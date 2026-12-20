"""Verify rows come from the scheduler's `spec_k`, not from a Python guess.

, phase R build step 3. The C++
scheduler writes `spec_k`, the number of draft tokens at the end of each row, into
the batch dict. A verify row is a row with `spec_k > 0`. Before it, `serve.py`
guessed "K + 1 tokens and a request seen before", which also matched a prompt's
final chunk of exactly K + 1 tokens: V4 then overwrote the chunk's second prompt
token with a draft. `worker.py` guessed with its own rule.

Build step 6 deleted the old guesses: a batch without `spec_k` has no verify
rows, and neither caller writes an `is_spec_verify` mask (the model runner
derives its own from `spec_k`).

These tests use stub runners and no GPU:
- the serve callback takes its verify rows from `spec_k`, and finds none in a
  batch without the key;
- the worker's `_prepare_verify_batch` does the same;
- the model runner derives its verify mask from `spec_k`, and falls back to the
  caller's `is_spec_verify` for a batch without it.
"""
import os
import sys
import types
import unittest
from unittest import mock

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_PY = os.path.join(_HERE, "..", "python")
if _PY not in sys.path:
    sys.path.insert(0, _PY)

from tnd.serve import make_forward_cb  # noqa: E402

_DRAFT = 7


class _StopAfterForward(RuntimeError):
    """Raised by the stub runner once it has recorded what the forward got."""


def _recording_runner(seen: list):
    """A V4-like runner (it verifies in one forward). Its forward records the
    verify mask and the token ids it receives. A step with a 2-token row then
    stops the callback; any other step returns one token per row, so the
    callback finishes it (and records the request ids it saw)."""

    class _Model:
        handles_spec_verify = True

    class _Runner:
        model = _Model()
        kv_cache = None

        def forward(self, batch, sampling_params, output_token_ids):
            mask = batch.get("is_spec_verify")
            seen.append({
                "mask": None if mask is None else np.asarray(mask, dtype=bool).tolist(),
                "token_ids": np.asarray(batch["token_ids"]).tolist(),
            })
            n = int(batch["num_reqs"])
            qsl = np.asarray(batch["query_start_loc"])
            if any(int(qsl[i + 1] - qsl[i]) == 2 for i in range(n)):
                raise _StopAfterForward()
            return {
                "req_ids": np.asarray(batch["req_ids"], dtype=np.uint64)[:n],
                "tokens": np.zeros(n, dtype=np.int32),
                "finished": np.zeros(n, dtype=bool),
            }

    return _Runner()


def _batch(dict_, rows, spec_k=None):
    """Fill the reused batch dict. `rows` is [(rid, n_tokens, seq_len)]."""
    lens = [n for _, n, _ in rows]
    qsl = np.concatenate([[0], np.cumsum(lens)]).astype(np.int32)
    dict_.update({
        "num_reqs": len(rows), "num_decodes": 0, "num_prefills": len(rows),
        "max_seq_len": max(s for _, _, s in rows),
        "req_ids": np.asarray([r for r, _, _ in rows], dtype=np.uint64),
        "query_start_loc": qsl,
        "seq_lens": np.asarray([s for _, _, s in rows], dtype=np.int32),
        "num_tokens": int(qsl[-1]),
        "token_ids": np.arange(100, 100 + int(qsl[-1]), dtype=np.int32),
    })
    if spec_k is None:
        dict_.pop("spec_k", None)
    else:
        dict_["spec_k"] = np.asarray(spec_k, dtype=np.int32)
    return dict_


def _no_sampling_params(**_kwargs):
    return None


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


class ServeCallbackReadsSpecKTest(unittest.TestCase):
    """K = 1. Request 1 is a chunked prompt; request 2 is generating. Step one
    runs a chunk of each prompt, so both request ids are known. Step two holds
    request 1's final prompt chunk of exactly 2 tokens and request 2's verify
    row of 2 tokens. The batch cannot tell them apart by shape."""

    def _run(self, with_spec_k: bool):
        fake_speculative = _fake_speculative()
        seen: list = []
        batch: dict = {}
        with mock.patch.dict(sys.modules, {"tnd.speculative": fake_speculative}):
            forward_cb = make_forward_cb(
                _recording_runner(seen), eos_token_ids=2,
                proposer=types.SimpleNamespace(
                    propose=lambda ctxs, rids: [[_DRAFT]] * len(rids)),
                num_spec_tokens=1,
            )
            with mock.patch("tnd.serve.make_sampling_params", _no_sampling_params):
                first = [(1, 16, 16), (2, 16, 16)]
                forward_cb(_batch(batch, first, [0, 0] if with_spec_k else None), {}, None)
                second = [(1, 2, 18), (2, 2, 18)]
                with self.assertRaises(_StopAfterForward):
                    forward_cb(_batch(batch, second, [0, 1] if with_spec_k else None), {}, None)
        return seen

    def test_final_prompt_chunk_of_k_plus_one_tokens_is_not_a_verify_row(self):
        seen = self._run(with_spec_k=True)
        # The callback writes no mask: the runner reads `spec_k` itself.
        self.assertEqual([s["mask"] for s in seen], [None, None])
        # Row 0 (the prompt chunk) keeps both prompt tokens; row 1's second
        # slot holds the draft.
        self.assertEqual(seen[1]["token_ids"], [100, 101, 102, _DRAFT])

    def test_without_spec_k_there_is_no_verify_row(self):
        """A hand-built batch without `spec_k` has no verify rows (build step 6
        deleted the old "K + 1 tokens and seen before" guess, which took the
        prompt chunk for a verify row too). No draft is written."""
        seen = self._run(with_spec_k=False)
        self.assertEqual([s["mask"] for s in seen], [None, None])
        self.assertEqual(seen[1]["token_ids"], [100, 101, 102, 103])

    def test_a_step_after_a_verify_step_writes_no_drafts(self):
        """The dict is reused: a prompt-only step after a verify step has
        `spec_k` all 0, so it gets no draft and no mask."""
        fake_speculative = _fake_speculative()
        seen: list = []
        batch: dict = {}
        with mock.patch.dict(sys.modules, {"tnd.speculative": fake_speculative}):
            forward_cb = make_forward_cb(
                _recording_runner(seen), eos_token_ids=2,
                proposer=types.SimpleNamespace(
                    propose=lambda ctxs, rids: [[_DRAFT]] * len(rids)),
                num_spec_tokens=1,
            )
            with mock.patch("tnd.serve.make_sampling_params", _no_sampling_params):
                with self.assertRaises(_StopAfterForward):
                    forward_cb(_batch(batch, [(2, 2, 18)], [1]), {}, None)
                with self.assertRaises(_StopAfterForward):
                    forward_cb(_batch(batch, [(3, 2, 2)], [0]), {}, None)
        self.assertEqual(seen[0]["token_ids"], [100, _DRAFT])
        self.assertEqual(seen[1]["token_ids"], [100, 101])
        self.assertEqual([s["mask"] for s in seen], [None, None])


def _worker(K, active, one_forward=True):
    """An InferenceWorker with only what `_prepare_verify_batch` reads."""
    from tnd.worker import InferenceWorker

    w = InferenceWorker.__new__(InferenceWorker)
    w._num_spec_tokens = K
    w._active = active
    w._fi_verify_one_forward = one_forward
    w._proposer = types.SimpleNamespace(
        propose=lambda ctxs, rids: np.full((len(rids), K), _DRAFT, dtype=np.int32))
    return w


def _active(prompt_len, outputs):
    sub = types.SimpleNamespace(_tokenized=[list(range(prompt_len))])
    return types.SimpleNamespace(finished=False, submission=sub, prompt_index=0,
                                 output_token_ids=list(outputs))


def _worker_batch(rows, spec_k=None):
    b = _batch({}, rows, spec_k)
    n = b["num_tokens"]
    b["slot_mapping"] = np.arange(n, dtype=np.int32)
    b["positions"] = np.arange(n, dtype=np.int32)
    b["block_table"] = np.zeros((len(rows), 4), dtype=np.int32)
    return b


class WorkerReadsSpecKTest(unittest.TestCase):
    """K = 1. Row 0 is a verify row (request past its 16-token prompt). Row 1 is
    a 2-token row the scheduler marks with spec_k = 0."""

    def _rows(self):
        return [(1, 2, 18), (2, 2, 18)]

    def test_verify_rows_are_the_rows_with_spec_k(self):
        # Request 2 is past its prompt too, so the old rule would take row 1;
        # spec_k says it carries no draft, and that wins.
        w = _worker(1, {1: _active(16, [5]), 2: _active(16, [5])})
        b = _worker_batch(self._rows(), spec_k=[1, 0])
        meta = w._prepare_verify_batch(b)
        self.assertIsNotNone(meta[0])
        self.assertIsNone(meta[1])
        # No mask: the model runner derives it from the same spec_k.
        self.assertNotIn("is_spec_verify", b)
        self.assertEqual(np.asarray(b["token_ids"]).tolist(), [100, _DRAFT, 102, 103])

    def test_spec_k_all_zero_means_no_verify_row(self):
        w = _worker(1, {1: _active(16, [5]), 2: _active(16, [5])})
        b = _worker_batch(self._rows(), spec_k=[0, 0])
        self.assertIsNone(w._prepare_verify_batch(b))
        self.assertNotIn("is_spec_verify", b)

    def test_without_spec_k_there_is_no_verify_row(self):
        # Build step 6 deleted the old rule ("K + 1 tokens, prompt computed"),
        # which would have taken row 0. A batch without spec_k has none.
        w = _worker(1, {1: _active(16, [5]), 2: _active(17, [])})
        b = _worker_batch(self._rows())
        self.assertIsNone(w._prepare_verify_batch(b))
        self.assertNotIn("is_spec_verify", b)
        self.assertEqual(np.asarray(b["token_ids"]).tolist(), [100, 101, 102, 103])


class ModelRunnerMaskFromSpecKTest(unittest.TestCase):
    def _runner(self, one_forward=True):
        from tnd.model_runner import GenerationModelRunner

        r = GenerationModelRunner.__new__(GenerationModelRunner)
        r.model = types.SimpleNamespace(handles_spec_verify=one_forward)
        r.kv_cache = types.SimpleNamespace(_flashinfer_prefill_runner=None)
        return r

    def test_mask_is_spec_k_above_zero(self):
        r = self._runner()
        mask = r._spec_verify_mask({"spec_k": np.array([0, 1, 0, 9], dtype=np.int32)}, 3)
        self.assertEqual(mask.tolist(), [False, True, False])

    def test_spec_k_wins_over_a_stale_is_spec_verify(self):
        r = self._runner()
        batch = {"spec_k": np.array([1, 0], dtype=np.int32),
                 "is_spec_verify": np.array([True, True])}
        self.assertEqual(r._spec_verify_mask(batch, 2).tolist(), [True, False])

    def test_no_drafts_is_no_mask(self):
        r = self._runner()
        self.assertIsNone(r._spec_verify_mask({"spec_k": np.zeros(4, dtype=np.int32)}, 4))
        self.assertIsNone(r._spec_verify_mask({}, 4))

    def test_without_spec_k_falls_back_to_is_spec_verify(self):
        r = self._runner()
        batch = {"is_spec_verify": np.array([False, True, False])}
        self.assertEqual(r._spec_verify_mask(batch, 3).tolist(), [False, True, False])
        self.assertIsNone(r._spec_verify_mask({"is_spec_verify": np.zeros(3, bool)}, 3))

    def test_a_runner_without_a_one_forward_verify_takes_no_mask_from_spec_k(self):
        """No FlashInfer paged-prefill runner and no `handles_spec_verify`: the
        callers verify with sequential decodes and set no mask, so `spec_k`
        must not create one. A caller's explicit `is_spec_verify` still works."""
        r = self._runner(one_forward=False)
        self.assertIsNone(r._spec_verify_mask({"spec_k": np.array([1, 0], dtype=np.int32)}, 2))
        self.assertEqual(
            r._spec_verify_mask({"is_spec_verify": np.array([True, False])}, 2).tolist(),
            [True, False])

    def test_a_flashinfer_prefill_runner_counts_as_one_forward(self):
        r = self._runner(one_forward=False)
        r.kv_cache = types.SimpleNamespace(_flashinfer_prefill_runner=object())
        mask = r._spec_verify_mask({"spec_k": np.array([1, 0], dtype=np.int32)}, 2)
        self.assertEqual(mask.tolist(), [True, False])


class _ReachedEagerVerify(RuntimeError):
    """Sentinel raised when `_forward_impl` cleanly bypasses the verify CUDA graph
    and enters the eager verify path."""


class VerifyGraphUniformKGateTest(unittest.TestCase):
    """Audit CRITICAL fix: VerifyCUDAGraphRunner assumes constant-stride
    `qo_indptr = [0, K+1, 2(K+1), ...]`, so it must verify uniform row lengths
    via `query_start_loc` and match the captured runner's `K`."""

    def test_unequal_lengths_averaging_to_integer_returns_none(self):
        from tnd.model_runner import _verify_graph_uniform_k

        # B=2, spec_k=[1, 3] -> row lens [2, 4], qsl=[0, 2, 6], 6 % 2 == 0!
        batch = {"query_start_loc": np.array([0, 2, 6], dtype=np.int32)}
        self.assertIsNone(_verify_graph_uniform_k(batch, num_reqs=2, num_tokens=6))

    def test_uniform_lengths_returns_k(self):
        from tnd.model_runner import _verify_graph_uniform_k

        batch = {"query_start_loc": np.array([0, 3, 6], dtype=np.int32)}
        self.assertEqual(_verify_graph_uniform_k(batch, num_reqs=2, num_tokens=6), 2)

        # Extra trailing slots in reused buffer are ignored past num_reqs + 1.
        batch_padded = {"query_start_loc": np.array([0, 5, 10, 99], dtype=np.int32)}
        self.assertEqual(_verify_graph_uniform_k(batch_padded, num_reqs=2, num_tokens=10), 4)

    def test_plain_one_token_rows_returns_none(self):
        from tnd.model_runner import _verify_graph_uniform_k

        batch = {"query_start_loc": np.array([0, 1, 2], dtype=np.int32)}
        self.assertIsNone(_verify_graph_uniform_k(batch, num_reqs=2, num_tokens=2))

    def test_missing_or_malformed_query_start_loc_returns_none(self):
        from tnd.model_runner import _verify_graph_uniform_k

        self.assertIsNone(_verify_graph_uniform_k({}, num_reqs=2, num_tokens=6))
        self.assertIsNone(_verify_graph_uniform_k({"query_start_loc": None}, 2, 6))
        self.assertIsNone(
            _verify_graph_uniform_k({"query_start_loc": np.array([0, 3], dtype=np.int32)}, 2, 6)
        )
        self.assertIsNone(
            _verify_graph_uniform_k({"query_start_loc": np.array([1, 4, 7], dtype=np.int32)}, 2, 6)
        )
        self.assertIsNone(
            _verify_graph_uniform_k({"query_start_loc": np.array([0, 3, 7], dtype=np.int32)}, 2, 6)
        )
        self.assertIsNone(_verify_graph_uniform_k({"query_start_loc": np.array([0, 3])}, 0, 0))

    def _stub_runner_for_verify_graph(self, vg_runner):
        from tnd.model_runner import GenerationModelRunner

        r = GenerationModelRunner.__new__(GenerationModelRunner)
        r.model = types.SimpleNamespace(handles_spec_verify=False, records_graph_hits=True)
        r.kv_cache = types.SimpleNamespace(
            dtype=None,
            cache=None,
            _flashinfer_runner=None,
            _flashinfer_prefill_runner=object(),
            _mla_runner=None,
            block_size=16,
            head_dim=64,
        )
        r._use_cuda_graph = True
        r._verify_graph_disabled = False
        r._verify_graph_runner = vg_runner
        r._graph_runner = None
        r._step_plan = None
        r.max_batch_size = 8
        r.device = "cpu"
        r._h2d_long = mock.Mock(side_effect=_ReachedEagerVerify("eager verify"))
        return r

    def _pure_verify_batch(self, spec_k_list):
        lens = [k + 1 for k in spec_k_list]
        qsl = np.concatenate([[0], np.cumsum(lens)]).astype(np.int32)
        n_reqs = len(spec_k_list)
        n_toks = int(qsl[-1])
        return {
            "num_reqs": n_reqs,
            "num_tokens": n_toks,
            "num_decodes": 0,
            "num_prefills": n_reqs,
            "max_seq_len": 32,
            "req_ids": np.arange(1, n_reqs + 1, dtype=np.uint64),
            "req_indices": np.arange(n_reqs, dtype=np.int32),
            "token_ids": np.arange(100, 100 + n_toks, dtype=np.int32),
            "positions": np.arange(n_toks, dtype=np.int32),
            "slot_mapping": np.arange(n_toks, dtype=np.int32),
            "block_table": np.zeros((n_reqs, 4), dtype=np.int32),
            "seq_lens": np.full(n_reqs, 32, dtype=np.int32),
            "query_start_loc": qsl,
            "sample_indices": (qsl[1:] - 1).astype(np.int32),
            "spec_k": np.asarray(spec_k_list, dtype=np.int32),
        }

    def _greedy_sp(self):
        return types.SimpleNamespace(
            temperature=0.0,
            penalties_active=False,
            logprobs=None,
            seed=None,
        )

    def test_k_mismatch_cleanly_skips_verify_graph_without_warning_or_error(self):
        import tnd.model_runner as mr

        fake_vg = types.SimpleNamespace(
            K=4,
            run=mock.Mock(side_effect=AssertionError("verify graph must not run on K mismatch")),
        )
        r = self._stub_runner_for_verify_graph(fake_vg)
        batch = self._pure_verify_batch([2, 2])  # uniform _vg_k=2 != runner.K=4
        with mock.patch.object(mr.logger, "warning") as warn_mock:
            with self.assertRaises(_ReachedEagerVerify):
                r._forward_impl(batch, sampling_params=self._greedy_sp(), output_token_ids=None)
        fake_vg.run.assert_not_called()
        warn_mock.assert_not_called()

    def test_unequal_qsl_cleanly_skips_verify_graph_without_warning_or_error(self):
        import tnd.model_runner as mr

        fake_vg = types.SimpleNamespace(
            K=2,
            run=mock.Mock(side_effect=AssertionError("verify graph must not run on unequal qsl")),
        )
        r = self._stub_runner_for_verify_graph(fake_vg)
        batch = self._pure_verify_batch([1, 3])  # qsl=[0, 2, 6], avg row_len=3, non-uniform!
        with mock.patch.object(mr.logger, "warning") as warn_mock:
            with self.assertRaises(_ReachedEagerVerify):
                r._forward_impl(batch, sampling_params=self._greedy_sp(), output_token_ids=None)
        fake_vg.run.assert_not_called()
        warn_mock.assert_not_called()

    def test_matching_uniform_k_replays_verify_graph(self):
        import tnd.model_runner as mr

        ppa_flat = np.arange(10, 20, dtype=np.int32)
        fake_vg = types.SimpleNamespace(K=4, run=mock.Mock(return_value=ppa_flat))
        r = self._stub_runner_for_verify_graph(fake_vg)
        batch = self._pure_verify_batch([4, 4])
        with mock.patch.object(mr.logger, "warning") as warn_mock:
            out = r._forward_impl(batch, sampling_params=self._greedy_sp(), output_token_ids=None)
        fake_vg.run.assert_called_once()
        warn_mock.assert_not_called()
        self.assertEqual([a.tolist() for a in out["per_position_argmax"]],
                         [[10, 11, 12, 13, 14], [15, 16, 17, 18, 19]])


if __name__ == "__main__":
    unittest.main()
