"""The speculative callbacks skip the token history for a self-drafting model.

, phase R build step 6. The serve
callback (`serve.make_forward_cb`) and the offline worker
(`InferenceWorker._prepare_verify_batch`) used to keep every request's tokens
in a Python list and copy the batch's whole token array each step to write
drafts into it. A model that drafts for itself (DeepSeek-V4 MTP,
`ModelDraftProposer`) reads neither: its drafts live on the device and the
model fills the draft slots. `ModelDraftProposer.needs_context = False` now
tells the callers to skip both. A proposer without the attribute (n-gram, a
draft model) keeps today's behaviour.

Since plan-2026-11-09 M1a a self-drafting model decides acceptance on the
device and takes the PLAIN callback: no history, no token copy, no Python
accept loop; its runner returns the raw counts and tokens (`spec_emitted`),
the callback applies the EOS rule, and the `max_new_tokens` cut is the C++
serve loop's (tests/test_v4_mtp_gpu_accept.py, `SpecLengthCutTest`).

Also checked:
- the accept loop and the `max_new_tokens` cut still work over several steps
  for a host-side proposer;
- a prompt's final chunk of K + 1 tokens (spec_k = 0) is not a verify row;
- variable per-row `0 < spec_k[i] <= K` is accepted (Track C PR 1 adaptive
  governor / tail truncation, with `spec_k[i] == 0` on miss), while negative or
  `> K` values are refused;
- `CppNgramProposer` reads C++-injected drafts from `batch["token_ids"]` with
  no token copy and no Python `_ctx`, and `verify_rejection_one_hot` matches
  `verify_greedy` at `temperature=0` and the target softmax at `T>0`.

Stub runners, no GPU, no pytest:
`PYTHONPATH=python python tests/test_spec_callbacks_need_context.py`.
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
from tnd.speculative import (  # noqa: E402
    CppNgramProposer, ModelDraftProposer, proposer_drafts_in_batch,
    proposer_needs_context, verify_greedy, verify_rejection_one_hot,
    verify_rows_from_spec_k,
)


def _no_sampling_params(**_kwargs):
    return None


def _cell(fn, name):
    return fn.__closure__[fn.__code__.co_freevars.index(name)].cell_contents


def _closure_var(cb, name):
    """The callback's state `name` (`_ctx`, `_out_len`): it lives in the
    closure of `_remember`, which the step function holds."""
    return _cell(_cell(_cell(cb, "_forward_cb_spec_impl"), "_remember"), name)


class _ScriptedRunner:
    """A runner that verifies in one forward. Each call pops the next step's
    script: per row (tokens sampled, per-position argmax or None), plus the
    drafts a self-drafting model reports. Records the token array it got."""

    def __init__(self, steps, self_drafting):
        self.model = types.SimpleNamespace(handles_spec_verify=True)
        self.kv_cache = None
        self.steps = list(steps)
        self.self_drafting = self_drafting
        self.seen = []
        self.cuts = []

    def mark_spec_rollback(self, batch, rows, drafts=None):
        """The serve callback reports the rows its EOS rule cut
        (`GenerationModelRunner.mark_spec_rollback`)."""
        self.cuts.append(([int(r) for r in rows], drafts))

    def forward(self, batch, sampling_params, output_token_ids):
        rows, model_drafts = self.steps.pop(0)
        n = int(batch["num_reqs"])
        self.seen.append(batch["token_ids"])
        out = {
            "req_ids": np.asarray(batch["req_ids"], dtype=np.uint64)[:n],
            "tokens": np.asarray([t for t, _ in rows], dtype=np.int32),
            "finished": np.zeros(n, dtype=bool),
        }
        if not any(p is not None for _, p in rows):
            return out
        if self.self_drafting:
            return _device_accept(out, rows, model_drafts)
        out["per_position_argmax"] = [None if p is None else np.asarray(p, dtype=np.int32)
                                      for _, p in rows]
        return out


def _device_accept(out, rows, model_drafts):
    """What the model runner returns for a model that decides acceptance on
    the device (`model_runner.spec_accept_outputs`): raw counts, the tokens per
    row, the verify rows."""
    drafts = iter(model_drafts)
    acc, em = [], []
    for t, p in rows:
        if p is None:
            acc.append(1)
            em.append([t, 0])
            continue
        acc.append(2 if next(drafts)[0] == p[0] else 1)
        em.append(list(p))
    out.update(accepted_counts=np.asarray(acc, np.int32),
               spec_emitted=np.asarray(em, np.int32),
               spec_verify=np.asarray([p is not None for _, p in rows]))
    return out


def _batch(rows):
    """`rows`: [(rid, tokens, seq_len, spec_k)]. A fresh dict with the keys the
    bridge writes, `spec_k` included."""
    toks = [t for _, ts, _, _ in rows for t in ts]
    qsl = np.concatenate([[0], np.cumsum([len(ts) for _, ts, _, _ in rows])]).astype(np.int32)
    return {
        "num_reqs": len(rows), "num_tokens": len(toks),
        "num_decodes": 0, "num_prefills": len(rows), "max_seq_len": 64,
        "req_ids": np.asarray([r for r, *_ in rows], dtype=np.uint64),
        "query_start_loc": qsl,
        "seq_lens": np.asarray([s for _, _, s, _ in rows], dtype=np.int32),
        "token_ids": np.asarray(toks, dtype=np.int32),
        "spec_k": np.asarray([k for *_, k in rows], dtype=np.int32),
    }


# K = 1, max_new_tokens = 5. Request 1: a 4-token prompt. Request 2: a prompt's
# final chunk of exactly K + 1 = 2 tokens (spec_k = 0, not a verify row).
STEPS = [
    ([(1, [11, 12, 13, 14], 4, 0), (2, [21, 22], 6, 0)],
     ([(50, None), (60, None)], None)),
    # 1 rejects its draft (9 != 51) and emits 51; 2 accepts 61 and emits 61, 62.
    ([(1, [50, 0], 6, 1), (2, [60, 0], 8, 1)],
     ([(51, [51, 52]), (61, [61, 62])], [[9], [61]])),
    # both accept: 1 reaches 4 tokens, 2 reaches 5 and finishes.
    ([(1, [51, 0], 7, 1), (2, [62, 0], 10, 1)],
     ([(53, [53, 54]), (63, [63, 64])], [[53], [63]])),
    # 1 accepts two tokens but has room for one: cut to [55], finished.
    ([(1, [54, 0], 9, 1)],
     ([(55, [55, 56])], [[55]])),
]
EMITTED = [[[50], [60]], [[51], [61, 62]], [[53, 54], [63, 64]], [[55]]]
FINISHED = [[False, False], [False, False], [False, True], [True]]
# A self-drafting model's callback leaves the length cut to C++: step 4 keeps
# both tokens and no row finishes here.
EMITTED_DEVICE = EMITTED[:3] + [[[55, 56]]]
FINISHED_DEVICE = [[False] * len(f) for f in FINISHED]


class _NoPropose(ModelDraftProposer):
    def propose(self, *a, **k):
        raise AssertionError("a self-drafting proposer must not be asked for drafts")


class ServeSelfDraftingTest(unittest.TestCase):

    def _run(self, proposer, self_drafting):
        runner = _ScriptedRunner([s for _, s in STEPS], self_drafting)
        cb = make_forward_cb(runner, proposer=proposer, num_spec_tokens=1, eos_token_ids=[])
        originals, outs = [], []
        with mock.patch("tnd.serve.make_sampling_params", _no_sampling_params):
            for rows, _ in STEPS:
                b = _batch(rows)
                originals.append(b["token_ids"])
                outs.append(cb(b, {"max_new_tokens": 5}, None))
        return cb, runner, originals, outs

    def _expect_accept_and_cut(self, outs, emitted=EMITTED, finished=FINISHED):
        for step, out in enumerate(outs):
            em = out.get("emitted_token_ids")
            acc = out.get("accepted_counts")
            if em is None:                        # a plain result: one token per row
                em = [[int(t)] for t in out["tokens"]]
                acc = np.ones(len(em), dtype=np.int32)
            elif not isinstance(em, list):        # the flat array of the plain callback
                off = out["new_token_offsets"]
                em = [em[off[i]:off[i + 1]].tolist() for i in range(len(off) - 1)]
            self.assertEqual(em, emitted[step], f"step {step}")
            self.assertEqual(acc.tolist(), [len(e) for e in emitted[step]])
            self.assertEqual(out["finished"].tolist(), finished[step], f"step {step}")

    def test_model_draft_proposer_needs_no_context(self):
        self.assertFalse(proposer_needs_context(ModelDraftProposer()))
        self.assertTrue(proposer_needs_context(types.SimpleNamespace()),
                        "an unknown proposer class keeps today's behaviour")

    def test_self_drafting_model_takes_the_plain_callback(self):
        cb, runner, originals, outs = self._run(_NoPropose(), self_drafting=True)
        # The runner got the bridge's own token array every step: no copy.
        for orig, got in zip(originals, runner.seen):
            self.assertIs(got, orig)
        self.assertNotIn("_forward_cb_spec_impl", cb.__code__.co_freevars,
                         "no speculative callback: no history, no accept loop")
        self._expect_accept_and_cut(outs, EMITTED_DEVICE, FINISHED_DEVICE)
        # Step 1's 2-token final prompt chunk kept its prompt tokens.
        self.assertEqual(runner.seen[0].tolist(), [11, 12, 13, 14, 21, 22])
        # A prompt step without verify rows passes as a plain result; the C++
        # bridge reads it as one token per row.
        self.assertNotIn("accepted_counts", outs[0])

    def test_a_host_side_proposer_still_gets_history_and_writes_drafts(self):
        calls = []

        def propose(ctxs, rids):
            calls.append(([list(c) for c in ctxs], [int(r) for r in rids]))
            return np.asarray([[[9], [61]], [[53], [63]], [[55]]][len(calls) - 1])

        # No `needs_context` attribute: the old behaviour.
        proposer = types.SimpleNamespace(propose=propose)
        cb, runner, originals, outs = self._run(proposer, self_drafting=False)
        # Drafts reach the batch: a copy whose draft slots hold them.
        self.assertIsNot(runner.seen[1], originals[1])
        self.assertEqual(runner.seen[1].tolist(), [50, 9, 60, 61])
        # The proposer drafted from each request's prompt and emitted tokens.
        ctxs, rids = calls[0]
        self.assertEqual(rids, [1, 2])
        self.assertEqual(ctxs, [[11, 12, 13, 14, 50], [21, 22, 60]])
        self.assertEqual(calls[1][0][0], [11, 12, 13, 14, 50, 51])
        self._expect_accept_and_cut(outs)

    def test_variable_spec_k_accepted_and_overflow_refused(self):
        # Track C PR 1: variable per-row 0 < spec_k[i] <= K is valid (miss -> 0,
        # tail truncation or adaptive governor -> 1..K).
        b_var = {"spec_k": np.asarray([4, 0, 2], dtype=np.int32)}
        self.assertEqual(verify_rows_from_spec_k(b_var, 3, 4), [0, 2])
        self.assertEqual(verify_rows_from_spec_k(b_var, 2, 4), [0])
        self.assertEqual(verify_rows_from_spec_k({}, 3, 4), [], "no spec_k: no verify row")
        # Rows exceeding num_spec_tokens or negative spec_k are still refused.
        b_over = {"spec_k": np.asarray([4, 0, 5], dtype=np.int32)}
        with self.assertRaises(ValueError):
            verify_rows_from_spec_k(b_over, 3, 4)
        b_neg = {"spec_k": np.asarray([4, -1, 2], dtype=np.int32)}
        with self.assertRaises(ValueError):
            verify_rows_from_spec_k(b_neg, 3, 4)


class CppNgramServeCallbackTest(unittest.TestCase):
    def test_cpp_ngram_proposer_reads_variable_drafts_without_copy_or_ctx(self):
        proposer = CppNgramProposer(num_spec_tokens=4, min_ngram=2, max_ngram=4)
        self.assertFalse(proposer_needs_context(proposer))
        self.assertTrue(proposer_drafts_in_batch(proposer))

        # Row 0: spec_k=4 (accepts 2 drafts + recovered 99);
        # Row 1: spec_k=0 (miss -> plain 1-token decode, emits 71);
        # Row 2: spec_k=2 (tail truncation, accepts all 2 drafts + bonus 88).
        runner = _ScriptedRunner(
            [([(11, [11, 12, 99, 0, 0]), (71, None), (21, [21, 22, 88])], None)],
            self_drafting=False,
        )
        cb = make_forward_cb(runner, proposer=proposer, num_spec_tokens=4, eos_token_ids=[])
        batch = _batch([
            (1, [10, 11, 12, 13, 14], 20, 4),
            (2, [70], 30, 0),
            (3, [20, 21, 22], 15, 2),
        ])
        orig_tokens = batch["token_ids"]
        with mock.patch("tnd.serve.make_sampling_params", _no_sampling_params):
            out = cb(batch, {"max_new_tokens": 100}, None)

        # Zero copy of batch["token_ids"] and zero Python _ctx duplication.
        self.assertIs(runner.seen[0], orig_tokens)
        self.assertEqual(_closure_var(cb, "_ctx"), {})
        self.assertEqual(out["emitted_token_ids"], [[11, 12, 99], [71], [21, 22, 88]])
        self.assertEqual(out["accepted_counts"].tolist(), [3, 1, 3])


class VerifyRejectionOneHotTest(unittest.TestCase):
    def test_temp_zero_matches_verify_greedy_and_eos(self):
        logits_row0 = np.zeros((4, 8), dtype=np.float64)
        logits_row0[0, 2] = 5.0
        logits_row0[1, 3] = 5.0
        logits_row0[2, 7] = 5.0  # mismatch vs draft 4
        logits_row0[3, 1] = 5.0

        logits_row1 = np.zeros((3, 8), dtype=np.float64)
        logits_row1[0, 5] = 5.0
        logits_row1[1, 6] = 5.0  # EOS
        logits_row1[2, 1] = 5.0

        acc, emitted, fin = verify_rejection_one_hot(
            [logits_row0, logits_row1],
            [np.array([2, 3, 4]), np.array([5, 6])],
            temperatures=0.0,
            eos_ids=[6],
        )
        self.assertEqual(emitted, [[2, 3, 7], [5, 6]])
        self.assertEqual(acc.tolist(), [3, 2])
        self.assertEqual(fin.tolist(), [False, True])

        # Exact parity with verify_greedy on row 0.
        g_acc, g_emitted, g_fin = verify_greedy(
            [np.argmax(logits_row0, axis=-1)], np.array([[2, 3, 4]]), eos_ids=[6],
        )
        self.assertEqual(g_emitted[0], emitted[0])
        self.assertEqual(int(g_acc[0]), int(acc[0]))
        self.assertEqual(bool(g_fin[0]), bool(fin[0]))

    def test_deterministic_uniforms_and_residual_never_resamples_rejected(self):
        # Single draft d=0 with p(0)=0.25, p(1)=0.50, p(2)=0.25.
        probs = np.array([0.25, 0.50, 0.25], dtype=np.float64)
        logits_pos0 = np.log(probs)
        logits_bonus = np.log(np.array([0.1, 0.2, 0.7], dtype=np.float64))
        logits = np.stack([logits_pos0, logits_bonus], axis=0)

        # Reject (u_acc = 0.30 >= 0.25): residual puts 0 mass on token 0,
        # 2/3 on token 1, 1/3 on token 2.
        acc_r, em_r, _ = verify_rejection_one_hot(
            [logits], [np.array([0])], temperatures=1.0,
            uniforms_accept=[np.array([0.30])], uniforms_sample=np.array([0.01]),
        )
        self.assertEqual(em_r, [[1]])
        self.assertEqual(acc_r.tolist(), [1])

        acc_r2, em_r2, _ = verify_rejection_one_hot(
            [logits], [np.array([0])], temperatures=1.0,
            uniforms_accept=[np.array([0.30])], uniforms_sample=np.array([0.90]),
        )
        self.assertEqual(em_r2, [[2]])
        self.assertEqual(acc_r2.tolist(), [1])

        # Accept (u_acc = 0.10 < 0.25): emits draft 0 + bonus sampled from logits_bonus.
        acc_a, em_a, _ = verify_rejection_one_hot(
            [logits], [np.array([0])], temperatures=1.0,
            uniforms_accept=[np.array([0.10])], uniforms_sample=np.array([0.50]),
        )
        self.assertEqual(em_a, [[0, 2]])
        self.assertEqual(acc_a.tolist(), [2])

    def test_lossless_marginal_distribution_matches_target_softmax(self):
        rng = np.random.default_rng(20261218)
        target_p = np.array([0.15, 0.35, 0.30, 0.20], dtype=np.float64)
        logits = np.stack([np.log(target_p), np.log(target_p)], axis=0)
        n_trials = 20000
        counts = np.zeros(4, dtype=np.int64)
        for _ in range(n_trials):
            _, em, _ = verify_rejection_one_hot(
                [logits], [np.array([1])], temperatures=1.0, rng=rng,
            )
            counts[em[0][0]] += 1
        empirical = counts / float(n_trials)
        np.testing.assert_allclose(empirical, target_p, atol=0.015)


class ServeKFourTest(unittest.TestCase):
    def test_k4_writes_four_drafts_into_a_whole_verify_row(self):
        runner = _ScriptedRunner([([(5, [5, 5, 5, 5, 5]), (8, None)], None)], self_drafting=False)
        proposer = types.SimpleNamespace(propose=lambda c, r: np.asarray([[1, 2, 3, 4]]))
        cb = make_forward_cb(runner, proposer=proposer, num_spec_tokens=4, eos_token_ids=[])
        with mock.patch("tnd.serve.make_sampling_params", _no_sampling_params):
            out = cb(_batch([(1, [40, 0, 0, 0, 0], 20, 4), (2, [70], 30, 0)]),
                     {"max_new_tokens": 100}, None)
        self.assertEqual(runner.seen[0].tolist(), [40, 1, 2, 3, 4, 70])
        self.assertEqual(out["emitted_token_ids"], [[5], [8]])


def _worker(proposer, active):
    from tnd.worker import InferenceWorker

    w = InferenceWorker.__new__(InferenceWorker)
    w._num_spec_tokens = 1
    w._active = active
    w._fi_verify_one_forward = True
    w._proposer = proposer
    return w


def _active(prompt_len, outputs):
    sub = types.SimpleNamespace(_tokenized=[list(range(prompt_len))])
    return types.SimpleNamespace(finished=False, submission=sub, prompt_index=0,
                                 output_token_ids=list(outputs))


def _worker_batch():
    b = _batch([(1, [50, 0], 18, 1), (2, [21, 22], 6, 0)])
    b["slot_mapping"] = np.arange(4, dtype=np.int32)
    b["positions"] = np.arange(4, dtype=np.int32)
    b["block_table"] = np.zeros((2, 4), dtype=np.int32)
    return b


class WorkerSelfDraftingTest(unittest.TestCase):
    def test_model_draft_proposer_gets_no_context_and_no_copy(self):
        w = _worker(_NoPropose(), {1: _active(16, [50]), 2: _active(6, [])})
        b = _worker_batch()
        before = b["token_ids"]
        meta = w._prepare_verify_batch(b)
        self.assertIs(b["token_ids"], before, "no token copy")
        self.assertEqual(meta[0]["drafts"].tolist(), [0])
        self.assertEqual(meta[0]["window"].tolist(), [50, 0])
        self.assertIsNone(meta[1], "the final prompt chunk of K + 1 tokens is not a verify row")
        self.assertNotIn("is_spec_verify", b)

    def test_a_host_side_proposer_drafts_from_the_request(self):
        seen = []

        def propose(ctxs, rids):
            seen.append(ctxs)
            return np.asarray([[7]])

        w = _worker(types.SimpleNamespace(propose=propose), {1: _active(16, [50]), 2: _active(6, [])})
        b = _worker_batch()
        meta = w._prepare_verify_batch(b)
        self.assertEqual(seen, [[list(range(16)) + [50]]])
        self.assertEqual(np.asarray(b["token_ids"]).tolist(), [50, 7, 21, 22])
        self.assertEqual(meta[0]["drafts"].tolist(), [7])


if __name__ == "__main__":
    unittest.main()
