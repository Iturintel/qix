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
- a verify row must carry all K drafts: a partial row (0 < spec_k < K) is
  refused instead of failing on a shape (the scheduler never makes one).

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
    ModelDraftProposer, proposer_needs_context, verify_rows_from_spec_k,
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

    def test_a_partial_verify_row_is_refused(self):
        b = {"spec_k": np.asarray([4, 0, 2], dtype=np.int32)}
        with self.assertRaises(ValueError):
            verify_rows_from_spec_k(b, 3, 4)
        self.assertEqual(verify_rows_from_spec_k(b, 2, 4), [0])
        self.assertEqual(verify_rows_from_spec_k({}, 3, 4), [], "no spec_k: no verify row")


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
