"""A mixed step WITH verify rows may take the two-stream split (S1 of
the MTP mixed-step two-stream work).

TERMS. A *verify row* is a running request's share of a step under MTP: its last
token and one draft (2 tokens). A *mixed step* holds decode rows (1-token rows
and verify rows) and prompt rows. The *split* (`GenerationModelRunner.
_forward_overlap`) cuts the step into a decode half and a prompt half, runs them
on two CUDA streams and joins the results.

WHAT IS PROVEN ON THE CPU. The CPU has no streams; `torch.cuda`'s stream calls are
stubbed (as tests/test_overlap_enqueue_order.py does) and both halves run in
order on the host. So this proves the cut, the join and the gate, not the
concurrency (tests/test_v4_mtp_split_gpu.py, GPU only).

  * `SplitEqualsWholeTest`: the tiny V4 with its MTP block inside the REAL
    `GenerationModelRunner` (the shell of tests/v4_mtp_accept_driver.py). Two
    runners from the same seed run the same requests; on every mixed step with
    verify rows one takes `_forward_overlap`, the other `_forward_impl`. Equal,
    exactly: ``tokens``, ``finished``, ``accepted_counts``, ``spec_emitted``,
    ``spec_verify``, ``req_ids``, ``req_indices`` (so the row order), and the
    model state after every step (draft store, reject flags, the whole window
    pool -- main and MTP -- every compressor ring and shadow). Cases: one prompt
    beside several verify rows; two prompts of different lengths; an accepted and
    a rejected draft in the same step; a 1-token decode row beside verify rows;
    a later chunk of a prompt beside verify rows.
  * `SliceTest`: without verify rows the two halves are the old code's, byte for
    byte (the old functions are copied below); with verify rows the cut falls at
    the decode token count and carries the speculative keys.
  * `GateTest`: off by default; on only with ``TND_MTP_OVERLAP=1`` and a model that
    makes the accept decision on the device; never on the async loop's path.

    PYTHONPATH=python python tests/test_mtp_mixed_step_split.py
"""
from __future__ import annotations

import contextlib
import os
import sys
import types
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))
sys.path.insert(0, _HERE)

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_grad_enabled(False)

import v4_mtp_accept_driver as drv  # noqa: E402
from tnd import model_runner as MR  # noqa: E402
from tnd.sampler import SamplingParams  # noqa: E402

ENV = {"TND_V4_MTP_RAGGED": "0", "TND_V4_RAGGED": "0", "TND_V4_MOE_KERNEL": "gemv",
       "TND_MTP_OVERLAP": "1"}
OUT_KEYS = ("tokens", "finished", "accepted_counts", "spec_emitted", "spec_verify",
            "req_ids", "req_indices")


# ---- a CPU stand-in for the stream calls of `_forward_overlap` ---------------

class _Stream:
    cuda_stream = 0

    def wait_stream(self, other):
        pass


class _CudaProxy:
    """`torch.cuda` with the stream calls made inert; everything else is torch's."""

    @staticmethod
    def Stream(*a, **k):
        return _Stream()

    @staticmethod
    def current_stream(*a, **k):
        return _Stream()

    @staticmethod
    def stream(_s):
        return contextlib.nullcontext()

    def __getattr__(self, name):
        return getattr(torch.cuda, name)


class _TorchProxy:
    cuda = _CudaProxy()

    def __getattr__(self, name):
        return getattr(torch, name)


def split_runner(eos=()):
    """`drv.build_runner` plus the state `_forward_overlap` reads."""
    r = drv.build_runner(list(eos))
    r._overlap_mode = True
    r._prefill_stream = r._decode_stream = None
    r._overlap_decode_priority, r._overlap_decode_first = False, True
    r._prefill_graph_runner, r._ovl_prof = None, False
    r._ovl_stats = {"n": 0}
    r._tp_count = r._tp_skip = r._tp_step = 0
    r._tp = None
    return r


def state(m) -> dict:
    out = {"draft": m._spec_draft, "reject": m._spec_reject, "window": m._win.pool}
    for k, c in m._comps.items():
        for f in ("m", "l", "acc", "entries", "shadow_m", "shadow_l", "shadow_acc"):
            if getattr(c, f, None) is not None:
                out[f"{k}.{f}"] = getattr(c, f)
    return {k: v.clone() for k, v in out.items()}


def fold(order, out):
    """Fold a step's result into the requests as the C++ side does: a verify row
    yields its first ``accepted_counts`` tokens, any other row its one token."""
    acc = out.get("accepted_counts")
    for i, (rq, r) in enumerate(order):
        if r[0] == "prefill":
            rq.done_prompt += len(r[1])
        else:
            rq.n_decode += 1
        if r[0] == "verify" and acc is not None:
            emitted = [int(t) for t in out["spec_emitted"][i][:int(acc[i])]]
        else:
            emitted = [int(out["tokens"][i])]
        drv.fold(rq, r[0], emitted, bool(out["finished"][i]))


def has_verify_and_prompt(order) -> bool:
    kinds = {r[0] for _, r in order}
    return "verify" in kinds and "prefill" in kinds


class SplitEqualsWholeTest(unittest.TestCase):

    def _run(self, sc, steps=10):
        with mock.patch.dict(os.environ, ENV):
            truth = drv.truth_chains({**sc, "eos": []}) if any(
                r.get("force") for r in sc["reqs"]) else {}
            self._models.clear()                 # the truth run's model is not compared
            whole, split = drv.build_runner([]), split_runner()
            reqs = {"whole": [drv.Req(r, i) for i, r in enumerate(sc["reqs"])],
                    "split": [drv.Req(r, i) for i, r in enumerate(sc["reqs"])]}
            n_split = 0
            for step in range(steps):
                n_split += self._step(step, (whole, split), reqs, truth)
        self.assertGreater(n_split, 0, "no step took the split")
        return n_split

    def _step(self, step, runners, reqs, truth) -> int:
        whole, split = runners
        live = {k: drv._live(v, step) for k, v in reqs.items()}
        if not live["whole"]:
            return 0
        o_w, b_w = drv.make_batch([(rq, rq.row()) for rq in live["whole"]])
        o_s, b_s = drv.make_batch([(rq, rq.row()) for rq in live["split"]])
        drv.force_drafts(whole.model, o_w, truth)
        drv.force_drafts(split.model, o_s, truth)
        cut = has_verify_and_prompt(o_s)
        with torch.inference_mode():
            # as `GenerationModelRunner.forward`: one request-slot bind per step
            # (pre-develop's per-request HCA rings), before either arm runs it
            whole._bind_request_slots(b_w)
            split._bind_request_slots(b_s)
            out_w = whole._forward_impl(b_w, SamplingParams(temperature=0.0), None)
            out_s = self._split_forward(step, split, b_s, cut)
        self._same(step, out_w, out_s)
        if cut:
            self._seen.append([(r[0], r[2], int(out_s["accepted_counts"][i]))
                               for i, (_, r) in enumerate(o_s)])
        fold(o_w, out_w)
        fold(o_s, out_s)
        return int(cut)

    def _split_forward(self, step, split, batch, cut: bool):
        """The split runner's step: `_forward_overlap` (with the gate checked)
        for a mixed step with verify rows, `_forward_impl` for any other."""
        sp = SamplingParams(temperature=0.0)
        if not cut:
            return split._forward_impl(batch, sp, None)
        self.assertTrue(split._splits_mixed_step(batch), f"step {step}: the gate")
        with mock.patch.object(MR, "torch", _TorchProxy()):
            return split._forward_overlap(batch, sp, None)

    def _same(self, step, out_w, out_s):
        for k in OUT_KEYS:
            if k in out_w or k in out_s:
                self.assertTrue(np.array_equal(np.asarray(out_w[k]), np.asarray(out_s[k])),
                                f"step {step}: {k}: {out_w.get(k)} vs {out_s.get(k)}")
        sw, ss = state(self._models[0]), state(self._models[1])
        for k in sw:
            self.assertTrue(torch.equal(sw[k], ss[k]), f"step {step}: {k}")

    def run_case(self, sc, steps=10):
        """Run ``sc``; returns the split steps' rows: ``[(kind, first position,
        accepted_counts)]`` per split step."""
        self._seen = []
        with mock.patch.object(drv, "build_runner", side_effect=self._track(drv.build_runner)):
            self._run(sc, steps)
        return self._seen

    def _track(self, real):
        self._models = []

        def build(eos):
            r = real(eos)
            self._models.append(r.model)
            return r
        return build

    def test_one_prompt_beside_verify_rows(self):
        self.run_case({"reqs": [{"rid": 1, "prompt_len": 20}, {"rid": 2, "prompt_len": 17},
                                {"rid": 3, "prompt_len": 23},
                                {"rid": 4, "prompt_len": 30, "arrive": 2}]})

    def test_two_prompts_of_different_lengths(self):
        self.run_case({"reqs": [{"rid": 1, "prompt_len": 20}, {"rid": 2, "prompt_len": 15},
                                {"rid": 3, "prompt_len": 25, "arrive": 2},
                                {"rid": 4, "prompt_len": 9, "arrive": 2}]})

    def test_an_accepted_and_a_rejected_draft_in_one_step(self):
        # step 2: rid 1's verify step 1 is forced right, rid 2's forced wrong
        seen = self.run_case({"reqs": [
            {"rid": 1, "prompt_len": 20, "force": {"0": "a", "1": "a", "2": "a"}},
            {"rid": 2, "prompt_len": 18, "force": {"0": "r", "1": "r", "2": "r"}},
            {"rid": 3, "prompt_len": 30, "arrive": 2}]}, steps=6)
        self.assertTrue(any({1, 2} <= {a for k, _, a in rows if k == "verify"} for rows in seen),
                        f"no split step with both an accept and a reject: {seen}")

    def test_a_one_token_decode_row_beside_verify_rows(self):
        seen = self.run_case({"reqs": [{"rid": 1, "prompt_len": 20, "plain": [0, 1, 2, 3]},
                                       {"rid": 2, "prompt_len": 18},
                                       {"rid": 3, "prompt_len": 30, "arrive": 2}]}, steps=6)
        self.assertTrue(any("plain" in {k for k, _, _ in rows} for rows in seen), seen)

    def test_a_later_chunk_beside_verify_rows(self):
        # rid 3 arrives at step 2 with 60 tokens cut 24 + 36: its later chunk
        # (positions 24..59) runs at step 3 beside the verify rows
        seen = self.run_case({"reqs": [{"rid": 1, "prompt_len": 20}, {"rid": 2, "prompt_len": 18},
                                       {"rid": 3, "prompt_len": 60, "arrive": 2, "chunk": 24}]},
                             steps=6)
        self.assertTrue(any(k == "prefill" and p > 0 for rows in seen for k, p, _ in rows), seen)


# ---- the cut ------------------------------------------------------------------

def _old_decode_only(batch):
    """`_batch_slice_decode_only` at e5d7fc05, verbatim."""
    nd = int(batch["num_decodes"])
    sub = {
        "token_ids": batch["token_ids"][:nd], "positions": batch["positions"][:nd],
        "slot_mapping": batch["slot_mapping"][:nd], "block_table": batch["block_table"][:nd],
        "seq_lens": batch["seq_lens"][:nd],
        "query_start_loc": np.arange(nd + 1, dtype=np.int32),
        "req_ids": batch["req_ids"][:nd], "req_indices": batch["req_indices"][:nd],
        # pre-develop's request slots, carried by both halves since the merge
        "req_slots": None if batch.get("req_slots") is None else batch["req_slots"][:nd],
        "max_seq_len": int(batch.get("max_seq_len", 0)),
        "num_reqs": nd, "num_tokens": nd, "num_decodes": nd, "num_prefills": 0,
        "sample_indices": np.arange(nd, dtype=np.int32),
    }
    if batch.get("logit_bitmasks") is not None:
        sub["logit_bitmasks"] = batch["logit_bitmasks"][:nd]
    MR._copy_per_row_keys(batch, sub, 0, nd)
    return sub


def _old_prefill_only(batch):
    """`_batch_slice_prefill_only` at e5d7fc05, verbatim."""
    nd, nr, nt = int(batch["num_decodes"]), int(batch["num_reqs"]), int(batch["num_tokens"])
    qsl = batch["query_start_loc"]
    sub = {
        "token_ids": batch["token_ids"][nd:nt], "positions": batch["positions"][nd:nt],
        "slot_mapping": batch["slot_mapping"][nd:nt], "block_table": batch["block_table"][nd:nr],
        "seq_lens": batch["seq_lens"][nd:nr],
        "query_start_loc": (np.asarray(qsl)[nd:] - nd).astype(np.int32),
        "req_ids": batch["req_ids"][nd:nr], "req_indices": batch["req_indices"][nd:nr],
        "req_slots": None if batch.get("req_slots") is None else batch["req_slots"][nd:nr],
        "num_reqs": nr - nd, "num_tokens": nt - nd, "num_decodes": 0,
        "max_seq_len": int(batch.get("max_seq_len", 0)), "num_prefills": nr - nd,
    }
    if batch.get("sample_indices") is not None:
        sub["sample_indices"] = (np.asarray(batch["sample_indices"])[nd:nr] - nd).astype(np.int32)
    if batch.get("logit_bitmasks") is not None:
        sub["logit_bitmasks"] = batch["logit_bitmasks"][nd:nr]
    if "ep_lockstep" in batch:
        sub["ep_lockstep"] = batch["ep_lockstep"]
    MR._copy_per_row_keys(batch, sub, nd, nr)
    return sub


def _same_dict(test, a, b):
    test.assertEqual(sorted(a), sorted(b))
    for k in a:
        x, y = a[k], b[k]
        if isinstance(x, np.ndarray):
            test.assertEqual(x.dtype, np.asarray(y).dtype, k)
            test.assertTrue(np.array_equal(x, y), k)
        else:
            test.assertEqual(x, y, k)


def _batch(rows):
    """A step's batch from ``(kind, tokens, first position, spec_k)`` rows."""
    reqs = [drv.Req({"rid": i + 1, "prompt_len": 4}, i) for i in range(len(rows))]
    return drv.make_batch(list(zip(reqs, rows)))[1]


class SliceTest(unittest.TestCase):
    PLAIN = [("plain", [5], 9, 0), ("plain", [6], 12, 0),
             ("prefill", [1, 2, 3, 4, 5], 0, 0), ("prefill", [7, 8], 0, 0)]
    VERIFY = [("plain", [5], 9, 0), ("verify", [6, 0], 12, 1), ("verify", [7, 0], 30, 1),
              ("prefill", [1, 2, 3, 4, 5], 0, 0), ("prefill", [7, 8], 0, 0)]

    def test_without_verify_rows_the_halves_are_the_old_code_s(self):
        b = _batch(self.PLAIN)
        self.assertEqual(0, b["num_spec_rows"])
        R = MR.GenerationModelRunner
        _same_dict(self, R._batch_slice_decode_only(None, b), _old_decode_only(b))
        _same_dict(self, R._batch_slice_prefill_only(None, b), _old_prefill_only(b))

    def test_with_verify_rows_the_cut_is_at_the_decode_token_count(self):
        b = _batch(self.VERIFY)
        R = MR.GenerationModelRunner
        d, p = R._batch_slice_decode_only(None, b), R._batch_slice_prefill_only(None, b)
        self.assertEqual((3, 5), (d["num_reqs"], d["num_tokens"]))
        self.assertEqual([0, 1, 3, 5], d["query_start_loc"].tolist())
        self.assertEqual([0, 2, 4], d["sample_indices"].tolist())
        self.assertEqual([5, 6, 0, 7, 0], d["token_ids"].tolist())
        self.assertEqual([0, 1, 1], d["spec_k"].tolist())
        self.assertEqual((2, 5), (d["num_spec_rows"], d["num_decode_tokens"]))
        self.assertEqual((2, 7), (p["num_reqs"], p["num_tokens"]))
        self.assertEqual([0, 5, 7], p["query_start_loc"].tolist())
        self.assertEqual([4, 6], p["sample_indices"].tolist())
        self.assertEqual([1, 2, 3, 4, 5, 7, 8], p["token_ids"].tolist())
        self.assertEqual([0, 0], p["spec_k"].tolist())
        self.assertEqual((0, 0), (p["num_spec_rows"], p["num_decode_tokens"]))
        for k in ("spec_slots", "req_ids"):
            self.assertEqual(np.concatenate([d[k], p[k]]).tolist(), b[k].tolist(), k)


# ---- the gate -----------------------------------------------------------------

class MtpOverlapEnvTest(unittest.TestCase):
    """`tnd.config.set_mtp_env`: what `tnd.serve --mtp-speculative` and
    `LLM(mtp_speculative=True)` do to ``TND_OVERLAP_MODE`` before the runner is
    built. Unconditionally forcing it to 0 made ``TND_MTP_OVERLAP=1`` inert on
    both entry points (found on a B300, 2026-11-12)."""

    def test_the_split_is_turned_off_without_the_flag(self):
        from tnd.config import set_mtp_env
        for env in ({}, {"TND_MTP_OVERLAP": "0"}, {"TND_OVERLAP_MODE": "1"}):
            env = dict(env)
            self.assertFalse(set_mtp_env(env))
            self.assertEqual(env["TND_OVERLAP_MODE"], "0")
            self.assertEqual(env["TND_V4_MTP"], "1")

    def test_the_flag_leaves_the_split_as_it_was(self):
        from tnd.config import set_mtp_env
        env = {"TND_MTP_OVERLAP": "1"}
        self.assertTrue(set_mtp_env(env))
        self.assertNotIn("TND_OVERLAP_MODE", env)          # the default (on) stands
        env = {"TND_MTP_OVERLAP": "1", "TND_OVERLAP_MODE": "0"}
        self.assertTrue(set_mtp_env(env))
        self.assertEqual(env["TND_OVERLAP_MODE"], "0")      # an explicit opt-out stands

    def test_both_entry_points_call_it(self):
        here = os.path.dirname(os.path.abspath(__file__))
        for name in ("serve.py", "llm.py"):
            with open(os.path.join(here, "..", "python", "tnd", name), encoding="utf-8") as f:
                src = f.read()
            self.assertIn("set_mtp_env()", src, name)


class GateTest(unittest.TestCase):
    def setUp(self):
        self.r = split_runner()
        self.b = _batch(SliceTest.VERIFY)

    def test_off_by_default(self):
        with mock.patch.dict(os.environ, {"TND_MTP_OVERLAP": "0"}):
            self.assertFalse(self.r._splits_mixed_step(self.b))
        env = dict(os.environ)
        env.pop("TND_MTP_OVERLAP", None)
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertFalse(self.r._splits_mixed_step(self.b))

    def test_on_for_a_model_that_decides_on_the_device(self):
        with mock.patch.dict(os.environ, {"TND_MTP_OVERLAP": "1"}):
            self.assertTrue(self.r._splits_mixed_step(self.b))

    def test_not_for_a_model_without_the_accept_decision(self):
        r = split_runner()
        r.model = types.SimpleNamespace(handles_spec_verify=True,
                                        merges_mixed_step=lambda b: False)
        with mock.patch.dict(os.environ, {"TND_MTP_OVERLAP": "1"}):
            self.assertFalse(r._splits_mixed_step(self.b))

    def test_not_on_the_async_loop(self):
        with mock.patch.dict(os.environ, {"TND_MTP_OVERLAP": "1"}):
            self.assertFalse(self.r._splits_mixed_step(self.b, verify_ok=False))

    def test_a_step_without_verify_rows_is_unchanged(self):
        b = _batch(SliceTest.PLAIN)
        for flag in ("0", "1"):
            with mock.patch.dict(os.environ, {"TND_MTP_OVERLAP": flag}):
                self.assertTrue(self.r._splits_mixed_step(b))
                self.assertTrue(self.r._splits_mixed_step(b, verify_ok=False))

    def test_a_verify_row_outside_the_decode_region_never_splits(self):
        b = dict(self.b, spec_k=np.array([0, 1, 1, 1, 0], np.int32))
        with mock.patch.dict(os.environ, {"TND_MTP_OVERLAP": "1"}):
            self.assertFalse(self.r._splits_mixed_step(b))


if __name__ == "__main__":
    unittest.main(verbosity=2)
