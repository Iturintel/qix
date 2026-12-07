"""A mixed step WITH verify rows takes the two-stream split by the rule a step
without them follows (S1 of the MTP mixed-step two-stream work; no MTP-only switch
since plan-2026-11-30 U8).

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
  * `AsyncSplitTest`: the async loop's `forward_launch` / `forward_collect` on split
    steps with verify rows, one of them launched behind the other's verify frame,
    against the same steps whole: tokens, accept arrays, the shift carry and the
    model state are equal, bit for bit (both arms per-kind, ``TND_V4_RAGGED=0``).
  * `MtpEnvTest`: `set_mtp_env` asks for the MTP block and leaves
    ``TND_OVERLAP_MODE`` alone.
  * `GateTest`: a step with verify rows splits by the MTP-off rule when the model
    makes the accept decision on the device, on the sync and the async path; it
    stays whole when a verify row lies outside the decode region or the model
    does not decide on the device.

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

import a4_fixup_util as U  # noqa: E402
import test_a4_fixup_cpu as A4  # noqa: E402  (its helpers; its tests are not collected here)
import v4_mtp_accept_driver as drv  # noqa: E402
from tnd import model_runner as MR  # noqa: E402
from tnd.sampler import SamplingParams  # noqa: E402

ENV = {"TND_V4_RAGGED": "0", "TND_V4_MOE_KERNEL": "gemv"}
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


def split_state(r):
    """The state `_forward_overlap` reads, on a runner built without `__init__`."""
    r._overlap_mode = True
    r._prefill_stream = r._decode_stream = None
    r._overlap_decode_priority, r._overlap_decode_first = False, True
    r._prefill_graph_runner, r._ovl_prof = None, False
    r._ovl_stats = {"n": 0}
    r._tp_count = r._tp_skip = r._tp_step = 0
    r._tp = None
    return r


def split_runner(eos=()):
    """`drv.build_runner` plus the state `_forward_overlap` reads."""
    return split_state(drv.build_runner(list(eos)))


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

class MtpEnvTest(unittest.TestCase):
    """`tnd.config.set_mtp_env`: what `tnd.serve --mtp-speculative` and
    `LLM(mtp_speculative=True)` do to the environment before the runner is built."""

    def test_it_asks_for_the_mtp_block_and_leaves_the_split_alone(self):
        from tnd.config import set_mtp_env
        for env in ({}, {"TND_OVERLAP_MODE": "1"}, {"TND_OVERLAP_MODE": "0"}):
            want = env.get("TND_OVERLAP_MODE")
            env = dict(env)
            set_mtp_env(env)
            self.assertEqual(env["TND_V4_MTP"], "1")
            self.assertEqual(env.get("TND_OVERLAP_MODE"), want)
        env = {"TND_V4_MTP": "0"}
        set_mtp_env(env)
        self.assertEqual(env, {"TND_V4_MTP": "0"})          # an explicit value stands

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

    def test_on_by_default_for_a_model_that_decides_on_the_device(self):
        with mock.patch.dict(os.environ, ENV):
            self.assertTrue(self.r._splits_mixed_step(self.b))

    def test_the_async_loop_takes_the_same_route(self):
        """`forward_launch` and `forward` both route through `_forward_routed`, which
        takes no argument that names the caller's loop: the async loop splits what the
        sync loop splits."""
        import inspect
        self.assertEqual(["self", "batch", "sampling_params", "output_token_ids", "materialize"],
                         list(inspect.signature(MR.GenerationModelRunner._forward_routed)
                              .parameters))
        seen = []
        r = split_runner()
        r._forward_overlap = lambda b, *a, **k: seen.append("split") or {}
        r._forward_impl = lambda b, *a, **k: seen.append("whole") or {}
        with mock.patch.dict(os.environ, ENV):
            r._forward_routed(self.b, SamplingParams(temperature=0.0), None, materialize=False)
            r._forward_routed(self.b, SamplingParams(temperature=0.0), None)
        self.assertEqual(["split", "split"], seen)

    def test_the_model_s_merge_line_keeps_a_big_step_whole(self):
        """Under MTP `merges_mixed_step` answers as with MTP off: from 4,096 prefill
        tokens (past the decode region's tokens) the step runs whole."""
        b = dict(self.b, num_tokens=int(self.b["num_decode_tokens"]) + 4096)
        with mock.patch.dict(os.environ, {**ENV, "TND_V4_RAGGED": "1"}):
            self.assertFalse(self.r._splits_mixed_step(b))
        with mock.patch.dict(os.environ, ENV):           # no ragged forward: no merge
            self.assertTrue(self.r._splits_mixed_step(b))

    def test_not_for_a_model_without_the_accept_decision(self):
        r = split_runner()
        r.model = types.SimpleNamespace(handles_spec_verify=True,
                                        merges_mixed_step=lambda b: False)
        self.assertFalse(r._splits_mixed_step(self.b))

    def test_a_step_without_verify_rows_is_unchanged(self):
        b = _batch(SliceTest.PLAIN)
        self.assertTrue(self.r._splits_mixed_step(b))

    def test_a_verify_row_outside_the_decode_region_never_splits(self):
        b = dict(self.b, spec_k=np.array([0, 1, 1, 1, 0], np.int32))
        self.assertFalse(self.r._splits_mixed_step(b))


# ---- the async loop -----------------------------------------------------------

class AsyncSplitTest(unittest.TestCase):
    """The async loop on split steps with verify rows, against the same steps whole.

    The tiny V4 with its MTP block in a CPU shell of the real runner
    (`test_a4_fixup_cpu.build_cpu_runner`), through `forward_launch` /
    `forward_collect` (CUDA event stubbed). The steps are `a4_fixup_util.Scenario`'s,
    at c = 125, 126:

    * step N: R1, R2 verify behind their prompt's plain frame, beside R3's prompt;
    * step N+1, launched before N is collected: R1, R2 verify behind N's verify frame
      (built at c + 1 and flagged, so the decode half moves them by N's shift carry),
      R3 verifies behind its plain frame, R4's prompt.

    Two plans: R1's draft kept and R2's rejected, and the reverse. Both arms run
    per-kind (``TND_V4_RAGGED=0``), so the decode half's verify forward is the one
    the whole step runs last, and the results are equal bit for bit: both collects'
    tokens, finished flags, accept counts, emitted tokens and verify flags, the shift
    carry after each step, and the compared model state (window, compressors,
    shadows, draft store, reject flags). The split arm is checked to have split both
    steps."""

    OUT = ("tokens", "finished", "accepted_counts", "spec_emitted", "spec_verify",
           "req_ids")

    @classmethod
    def setUpClass(cls):
        cls.patches = [mock.patch.object(torch.cuda, "Event", A4._Event),
                       mock.patch.dict(os.environ, ENV)]
        for p in cls.patches:
            p.start()
        from test_v4_decode_indexer import VOCAB
        r = cls.r = split_state(A4.build_cpu_runner())
        cls.sp = SamplingParams(temperature=0)
        sc = cls.sc = U.Scenario(r, A4.CpuIO(r, cls.sp), l1=125, l2=126, vocab=(0, VOCAB),
                                 cols=4, sp=cls.sp)
        r._overlap_mode = False
        sc.step_a()
        start = U.snapshot(r)
        e0 = sc.probe_emitted0(start)
        cls.results = {name: {road: cls._arm(start, sc.drafts_for(e0, plan), road == "split")
                              for road in ("whole", "split")}
                       for name, plan in A4.PLANS}

    @classmethod
    def tearDownClass(cls):
        for p in reversed(cls.patches):
            p.stop()

    @classmethod
    def _arm(cls, start, drafts, split: bool) -> dict:
        r, sc = cls.r, cls.sc
        U.restore(r, start)
        sc.set_drafts(drafts)
        bn, _ = sc.batch_n(True)
        bn1, _ = sc.batch_n1(True, {1: 1, 2: 1}, {1: 0, 2: 0}, 0)
        real, splits = MR.GenerationModelRunner._forward_overlap, []

        def spy(self, *a, **k):
            splits.append(1)
            return real(self, *a, **k)
        r._overlap_mode = split
        try:
            with mock.patch.object(MR, "torch", _TorchProxy()), \
                    mock.patch.object(MR.GenerationModelRunner, "_forward_overlap", spy):
                r.forward_launch(bn, cls.sp, None, slot=0)
                with torch.inference_mode():
                    shift_n = r.model._spec_shift.clone()
                r.forward_launch(bn1, cls.sp, None, slot=1)
                outs = [r.forward_collect(0), r.forward_collect(1)]
        finally:
            r._overlap_mode = False
        slots = [sc.q[i].slot for i in (1, 2, 3)]
        with torch.inference_mode():
            shift_n1 = [int(r.model._spec_shift[s]) for s in slots]
        return {"outs": outs, "splits": len(splits), "shift_n": [int(shift_n[s]) for s in slots],
                "shift_n1": shift_n1, "state": U.state_of(r.model)}

    def test_the_split_arm_split_both_steps_and_the_whole_arm_none(self):
        for name, arms in self.results.items():
            self.assertEqual(2, arms["split"]["splits"], name)
            self.assertEqual(0, arms["whole"]["splits"], name)

    def test_the_collected_results_are_the_whole_steps(self):
        for name, arms in self.results.items():
            for k, (a, b) in enumerate(zip(arms["whole"]["outs"], arms["split"]["outs"])):
                for f in self.OUT:
                    self.assertTrue(np.array_equal(np.asarray(a[f]), np.asarray(b[f])),
                                    f"{name} collect {k}: {f}: {a.get(f)} vs {b.get(f)}")

    def test_the_shift_carry_is_written_by_the_decode_half(self):
        """After N the carry is the drafts N kept (1 for the kept one, 0 for the other);
        after N+1 it is what N+1 kept. Without the carry keys in the decode half the
        split writes no carry and N+1's flagged rows do not move."""
        for name, arms in self.results.items():
            w, s = arms["whole"], arms["split"]
            self.assertEqual([0, 1], sorted(w["shift_n"][:2]), name)
            self.assertEqual(w["shift_n"], s["shift_n"], name)
            self.assertEqual(w["shift_n1"], s["shift_n1"], name)

    def test_the_model_state_is_the_whole_steps(self):
        for name, arms in self.results.items():
            diffs = U.diff_state(self.r.model, arms["whole"]["state"], arms["split"]["state"])
            self.assertFalse(U.unequal(diffs), f"{name}: {U.first_bad(diffs)}")


# ---- the load-time pair step ---------------------------------------------------

class LoadPairStepTest(unittest.TestCase):
    """The dummy mixed step the load-time route price builds under MTP
    (`mixed_route.price_batch(pairs=True)`: pairs in the assembler's layout, no
    ``spec_slots``) on the tiny V4 with its MTP block, over a prefix walked from position 0.
    It runs whole (`_forward_impl`) and split (`_forward_overlap`, streams stubbed) with
    equal results and equal model state. Every real slot's speculative state (draft,
    reject flag, shift carry, compressor shadows of slots 0..7) is what it was before:
    the step wrote only the trash slot."""

    C, P, D = 256, 128, 3

    def test_whole_equals_split_and_no_real_slot_moves(self):
        from tnd import memory_probe as mp
        from tnd import mixed_route as mr
        with mock.patch.dict(os.environ, ENV):
            r = split_state(A4.build_cpu_runner())
            m, bs, cols = r.model, 128, 4
            sp = SamplingParams(temperature=0.0, max_new_tokens=1)

            def run(b, split=False):
                with torch.inference_mode():
                    r._validate_batch_indices(b)
                    r._take_plan(b)
                    r._bind_window_planes(b)
                    r._bind_request_slots(b)
                    if not split:
                        return r._forward_impl(b, sp, None)
                    with mock.patch.object(MR, "torch", _TorchProxy()):
                        return r._forward_overlap(b, sp, None)
            vocab = r.config.vocab_size
            for start in (0, bs):                       # the live prefix, blocks 0 and 1
                run(mp.prompt_batch(bs, start, bs, cols, vocab, 1))
            real = torch.arange(8)
            g = torch.Generator().manual_seed(5)
            with torch.inference_mode():                # distinct values on every real slot
                m._spec_draft[real] = torch.randint(0, 50, (8,), generator=g)
                m._spec_reject[real] = torch.tensor([0, 1] * 4, dtype=torch.uint8)
                m._spec_shift[real] = torch.tensor([1, 0] * 4, dtype=torch.int32)
                for c in m._comps.values():
                    for f in ("shadow_m", "shadow_l", "shadow_acc"):
                        t = getattr(c, f, None)
                        if t is not None:
                            t[:, :8] = torch.rand(t[:, :8].shape, generator=g).to(t.dtype)

            def slots_state():
                out = {"draft": m._spec_draft[:8], "reject": m._spec_reject[:8],
                       "shift": m._spec_shift[:8]}
                for k, c in m._comps.items():
                    for f in ("shadow_m", "shadow_l", "shadow_acc"):
                        if getattr(c, f, None) is not None:
                            out[f"{k}.{f}"] = getattr(c, f)[:, :8]
                return {k: v.clone() for k, v in out.items()}

            before, start = slots_state(), U.snapshot(r)
            b = mr.price_batch(self.C, self.P, self.D, bs, cols, vocab,
                               self.C // bs, self.C // bs + self.D, pairs=True)
            self.assertNotIn("spec_slots", b)
            self.assertTrue(r._verify_rows_allow_split(b), "a pair step may split")
            trash = int(m._spec_trash_slot)
            # Every row of the step keys the trash slot, the prompt row too. The whole road
            # seeds the prompt's first draft there before its pairs read it; the split reads
            # first and seeds after. So both arms start from the trash draft the prompt seeds
            # (and a clear reject flag, as the seed leaves it): the first split run ends with it.
            run(b, split=True)
            seed = int(m._spec_draft[trash])

            def arm(split: bool):
                U.restore(r, start)
                with torch.inference_mode():
                    m._spec_draft[trash] = seed
                    m._spec_reject[trash] = 0
                out = run(b, split=split)
                return out, U.state_of(m), slots_state()
            out_w, state_w, slots_w = arm(False)
            out_s, state_s, slots_s = arm(True)
        self.assertIn("accepted_counts", out_w, "the pairs ran as verify rows")
        for k in OUT_KEYS:
            if k in out_w or k in out_s:
                self.assertTrue(np.array_equal(np.asarray(out_w[k]), np.asarray(out_s[k])),
                                f"{k}: {out_w.get(k)} vs {out_s.get(k)}")
        diffs = U.diff_state(m, state_w, state_s)
        self.assertFalse(U.unequal(diffs), U.first_bad(diffs))
        for name, want in before.items():
            self.assertTrue(torch.equal(slots_w[name], want), f"whole moved real slots: {name}")
            self.assertTrue(torch.equal(slots_s[name], want), f"split moved real slots: {name}")
        self.assertIsNone(getattr(m, "_spec_last_accept", None), "the runner took the decision")


class LoadPairStepTraceTest(unittest.TestCase):
    """The load-time pair step with TND_STEP_TRACE on leaves no MTP line (fd9fd4922 on
    2x RTX PRO 6000: the price wrote 112 "SS"/"SM" lines with no step line, and the
    tiny-sessions reader refused the trace, spec_unattached 112). Whole and split
    (`_forward_impl`, `_forward_overlap`, as `price_mixed_routes` calls them) write
    nothing; the same step through `_forward_routed`, the served road, writes its line."""

    def test_the_dummy_step_writes_no_mtp_line_and_a_served_step_does(self):
        import json
        import tempfile
        from tnd import memory_probe as mp
        from tnd import mixed_route as mr
        from tnd import step_profile as SPM
        from tnd.models import deepseek_v4_runner as V4R
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, ENV):
            path = os.path.join(d, "trace.json")
            with mock.patch.dict(os.environ, {"TND_STEP_TRACE": path}):
                prof = SPM.StepProfile(enabled=True, every=10**9)
            r = split_state(A4.build_cpu_runner())
            bs, cols = 128, 4
            sp = SamplingParams(temperature=0.0, max_new_tokens=1)
            vocab = r.config.vocab_size

            def prep(b):
                r._validate_batch_indices(b)
                r._take_plan(b)
                r._bind_window_planes(b)
                r._bind_request_slots(b)

            def mtp_lines():
                prof._trace_f is not None and prof._trace_f.flush()
                if not os.path.exists(path):
                    return []
                with open(path) as f:
                    return [json.loads(l)["mtp"] for l in f.read().splitlines()
                            if l.startswith('{"mtp"')]
            with mock.patch.object(MR, "STEP_PROFILE", prof), \
                    mock.patch.object(V4R, "STEP_PROFILE", prof), torch.inference_mode(), \
                    contextlib.ExitStack() as done:
                done.callback(prof._trace_close)        # the file closes before its folder goes
                for start in (0, bs):
                    b = mp.prompt_batch(bs, start, bs, cols, vocab, 1)
                    prep(b)
                    r._forward_impl(b, sp, None)
                b = mr.price_batch(256, 128, 3, bs, cols, vocab, 2, 5, pairs=True)
                prep(b)
                r._forward_impl(b, sp, None)
                prep(b)
                with mock.patch.object(MR, "torch", _TorchProxy()):
                    r._forward_overlap(b, sp, None)
                self.assertEqual([], mtp_lines(), "a load-time dummy step wrote an MTP line")
                r._overlap_mode = False                 # the served step runs whole
                prep(b)
                r._forward_routed(b, sp, None)
                got = mtp_lines()
        self.assertEqual(1, len(got), got)
        self.assertEqual(("SM", 3), (got[0][1], got[0][2]))
        self.assertFalse(prof.served_step, "the served step closed")


if __name__ == "__main__":
    unittest.main(verbosity=2)
