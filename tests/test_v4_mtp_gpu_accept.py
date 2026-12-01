"""DeepSeek-V4 MTP: the accept decision is made on the device, and the result
is the same as the Python accept loop's (plan-2026-11-09 M1a, with M1b).

WHAT CHANGED.
- The verify step decides acceptance itself (`V4ForCausalLM._verify_accept`):
  ``accepted [B]`` (1 + drafts accepted) and ``emitted [B, K+1]``, inside the
  region the verify graph captures. The model runner hands them over with one
  device-to-host copy (`model_runner.spec_accept_outputs`); the per-position
  argmax and its per-request slicing are gone for this model.
- The server takes the plain callback for a self-drafting model. The verify
  rows' EOS rule runs over all rows at once (`serve.finish_verify_rows`,
  `speculative.cut_verify_rows_at_eos`). The length cut moved to C++: the
  serve loop cuts before it streams (`spec_tokens_within_limit`), the
  scheduler's fold never appends past the limit (`tokens_within_output_limit`).
- The offline worker feeds the device decision to its own `verify_greedy`
  (`speculative.drafts_from_accept`), so its EOS and length rules are as before.
- M1b: the MTP block writes its window K/V for both rows of a verify pair, and
  runs its attention, FFN and head on the one row whose draft is kept.

THE REFERENCE. `tests/v4_mtp_accept_driver.py` runs one scenario through the
REAL `GenerationModelRunner._forward_impl` (a CPU shell around the tiny V4
model) and a consumer (the server callback or the worker), and folds the
result the way the C++ side does. The test runs it twice, on the working tree
and on the tree before M1a (``git archive`` of ``TND_ACCEPT_REF``, default
``2ee5f916``, into a temporary directory), and compares, step by step: every
row's emitted tokens and finished flag, the draft store, the reject flags and
the MTP block's window K/V. Bit for bit.

The scenarios cover: drafts forced right and wrong, the model's own drafts,
EOS on the first token of an accepted pair, on the second, on a rejected
step; a request that ignores EOS; the length limit reached in the middle of a
pair; prompts arriving beside verify rows; a later prompt chunk beside verify
rows; a row cut to one token (no drafts) beside verify rows; sampled requests
(temperature 0.8, verified greedily) with logprobs requested.

WHERE THE RESULT DIFFERS, ON PURPOSE. Today's Python loop cut the length with
the step's FIRST row's ``max_new_tokens`` and its own count of emitted tokens,
which also counted every intermediate prompt chunk. So a request whose limit
is smaller than the first row's got one token past its limit, and a chunked
prompt got one token less. The C++ cut uses each request's own limit and
count. Two tests pin both differences.

NOT COVERED HERE: any GPU kernel, the CUDA graph capture of the verify step
(the region is checked for host reads in tests/test_v4_mtp_spec.py), the C++
side itself (tests/test_scheduler_core.cpp `SpecLengthCutTest`), a live
server.

``PYTHONPATH=python python tests/test_v4_mtp_gpu_accept.py`` (needs git).
"""
from __future__ import annotations

import io
import itertools
import json
import os
import pickle
import subprocess
import sys
import tarfile
import tempfile
import types
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(_ROOT, "python"))
sys.path.insert(0, _HERE)

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_grad_enabled(False)

from tnd.speculative import (  # noqa: E402
    cut_verify_rows_at_eos, drafts_from_accept, ragged_rows, verify_greedy,
)

DRIVER = os.path.join(_HERE, "v4_mtp_accept_driver.py")
REF = os.environ.get("TND_ACCEPT_REF", "2ee5f916")
EOS = [1, 41]
_A = {str(i): "a" for i in range(40)}     # every draft right
_R = {str(i): "r" for i in range(40)}     # every draft wrong


def _scenario(**over):
    """Six requests, one shared limit (12). Request 1 hits EOS on the first
    token of an accepted pair, 2 on the second, 3 (chunked, arrives late) on a
    rejected step; 4 ignores EOS and reaches the limit inside a pair, 5 reaches
    it inside a pair; 6 drafts for itself and runs three steps without drafts."""
    sc = {"eos": EOS, "steps": 40, "truth_len": 30, "consumer": "serve", "reqs": [
        {"rid": 1, "prompt_len": 9, "max_new": 12, "force": _A},
        {"rid": 2, "prompt_len": 11, "max_new": 12, "force": _A},
        {"rid": 3, "prompt_len": 6, "arrive": 2, "chunk": 3, "max_new": 12, "force": _R},
        {"rid": 4, "prompt_len": 13, "max_new": 12, "force": _A, "ignore_eos": True},
        {"rid": 5, "prompt_len": 8, "arrive": 1, "max_new": 12, "force": _A},
        {"rid": 6, "prompt_len": 10, "arrive": 3, "max_new": 12, "plain": [1, 2, 5]}]}
    sc.update(over)
    return sc


SCENARIOS = {
    "serve": _scenario(),
    "worker": _scenario(consumer="worker"),
    "sampled": _scenario(temperature=0.8, logprobs=2, seed=7),
    # request 5's limit (8) is below the first row's (24)
    "limits": _scenario(reqs=[
        {"rid": 3, "prompt_len": 6, "max_new": 24, "force": _R},
        {"rid": 5, "prompt_len": 8, "arrive": 1, "max_new": 8, "force": _A}], eos=[]),
    # a chunked prompt that runs to its limit
    "chunk": _scenario(reqs=[
        {"rid": 3, "prompt_len": 12, "chunk": 5, "max_new": 9, "force": _R}], eos=[]),
}


def _extract_ref(dest: str) -> str | None:
    """``python/tnd`` of the reference commit under ``dest``; None without git
    or the commit."""
    try:
        blob = subprocess.run(["git", "-C", _ROOT, "archive", REF, "python/tnd"],
                              check=True, capture_output=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    with tarfile.open(fileobj=io.BytesIO(blob)) as tf:
        if hasattr(tarfile, "data_filter"):
            tf.extractall(dest, filter="data")
        else:
            tf.extractall(dest)
    return os.path.join(dest, "python")


def _launch(path: str, out: str, py: str):
    """The driver on one scenario file, importing `tnd` from ``py``.

    Both trees run a later chunk's main layers on the decode road. The
    reference tree has no other road under MTP; the working tree takes the
    prefill road by default since, and its
    MTP window K/V then differs from the reference in the last bits (4.8e-7,
    fp32), which this test's exact comparison would report. The two roads are
    held equal under MTP by tests/test_v4_mtp_prefill_graphs.py."""
    return subprocess.Popen([sys.executable, DRIVER, path, out],
                            env=dict(os.environ, TND_ACCEPT_PY=py,
                                     TND_V4_CHUNK_ROAD="decode"),
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def _write_scenario(tmp: str, name: str) -> str:
    path = os.path.join(tmp, f"{name}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(SCENARIOS[name], f)
    return path


def _collect(key, proc, out: str):
    """Wait for one driver run; its trace."""
    _, err = proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"driver failed for {key}:\n{err.decode(errors='replace')[-3000:]}")
    with open(out, "rb") as f:
        return pickle.load(f)


def _run_all(tmp: str, ref_py: str) -> dict:
    """Every scenario on both trees, in parallel subprocesses."""
    trees = (("new", os.path.join(_ROOT, "python")), ("ref", ref_py))
    paths = {name: _write_scenario(tmp, name) for name in SCENARIOS}
    procs = {}
    for (name, path), (tree, py) in itertools.product(paths.items(), trees):
        out = os.path.join(tmp, f"{name}.{tree}.pkl")
        procs[(name, tree)] = (_launch(path, out, py), out)
    return {key: _collect(key, p, out) for key, (p, out) in procs.items()}


def _eos_cut_slots(rows, slot_of, eos) -> set:
    """The slots of the verify rows of a step that yielded ONE token, an EOS:
    the rows the EOS cut may have shortened (an accepted second token dropped).
    A row whose EOS was its second token was not cut and is not here. A row
    the device rejected, whose one token is an EOS, cannot be told apart from
    the trace and is here too."""
    return {slot_of[rid] for rid, kind, got, _ in rows
            if kind == "verify" and len(got) == 1 and int(got[0]) in eos}


def _rewritten(prev, now) -> set:
    """The slots whose stored draft changed between two steps of one trace."""
    if prev is None:
        return set()
    return {int(s) for s in np.flatnonzero(np.asarray(prev) != np.asarray(now))}


def _by_request(steps) -> dict:
    """request id -> [(row kind, emitted, finished)] over the run."""
    by = {}
    for s in steps:
        for rid, kind, got, fin in s["rows"]:
            by.setdefault(rid, []).append((kind, got, fin))
    return by


class EqualToTheAcceptLoopTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        ref_py = _extract_ref(cls._tmp.name)
        if ref_py is None:
            raise unittest.SkipTest(f"no git or no commit {REF}: no reference tree")
        cls.traces = _run_all(cls._tmp.name, ref_py)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _same(self, name):
        new, ref = self.traces[(name, "new")], self.traces[(name, "ref")]
        self.assertTrue(new["m1a"], "the working tree must have the M1a path")
        self.assertFalse(ref["m1a"], f"{REF} must be a tree before M1a")
        self.assertEqual(len(new["steps"]), len(ref["steps"]), name)
        slot_of = {int(r["rid"]): i for i, r in enumerate(SCENARIOS[name]["reqs"])}
        eos = set(SCENARIOS[name].get("eos", []))
        cut, draft_cut, prev = set(), set(), None
        for i, (a, b) in enumerate(zip(new["steps"], ref["steps"])):
            self.assertEqual(a["rows"], b["rows"], f"{name} step {i}: emitted / finished")
            now = _eos_cut_slots(a["rows"], slot_of, eos)
            cut |= now
            # a cut slot's draft is tolerated until the slot's draft is written again
            draft_cut = (draft_cut - _rewritten(prev, b["draft"])) | now
            prev = b["draft"]
            self.assertTrue(np.array_equal(a["mtp_kv"], b["mtp_kv"]), f"{name} step {i}: mtp_kv")
            self._same_draft(a["draft"], b["draft"], draft_cut, f"{name} step {i}")
            self._same_reject(a["reject"], b["reject"], cut, f"{name} step {i}")
        return new

    def _same_draft(self, new, ref, cut, what):
        """The stored drafts agree, except on a slot whose verify row the serve
        path cut at an EOS: the working tree stores the token after the cut as
        that slot's next draft (`V4ForCausalLM.mark_spec_rollback`). ``cut``
        holds such a slot from the step of the cut until the reference tree
        writes that slot's draft again."""
        diff = {int(s) for s in np.flatnonzero(np.asarray(new) != np.asarray(ref))}
        self.assertTrue(diff <= cut, f"{what}: draft differs at slots {sorted(diff - cut)}")

    def _same_reject(self, new, ref, cut, what):
        """The reject flags agree, except that the working tree sets the flag of a
        slot whose verify row the serve path cut at an EOS (`serve._report_cut`,
        the 2026-11-13 fix of H2; tests/test_v4_mtp_reject_flag.py). The reference
        tree predates it. Those requests have finished here; the slot's next owner
        clears the flag on its first row."""
        diff = {int(s) for s in np.flatnonzero(np.asarray(new) != np.asarray(ref))}
        self.assertTrue(diff <= cut, f"{what}: reject differs at slots {sorted(diff - cut)}")
        for s in diff:
            self.assertEqual((1, 0), (int(new[s]), int(ref[s])), f"{what}: slot {s}")

    def test_server_callback(self):
        by = _by_request(self._same("serve")["steps"])
        # the cases the scenario is built to reach, read off the result
        self.assertIn(("verify", [1], True), by[1], "EOS on the first token of a pair")
        self.assertIn(("verify", [2, 41], True), by[2], "EOS on the second token")
        self.assertIn(("verify", [41], True), by[3], "EOS on a rejected step")
        self.assertIn(("verify", [41, 56], False), by[4], "ignore_eos keeps both tokens")
        self.assertEqual(("verify", [50], True), by[4][-1], "length cut inside a pair")
        self.assertEqual(("verify", [62], True), by[5][-1], "length cut inside a pair")
        self.assertIn(("verify", [55, 55], False), by[6], "the model's own draft accepted")
        self.assertIn("plain", [k for k, _, _ in by[6]], "a row without drafts")
        kinds = [{k for _, k, _, _ in s["rows"]} for s in self.traces[("serve", "new")]["steps"]]
        self.assertTrue(any({"verify", "prefill"} <= k for k in kinds))
        self.assertTrue(any({"verify", "plain"} <= k for k in kinds))

    def test_offline_worker(self):
        self._same("worker")

    def test_sampled_requests_with_logprobs(self):
        self._same("sampled")

    def test_each_request_is_cut_at_its_own_limit(self):
        new = self.traces[("limits", "new")]["outputs"]
        ref = self.traces[("limits", "ref")]["outputs"]
        self.assertEqual(8, len(new[5]))
        self.assertEqual(9, len(ref[5]), "the loop cut with the first row's limit (24)")
        self.assertEqual(ref[5][:8], new[5])

    def test_a_chunked_prompt_gets_its_whole_limit(self):
        new = self.traces[("chunk", "new")]["outputs"]
        ref = self.traces[("chunk", "ref")]["outputs"]
        self.assertEqual(9, len(new[3]))
        self.assertEqual(8, len(ref[3]), "the loop counted the intermediate chunk")
        self.assertEqual(ref[3], new[3][:8])


class HelperRulesTest(unittest.TestCase):
    """The vectorised rules against `verify_greedy`, row by row."""

    def test_eos_cut_equals_verify_greedy(self):
        rng = np.random.default_rng(0)
        for _ in range(300):
            n, k = int(rng.integers(1, 7)), int(rng.integers(1, 4))
            em = rng.integers(0, 6, size=(n, k + 1))
            acc = rng.integers(1, k + 2, size=n).astype(np.int32)
            verify = rng.random(n) < 0.7
            ignore = rng.random(n) < 0.2
            eos = [int(e) for e in rng.choice(6, size=int(rng.integers(0, 3)), replace=False)]
            got_acc, hit = cut_verify_rows_at_eos(acc, em, verify & ~ignore, eos)
            for i in range(n):
                if not verify[i]:
                    self.assertEqual(acc[i], got_acc[i])
                    self.assertFalse(hit[i])
                    continue
                d = drafts_from_accept(em[i], int(acc[i]), k)
                c, e, f = verify_greedy([em[i]], d.reshape(1, -1),
                                        eos_ids=[] if ignore[i] else eos)
                self.assertEqual(int(c[0]), int(got_acc[i]))
                self.assertEqual(e[0], em[i, :got_acc[i]].tolist())
                self.assertEqual(bool(f[0]), bool(hit[i]))

    def test_drafts_from_accept_reproduce_the_count(self):
        t = np.array([7, 8, 9, 10])
        for acc in range(1, 5):
            d = drafts_from_accept(t, acc, 3)
            c, e, _ = verify_greedy([t], d.reshape(1, -1))
            self.assertEqual(acc, int(c[0]))
            self.assertEqual(t[:acc].tolist(), e[0])

    def test_ragged_rows(self):
        em = np.array([[5, 6], [7, 8], [9, 1]], dtype=np.int32)
        off, flat = ragged_rows(np.array([2, 1, 2]), em)
        self.assertEqual([0, 2, 3, 5], off.tolist())
        self.assertEqual([5, 6, 7, 9, 1], flat.tolist())
        self.assertEqual(np.int32, flat.dtype)


class RunnerMergeTest(unittest.TestCase):
    """`spec_accept_outputs`: the verify rows' decision merged with the other
    rows' sampled tokens in batch order, through ONE device-to-host copy."""

    def test_merge_in_row_order_with_one_copy(self):
        from tnd.model_runner import spec_accept_outputs
        calls = []
        orig = torch.Tensor.cpu

        def counting(t, *a, **k):
            calls.append(tuple(t.shape))
            return orig(t, *a, **k)

        mask = np.array([False, True, False, True])
        torch.Tensor.cpu = counting
        try:
            out = spec_accept_outputs(
                (np.array([10, 11, 12, 13], np.uint64), np.arange(4, dtype=np.int32)),
                (torch.tensor([3, 99, 5, 98]), torch.tensor([True, True, False, False])),
                mask, (torch.tensor([2, 1], dtype=torch.int32),
                       torch.tensor([[20, 21], [30, 31]], dtype=torch.int32)))
        finally:
            torch.Tensor.cpu = orig
        self.assertEqual(1, len(calls), "one device-to-host copy")
        self.assertEqual([1, 2, 1, 1], out["accepted_counts"].tolist())
        self.assertEqual([[3, 0], [20, 21], [5, 0], [30, 31]], out["spec_emitted"].tolist())
        self.assertEqual([3, 20, 5, 30], out["tokens"].tolist())
        self.assertEqual([True, False, False, False], out["finished"].tolist(),
                         "a plain row keeps the sampler's EOS flag; a verify row's is decided later")
        self.assertEqual(mask.tolist(), out["spec_verify"].tolist())

    def test_a_count_mismatch_raises(self):
        from tnd.model_runner import spec_accept_outputs
        with self.assertRaises(RuntimeError):
            spec_accept_outputs((np.zeros(2, np.uint64), np.zeros(2, np.int32)),
                                (torch.zeros(2), torch.zeros(2, dtype=torch.bool)),
                                np.array([True, True]),
                                (torch.ones(1, dtype=torch.int32),
                                 torch.zeros(1, 2, dtype=torch.int32)))


class ServeFinishTest(unittest.TestCase):
    """`serve.finish_verify_rows` on a hand-made runner result."""

    def _out(self):
        return {"req_ids": np.array([1, 2, 3, 4], np.uint64),
                "tokens": np.array([5, 41, 7, 41], np.int32),
                "finished": np.array([True, False, False, False]),
                "accepted_counts": np.array([1, 2, 2, 2], np.int32),
                "spec_emitted": np.array([[5, 0], [41, 8], [7, 41], [41, 9]], np.int32),
                "spec_verify": np.array([False, True, True, True])}

    def test_eos_cut_ignore_eos_and_the_ragged_keys(self):
        from tnd.serve import apply_row_ignore_eos, finish_verify_rows
        batch = {"num_reqs": 4, "req_ids": np.array([1, 2, 3, 4], np.uint64),
                 "ignore_eos": np.array([0, 0, 0, 1], np.uint8)}
        out = finish_verify_rows(batch, apply_row_ignore_eos(batch, self._out()), [41])
        self.assertEqual([1, 1, 2, 2], out["accepted_counts"].tolist())
        self.assertEqual([True, True, True, False], out["finished"].tolist())
        self.assertEqual([0, 1, 2, 4, 6], out["new_token_offsets"].tolist())
        self.assertEqual([5, 41, 7, 41, 41, 9], out["emitted_token_ids"].tolist())

    def test_a_plain_result_passes(self):
        from tnd.serve import finish_verify_rows
        out = {"tokens": np.array([1]), "finished": np.array([True])}
        self.assertIs(out, finish_verify_rows({}, out, [1]))


class MTPBlockKeepTest(unittest.TestCase):
    """M1b on the block alone: with ``keep`` the block writes the window K/V of
    every row and returns the kept rows' logits, equal to running every row."""

    def test_keep_equals_every_row_then_select(self):
        from test_v4_mtp_spec import BT, _slot, mtp_model, prefill
        base = mtp_model()
        torch.manual_seed(11)
        prompt = torch.randint(0, 64, (9,)).tolist()
        prefill(base, prompt)
        import copy
        a, b = copy.deepcopy(base), copy.deepcopy(base)
        p = len(prompt)
        mtp = a.stack.mtp
        T = 2
        stream = torch.randn(T, 1, a.stack.hc_mult, a.stack.dim)
        ids = torch.tensor([3, 4])
        pos = torch.tensor([p, p + 1])
        slots = torch.tensor([_slot(p), _slot(p + 1)])
        bt = BT.repeat(2, 1)
        outs = []
        for m, keep in ((a, None), (b, torch.tensor([1]))):
            ws, wv = m._win.plan_window(bt, pos, mtp.attn.window_size, graph_safe=False)
            plan = (ws, wv, torch.where(wv, ws, torch.full_like(ws, -1)).to(torch.int32))
            outs.append(m.stack.mtp.decode_rows(
                stream, ids, embed=m.stack.embed, lm_head=m.stack.lm_head,
                freqs_cis=m.stack.mtp_freqs(), window=m._win, block_table=bt,
                positions=pos, slots=slots, win_plan=plan, keep=keep))
        self.assertEqual((2, 64), tuple(outs[0].shape))
        self.assertEqual((1, 64), tuple(outs[1].shape))
        # Equal to the last bits: a CPU GEMM over 1 row and over 2 rows rounds
        # differently (3e-7 here). The draft is the argmax, so it is equal.
        torch.testing.assert_close(outs[1][0], outs[0][1], rtol=1e-5, atol=1e-5)
        self.assertEqual(int(outs[1][0].argmax()), int(outs[0][1].argmax()))
        layer = len(a.stack.blocks)
        self.assertTrue(torch.equal(a._win.pool[layer], b._win.pool[layer]),
                        "the window K/V of both rows is written either way")

    def test_keep_refuses_a_layer_with_a_compressor(self):
        from tnd.models.deepseek_v4_attention import _check_keep
        with self.assertRaises(ValueError):
            _check_keep(torch.tensor([0]), object(), None)
        _check_keep(None, object(), (0, 1))


class ServeRouteTest(unittest.TestCase):
    """Which callback a server gets, and what it carries."""

    class _Runner:
        def forward(self, batch, sp, out_ids):
            n = int(batch["num_reqs"])
            return {"req_ids": np.asarray(batch["req_ids"][:n], np.uint64),
                    "tokens": np.zeros(n, np.int32), "finished": np.zeros(n, bool)}

        def forward_launch(self, *a, **k):     # the async hooks need it
            raise AssertionError("not called here")

        def mark_spec_rollback(self, *a, **k):  # the EOS cut reports to it
            raise AssertionError("no row is cut here")

    def test_mtp_takes_the_plain_callback_with_the_async_hooks(self):
        from tnd.serve import make_forward_cb
        from tnd.speculative import ModelDraftProposer
        cb = make_forward_cb(self._Runner(), proposer=ModelDraftProposer(1),
                             num_spec_tokens=1, eos_token_ids=[2])
        self.assertNotIn("_forward_cb_spec_impl", cb.__code__.co_freevars)
        # Attached, so the C++ loop is asked and refuses with a logged line
        # under speculation (tests/test_serve_spec_bridge_arrays.py).
        self.assertTrue(hasattr(cb, "launch") and hasattr(cb, "collect"))

    def test_a_host_side_proposer_keeps_the_speculative_callback(self):
        from tnd.serve import make_forward_cb
        cb = make_forward_cb(self._Runner(), proposer=types.SimpleNamespace(propose=None),
                             num_spec_tokens=2, eos_token_ids=[2])
        self.assertIn("_forward_cb_spec_impl", cb.__code__.co_freevars)
        self.assertFalse(hasattr(cb, "launch"))

    def test_the_stats_line_names_mtp(self):
        from tnd.serve import SpecStats
        st = SpecStats("MTP", every=2)
        out = {"spec_verify": np.array([True, False, True]),
               "accepted_counts": np.array([2, 1, 1], np.int32)}
        with self.assertLogs("tnd.serve", level="INFO") as logs:
            st.observe(out)
            st.observe(out)
        self.assertEqual((4, 6, 2), (st.verify_rows, st.emitted, st.accepted))
        self.assertIn("MTP speculative stats", logs.output[0])


if __name__ == "__main__":
    unittest.main()
