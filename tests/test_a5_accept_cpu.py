"""Phase A5 of the async MTP reserve-for-accept work
on the CPU: the accept result reaches the host on the async serve loop.

Terms (the plan's): a **verify row** feeds one confirmed token at P and one draft at
P + 1 (K = 1); its **accept result** is ``accepted`` (1 + drafts kept) and ``emitted``
(the main model's tokens), on the device, in verify-row order. On the async loop step
k is launched before step k - 1 is collected, and the C++ bridge reuses the batch dict,
so what collect needs of a step is copied at its launch.

What is pinned here:
- `AcceptCopyTest`: `GenerationModelRunner._copy_accept_to_host` /
  `_accept_from_host` (the launch queues the copy into the slot's own buffer; collect
  puts it into batch order): two launches before the first collect, the device pair
  overwritten after each launch (a graph replay's static buffers), verify rows that are
  a subset and not first.
- `SyncResultUnchangedTest`: the sync loop's verify result (`spec_accept_outputs`, which
  now shares `accept_in_batch_order` with the async collect) is byte for byte the
  pre-A5 function's.
- `SelectFaultSlotTest`: an async verify step's select-fault copy goes to its slot's
  buffer and is read at that slot's collect; the launch-time check reads nothing.
- `AsyncFinisherTest`: serve.py's async `launch` / `collect` / `mark_cut`
  (`make_forward_cb`): the EOS cut at collect reports its rows and marks nothing; the
  C++ loop's `mark_cut` then calls `mark_spec_rollback` on the collected step's spec
  slot when the next step reordered the rows and the bridge reused the dict; per-row
  `ignore_eos`.
- `SwitchTest`: the served switch stays refused until A6; only the module attribute
  lifts that refusal; no environment variable reaches it.
- `ServedLoopTest` (needs the built `_paged_core`): the tiny V4 with its MTP block,
  through the real runner, the real scheduler and serve.py's real callbacks, in the
  sync loop's order and in the async loop's order: the same tokens for every request,
  in a fixed-length set and an EOS set (one request ignoring EOS), with about half the
  drafts accepted (`a4_fixup_util.forced_accept`).

NOT COVERED: anything on a GPU (pinned buffers, graph replays, the event): T16
(an RTX 5090 run, 2026-11-20). The C++ fan-out and fold:
tests/test_serve_loop_async_accept.cpp.

``PYTHONPATH=python:tests python tests/test_a5_accept_cpu.py``
"""
from __future__ import annotations

import os
import re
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
import tnd.models.deepseek_v4_runner as v4  # noqa: E402
import tnd.serve as serve  # noqa: E402
from tnd.model_runner import GenerationModelRunner, SPEC_ASYNC_SLOT  # noqa: E402

V4 = v4.V4ForCausalLM


def _shell(model=None):
    r = GenerationModelRunner.__new__(GenerationModelRunner)
    r.model, r.device = model or types.SimpleNamespace(), torch.device("cpu")
    return r


def _launch_out(n, rows, accepted, emitted):
    """What `_forward_impl` hands `forward_launch` for a verify step of ``n`` rows."""
    mask = np.zeros(n, bool)
    mask[rows] = True
    return {"req_ids": np.arange(n, dtype=np.uint64),
            "spec_accept": ((accepted, emitted), mask)}


class AcceptCopyTest(unittest.TestCase):
    def test_two_launches_before_the_first_collect(self):
        r = _shell()
        # step k-1: 4 rows, verify rows 1 and 3 (not first); step k: 3 rows, verify row 0
        acc0, em0 = torch.tensor([2, 1], dtype=torch.int32), torch.tensor([[11, 12], [31, 32]],
                                                                        dtype=torch.int32)
        acc1, em1 = torch.tensor([2], dtype=torch.int32), torch.tensor([[51, 52]], dtype=torch.int32)
        a0 = r._copy_accept_to_host(_launch_out(4, [1, 3], acc0, em0), 0)
        acc0.fill_(9)                    # the next replay overwrites the static buffers
        em0.fill_(9)
        a1 = r._copy_accept_to_host(_launch_out(3, [0], acc1, em1), 1)
        acc1.fill_(9)
        em1.fill_(9)
        out0 = r._accept_from_host(0, a0, {"tokens": np.array([5, 6, 7, 8], np.int32),
                                           "finished": np.array([0, 1, 0, 1], bool)})
        self.assertEqual(out0["accepted_counts"].tolist(), [1, 2, 1, 1])
        self.assertEqual(out0["spec_emitted"].tolist(), [[5, 0], [11, 12], [7, 0], [31, 32]])
        self.assertEqual(out0["tokens"].tolist(), [5, 11, 7, 31])
        self.assertEqual(out0["spec_verify"].tolist(), [False, True, False, True])
        self.assertEqual(out0["finished"].tolist(), [False, False, False, False],
                         "a verify row's finish waits for the EOS rule")
        out1 = r._accept_from_host(1, a1, {"tokens": np.array([1, 2, 3], np.int32),
                                           "finished": np.zeros(3, bool)})
        self.assertEqual(out1["accepted_counts"].tolist(), [2, 1, 1])
        self.assertEqual(out1["spec_emitted"][0].tolist(), [51, 52])

    def test_a_plain_step_copies_nothing(self):
        r = _shell()
        self.assertIsNone(r._copy_accept_to_host({"req_ids": np.arange(2)}, 0))
        self.assertIsNone(getattr(r, "_accept_pins", None))

    def test_the_result_does_not_alias_the_buffer(self):
        r = _shell()
        a = r._copy_accept_to_host(
            _launch_out(1, [0], torch.tensor([2], dtype=torch.int32),
                        torch.tensor([[3, 4]], dtype=torch.int32)), 0)
        out = r._accept_from_host(0, a, {"tokens": np.array([3], np.int32),
                                         "finished": np.zeros(1, bool)})
        r._accept_pins[0].fill_(0)
        self.assertEqual(out["spec_emitted"].tolist(), [[3, 4]])

    def test_a_row_count_mismatch_raises(self):
        r = _shell()
        with self.assertRaisesRegex(RuntimeError, "verify rows"):
            r._copy_accept_to_host(_launch_out(3, [0, 1], torch.ones(1, dtype=torch.int32),
                                               torch.ones(1, 2, dtype=torch.int32)), 0)

    def test_the_carry_view_names_the_slot(self):
        m = types.SimpleNamespace(handles_spec_verify=True, take_spec_accept=lambda: None)
        r = _shell(m)
        batch = {"num_reqs": 1, "spec_k": np.array([1], np.int32)}
        self.assertEqual(r._with_carry_key(batch, 1)[SPEC_ASYNC_SLOT], 1)
        m.takes_host_rows = True
        view = dict(r._with_carry_key(batch, 1), query_start_loc=np.array([0, 2]),
                    positions=np.array([5, 6]))
        r._hand_host_inputs(view, 1, 2, None)
        self.assertEqual(m._select_faults_slot, 1)
        r._hand_host_inputs(None)
        self.assertIsNone(m._select_faults_slot)


def _spec_accept_outputs_before_a5(ids, sampled, verify_mask, accept) -> dict:
    """`spec_accept_outputs` as it was before A5 (worktree before this phase, body copied
    verbatim): the sync loop's verify result, which A5 refactored to share
    `accept_in_batch_order` with the async collect."""
    (req_ids, req_indices), (next_tokens, finished), (accepted_v, emitted_v) = ids, sampled, accept
    n = int(next_tokens.shape[0])
    rows = np.flatnonzero(np.asarray(verify_mask, dtype=bool)[:n])
    bv, width = int(emitted_v.shape[0]), int(emitted_v.shape[1])
    packed = torch.cat([
        next_tokens.reshape(-1).to(torch.int32), finished.reshape(-1).to(torch.int32),
        accepted_v.reshape(-1).to(torch.int32), emitted_v.reshape(-1).to(torch.int32),
    ]).cpu().numpy()
    accepted = np.ones(n, dtype=np.int32)
    accepted[rows] = packed[2 * n:2 * n + bv]
    emitted = np.zeros((n, width), dtype=np.int32)
    emitted[:, 0] = packed[:n]
    emitted[rows] = packed[2 * n + bv:].reshape(bv, width)
    fin = packed[n:2 * n].astype(bool)
    fin[rows] = False
    spec_rows = np.zeros(n, dtype=bool)
    spec_rows[rows] = True
    return {"req_ids": np.asarray(req_ids).astype(np.uint64),
            "req_indices": np.asarray(req_indices).astype(np.int32),
            "tokens": emitted[:, 0].copy(), "finished": fin, "accepted_counts": accepted,
            "spec_emitted": emitted, "spec_verify": spec_rows}


class SyncResultUnchangedTest(unittest.TestCase):
    """The sync loop's verify result is byte for byte what it was before A5."""

    def test_spec_accept_outputs_is_unchanged(self):
        from tnd.model_runner import spec_accept_outputs
        g = torch.Generator().manual_seed(3)
        for n, rows in ((1, [0]), (5, [1, 3]), (6, [0, 1, 2, 3, 4, 5]), (4, [3])):
            mask = np.zeros(n, bool)
            mask[rows] = True
            bv = len(rows)
            args = ((np.arange(n, dtype=np.int64) + 7, np.arange(n, dtype=np.int64)),
                    (torch.randint(0, 99, (n,), generator=g), torch.randint(0, 2, (n,), generator=g) > 0),
                    mask,
                    (torch.randint(1, 3, (bv,), generator=g, dtype=torch.int32),
                     torch.randint(0, 99, (bv, 2), generator=g, dtype=torch.int32)))
            new, old = spec_accept_outputs(*args), _spec_accept_outputs_before_a5(*args)
            self.assertEqual(sorted(new), sorted(old))
            for k in old:
                self.assertEqual(new[k].dtype, old[k].dtype, k)
                self.assertEqual(new[k].tobytes(), old[k].tobytes(), k)


class SelectFaultSlotTest(unittest.TestCase):
    """plan §5 "The select-fault read": T5's concern under the async order."""

    def _model(self, slot):
        m = types.SimpleNamespace(
            _select_faults_slot=slot,
            # the launch-time buffer holds a fault: reading it would raise
            _select_faults_host=torch.tensor([0, 1], dtype=torch.int64),
            _select_faults_slots=[torch.zeros(2, dtype=torch.int64),
                                  torch.tensor([0, 2], dtype=torch.int64)],
            _comps={"index": types.SimpleNamespace(select_faults=torch.zeros(2, dtype=torch.int64))})
        m._raise_on_select_faults = lambda h: V4._raise_on_select_faults(m, h)
        return m

    def test_an_async_launch_reads_nothing(self):
        V4._check_select_faults(self._model(0))      # would raise on the host buffer

    def test_a_sync_step_reads_the_host_buffer_as_before(self):
        with self.assertRaisesRegex(RuntimeError, "more compressed entries"):
            V4._check_select_faults(self._model(None))

    def test_the_collect_reads_its_own_slot(self):
        m = self._model(None)
        V4.check_async_select_faults(m, 0)
        with self.assertRaisesRegex(RuntimeError, "2 rows"):
            V4.check_async_select_faults(m, 1)

    def test_the_copy_goes_to_the_steps_slot(self):
        m = self._model(1)
        self.assertIs(V4._select_faults_dest(m), m._select_faults_slots[1])
        m._select_faults_slot = None
        self.assertIs(V4._select_faults_dest(m), m._select_faults_host)

    def test_the_collect_checks_the_slot(self):
        seen = []
        r = _shell(types.SimpleNamespace(check_async_select_faults=seen.append))
        a = r._copy_accept_to_host(_launch_out(1, [0], torch.tensor([1], dtype=torch.int32),
                                               torch.tensor([[3, 4]], dtype=torch.int32)), 1)
        r._accept_from_host(1, a, {"tokens": np.array([3], np.int32),
                                   "finished": np.zeros(1, bool)})
        self.assertEqual(seen, [1])


EOS = 2


class _StubRunner(GenerationModelRunner):
    """`forward_launch` / `forward_collect` replaced: each launch's batch-order result
    is set by the test; `mark_spec_rollback` is the real one, over a model that
    records the slots it marks."""

    def __init__(self, results):
        self.model = types.SimpleNamespace(spec_slots_available=True, spec_active=True,
                                           _spec_slot_space=8, take_spec_accept=None,
                                           marks=[])
        self.model.mark_spec_rollback = lambda slots, drafts: self.model.marks.append(
            (np.asarray(slots).tolist(), np.asarray(drafts).tolist()))
        self.results, self.pending = list(results), {}

    def forward_launch(self, batch, sp, oti, slot):
        self.pending[slot] = self.results.pop(0)

    def forward_collect(self, slot):
        return dict(self.pending.pop(slot))


def _result(rids, accepted, emitted, verify):
    n = len(rids)
    emitted = np.asarray(emitted, np.int32)
    return {"req_ids": np.asarray(rids, np.uint64), "tokens": emitted[:, 0].copy(),
            "finished": np.zeros(n, bool), "accepted_counts": np.asarray(accepted, np.int32),
            "spec_emitted": emitted, "spec_verify": np.asarray(verify, bool)}


class AsyncFinisherTest(unittest.TestCase):
    def setUp(self):
        # step k-1: rows A(101) B(102) C(103) D(104); D at row 3 emits [EOS, 9] accepted;
        #   C ignores EOS and emits [EOS, 8] accepted.
        # step k: other requests, D's row 3 now holds request 108 at slot 0.
        self.r = _StubRunner([
            _result([101, 102, 103, 104], [1, 2, 2, 2], [[5, 0], [6, 7], [EOS, 8], [EOS, 9]],
                    [True] * 4),
            _result([105, 106, 107, 108], [1, 1, 1, 1], [[5, 0]] * 4, [True] * 4)])
        from tnd.speculative import ModelDraftProposer
        self.cb = serve.make_forward_cb(self.r, ModelDraftProposer(1), 1, eos_token_ids=[EOS])
        # ONE dict and ONE ignore_eos buffer, rewritten in place: the bridge's reuse
        self.ign = np.array([0, 0, 1, 0], np.uint8)
        self.slots = np.array([4, 5, 6, 7], np.int32)
        self.rids = np.array([101, 102, 103, 104], np.uint64)
        self.batch = {"num_reqs": 4, "req_ids": self.rids, "ignore_eos": self.ign,
                      "spec_slots": self.slots}
        self.cb.launch(self.batch, {"temperature": 0.0}, 0)
        self.rids[:] = [105, 106, 107, 108]
        self.slots[:] = [1, 2, 3, 0]
        self.ign[:] = [1, 1, 0, 1]
        self.cb.launch(self.batch, {"temperature": 0.0}, 1)
        self.out0 = self.cb.collect(0)

    def test_the_collect_reports_the_cut_and_marks_nothing(self):
        self.assertEqual(self.r.model.marks, [], "the collect itself marked a rollback")
        self.assertEqual(self.out0["spec_cut_rows"].tolist(), [3])
        self.assertEqual(self.out0["spec_cut_slots"].tolist(), [7],
                         "the cut row 3 is request 104 at slot 7, not slot 0 of step k")

    def test_mark_cut_marks_the_collected_steps_slot(self):
        # the C++ loop's call after the fold, for a row whose request keeps running
        self.cb.mark_cut(0, np.array([3], np.int32))
        self.assertEqual(self.r.model.marks, [([7], [9])],
                         "the cut row 3 is request 104 at slot 7, not slot 0 of step k")

    def test_mark_cut_refuses_a_row_that_was_not_cut(self):
        with self.assertRaises(RuntimeError):
            self.cb.mark_cut(0, np.array([1], np.int32))
        self.assertEqual(self.r.model.marks, [])

    def test_a_slot_never_kept_raises_the_marks_own_error(self):
        from tnd.speculative import ModelDraftProposer
        cb = serve.make_forward_cb(_StubRunner([]), ModelDraftProposer(1), 1, eos_token_ids=[EOS])
        for slot in (0, 1, 2):
            with self.assertRaisesRegex(RuntimeError, "no step was kept"):
                cb.mark_cut(slot, np.array([0], np.int32))

    def test_a_step_with_no_cut_reports_none(self):
        o = self.cb.collect(1)
        self.assertNotIn("spec_cut_rows", o)
        with self.assertRaises(RuntimeError):
            self.cb.mark_cut(1, np.array([0], np.int32))

    def test_the_eos_rule_at_collect(self):
        o = self.out0
        self.assertEqual(o["accepted_counts"].tolist(), [1, 2, 2, 1])
        self.assertEqual(o["finished"].tolist(), [False, False, False, True])
        self.assertEqual(o["new_token_offsets"].tolist(), [0, 1, 3, 5, 6])
        self.assertEqual(o["emitted_token_ids"].tolist(), [5, 6, 7, EOS, 8, EOS])

    def test_the_next_collect_uses_its_own_copy(self):
        o = self.cb.collect(1)
        self.assertEqual(o["accepted_counts"].tolist(), [1, 1, 1, 1])
        self.assertEqual(len(self.r.model.marks), 0)

    def test_plain_async_has_no_spec_half(self):
        self.assertIsNone(serve._async_step_finisher(None, 0, [EOS]))


class SwitchTest(unittest.TestCase):
    """The served choice: granted when every condition holds, the default since
    2026-11-26 (plan-2026-11-26 D4). The "until A6" refusal went with the
    scheduler's resume fix (2026-11-21)."""

    MODEL = types.SimpleNamespace(handles_spec_verify=True, take_spec_accept=lambda: None,
                                  spec_ragged=False)

    def _choice(self, env):
        return serve.async_spec_choice(env, model=self.MODEL, spec_k=1, ep_convoy=False,
                                       trash_block=10)

    def test_granted_with_every_condition_met(self):
        on, line = self._choice({"TND_ASYNC_SPEC": "1"})
        self.assertTrue(on)
        self.assertEqual(line, serve.ASYNC_SPEC_GRANTED_LINE)
        # the line names what is still owed: preemption has one served pass only
        self.assertIn("one served pass", line)

    def test_the_other_refusals_still_hold(self):
        self.assertFalse(serve.async_spec_choice(
            {"TND_ASYNC_SPEC": "1"}, model=self.MODEL, spec_k=2, ep_convoy=False,
            trash_block=10)[0])
        self.assertFalse(serve.async_spec_choice(
            {"TND_ASYNC_SPEC": "1"}, model=self.MODEL, spec_k=1, ep_convoy=True,
            trash_block=10)[0])

    def test_on_by_default_and_0_overrides(self):
        self.assertEqual(self._choice({}), (True, serve.ASYNC_SPEC_GRANTED_LINE))
        self.assertEqual(self._choice({"TND_ASYNC_SPEC": "0"}),
                         (False, serve.ASYNC_SPEC_OVERRIDE_LINE))

    def test_the_test_only_override_is_gone(self):
        self.assertFalse(hasattr(serve, "ALLOW_ASYNC_SPEC_BEFORE_A6_FOR_TESTS"))
        self.assertFalse(hasattr(serve, "ASYNC_SPEC_UNTIL_A6_REFUSAL"))


class ServedLoopTest(unittest.TestCase):
    """The tiny V4 through the sync and the async order of the serve loop."""

    NUM_BLOCKS = 24       # build_cpu_runner's pool; the trash block is 24

    @classmethod
    def setUpClass(cls):
        try:
            import _paged_core  # noqa: F401
        except ImportError:
            try:
                from tnd import _paged_core  # noqa: F401
            except ImportError as e:
                raise unittest.SkipTest(f"_paged_core not built: {e}")
        cls.pc = _paged_core
        from test_a4_fixup_cpu import _Event, build_cpu_runner
        from test_v4_decode_indexer import VOCAB
        cls.patch = mock.patch.object(torch.cuda, "Event", _Event)
        cls.patch.start()
        cls.vocab = VOCAB
        cls.build = staticmethod(build_cpu_runner)
        # Prompts: 120 (its decode rows cross the block boundary at 128), 30, 140 (its
        # prompt is chunked beside verify rows: max_tokens 160), 9.
        lens, news = (120, 30, 140, 9), (24, 20, 16, 28)
        cls.prompts = [U.prompt_tokens(n, 50 + i, 1, VOCAB) for i, n in enumerate(lens)]
        cls.news = news
        cls.runs = {}
        base = cls._pair("fixed", None, ignore=())
        cls.eos, cls.floor_k = cls._pick_eos(base[0])
        cls._pair("eos", [cls.eos], ignore=(1,))
        # The request whose stream gave the EOS gets a floor of its whole length: every cut
        # of it keeps running, so both loops must mark it, the async one after the fold.
        cls._pair("floor", [cls.eos], ignore=(1,), floor={cls.floor_k: news[cls.floor_k]})

    @classmethod
    def tearDownClass(cls):
        cls.patch.stop()

    @classmethod
    def _run(cls, async_loop, eos, ignore, floor=None):
        floor = floor or {}
        jobs = [U.Job(p, n, i in ignore, floor.get(i, 0))
                for i, (p, n) in enumerate(zip(cls.prompts, cls.news))]
        r = cls.build()
        # marks: the rows of each call; marked: (request id or None, draft) per row. The sync
        # batch carries req_ids; the async step copy does not, so the loop names them.
        marks, marked = [], []
        real = r.mark_spec_rollback

        def record(b, rows, d=None):
            marks.append(list(rows))
            rids = b.get("req_ids")
            for j, row in enumerate(np.asarray(rows)):
                marked.append((None if rids is None else int(np.asarray(rids)[row]),
                               None if d is None else int(np.asarray(d)[j])))
            return real(b, rows, d)
        r.mark_spec_rollback = record
        counts = {}
        with U.forced_accept(counts):
            loop = U.ServedLoop(cls.pc, r, jobs, async_loop=async_loop, eos=eos,
                                trash=cls.NUM_BLOCKS, num_blocks=cls.NUM_BLOCKS,
                                max_tokens=160).run()
        loop.counts, loop.marks = counts, marks
        # async: the loop named each marked row's request (ServedLoop.marked_rids)
        loop.marked = ([(rid, d) for rid, (_, d) in zip(loop.marked_rids, marked)]
                       if async_loop else marked)
        return loop

    @classmethod
    def _pair(cls, name, eos, ignore, floor=None):
        pair = (cls._run(False, eos, ignore, floor), cls._run(True, eos, ignore, floor))
        cls.runs[name] = pair
        return pair

    @classmethod
    def _pick_eos(cls, run):
        """An EOS that the EOS cut meets as the first token of a kept pair, so the cut
        lowers a row's count below the device's: the first token of a two-token row of
        the fixed run, at stream index >= 2, not earlier in its own stream and not in
        any stream's first two tokens. Request 1 ignores EOS in the EOS set. Returns
        ``(eos, k)``: k is the request whose stream it came from."""
        early = {t for s in run.streams.values() for t in s[:2]}
        for k, i in run.pairs:
            s = run.streams[k]
            if k != 1 and i >= 2 and s[i] not in early and s[i] not in s[:i]:
                return int(s[i]), k
        raise AssertionError("no EOS candidate")

    def _same(self, name):
        sync, asyn = self.runs[name]
        for k in sync.streams:
            self.assertEqual(asyn.streams[k], sync.streams[k], f"{name}: request {k}")
        self.assertEqual(sorted(asyn.finished), sorted(sync.finished))

    def test_fixed_length_tokens_equal_the_sync_loop(self):
        self._same("fixed")
        sync, _ = self.runs["fixed"]
        self.assertEqual([len(s) for s in sync.streams.values()], list(self.news))

    def test_eos_set_tokens_equal_the_sync_loop(self):
        self._same("eos")

    def test_a_request_kept_by_its_floor_gets_the_sync_loops_marks(self):
        """Request ``floor_k`` has a floor of its whole length, so every EOS cut of it keeps
        it running. The async loop must mark exactly what the sync loop marks for it (the
        same rows, in order, with the same drafts) and stream the same tokens. Every other
        cut row finishes: the sync loop marks it anyway, the async loop never does."""
        self._same("floor")
        sync, asyn = self.runs["floor"]
        rid = self.floor_k + 1
        self.assertEqual(len(sync.streams[self.floor_k]), self.news[self.floor_k],
                         "the floor did not keep the request running past its EOS")
        kept_sync = [m for m in sync.marked if m[0] == rid]
        self.assertGreater(len(kept_sync), 0, "no cut of the floor request")
        self.assertEqual(asyn.marked, kept_sync)
        print(f"[A5 CPU floor] request {self.floor_k}: marks sync {len(sync.marked)} "
              f"(of them for it {len(kept_sync)}), async {len(asyn.marked)}", flush=True)

    def test_the_runs_cover_what_matters(self):
        for name, (sync, asyn) in self.runs.items():
            self.assertGreater(asyn.counts.get(2, 0), 0, f"{name}: no two-token row")
            self.assertGreater(asyn.counts.get(1, 0), 0, f"{name}: no one-token row")
            reordered = any(a != b for a, b in zip(asyn.launch_rows, asyn.launch_rows[1:]))
            self.assertTrue(reordered, f"{name}: the rows never changed between steps")
        sync, asyn = self.runs["eos"]
        self.assertLess(len(sync.streams[0]) + len(sync.streams[2]) + len(sync.streams[3]),
                        self.news[0] + self.news[2] + self.news[3], "EOS finished nobody")
        self.assertEqual(len(sync.streams[1]), self.news[1], "request 1 ignores EOS")
        print(f"[A5 CPU] eos {self.eos}; rows the EOS cut lowered: sync {len(sync.marks)}, "
              f"async {len(asyn.marks)}; accept counts async "
              f"{ {n: r[1].counts for n, r in self.runs.items()} }", flush=True)
        self.assertGreater(len(sync.marks), 0, "the EOS cut never lowered a kept pair")
        # No request here has a min_tokens floor, so every cut row finishes. The sync
        # loop marks it anyway (harmless: no frame is in flight, the next owner's seed
        # clears it); the async loop marks only a request that keeps running
        # (ServeLoop::mark_surviving_cuts_), so none.
        self.assertEqual(len(asyn.marks), 0, "the async loop marked a finished request")


if __name__ == "__main__":
    unittest.main(verbosity=2)
