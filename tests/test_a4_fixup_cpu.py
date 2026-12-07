"""Phase A4 of the async MTP reserve-for-accept work
on the CPU: the device fix-up, the shift carry and the token feed.

Terms (the plan's): **c** the confirmed count; a **verify row** feeds one confirmed
token at P and one draft at P + 1 (K = 1); a row **behind a verify frame** is built on
the host at c + 1 and moved on the device by the drafts that frame accepted (the
**fix-up**, `V4ForCausalLM._shift_from_carry`), read from the **shift carry**
(`_spec_shift`, one entry per spec slot, written by every async verify step,
`_write_shift_carry`). The **token feed**: a row behind a frame reads group 0 from the
runner's **last-token store**; a verify step writes ``emitted[accepted - 1]`` there
(`GenerationModelRunner._store_verify_tokens`).

What is pinned here:
- `FixUpArithmeticTest`: positions and KV slots of flagged rows, across a block
  boundary, at a position = 127 mod 128, into the trash column; unflagged rows and
  dead rows keep their host values whatever their slot's carry holds.
- `CarryTest`: the carry write and read keyed by spec slot: an accept, a reject, a slot
  reused by another request, a request with no earlier verify step.
- `TokenFeedTest`: the store write through the verify-row map, the in-flight gather at
  group 0 of a two-token row, the `spec_write_carry` key (set by `forward_launch` only,
  on a copy), the host hand-over of the carry.
- `TrashValidationTest`: the runner's index check accepts the trash block id past the
  pool and nothing else (an A3 trash column made every async verify step raise).
- `TinyModelTest`: the tiny V4 with its MTP block through the REAL
  `GenerationModelRunner.forward_launch` / `forward_collect` (CUDA event and pinned
  buffers stubbed) against `_forward_impl` (the sync loop's call): fixed-up inputs give
  bitwise the logits, verify inputs, window and compressor arenas, shadows, drafts and
  reject flags of host-built inputs, for an accept and a reject at a block boundary and
  at 127 mod 128, for rows behind both frame kinds, and for a row built at a block
  boundary behind an accepted draft (the per-request HCA ring bind must not empty the
  entry its frame opened there). Controls show the comparison is not
  vacuous: without the shift, without the feed, or with a wrong carry, the results
  differ. A sync step calls no fix-up and writes no carry.
- `RaggedStepCarryTest`: the same async mixed steps through the one ragged forward
  give the per-kind road's results, with a flagged row that moved and one that did not.
- `EngineCoreBatchTest` (needs the built `_paged_core`): the C++ assembler's async
  verify rows have the fields `tests/a4_fixup_util.make_batch` builds for them.

NOT COVERED: anything on a GPU (the captured verify graph, pinned copies, stream
order): T6, tests/test_a4_t6_fixup_gpu.py. The accept result on the host (A5).

``PYTHONPATH=python python tests/test_a4_fixup_cpu.py``
"""
from __future__ import annotations

import contextlib
import os
import sys
import threading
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
from tnd.batch_validation import BatchIndexError, validate_batch_indices  # noqa: E402
from tnd.model_runner import (GenerationModelRunner, SPEC_WRITE_CARRY,  # noqa: E402
                              spec_carry_host)
from tnd.sampler import Sampler, SamplingParams  # noqa: E402

BS = 128
V4 = v4.V4ForCausalLM


def _stub(shift, slot_space=8):
    """The few attributes `_shift_from_carry` / `_write_shift_carry` / `_verify_carry`
    read, with the real `_spec_key` rule (slots when the slot space is known)."""
    ns = types.SimpleNamespace(_spec_shift=torch.tensor(shift, dtype=torch.int32),
                               _win=types.SimpleNamespace(block_size=BS),
                               _spec_carry=None, _spec_slot_space=slot_space,
                               _trash_block=99)
    ns._spec_key = lambda bt, slots: slots.to(torch.long)
    return ns


def _group_major(rows):
    """``rows``: [(p0, block-table row)] -> pos_g, sl_g [2B] built at p0, p0 + 1, and bt1."""
    pos = torch.tensor([[p, p + 1] for p, _ in rows], dtype=torch.long)
    bt = torch.tensor([b for _, b in rows], dtype=torch.long)
    sl = torch.stack([bt[i, pos[i] // BS] * BS + pos[i] % BS for i in range(len(rows))])
    return pos.t().reshape(-1), sl.t().reshape(-1), bt


class FixUpArithmeticTest(unittest.TestCase):
    # Row 0: built at 126, 127 (block 0 = 11), list [11, 12], trash 99 in column 2.
    #   Carry 1: moves to 127, 128 -- position 128 in block 12, offset 0.
    # Row 1: built at 127, 128 across the boundary, carry 0: stays.
    # Row 2: built at 254, 255, list [21, 22] then trash: carry 1 moves it to 255
    #   (block 22) and 256, in the trash column (the slot a reservation one block
    #   short would leave).
    # Row 3: not flagged, its slot's carry is 1: keeps its host values.
    # Row 4: a dead row (slot -1 from the host, trash table): not flagged, stays -1.
    def setUp(self):
        self.m = _stub([1, 0, 1, 1, 1, 0, 0, 0, 0])
        rows = [(126, [11, 12, 99]), (127, [13, 14, 99]), (254, [21, 22, 99]),
                (40, [31, 99, 7]), (0, [99, 99, 99])]
        self.pos, self.sl, self.bt = _group_major(rows)
        self.sl[4] = self.sl[9] = -1
        self.slots = torch.tensor([0, 1, 2, 3, 4], dtype=torch.int32)
        self.flags = torch.tensor([1, 1, 1, 0, 0], dtype=torch.long)
        self.out = V4._shift_from_carry(self.m, self.pos.clone(), self.sl.clone(), self.bt,
                                        self.slots, self.flags)

    def test_positions_move_by_the_carry_on_flagged_rows_only(self):
        pos, _ = self.out
        self.assertEqual(pos.view(2, 5).t().tolist(),
                         [[127, 128], [127, 128], [255, 256], [40, 41], [0, 1]])

    def test_slots_come_from_the_block_table_row(self):
        _, sl = self.out
        g = sl.view(2, 5).t().tolist()
        self.assertEqual(g[0], [11 * BS + 127, 12 * BS + 0], "across the block boundary")
        self.assertEqual(g[1], [13 * BS + 127, 14 * BS + 0], "carry 0: the host slots")
        self.assertEqual(g[2], [22 * BS + 127, 99 * BS + 0], "into the trash column")
        self.assertEqual(g[3], self.sl.view(2, 5).t().tolist()[3], "unflagged row")
        self.assertEqual(g[4], [-1, -1], "dead row")

    def test_equals_a_row_built_at_the_true_start(self):
        true = [(127, [11, 12, 99]), (127, [13, 14, 99]), (255, [21, 22, 99]),
                (40, [31, 99, 7]), (0, [99, 99, 99])]
        pos_t, sl_t, _ = _group_major(true)
        sl_t[4] = sl_t[9] = -1
        pos, sl = self.out
        self.assertTrue(torch.equal(pos, pos_t))
        self.assertTrue(torch.equal(sl, sl_t))

    def test_an_overrun_past_a_full_row_goes_to_the_trash_block(self):
        # A4 review F5. A full table row of 2 columns [41, 42] (no trash
        # column: A3 writes none for a full list). Built at 254, 255, carry 1: the
        # device row is 255, 256. Column 2 does not exist: position 256 must go to the
        # trash block (99), not to the row's own last block (42), over the KV of 128.
        m = _stub([1, 0])
        pos, sl, bt = _group_major([(254, [41, 42])])
        _, out = V4._shift_from_carry(m, pos, sl, bt, torch.tensor([0], dtype=torch.int32),
                                      torch.tensor([1], dtype=torch.long))
        self.assertEqual(out.tolist(), [42 * BS + 127, 99 * BS + 0])

    def test_no_flag_changes_nothing(self):
        pos, sl = V4._shift_from_carry(self.m, self.pos.clone(), self.sl.clone(), self.bt,
                                       self.slots, torch.zeros(5, dtype=torch.long))
        self.assertTrue(torch.equal(pos, self.pos))
        self.assertTrue(torch.equal(sl, self.sl))


class CarryTest(unittest.TestCase):
    """The carry as two consecutive async verify steps use it, keyed by slot."""

    def _step(self, m, slots, accepted, host_flags, rows):
        """One step's fix-up (from the host flags, `_verify_carry`) then its carry write."""
        m._spec_carry = (True, np.array(host_flags, np.uint8))
        carry = V4._verify_carry(m, list(range(len(host_flags))), torch.device("cpu"))
        pos, sl, bt = _group_major(rows)
        s = torch.tensor(slots, dtype=torch.int32)
        if carry.rows is not None:
            pos, sl = V4._shift_from_carry(m, pos, sl, bt, s, carry.rows)
        if carry.write:
            V4._write_shift_carry(m, bt, s, torch.tensor(accepted, dtype=torch.int32))
        return pos.view(2, -1).t()[:, 0].tolist()

    def test_accept_then_reject_by_slot(self):
        m = _stub([7] * 6)              # stale values: never read before a write
        # step k: requests at slots 4 and 1, both behind plain frames (first verify),
        # slot 4 accepts, slot 1 rejects.
        first = self._step(m, [4, 1], [2, 1], [0, 0], [(100, [1, 2]), (50, [3, 4])])
        self.assertEqual(first, [100, 50], "no flag: the stale carry 7 is not read")
        self.assertEqual(m._spec_shift.tolist(), [7, 0, 7, 7, 1, 7])
        # step k+1: both behind verify frames, built at c + 1.
        second = self._step(m, [4, 1], [1, 2], [1, 1], [(101, [1, 2]), (51, [3, 4])])
        self.assertEqual(second, [102, 51], "slot 4 accepted: +1; slot 1 rejected: +0")
        self.assertEqual(m._spec_shift.tolist(), [7, 1, 7, 7, 0, 7])

    def test_a_reused_slot_is_not_read_by_its_new_owner_first_row(self):
        m = _stub([0] * 4)
        self._step(m, [2], [2], [0], [(100, [1, 2])])      # old owner accepts: carry 1
        self.assertEqual(int(m._spec_shift[2]), 1)
        # the new owner of slot 2: its first verify row is behind its prompt's plain
        # frame, so it is not flagged and starts exactly at its prompt length.
        first = self._step(m, [2], [1], [0], [(30, [5, 6])])
        self.assertEqual(first, [30])
        self.assertEqual(int(m._spec_shift[2]), 0, "its own step wrote its carry")
        nxt = self._step(m, [2], [2], [1], [(31, [5, 6])])
        self.assertEqual(nxt, [31], "reads its own reject, not the old owner's accept")

    def test_no_carry_on_the_step_means_no_fix_up_and_no_write(self):
        m = _stub([1, 1])
        m._spec_carry = None
        self.assertIsNone(V4._verify_carry(m, [0, 1], torch.device("cpu")))

    def test_flags_are_read_per_verify_row(self):
        m = _stub([0] * 4)
        m._spec_carry = (True, np.array([0, 1, 0, 1], np.uint8))   # batch rows
        carry = V4._verify_carry(m, [1, 2], torch.device("cpu"))     # verify rows 1, 2
        self.assertTrue(carry.write)
        self.assertEqual(carry.rows.tolist(), [1, 0])
        none = V4._verify_carry(m, [0, 2], torch.device("cpu"))
        self.assertIsNone(none.rows, "no flagged verify row: no copy, no fix-up")


def _shell(model, device="cpu"):
    r = GenerationModelRunner.__new__(GenerationModelRunner)
    r.model, r.device = model, torch.device(device)
    return r


class TokenFeedTest(unittest.TestCase):
    def test_the_store_gets_the_last_kept_token_through_the_verify_row_map(self):
        r = _shell(types.SimpleNamespace())
        r._ensure_last_token_store(0)
        r._last_token_store[:] = -5
        # batch rows: 0 verify (request 3, accepts: emitted [10, 11]); 1 prompt
        # (request 5); 2 verify (request 9, rejects: emitted [20, 21])
        mask = np.array([True, False, True])
        out = {"spec_accept": ((torch.tensor([2, 1], dtype=torch.int32),
                                torch.tensor([[10, 11], [20, 21]], dtype=torch.int32)), mask)}
        r._store_verify_tokens(out, np.array([3, 5, 9], np.int64))
        s = r._last_token_store
        self.assertEqual([int(s[3]), int(s[5]), int(s[9])], [11, -5, 20])

    def test_no_accept_decision_writes_nothing(self):
        r = _shell(types.SimpleNamespace())
        r._ensure_last_token_store(0)
        before = r._last_token_store.clone()
        r._store_verify_tokens({"tokens": None}, np.array([1], np.int64))
        self.assertTrue(torch.equal(before, r._last_token_store))

    def test_a_pad_row_flagged_verify_raises(self):
        r = _shell(types.SimpleNamespace())
        r._ensure_last_token_store(0)
        out = {"spec_accept": ((torch.tensor([1], dtype=torch.int32),
                                torch.tensor([[1, 2]], dtype=torch.int32)), np.array([True]))}
        with self.assertRaisesRegex(RuntimeError, "request indices"):
            r._store_verify_tokens(out, np.array([-1], np.int64))

    def test_the_gather_writes_group_0_of_a_two_token_row(self):
        r = _shell(types.SimpleNamespace())
        r._ensure_last_token_store(8)
        r._last_token_store[6] = 42
        batch = {"row_token_in_flight": np.array([0, 1], np.uint8),
                 "req_indices": np.array([2, 6], np.int32),
                 "query_start_loc": np.array([0, 30, 32], np.int32)}
        flat, slots, store = r._in_flight_inputs(batch, 2)
        self.assertEqual(flat.tolist(), [30])
        ids = torch.zeros(32, dtype=torch.long)
        ids.index_copy_(0, flat, store.index_select(0, slots))
        self.assertEqual(int(ids[30]), 42)
        self.assertEqual(int(ids[31]), 0, "the draft slot is left for _spec_draft")

    def test_forward_launch_marks_a_verify_step_of_a_device_accepting_model_on_a_copy(self):
        dev_model = types.SimpleNamespace(handles_spec_verify=True, take_spec_accept=lambda: None)
        r = _shell(dev_model)
        batch = {"num_reqs": 2, "spec_k": np.array([1, 0], np.int32), "num_spec_rows": 1}
        view = r._with_carry_key(batch)
        self.assertIsNot(view, batch)
        self.assertEqual(view[SPEC_WRITE_CARRY], 1)
        self.assertNotIn(SPEC_WRITE_CARRY, batch, "the bridge's dict is not written")
        plain = {"num_reqs": 2, "spec_k": np.zeros(2, np.int32), "num_spec_rows": 0}
        self.assertIs(r._with_carry_key(plain), plain)
        host = _shell(types.SimpleNamespace(handles_spec_verify=False))
        self.assertIs(host._with_carry_key(batch), batch)

    def test_the_key_follows_the_verify_mask_not_num_spec_rows(self):
        # A4 review F6: a verify row outside the decode region
        # (num_spec_rows 0) is still verified, so its step must write the carry.
        r = _shell(types.SimpleNamespace(handles_spec_verify=True, take_spec_accept=lambda: None))
        batch = {"num_reqs": 2, "spec_k": np.array([0, 1], np.int32), "num_spec_rows": 0}
        self.assertEqual(r._with_carry_key(batch).get(SPEC_WRITE_CARRY), 1)

    def test_spec_carry_host(self):
        self.assertIsNone(spec_carry_host({"row_shift_from_carry": np.ones(2, np.uint8)}, 2))
        write, rows = spec_carry_host({SPEC_WRITE_CARRY: 1,
                                       "row_shift_from_carry": np.array([0, 1, 1], np.uint8)}, 2)
        self.assertTrue(write)
        self.assertEqual(rows.tolist(), [0, 1])
        self.assertEqual(spec_carry_host({SPEC_WRITE_CARRY: 1}, 2), (True, None))

    def test_the_hand_over_sets_and_clears_the_carry(self):
        m = types.SimpleNamespace(takes_host_rows=True)
        r = _shell(m)
        batch = {"query_start_loc": np.array([0, 2]), "positions": np.array([5, 6]),
                 SPEC_WRITE_CARRY: 1, "row_shift_from_carry": np.array([1], np.uint8)}
        r._hand_host_inputs(batch, 1, 2, None)
        self.assertEqual(m._spec_carry[1].tolist(), [1])
        r._hand_host_inputs(None)
        self.assertIsNone(m._spec_carry)
        del batch[SPEC_WRITE_CARRY]
        r._hand_host_inputs(batch, 1, 2, None)
        self.assertIsNone(m._spec_carry, "a step without the key (every sync step)")


class TrashValidationTest(unittest.TestCase):
    def _batch(self, bt):
        return {"num_tokens": 1, "num_reqs": 1, "token_ids": np.array([1]),
                "positions": np.array([0]), "block_table": np.array([bt], np.int32)}

    def test_the_trash_id_past_the_pool_passes(self):
        validate_batch_indices(self._batch([3, 8, 2]), num_gpu_blocks=8, trash_block=8)
        # a trash id that is not the pool size (a growable pool): the exact check
        validate_batch_indices(self._batch([3, 20, 2]), num_gpu_blocks=8, trash_block=20)

    def test_another_id_past_the_pool_still_raises(self):
        for bt, trash in (([3, 9, 2], 8), ([3, 8, 9], 8), ([3, 8, 2], None),
                          ([3, 9, 20], 20), ([3, 8, 2], 20)):
            with self.assertRaises(BatchIndexError, msg=f"{bt} trash {trash}"):
                validate_batch_indices(self._batch(bt), num_gpu_blocks=8, trash_block=trash)

    def test_the_message_names_the_bad_id(self):
        with self.assertRaisesRegex(BatchIndexError, r"\b9\b"):
            validate_batch_indices(self._batch([3, 8, 9]), num_gpu_blocks=8, trash_block=8)


# ---- the tiny V4 through the real runner ------------------------------------------------

class _Event:
    """`torch.cuda.Event` on a CPU run: the work is done when the call returns."""

    def record(self, *a):
        pass

    def synchronize(self):
        pass


def build_cpu_runner(*, num_blocks: int = 24, window: int | None = None, max_seq_len=512):
    """The tiny V4 of tests/test_v4_decode_indexer.py with its MTP block, in a CPU
    shell of the real `GenerationModelRunner`. ``window``: another sliding window (128
    for window planes, which need it equal to the block size)."""
    from test_v4_decode_indexer import CFG
    cfg = dict(CFG) if window is None else dict(CFG, sliding_window=int(window))
    os.environ["TND_V4_MTP"] = "1"
    try:
        torch.manual_seed(0)
        m = V4(types.SimpleNamespace(**cfg), max_seq_len=max_seq_len, dtype=torch.float32)
    finally:
        os.environ.pop("TND_V4_MTP", None)
    m.set_spec_slot_space(8)
    r = GenerationModelRunner.__new__(GenerationModelRunner)
    r.model, r.device = m, torch.device("cpu")
    r.kv_cache = types.SimpleNamespace(num_blocks=num_blocks, block_size=BS,
                                       _flashinfer_runner=None)
    r._graph_runner, r._use_cuda_graph, r.max_batch_size = None, False, 8
    r._step_plan, r.sampler, r.eos_token_ids = None, Sampler(), []
    r._graph_host, r._kv_grower, r._overlap_mode = None, None, False
    r._forward_lock = threading.Lock()
    r._engine_vocab_size = None
    r.config = types.SimpleNamespace(vocab_size=cfg["vocab_size"],
                                     max_position_embeddings=max_seq_len)
    r.num_gpu_blocks = num_blocks
    r._async_pins = [(torch.zeros(1024, dtype=torch.int32), torch.zeros(1024, dtype=torch.bool))
                     for _ in range(2)]
    return r


class CpuIO:
    """The runner calls of `Scenario` on the CPU. Nothing runs ahead of the host here,
    so ``hold`` does nothing and ``pending`` cannot tell (None)."""

    def __init__(self, r, sp):
        self.r, self.sp = r, sp

    def sync(self, batch):
        """What `GenerationModelRunner.forward` does before `_forward_impl` on this path:
        the view, the index check, the step's plane bind (window planes) and its
        request-slot bind (pre-develop's per-request HCA rings)."""
        r = self.r
        with torch.inference_mode():
            batch = r._spec_view(batch)
            r._validate_batch_indices(batch)
            r._bind_window_planes(batch)
            r._bind_request_slots(batch)
            return r._forward_impl(batch, self.sp, None)

    def launch(self, batch, slot):
        self.r.forward_launch(batch, self.sp, None, slot=slot)

    def collect(self, slot):
        return self.r.forward_collect(slot)

    def hold(self):
        pass

    def mark(self):
        return None

    def pending(self, ev):
        return None


PLANS = (("r1a_r2r", {1: "a", 2: "r"}), ("r1r_r2a", {1: "r", 2: "a"}))
#: The verify-only chain (`Scenario.chain_fixed_arm`): request -> (outcome at N-1, at N).
CHAIN_PLANS = (("chain_ar_ra", {1: ("a", "r"), 2: ("r", "a")}),
               ("chain_aa_rr", {1: ("a", "a"), 2: ("r", "r")}))


#: `A4Checks` pins the per-kind road of a mixed step: it compares what `_decode_pairs`
#: hands the verify forward (`VerifyInputSpy`). The ragged forward, which a mixed step
#: takes by default, is off for it; `RaggedStepCarryTest` covers that road.
PER_KIND = {"TND_V4_RAGGED": "0"}


class A4Checks:
    """The A4 comparisons, for any model and device. The class that mixes it in sets
    ``r`` (the runner), ``io``, ``vocab``, ``cols``, ``sp``, ``planes`` and
    ``selecting`` (run the scenario past the selecting limit), then calls `run_cases`.

    Scenarios (R1, R2 at confirmed counts c1, c2 after step A; `a4_fixup_util.Scenario`):

    * ``low``: c = 125, 126. Step N+1 rows at 126/127 (R1 reject), 127/128 (R1 accept,
      across the block boundary), 127/128 (R2 reject, across) and 128/129 (R2 accept).
      Both accept/reject plans, in the assembler's layout and in two layouts where the
      verify rows are not first (`LAYOUTS`, review F4).
    * ``past`` (``selecting`` only): the same plans past the model's `graph_ctx_limit`,
      across the next block boundary above it (`limit_lengths`): the selecting graph.
    * ``chain`` (and ``chain_past`` with ``selecting``): steps N and N+1 hold only verify
      rows (the shape the serve loop launches behind an in-flight step); N's rows are
      behind N-1's verify frame and N+1's behind N's, so the frame itself was moved
      (`Scenario.chain_fixed_arm`, `CHAIN_PLANS`).
    * ``edge``: both rows reject at c = limit - 3, so each row's true context is the
      limit and only the async row's upper end (limit + 1) is past it. The host arm runs
      with that same ``max_seq_len`` forced, so both arms take the same graph; a host
      arm with its natural value is kept as an observation (`edge_observation`).

    A fixed arm discarded before each scenario's cases warms the allocators."""

    planes = False
    selecting = False
    observations: dict = {}

    @classmethod
    def _scenario(cls, l1, l2):
        sc = U.Scenario(cls.r, cls.io, l1=l1, l2=l2, vocab=cls.vocab, cols=cls.cols,
                        sp=cls.sp, planes=cls.planes)
        sc.step_a()
        start = U.snapshot(cls.r)
        e0 = sc.probe_emitted0(start)
        sc.fixed_arm(start, sc.drafts_for(e0, PLANS[0][1]))        # warm-up, discarded
        return sc, start, e0

    @classmethod
    def _case(cls, name, sc, start, drafts, plan, **kw):
        """One host arm and one fixed arm. ``same_msl``: the host arm's step N+1 runs
        with the fixed arm's ``max_seq_len`` (the edge case: the same graph)."""
        layout = kw.get("layout", "assembler")
        fixed = sc.fixed_arm(start, drafts, layout=layout)
        host = sc.host_arm(start, drafts, layout=layout,
                           max_seq_len=fixed.msl_n1 if kw.get("same_msl") else None)
        gains = [2 if plan[i] == "a" else 1 for i in (1, 2)]
        cls.cases[name] = {"plan": plan, "drafts": drafts, "host": host, "fixed": fixed,
                           "scenario": sc, "start": start, "kind": kw.get("kind", "low"),
                           "want_gains": gains, "want_carry": [g - 1 for g in gains]}

    @classmethod
    def _chain_case(cls, name, sc, start, plan, kind):
        """The verify-only chain N-1, N, N+1 (`Scenario.chain_fixed_arm`)."""
        drafts = sc.chain_drafts(start, plan)
        host = sc.chain_host_arm(start, drafts)
        fixed = sc.chain_fixed_arm(start, drafts, {1: host.gains[0], 2: host.gains[1]})
        gains = [2 if plan[i][k] == "a" else 1 for k in (0, 1) for i in (1, 2)]
        cls.cases[name] = {"plan": plan, "drafts": drafts, "host": host, "fixed": fixed,
                           "scenario": sc, "start": start, "kind": kind,
                           "want_gains": gains, "want_carry": [gains[2] - 1, gains[3] - 1]}

    @classmethod
    def _chains(cls, sc, start, kind):
        drafts = sc.chain_drafts(start, CHAIN_PLANS[0][1])
        sc.chain_fixed_arm(start, drafts, {1: 1, 2: 1})            # warm-up, discarded
        for name, plan in CHAIN_PLANS:
            cls._chain_case(f"{kind}_{name}", sc, start, plan, kind)

    @classmethod
    def run_cases(cls):
        cls.limit = int(cls.r.model.graph_ctx_limit)
        cls.cases = {}
        sc, start, e0 = cls._scenario(125, 126)
        cls.sc, cls.start = sc, start
        for name, plan in PLANS:
            cls._case(name, sc, start, sc.drafts_for(e0, plan), plan)
        for layout in ("not_first", "middle"):
            plan = PLANS[0][1]
            cls._case(f"r1a_r2r_{layout}", sc, start, sc.drafts_for(e0, plan), plan,
                      layout=layout)
        cls.host_repeat = sc.host_arm(start, cls.cases["r1a_r2r"]["drafts"])
        cls._chains(sc, start, "chain")
        cls._boundary_cases()
        if cls.selecting:
            l1, l2 = U.limit_lengths(cls.limit)
            sp_, st, e = cls._scenario(l1, l2)
            for name, plan in PLANS:
                cls._case(f"past_{name}", sp_, st, sp_.drafts_for(e, plan), plan, kind="past")
            cls._chains(sp_, st, "chain_past")
        cls._edge_case()

    @classmethod
    def _boundary_cases(cls):
        """R1 and R2 at c = BS - 1 = 127: step N's verify frame runs at 127, 128 and
        opens the HCA entry at 128 (ratio 128 = BS). Step N+1 is built at the host
        start 128, a block boundary, and moved to 129 when the frame kept its draft."""
        sc, start, e0 = cls._scenario(BS - 1, BS - 1)
        for name, plan in PLANS:
            cls._case(f"boundary_{name}", sc, start, sc.drafts_for(e0, plan), plan,
                      kind="boundary")

    @classmethod
    def _edge_case(cls):
        l1, l2 = U.edge_lengths(cls.limit)
        sc, start, e0 = cls._scenario(l1, l2)
        plan = {1: "r", 2: "r"}
        drafts = sc.drafts_for(e0, plan)
        # the host arm takes the fixed arm's step N+1 max_seq_len: the upper end
        cls._case("edge", sc, start, drafts, plan, kind="edge", same_msl=True)
        natural = sc.host_arm(start, drafts)
        fixed = cls.cases["edge"]["fixed"]
        cls.edge_natural = natural
        a, b = natural.logits_n1.float(), fixed.logits_n1.float()
        cls.observations = {
            "edge_natural_max_seq_len": natural.msl_n1, "edge_fixed_max_seq_len": fixed.msl_n1,
            "edge_same_tokens": bool(torch.equal(a.argmax(-1), b.argmax(-1))),
            "edge_max_abs_logit_diff": U.nan_safe_max(a, b)}
        print(f"[A4 OBSERVATION, not part of the verdict] limit {cls.limit}: host arm on "
              f"its natural max_seq_len {natural.msl_n1} against the fixed arm on "
              f"{fixed.msl_n1}: {cls.observations}", flush=True)

    def _main(self):
        return {k: c for k, c in self.cases.items() if c["kind"] in ("low", "past", "edge")}

    def test_the_forced_drafts_gave_the_planned_gains(self):
        for name, c in self.cases.items():
            self.assertEqual(c["host"].gains, c["want_gains"], name)

    def test_fixed_up_inputs_give_the_host_built_bits(self):
        for name, c in self.cases.items():
            diffs = U.compare_arms(self.r.model, c["host"], c["fixed"])
            self.assertFalse(U.unequal(diffs), f"{name}: {U.first_bad(diffs)}")

    def test_the_fix_up_really_moved_the_accepted_row(self):
        # in the R1-accept case the host built R1 at 126, 127; the forward got 127, 128
        pos = self.cases["r1a_r2r"]["fixed"].verify_in[-1]["pos_g"]
        self.assertEqual(int(pos[0]), 127)       # group 0 of verify row 0 (R1)
        self.assertEqual(int(pos[3]), 128)       # group 1 of R1 (B = 3)
        self.assertEqual(int(pos[1]), 127, "R2 rejected: built at 127, not moved")

    def test_a_boundary_start_behind_an_accepted_draft_keeps_the_frames_entry(self):
        """The per-request HCA ring bind (`V4ForCausalLM.bind_request_slots`) of a row
        built at a block boundary. With the draft accepted (R1 of ``boundary_r1a_r2r``)
        the device starts the row at 129: the bind must not empty the ring at the host
        start 128, which would erase the entry the frame opened there. With it rejected
        (R2 there, R1 of ``boundary_r1r_r2a``) the device starts at 128 and the
        compressor step empties the entry on its first token itself."""
        pos = self.cases["boundary_r1a_r2r"]["fixed"].verify_in[-1]["pos_g"]
        self.assertEqual(int(pos[0]), BS + 1, "R1 accepted: built at 128, moved to 129")
        self.assertEqual(int(pos[1]), BS, "R2 rejected: built at 128, not moved")
        for name in ("boundary_r1a_r2r", "boundary_r1r_r2a"):
            c = self.cases[name]
            diffs = U.compare_arms(self.r.model, c["host"], c["fixed"])
            self.assertFalse(U.unequal(diffs), f"{name}: {U.first_bad(diffs)}")

    def test_the_carry_after_step_n_is_the_drafts_kept(self):
        for name, c in self.cases.items():
            self.assertEqual(c["fixed"].carry_after_n, c["want_carry"], name)
            self.assertEqual(c["host"].carry_after_n, [0, 0],
                             f"{name}: the sync step wrote a carry")

    def test_no_select_faults_in_any_arm(self):
        for name, c in self.cases.items():
            for arm in ("host", "fixed"):
                self.assertFalse(any(c[arm].faults), f"{name} {arm}: {c[arm].faults}")

    def test_host_repeat_is_bitwise_reproducible(self):
        # The validity check: the same host arm twice. If this fails, the kernels are not
        # reproducible here and every other bitwise result is uninterpretable: the run is
        # INVALID, not a fail of A4 (RTX 5090 run, 2026-11-20).
        diffs = U.compare_arms(self.r.model, self.cases["r1a_r2r"]["host"], self.host_repeat)
        self.assertFalse(U.unequal(diffs), U.first_bad(diffs))

    def _differs(self, name, **kw):
        c = self.cases[name]
        arm = self.sc.fixed_arm(self.start, c["drafts"], **kw)
        return bool(U.unequal(U.compare_arms(self.r.model, c["host"], arm)))

    def test_control_without_the_shift_the_accept_case_differs(self):
        self.assertTrue(self._differs("r1a_r2r", edit_n1=U.zero_key("row_shift_from_carry")))

    def test_control_without_the_feed_the_result_differs(self):
        self.assertTrue(self._differs("r1r_r2a", edit_n1=U.zero_key("row_token_in_flight")))

    def test_control_a_wrong_carry_differs_for_accept_and_for_reject(self):
        for name, _ in PLANS:
            plan = self.cases[name]["plan"]
            wrong = {i: 0 if plan[i] == "a" else 1 for i in (1, 2)}
            self.assertTrue(self._differs(name, between=self.sc.poison_carry(wrong)), name)

    def test_a_sync_step_launches_no_fix_up_and_writes_no_carry(self):
        c = self.cases["r1a_r2r"]
        seen = []
        real = V4._verify_carry

        def watch(model, verify_rows, dev):
            seen.append(model._spec_carry)
            return real(model, verify_rows, dev)

        def trip(*a, **k):
            raise AssertionError("the sync step called the fix-up or the carry write")
        with mock.patch.object(V4, "_verify_carry", watch), \
                mock.patch.object(V4, "_shift_from_carry", trip), \
                mock.patch.object(V4, "_write_shift_carry", trip):
            again = self.sc.host_arm(self.start, c["drafts"])
        self.assertTrue(seen and all(x is None for x in seen))
        self.assertFalse(U.unequal(U.compare_arms(self.r.model, c["host"], again)))


class TinyModelTest(A4Checks, unittest.TestCase):
    """`A4Checks` on the tiny V4 of tests/test_v4_decode_indexer.py, on the CPU (the
    eager verify forward; no graph). Its `graph_ctx_limit` is 11 (index_topk 2), so the
    ``low`` scenario already runs past the limit, through the eager selection; there is
    no selecting graph on a CPU, so the ``past`` scenario is GPU-only (T6)."""

    @classmethod
    def setUpClass(cls):
        cls.patch = mock.patch.object(torch.cuda, "Event", _Event)
        cls.patch.start()
        cls.env = mock.patch.dict(os.environ, PER_KIND)
        cls.env.start()
        from test_v4_decode_indexer import VOCAB
        cls.r = build_cpu_runner()
        cls.sp = SamplingParams(temperature=0)
        cls.io, cls.vocab, cls.cols = CpuIO(cls.r, cls.sp), (0, VOCAB), 4
        cls.run_cases()

    @classmethod
    def tearDownClass(cls):
        cls.env.stop()
        cls.patch.stop()


class _RecIO(CpuIO):
    """`CpuIO` that keeps each collect's output: the accept arrays the host reads."""

    def __init__(self, r, sp):
        super().__init__(r, sp)
        self.outs = []

    def collect(self, slot):
        out = super().collect(slot)
        self.outs.append(out)
        return out


def _close(a, b, tol: float = 1e-4) -> bool:
    """Equal to ``tol`` with the same non-finite pattern; integer tensors exactly."""
    if not a.is_floating_point():
        return torch.equal(a, b)
    fa, fb = torch.isfinite(a), torch.isfinite(b)
    if not torch.equal(fa, fb):
        return False
    return not bool(fa.any()) or float((a[fa] - b[fa]).abs().max()) <= tol


class RaggedStepCarryTest(unittest.TestCase):
    """The async mixed step through the ONE ragged forward (`_forward_paged` ->
    `_forward_ragged` -> `_ragged_spec_rows`) against the per-kind road
    (``TND_V4_RAGGED=0``: `_pairs_into` -> `_decode_pairs`), from one snapshot with the
    same inputs (`a4_fixup_util.Scenario.fixed_arm`).

    Step N: R1 and R2 verify behind their prompt's plain frame (a write-only carry: no
    row flagged) beside R3's prompt. Step N+1: R1 and R2 behind N's verify frame, built
    at c + 1 and flagged (`row_shift_from_carry`); R3 verifies behind its plain frame;
    R4's prompt. In each plan one flagged row moved on the device (its draft was
    accepted) and the other did not. The ragged step sizes the unmoved row at the
    later start c + 2 and never reads the spare element (`RaggedStep.first`).

    Cases: c = 124 (the unmoved row's true end is 127 and its upper end 128: the upper
    bound crosses a multiple of both ratios, 4 and 128), c = 128 (the unmoved row's
    spare ratio-4 entry, entry 32, is the first entry of block 1, whose indexer keys
    are not written yet: without `lane_plan`'s mask of entries that exist only in the
    upper bound, the step refuses for unkeyed blocks) and c = 3 (the rows start below
    sliding_window - 1 = 7). Compared: the logits of both steps and the compared
    state (window, compressors, shadows, key bits, draft store, reject flags) to 1e-4,
    integer tensors exactly; the accept counts, emitted tokens, sampled tokens and the
    carry after each step exactly. The ragged road is checked to have run: two ragged
    forwards, no `_pairs_into`, and the segment starts and device positions of the
    moved and the unmoved row. The tiny model's index_topk 2 makes the CSA layers
    select, so the shared-key selection and its key-coverage refusal run on the verify
    segments."""

    CASES = (124, 128, 3)

    @classmethod
    def setUpClass(cls):
        cls.patch = mock.patch.object(torch.cuda, "Event", _Event)
        cls.patch.start()
        from test_v4_decode_indexer import VOCAB
        from tnd import dsa_index
        from tnd.models.deepseek_v4_attention import V4Attention
        from tnd.models.deepseek_v4_compressor import V4Indexer
        from tnd.models.deepseek_v4_stack import V4LayerStack
        cls.r = build_cpu_runner()
        cls.sp = SamplingParams(temperature=0)
        cls.results = {}
        for c in cls.CASES:
            io = _RecIO(cls.r, cls.sp)
            sc = U.Scenario(cls.r, io, l1=c, l2=c, vocab=(0, VOCAB), cols=4, sp=cls.sp)
            sc.step_a()
            start = U.snapshot(cls.r)
            e0 = sc.probe_emitted0(start)
            for name, plan in PLANS:
                drafts = sc.drafts_for(e0, plan)
                arms = {}
                for road, flag in (("per_kind", "0"), ("ragged", "1")):
                    io.outs = []
                    gathered, real_g = [], dsa_index.select_blocks_decode_gathered

                    def spy_g(q, *a, _real=real_g, _seen=gathered, **k):
                        _seen.append(int(q.shape[0]))
                        return _real(q, *a, **k)
                    with mock.patch.dict(os.environ, {"TND_V4_RAGGED": flag}), \
                            mock.patch.object(V4LayerStack, "prefill_ragged", autospec=True,
                                              side_effect=V4LayerStack.prefill_ragged) as pr, \
                            mock.patch.object(V4, "_pairs_into", autospec=True,
                                              side_effect=V4._pairs_into) as pi, \
                            mock.patch.object(V4Attention, "_ragged_select", autospec=True,
                                              side_effect=V4Attention._ragged_select) as rs, \
                            mock.patch.object(V4Indexer, "select_shared_keys", autospec=True,
                                              side_effect=V4Indexer.select_shared_keys) as sk, \
                            mock.patch.object(dsa_index, "select_blocks_decode_gathered", spy_g):
                        arm = sc.fixed_arm(start, drafts)
                    with torch.inference_mode():
                        shift = [int(cls.r.model._spec_shift[sc.q[i].slot]) for i in (1, 2, 3)]
                    arms[road] = {"arm": arm, "outs": list(io.outs), "shift": shift,
                                  "ragged": [(k.args[2].clone(), list(k.args[6]))
                                             for k in pr.call_args_list],
                                  "pairs": pi.call_count, "selects": rs.call_count,
                                  "gathered": list(gathered),
                                  "shared": [int(k.args[1].shape[0]) for k in sk.call_args_list]}
                cls.results[(c, name)] = (plan, sc, arms)

    @classmethod
    def tearDownClass(cls):
        cls.patch.stop()

    def test_the_ragged_road_ran_and_the_per_kind_road_did_not(self):
        for key, (_, _, arms) in self.results.items():
            self.assertEqual(2, len(arms["ragged"]["ragged"]), key)
            self.assertEqual(0, arms["ragged"]["pairs"], key)
            self.assertEqual(0, len(arms["per_kind"]["ragged"]), key)
            self.assertEqual(2, arms["per_kind"]["pairs"], key)

    def test_moved_and_unmoved_rows_in_the_segment_table(self):
        """Step N+1 in the assembler's order R1, R2, R3, R4: a flagged row's segment
        starts at c + 2 (the upper bound); its device positions start at c + 2 when its
        frame kept the draft and at c + 1 when it did not. R3 (not flagged) is exact."""
        for (c, name), (plan, sc, arms) in self.results.items():
            pos, segs = arms["ragged"]["ragged"][-1]
            for k, i in enumerate((1, 2)):
                lo, hi, p = segs[k]
                self.assertEqual(c + 2, p, (c, name, i))
                first = c + 2 if plan[i] == "a" else c + 1
                self.assertEqual([first, first + 1], pos[lo:hi].tolist(), (c, name, i))
            lo, hi, p = segs[2]
            self.assertEqual(len(sc.q[3].prompt), p, (c, name))
            self.assertEqual([p, p + 1], pos[lo:hi].tolist(), (c, name))

    def test_the_ragged_step_gives_the_per_kind_results(self):
        for key, (_, _, arms) in self.results.items():
            a, b = arms["per_kind"], arms["ragged"]
            ha, hb = a["arm"], b["arm"]
            self.assertTrue(_close(ha.logits_n, hb.logits_n), f"{key}: logits of step N")
            self.assertTrue(_close(ha.logits_n1, hb.logits_n1), f"{key}: logits of step N+1")
            self.assertEqual(ha.carry_after_n, hb.carry_after_n, f"{key}: carry after N")
            self.assertEqual(a["shift"], b["shift"], f"{key}: carry after N+1")
            for k, x in ha.state.items():
                self.assertTrue(_close(x, hb.state[k]), f"{key}: {k}")
            self.assertEqual(2, len(b["outs"]))
            for out_a, out_b in zip(a["outs"], b["outs"]):
                for f in ("accepted_counts", "spec_emitted", "tokens"):
                    self.assertEqual(np.asarray(out_a[f]).tolist(),
                                     np.asarray(out_b[f]).tolist(), f"{key}: {f}")

    def test_verify_rows_select_with_the_decode_rows_in_one_call(self):
        """Past index_topk (c = 124 and 128: 32 entries at ratio 4, index_topk 2) the
        verify rows are decode rows of the ragged step: each selecting CSA layer makes
        ONE gathered call over every verify row's two rows (step N: R1, R2 = 4 rows;
        step N+1: R1, R2, R3 = 6 rows), and `select_shared_keys` runs only for the
        prompt segments, never for a two-row verify segment."""
        for (c, name), (_, sc, arms) in self.results.items():
            if c < 8:
                continue
            a = arms["ragged"]
            self.assertGreater(a["selects"], 0, (c, name))
            self.assertEqual(a["selects"], len(a["gathered"]), (c, name))
            self.assertEqual({4, 6}, set(a["gathered"]), (c, name))
            prompts = {len(sc.q[3].prompt), len(sc.q[4].prompt)}
            self.assertTrue(a["shared"] and set(a["shared"]) <= prompts, (c, name, a["shared"]))

    def test_each_plan_moved_one_flagged_row_and_not_the_other(self):
        for (c, name), (_, _, arms) in self.results.items():
            # the carry after step N: 1 for the row whose draft was kept, 0 for the other
            self.assertEqual([0, 1], sorted(arms["ragged"]["arm"].carry_after_n), (c, name))


class _ConvoyIO(_RecIO):
    """`_RecIO` on one rank of a simulated EP convoy: every launched batch gets one
    prompt-shaped convoy pad row (slot -1, no request) to ``T_group = num_tokens + extra``
    and the convoy's agreement (``ep_lockstep``), as the assembler hands it over. ``T``
    keeps each launch's T_group."""

    def __init__(self, r, sp, extra: int = 3):
        super().__init__(r, sp)
        self.extra, self.T = int(extra), []

    def launch(self, batch, slot):
        b, n, T = dict(batch), self.extra, int(batch["num_tokens"]) + self.extra
        self.T.append(T)
        b["token_ids"] = np.append(b["token_ids"], np.zeros(n, np.int32)).astype(np.int32)
        b["positions"] = np.append(b["positions"], np.arange(n)).astype(np.int32)
        b["slot_mapping"] = np.append(b["slot_mapping"], np.full(n, -1)).astype(np.int32)
        b["sample_indices"] = np.append(b["sample_indices"], T - 1).astype(np.int32)
        b["query_start_loc"] = np.append(b["query_start_loc"], T).astype(np.int32)
        for k, v in (("req_ids", 0), ("req_indices", -1), ("spec_slots", -1), ("spec_k", 0),
                     ("ignore_eos", 1), ("seq_lens", n), ("row_token_in_flight", 0),
                     ("row_shift_from_carry", 0)):
            if k in b:
                b[k] = np.append(b[k], v).astype(b[k].dtype)
        b["block_table"] = np.concatenate(
            [b["block_table"], np.zeros((1, b["block_table"].shape[1]), np.int32)])
        b.update(num_reqs=b["num_reqs"] + 1, num_prefills=b["num_prefills"] + 1,
                 num_tokens=T, ep_lockstep=(T, 3, 1, 1))
        super().launch(b, slot)


def _trimmed_step_logits(real):
    """`a4_fixup_util.step_logits` for a convoy step: the real rows come first, the convoy
    pad row's logits (zeros) after them are cut off before the join."""
    def step_logits(calls, batch):
        nt = int(batch["num_tokens"])
        return real([{**c, "logits": c["logits"][:nt]} for c in calls], batch)
    return step_logits


class ConvoyCarryTest(unittest.TestCase):
    """E3b of the ASYNC MTP convoy step with a carried
    shift equals the one-GPU async road (`RaggedStepCarryTest`'s scenario at c = 124).

    One rank of a simulated convoy: every MoE layer's exchange (the main layers' and the
    MTP block's) forced and recorded at EP=1, pad mode patched on, and each step padded
    by one convoy pad row (`_ConvoyIO`). The reference is the same model with the same
    forced exchange and no convoy. Two roads with a flagged verify row at step N+1:

    * a prompt beside pairs (`Scenario.fixed_arm`: R1, R2 flagged, R3 verify, R4 prompt):
      the ragged forward (`_ragged_carry_in`, `_carry_out` of `_ragged_spec_rows`);
    * pairs only (`Scenario.chain_fixed_arm`: R1, R2 verify behind a verify frame, both
      steps): the verify forward (`_pairs_into(ep_tokens=T_group)` -> `_decode_pairs`, its
      `_carry_in` / `_carry_out`).

    Compared: the logits of steps N and N+1 and the compared state to 1e-4 (integer
    tensors exactly), the carry after N and after N+1, and each collect's accept counts,
    emitted tokens and sampled tokens for the real rows, exactly. Checked to have run: the
    MTP convoy step on every convoy launch, its exchange list (each main layer at
    T_group, the MTP FFN at ``min(T_group, max_num_seqs)``), and a flagged row in step
    N+1. CPU only: the dispatcher transport."""

    C = 124

    @classmethod
    def setUpClass(cls):
        from test_v4_decode_indexer import VOCAB
        from tnd import _ep_ops
        cls.calls, cls.steps, cls.forwards = [], [], []
        r = cls.r = build_cpu_runner()
        sp = SamplingParams(temperature=0)
        ffns = [*((f"layer{i}", b.ffn) for i, b in enumerate(r.model.stack.blocks)),
                ("mtp", r.model.stack.mtp.ffn)]
        for name, ffn in ffns:
            ffn.attach_ep_dispatcher(types.SimpleNamespace(name=name))
            ffn._ep_force_exchange = True
        opened = []

        def dispatch(d, hidden, ids, w):
            T, k = ids.shape
            cls.calls.append((d.name, T))
            opened.append((T, k, w.reshape(-1)))
            return (hidden.repeat_interleave(k, 0), w.reshape(-1).clone(),
                    ids.reshape(-1).to(torch.int32))

        def combine(d, packet):
            T, k, w = opened.pop()
            return (packet.float() * w.unsqueeze(-1)).reshape(T, k, -1).sum(1).to(torch.bfloat16)
        real_step, real_pairs = V4._lockstep_mtp_step, V4._pairs_into

        def mtp_step(self, *a, **kw):
            cls.steps.append(len(cls.calls))
            return real_step(self, *a, **kw)

        def pairs_into(self, *a, **kw):
            # the group's width, for the EP replay rule (E4); on the CPU no graph replays
            cls.forwards.append(("verify", bool(kw.get("ep_tokens"))))
            return real_pairs(self, *a, **kw)
        patches = [mock.patch.object(torch.cuda, "Event", _Event),
                   mock.patch.object(_ep_ops, "ep_dispatch", dispatch),
                   mock.patch.object(_ep_ops, "ep_combine", combine),
                   mock.patch.object(V4, "mtp_skips_load_decode_graphs", lambda self: True),
                   mock.patch.object(V4, "_lockstep_mtp_step", mtp_step),
                   mock.patch.object(V4, "_pairs_into", pairs_into)]
        for p in patches:
            p.start()
        try:
            ref = _RecIO(r, sp)
            sc = U.Scenario(r, ref, l1=cls.C, l2=cls.C, vocab=(0, VOCAB), cols=4, sp=sp)
            sc.step_a()
            start = U.snapshot(r)
            plan = PLANS[0][1]
            drafts = sc.drafts_for(sc.probe_emitted0(start), plan)
            chain = sc.chain_drafts(start, CHAIN_PLANS[0][1])
            host = sc.chain_host_arm(start, chain)
            gains_a = {1: host.gains[0], 2: host.gains[1]}
            cls.arms = {}
            for convoy in (False, True):
                for road in ("ragged", "pairs"):
                    io = _ConvoyIO(r, sp) if convoy else _RecIO(r, sp)
                    sc.io = io
                    n0, s0 = len(cls.calls), len(cls.steps)
                    trim = (mock.patch.object(U, "step_logits",
                                              _trimmed_step_logits(U.step_logits))
                            if convoy else contextlib.nullcontext())
                    with trim:
                        arm = (sc.fixed_arm(start, drafts) if road == "ragged"
                               else sc.chain_fixed_arm(start, chain, gains_a))
                    with torch.inference_mode():
                        shift = [int(r.model._spec_shift[sc.q[i].slot]) for i in (1, 2, 3)]
                    cls.arms[(convoy, road)] = {
                        "arm": arm, "outs": list(io.outs), "shift": shift,
                        "T": list(getattr(io, "T", [])), "calls": cls.calls[n0:],
                        "steps": [k - n0 for k in cls.steps[s0:]]}
        finally:
            for p in reversed(patches):
                p.stop()
            for _, ffn in ffns:
                ffn.attach_ep_dispatcher(None)
                ffn._ep_force_exchange = False

    def test_the_convoy_step_ran_with_the_planned_exchanges(self):
        n = len(self.r.model.stack.blocks)
        for road in ("ragged", "pairs"):
            a = self.arms[(True, road)]
            self.assertEqual(len(a["T"]), len(a["steps"]), road)
            want = []
            for T in a["T"]:
                want += [(f"layer{i}", T) for i in range(n)] + [("mtp", min(T, 8))]
            self.assertEqual(want, a["calls"], road)
            self.assertEqual([], [k for k in a["steps"] if k % (n + 1)], road)
        self.assertIn(("verify", True), self.forwards)

    def test_the_async_convoy_step_gives_the_one_gpu_results(self):
        for road in ("ragged", "pairs"):
            a, b = self.arms[(False, road)], self.arms[(True, road)]
            ha, hb = a["arm"], b["arm"]
            self.assertTrue(_close(ha.logits_n, hb.logits_n), f"{road}: logits of step N")
            self.assertTrue(_close(ha.logits_n1, hb.logits_n1), f"{road}: logits of step N+1")
            self.assertEqual(ha.carry_after_n, hb.carry_after_n, f"{road}: carry after N")
            self.assertEqual(a["shift"], b["shift"], f"{road}: carry after N+1")
            for k, x in ha.state.items():
                self.assertTrue(_close(x, hb.state[k]), f"{road}: {k}")
            self.assertEqual(len(a["outs"]), len(b["outs"]), road)
            for out_a, out_b in zip(a["outs"], b["outs"]):
                n = len(np.asarray(out_a["tokens"]))
                for f in ("accepted_counts", "spec_emitted", "tokens"):
                    if f not in out_a:
                        continue
                    self.assertEqual([np.asarray(x).tolist() for x in list(out_a[f])[:n]],
                                     [np.asarray(x).tolist() for x in list(out_b[f])[:n]],
                                     f"{road}: {f}")
            # a flagged row moved: one of R1, R2 kept its draft at step N
            self.assertEqual([0, 1], sorted(ha.carry_after_n), road)


class TinyModelPlanesTest(A4Checks, unittest.TestCase):
    """The same with the window in planes (``TND_V4_WINDOW_PLANES=1``; the window must
    equal the block size, so this tiny V4 has a 128-token window). Each step binds a
    plane table through the runner (`_bind_window_planes`), and the shifted rows write
    the plane store through `b2p` (A4 review F7)."""

    planes = True

    @classmethod
    def setUpClass(cls):
        cls.patch = mock.patch.object(torch.cuda, "Event", _Event)
        cls.patch.start()
        env = {"TND_V4_WINDOW_PLANES": "1", "TND_WINDOW_PLANES": "24",
               "TND_V4_WINDOW_STAGE_PLANES": "3", **PER_KIND}
        cls.env = mock.patch.dict(os.environ, env)
        cls.env.start()
        from test_v4_decode_indexer import VOCAB
        cls.r = build_cpu_runner(window=BS)
        if not cls.r.model.uses_window_planes:
            raise RuntimeError("the model did not take window planes from the environment")
        cls.sp = SamplingParams(temperature=0)
        cls.io, cls.vocab, cls.cols = CpuIO(cls.r, cls.sp), (0, VOCAB), 4
        cls.run_cases()

    @classmethod
    def tearDownClass(cls):
        cls.env.stop()
        cls.patch.stop()


class EngineCoreBatchTest(unittest.TestCase):
    """The real assembler, in the async order, against `make_batch`'s async rows."""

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

    def test_rows_behind_both_frame_kinds(self):
        TRASH, MBPS = 900, 4
        e = self.pc.EngineCore(64, BS, 4, 512, MBPS)
        e.set_overlap_mode(True)
        e.set_spec_overlap_ok(True)
        e.set_trash_block(TRASH)
        prompt = list(range(1, 126))
        e.add_request(1, prompt, 50, num_spec_tokens=1)
        b = e.step_begin()                                       # the prompt
        self.assertEqual(int(b["row_token_in_flight"][0]), 0)
        b = e.step_begin()                                       # behind the plain frame
        blocks = [int(x) for x in np.asarray(b["block_table"])[0][:1]]
        q = U.Req(0, 0, prompt, blocks + [-1])
        self._same(b, U.plain_frame_row(q, 0, async_spec=True), TRASH, MBPS)
        e.step_end(np.array([1], np.uint64), np.array([7], np.int32), np.array([False]),
                   accepted_counts=np.array([1], np.int32),
                   new_token_offsets=np.array([0, 1], np.int32))
        b = e.step_begin()                                       # behind the verify frame
        blocks = [int(x) for x in np.asarray(b["block_table"])[0][:2]]
        q = U.Req(0, 0, prompt, blocks)
        self._same(b, U.verify_frame_row(q, 125, 0, 0, async_spec=True), TRASH, MBPS)

    def _same(self, b, row, trash, mbps):
        want, _ = U.make_batch([row], cols=mbps, stale=-12345, trash=trash, async_spec=True)
        n_list = len(row.blocks)
        for k in ("positions", "slot_mapping", "token_ids", "seq_lens", "row_token_in_flight",
                  "row_shift_from_carry", "spec_k"):
            got = np.asarray(b[k])[:len(want[k])]
            self.assertEqual(got.tolist(), want[k].tolist(), k)
        self.assertEqual(int(b["max_seq_len"]), int(want["max_seq_len"]))
        self.assertEqual(np.asarray(b["block_table"])[0][:n_list + 1].tolist(),
                         want["block_table"][0][:n_list + 1].tolist())


if __name__ == "__main__":
    unittest.main(verbosity=2)
