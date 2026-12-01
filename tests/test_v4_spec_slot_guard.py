"""MTP slots on the host: the out-of-range guard, no block-id fallback, and the
trash slot for dummy rows. CPU only.

WHY THIS EXISTS (M0 steps 7 and 9).
DeepSeek-V4 keeps MTP state per request slot: `_spec_draft`, `_spec_reject` and
every compressor's shadow, `max_num_seqs + 1` rows, the last one the trash row.
On the first GPU run two roads indexed past those rows:

- step 7: the batch's `req_indices` were the slots, and a waiting request holds
  an index too, so with 200 requests queued at `max_num_seqs = 32` the index ran
  past the arrays (a device-side assert in `_spec_seed`). The C++ scheduler now
  hands out `spec_slots` in `[0, max_num_seqs)`; `spec_slots_host` checks them
  on the host before any kernel reads them.
- step 9: the decode-graph capture called the model without slots, and
  `_spec_key` fell back to each row's first block id, also past the arrays.
  A model with a slot space now raises instead of falling back, and the graph
  runner passes the trash slot for its dummy rows.
"""
from __future__ import annotations

import os
import sys
import types
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))
sys.path.insert(0, _HERE)

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_grad_enabled(False)

from tnd.model_runner import spec_slots_host  # noqa: E402
from tnd.models.deepseek_v4_runner import V4ForCausalLM, _put_slots  # noqa: E402


class SpecSlotsHostTest(unittest.TestCase):
    """`spec_slots_host`: the batch's slots as the model's row indices."""

    def test_real_slots_pass_and_no_slot_takes_the_trash_row(self):
        batch = {"spec_slots": np.array([2, -1, 0, 3, 9], dtype=np.int32)}
        got = spec_slots_host(batch, 4, slot_space=4)
        self.assertEqual([2, 4, 0, 3], got.tolist(), "-1 -> trash row 4; past num_reqs ignored")
        self.assertEqual(np.int32, got.dtype)

    def test_the_batch_array_is_not_written(self):
        """The dict's arrays are views of the C++ assembler's pinned buffers."""
        src = np.array([-1, 1], dtype=np.int32)
        spec_slots_host({"spec_slots": src}, 2, slot_space=4)
        self.assertEqual([-1, 1], src.tolist())

    def test_a_slot_at_or_past_the_slot_space_raises(self):
        for bad in (4, 32, -2):
            with self.subTest(slot=bad), self.assertRaisesRegex(ValueError, "slot space"):
                spec_slots_host({"spec_slots": np.array([0, bad], dtype=np.int32)}, 2, 4)

    def test_the_old_key_does_not_count(self):
        """`req_indices` is not a slot any more: a batch with only it has no slot
        for its rows, so they take the trash row (the startup memory probe's
        synthetic prompts are such a batch)."""
        batch = {"req_indices": np.array([33, 7], dtype=np.int32)}
        self.assertEqual([4, 4], spec_slots_host(batch, 2, 4).tolist())

    def test_an_empty_step_has_none(self):
        self.assertIsNone(spec_slots_host({"spec_slots": np.zeros(0, np.int32)}, 0, 4))


class _M:
    """Just the speculative-state surface of the model."""

    spec_active = True
    _spec_slot_space = 0
    _spec_trash_slot = 0
    _spec_key = V4ForCausalLM._spec_key
    _need_spec_slots = V4ForCausalLM._need_spec_slots
    _trash_slots = V4ForCausalLM._trash_slots
    set_spec_slot_space = V4ForCausalLM.set_spec_slot_space


class NoBlockIdFallbackTest(unittest.TestCase):

    def test_a_slot_keyed_model_raises_without_slots(self):
        m = _M()
        m.set_spec_slot_space(4)
        with self.assertRaisesRegex(ValueError, "no spec_slots"):
            m._spec_key(torch.tensor([[40, 41]]), None)

    def test_the_trash_slot_is_known_when_the_space_is_declared(self):
        """A graph buffer allocated before the first forward reads it."""
        m = _M()
        m.set_spec_slot_space(32)
        self.assertEqual(32, m._spec_trash_slot)
        self.assertEqual([32, 32, 32], m._trash_slots(3, "cpu").tolist())

    def test_a_block_keyed_model_still_uses_the_first_block(self):
        """The CPU tests' models have no slot space; their key is unchanged."""
        m = _M()
        self.assertEqual([40], m._spec_key(torch.tensor([[40, 41]]), None).tolist())
        self.assertIsNone(m._trash_slots(3, "cpu"))

    def test_the_forward_refuses_a_step_without_slots(self):
        """A prompt step seeds its draft by key (`_spec_seed`), so it is refused
        too; the graph replays refuse in `_put_slots`."""
        from test_v4_mtp_spec import mtp_model, _Cache, _slot, BT
        m = mtp_model()
        m.set_spec_slot_space(4)
        with self.assertRaisesRegex(ValueError, "no spec_slots"):
            m(torch.tensor([1, 2, 3]), torch.arange(3), kv_cache=_Cache(),
              slot_mapping=torch.tensor([_slot(p) for p in range(3)]), block_table=BT,
              query_start_loc=torch.tensor([0, 3]), num_prefills=1)


class GraphSlotBufferTest(unittest.TestCase):
    """The static slot input of a graph replay (`_put_slots`, V4's own
    families) and of the model runner's decode graph (`CUDAGraphRunner`)."""

    @staticmethod
    def _model(slot_space):
        m = _M()
        m.set_spec_slot_space(slot_space)
        m._spec_trash_slot = 8
        return m

    def test_put_slots_real_rows_then_trash(self):
        buf = torch.full((5,), 3, dtype=torch.int32)
        _put_slots(self._model(8), buf, 2, torch.tensor([6, 1]))
        self.assertEqual([6, 1, 8, 8, 8], buf.tolist())

    def test_put_slots_without_slots_refuses_a_slot_keyed_model(self):
        """Before the fix the real rows kept the previous replay's slots."""
        buf = torch.tensor([6, 1, 8, 8, 8], dtype=torch.int32)
        with self.assertRaisesRegex(ValueError, "no spec_slots"):
            _put_slots(self._model(8), buf, 2, None)

    def test_put_slots_without_slots_is_all_trash_for_any_other_model(self):
        """A block-keyed model (no slot space) reads no slot from the buffer."""
        buf = torch.tensor([6, 1, 8, 8, 8], dtype=torch.int32)
        _put_slots(self._model(0), buf, 2, None)
        self.assertEqual([8] * 5, buf.tolist())

    @staticmethod
    def _runner(spec: bool):
        from tnd.cuda_graph import CUDAGraphRunner
        r = object.__new__(CUDAGraphRunner)      # no CUDA buffers: helpers only
        r.model = types.SimpleNamespace(spec_slots_available=spec, spec_active=spec,
                                        _spec_trash_slot=4)
        r.max_batch_size, r.device, r._spec_slots_buf = 6, "cpu", None
        return r

    def test_capture_rows_take_the_trash_slot(self):
        r = self._runner(True)
        kw = r._capture_spec_kwargs(4)
        self.assertEqual([4, 4, 4, 4], kw["spec_slots"].tolist())
        # a later capture after a replay left real slots in the buffer
        r._spec_slots_buf[:2] = torch.tensor([0, 3], dtype=torch.int32)
        self.assertEqual([4, 4], r._capture_spec_kwargs(2)["spec_slots"].tolist())

    def test_replay_real_rows_then_trash(self):
        r = self._runner(True)
        r._populate_spec_slots(np.array([3, 0, 2], dtype=np.int32), 2, 4)
        self.assertEqual([3, 0, 4, 4], r._spec_slots_buf[:4].tolist())
        r._populate_spec_slots(None, 2, 4)          # dummy-row price replays
        self.assertEqual([4, 4, 4, 4], r._spec_slots_buf[:4].tolist())

    def test_a_model_without_slot_state_gets_nothing(self):
        r = self._runner(False)
        self.assertEqual({}, r._capture_spec_kwargs(4))
        r._populate_spec_slots(np.array([1], dtype=np.int32), 1, 1)
        self.assertIsNone(r._spec_slots_buf)


class RunnerSlotKwargTest(unittest.TestCase):
    """`GenerationModelRunner._spec_slot_kwarg` reads `spec_slots`, not `req_indices`."""

    @staticmethod
    def _runner(spec: bool):
        from tnd.model_runner import GenerationModelRunner
        r = object.__new__(GenerationModelRunner)
        r.model = types.SimpleNamespace(spec_slots_available=spec, spec_active=spec,
                                        _spec_slot_space=4)
        r.device = "cpu"
        return r

    def test_slots_come_from_the_scheduler(self):
        batch = {"req_indices": np.array([37, 12], dtype=np.int32),
                 "spec_slots": np.array([1, -1], dtype=np.int32)}
        kw = self._runner(True)._spec_slot_kwarg(batch, 2)
        self.assertEqual([1, 4], kw["spec_slots"].tolist())

    def test_the_guard_runs_before_any_tensor_is_built(self):
        batch = {"spec_slots": np.array([5], dtype=np.int32)}
        with self.assertRaisesRegex(ValueError, "slot space"):
            self._runner(True)._spec_slot_kwarg(batch, 1)

    def test_no_kwarg_without_mtp(self):
        batch = {"spec_slots": np.array([99], dtype=np.int32)}
        self.assertEqual({}, self._runner(False)._spec_slot_kwarg(batch, 1))


if __name__ == "__main__":
    unittest.main()
