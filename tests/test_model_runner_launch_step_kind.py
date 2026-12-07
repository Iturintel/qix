"""Which kind of step a rank's batch is, and why a convoy chunk ran eagerly (CPU).

Run 42647125980 (agent-auto-b200, 4xB200, one EP group of 4): `bridge_launch`
was 51.0 ms on steps where this rank's ``num_prefills`` is 0 and nothing said
whether the others were this rank's own prompts or pad rows for a peer's; 425
chunks ran eagerly under the convoy for 1 replay and no counter said why.
"""
from __future__ import annotations

import os
import types
import unittest
from unittest import mock

import numpy as np
import torch

from tnd.graph_fit import GRAPH_HITS
from tnd.model_runner import (PINNED_FROM_BYTES, GenerationModelRunner, owns_prompt_row,
                              pinned_for, pinned_inputs_on)
from tnd.models.deepseek_v4_runner import V4ForCausalLM, lockstep_chunk_refusal
from tnd.step_profile import DeviceSpans, StepProfile


def _batch(lens, req_indices, ep=None):
    qsl = np.concatenate([[0], np.cumsum(lens)]).astype(np.int32)
    b = {"num_reqs": len(lens), "query_start_loc": qsl,
         "req_indices": np.asarray(req_indices, dtype=np.int32)}
    if ep is not None:
        b["ep_lockstep"] = ep
    return b


class OwnsPromptRow(unittest.TestCase):
    def test_only_one_token_rows_is_not_a_prompt(self):
        self.assertFalse(owns_prompt_row(_batch([1, 1, 1], [4, 5, 6])))

    def test_a_real_multi_token_row_is_a_prompt(self):
        self.assertTrue(owns_prompt_row(_batch([1, 1, 3459], [4, 5, 6])))

    def test_a_convoy_pad_row_is_not_this_ranks_prompt(self):
        # 30 decode rows padded to T_group with one prefill-shaped pad row
        b = _batch([1] * 30 + [3429], list(range(30)) + [-1], ep=(3459, 1, 1, 1))
        self.assertFalse(owns_prompt_row(b))

    def test_a_real_prompt_beside_a_pad_row_is_a_prompt(self):
        b = _batch([1, 2048, 1410], [7, 8, -1], ep=(3459, 1, 1, 1))
        self.assertTrue(owns_prompt_row(b))

    def test_an_empty_batch_is_not_a_prompt(self):
        self.assertFalse(owns_prompt_row({"num_reqs": 0}))


class TheInputCopy(unittest.TestCase):
    """`_h2d_long`: the same int64 values on either road; the pinned road is
    opt-in and CUDA-only."""

    def test_the_flag_is_off_by_default_and_read_per_call(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TND_RUNNER_PINNED_INPUTS", None)
            self.assertFalse(pinned_inputs_on())
            os.environ["TND_RUNNER_PINNED_INPUTS"] = "1"
            self.assertTrue(pinned_inputs_on())

    def test_values_and_dtype_on_cpu(self):
        runner = types.SimpleNamespace(device=torch.device("cpu"))
        bt = np.arange(12, dtype=np.int32).reshape(3, 4)
        for flag in ("0", "1"):
            with mock.patch.dict(os.environ, {"TND_RUNNER_PINNED_INPUTS": flag}):
                got = GenerationModelRunner._h2d_long(runner, bt)
            self.assertEqual(got.dtype, torch.long)
            self.assertEqual(got.tolist(), bt.tolist())

    def test_a_string_device_takes_the_flag(self):
        # `tnd.serve` passes device="cuda" as a string; the runner stores it as
        # given. `"cpu".type` raised AttributeError with the flag on.
        runner = types.SimpleNamespace(device="cpu")
        bt = np.arange(6, dtype=np.int32).reshape(2, 3)
        with mock.patch.dict(os.environ, {"TND_RUNNER_PINNED_INPUTS": "1"}):
            got = GenerationModelRunner._h2d_long(runner, bt)
        self.assertEqual(got.dtype, torch.long)
        self.assertEqual(got.tolist(), bt.tolist())


class LargeInputsArePinned(unittest.TestCase):
    """`pinned_for`: at 128 decode rows the V4-Flash
    block table, [128, 7,158] int32 = 3,664,896 bytes, went pageable and held the host
    21.5 ms in `cudaMemcpyAsync` until the step in flight ended; the GPU then idled
    2.3 ms a step. From 64 KiB up an input is copied from pinned memory."""

    def test_the_128_row_block_table_is_pinned_by_default(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TND_RUNNER_PINNED_INPUTS", None)
            self.assertTrue(pinned_for(128 * 7158 * 4))
            self.assertFalse(pinned_for(16 * 8))          # a 16-row seq_lens stays pageable

    def test_the_64_kib_boundary_and_the_two_overrides(self):
        """Boundary: 64 KiB pins, one byte less does not; =1 pins everything, =0 nothing."""
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TND_RUNNER_PINNED_INPUTS", None)
            self.assertTrue(pinned_for(PINNED_FROM_BYTES))
            self.assertFalse(pinned_for(PINNED_FROM_BYTES - 1))
        with mock.patch.dict(os.environ, {"TND_RUNNER_PINNED_INPUTS": "1"}):
            self.assertTrue(pinned_for(8))
        with mock.patch.dict(os.environ, {"TND_RUNNER_PINNED_INPUTS": "0"}):
            self.assertFalse(pinned_for(128 * 7158 * 4))


class _Bank:
    """A chunk bank with one captured size per entry of ``by_rows``."""

    def __init__(self, by_rows, key=None, has=True, covered=True):
        self._by_rows = dict.fromkeys(by_rows)
        self._key, self._has, self._covered = key, has, covered

    def bucket_for(self, p, s):
        return self._key

    def has(self, key, pad=None):
        return self._has

    def covered(self, model, bt_row, p):
        return self._covered

    def run(self, model, key, ids, slots, bt_row, p, pad=None):
        return torch.zeros(8)


class WhyAConvoyChunkRanEagerly(unittest.TestCase):
    def setUp(self):
        GRAPH_HITS.reset()

    def tearDown(self):
        GRAPH_HITS.reset()

    def _run(self, bank, rows=3459, p=4096):
        logits = torch.zeros(1, 8)
        model = types.SimpleNamespace(
            _chunk_graphs=bank, _win=None, _comps=None,
            stack=types.SimpleNamespace(prefill_paged=lambda *a, **k: logits))
        qsl = [0, rows]
        out = torch.zeros(rows, 8)
        V4ForCausalLM._lockstep_context_row(
            model, 0, p, torch.zeros(rows, dtype=torch.long),
            torch.zeros(rows, dtype=torch.long), torch.zeros(1, 4, dtype=torch.long),
            qsl, out, 4096)
        return GRAPH_HITS.summary()["later_chunk"]

    def test_no_bank(self):
        got = self._run(None)
        self.assertEqual((got["graph"], got["eager"]), (0, 1))
        self.assertEqual(got["eager_why"], {"no_bank": 1})

    def test_a_tail_whose_length_is_no_captured_size(self):
        got = self._run(_Bank([2048, 4096, 8192]), rows=3459)
        self.assertEqual(got["eager_why"], {"size_not_captured": 1})

    def test_a_captured_size_whose_start_is_refused(self):
        got = self._run(_Bank([2048, 4096, 8192]), rows=2048)
        self.assertEqual(got["eager_why"], {"start_refused": 1})

    def test_the_pad_was_not_captured(self):
        got = self._run(_Bank([2048], key=(2048, 8192), has=False), rows=2048)
        self.assertEqual(got["eager_why"], {"pad_not_captured": 1})

    def test_the_prefix_has_no_indexer_keys(self):
        got = self._run(_Bank([2048], key=(2048, 8192), covered=False), rows=2048)
        self.assertEqual(got["eager_why"], {"not_covered": 1})

    def test_a_replay_is_a_graph_hit(self):
        got = self._run(_Bank([2048], key=(2048, 8192)), rows=2048)
        self.assertEqual((got["graph"], got["eager"]), (1, 0))

    def test_the_reasons_sum_to_the_chunk_count(self):
        for rows in (3459, 1200, 2048, 700):
            self._run(_Bank([2048, 4096]), rows=rows)
        got = GRAPH_HITS.summary()["later_chunk"]
        self.assertEqual(got["graph"] + got["eager"], 4)
        self.assertEqual(sum(got["eager_why"].values()), got["eager"])

    def test_a_single_size_bank_that_pads_takes_a_shorter_chunk(self):
        one = types.SimpleNamespace(rows=2048, padded=True)
        self.assertEqual(lockstep_chunk_refusal(one, 1500), "start_refused")
        self.assertEqual(lockstep_chunk_refusal(one, 3459), "size_not_captured")
        self.assertEqual(lockstep_chunk_refusal(
            types.SimpleNamespace(rows=2048, padded=False), 1500), "size_not_captured")



class _Event:
    """A timing event that the device has always passed; 40 ms apart."""
    t = 0.0

    def record(self):
        type(self).t += 40.0
        self.at = type(self).t

    def query(self):
        return True

    def elapsed_time(self, other):
        return other.at - self.at


def _stand_in(**fields):
    """A stand-in V4 model for `_lockstep_ragged`: the given fields, plus the real
    `_first_positions` (the row starts it reads since the MTP convoy step, #1193) with no
    host rows handed over, so it reads them from ``positions``."""
    model = types.SimpleNamespace(_host_rows=None, **fields)
    model._first_positions = types.MethodType(V4ForCausalLM._first_positions, model)
    return model


class AMergedStepIsRecordedByContextAndFill(unittest.TestCase):
    """`_lockstep_ragged` records the merged forward's host wall and device
    time under the step's context bin and fill (`merged_step_shape`)."""

    def _run(self, lens, firsts, t_group, n_pad=0):
        prof = StepProfile(enabled=True, every=10**9)
        prof.device = DeviceSpans(prof, event_fn=_Event)
        n_real = len(lens)
        qsl, positions = [0], []
        for n, f in zip(lens, firsts):
            qsl.append(qsl[-1] + n)
            positions += list(range(f, f + n))
        real = qsl[-1]
        for _ in range(n_pad):
            qsl.append(qsl[-1] + 1)
            positions.append(0)
        T = qsl[-1]
        seen = {}
        model = _stand_in(
            _ep_plan=types.SimpleNamespace(pad_rows={n_real + i for i in range(n_pad)}),
            vocab_size=8,
            _forward_ragged=lambda *a, **k: seen.setdefault("rows", int(a[0].shape[0])))
        moes = [types.SimpleNamespace(_ep_pad_rows=None)]
        with mock.patch("tnd.models.deepseek_v4_runner.STEP_PROFILE", prof):
            V4ForCausalLM._lockstep_ragged(
                model, moes, torch.zeros(T, dtype=torch.long),
                torch.tensor(positions), torch.zeros(T, dtype=torch.long),
                torch.zeros(n_real + n_pad, 4, dtype=torch.long), qsl,
                n_real + n_pad, torch.device("cpu"), torch.float32)
            prof.device.drain()
        self.assertEqual(seen["rows"], real)
        self.assertIsNone(moes[0]._ep_pad_rows)
        return prof

    def test_a_deep_chunk_beside_decode_rows(self):
        prof = self._run([3000, 1, 1], [70000, 170000, 171000], t_group=3002)
        self.assertEqual(prof.summary("v4_merged")["n"], 1)
        self.assertEqual(prof.summary("v4_merged_ctx_64k_128k")["n"], 1)
        self.assertEqual(prof.summary("v4_merged_full")["n"], 1)
        self.assertIsNone(prof.summary("v4_merged_part"))
        self.assertEqual(
            prof.summary_all()["phases"]["v4_merged_segments"]["rows_total"], 1.0)
        self.assertAlmostEqual(prof.summary("v4_merged_gpu")["mean_ms"], 40.0)
        self.assertAlmostEqual(prof.summary("v4_merged_gpu_ctx_64k_128k")["mean_ms"], 40.0)

    def test_a_rank_with_few_rows_in_a_wide_group_step(self):
        prof = self._run([200, 1], [0, 500], t_group=0, n_pad=3000)
        self.assertEqual(prof.summary("v4_merged_ctx_0_16k")["n"], 1)
        self.assertEqual(prof.summary("v4_merged_part")["n"], 1)

    def test_off_it_records_nothing(self):
        prof = StepProfile(enabled=False)
        with mock.patch("tnd.models.deepseek_v4_runner.STEP_PROFILE", prof):
            V4ForCausalLM._lockstep_ragged(
                _stand_in(
                    _ep_plan=types.SimpleNamespace(pad_rows=set()), vocab_size=8,
                    _forward_ragged=lambda *a, **k: None),
                [], torch.zeros(5, dtype=torch.long), torch.arange(5),
                torch.zeros(5, dtype=torch.long), torch.zeros(2, 4, dtype=torch.long),
                [0, 4, 5], 2, torch.device("cpu"), torch.float32)
        self.assertEqual(prof.phases(), [])


if __name__ == "__main__":
    unittest.main()
