"""DeepSeek-V4's forward returns only the rows the sampler reads (CPU).

, change 2. `V4ForCausalLM._forward_paged` used to allocate a
``[T, vocab]`` logits buffer for a step of ``T`` rows and write one row per sequence into it:
3.97 GiB at a 16,512-row step on V4-Flash, all of it in the prompt-step transient the KV pool
gives up. With ``sampled_rows_only`` (set by the model runner) it returns ``[n_seqs, vocab]``,
row i = sequence i's last row, and `tnd.model_runner.select_sampled_logits` reads it as it is.

Pinned here, on the CPU toy V4 of `test_v4_chunk_prefill_road` (the mixes of
`test_v4_ragged_forward`): on the ragged route and on the per-kind route (fresh prompts,
context chunks, decode rows), the compact rows equal the full output at the sampled rows.
"""
from __future__ import annotations

import copy
import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

import test_v4_chunk_prefill_road as road  # noqa: E402
import test_v4_ragged_forward as rf  # noqa: E402
from tnd.model_runner import select_sampled_logits  # noqa: E402


class SelectSampledLogitsTest(unittest.TestCase):
    def test_full_rows_are_read_at_the_sample_indices(self):
        logits = torch.arange(12.0).view(6, 2)                 # 6 tokens, 2 requests
        idx = torch.tensor([3, 5])
        torch.testing.assert_close(select_sampled_logits(logits, idx, 6, 2), logits[idx])
        # a padded graph output (more rows than tokens) is read the same way
        torch.testing.assert_close(select_sampled_logits(logits, idx, 5, 2), logits[idx])

    def test_compact_rows_are_read_as_they_are_and_refused_unasked(self):
        """Boundary: one row per request is taken whole only when the model was asked
        for it; otherwise fewer rows than tokens is a model bug and raises."""
        logits = torch.arange(4.0).view(2, 2)
        idx = torch.tensor([3, 5])
        torch.testing.assert_close(select_sampled_logits(logits, idx, 6, 2, True), logits)
        with self.assertRaises(RuntimeError):
            select_sampled_logits(logits, idx, 6, 2, False)
        with self.assertRaises(RuntimeError):
            select_sampled_logits(logits[:1], idx, 6, 2, True)

    def test_one_token_per_request_reads_the_rows_as_a_view(self):
        """A decode step (one token per request) samples rows 0..n-1: no gather copy, the
        same values, also from a graph output padded past the batch."""
        logits = torch.arange(10.0).view(5, 2)                 # 3 decode rows, a 5-row bucket
        idx = torch.tensor([0, 1, 2])
        got = select_sampled_logits(logits, idx, 3, 3)
        torch.testing.assert_close(got, logits[idx])
        self.assertEqual(got.data_ptr(), logits.data_ptr())    # a view, not a copy


class CompactEqualsFullTest(unittest.TestCase):
    """The same step on two copies of one model, compact and full, on both routes."""

    @classmethod
    def setUpClass(cls):
        cls.base = {}
        for name in ("chunk_and_decodes", "tail_fresh_head_and_decodes", "two_fresh_prompts_and_a_chunk",
                     "two_context_rows"):
            history, _ = rf.MIXES[name]
            m = road._model()
            for rows in history:
                rf._step(m, rows, rf.OFF)
            cls.base[name] = m

    def _same(self, name, env):
        full, compact = copy.deepcopy(self.base[name]), copy.deepcopy(self.base[name])
        compact.sampled_rows_only = True
        rows = rf.MIXES[name][1]
        out_f, last = rf._step(full, rows, env)
        out_c, _ = rf._step(compact, rows, env)
        self.assertEqual(tuple(out_c.shape), (len(rows), out_f.shape[1]), name)
        torch.testing.assert_close(out_c, out_f[last], rtol=rf.TOL, atol=rf.TOL,
                                   msg=lambda m: f"{name}: {m}")

    def test_ragged_route(self):
        for name in self.base:
            self._same(name, rf.ON)

    def test_per_kind_route(self):
        """Fresh prompts (the eager first chunk now runs its head on the last row only),
        context chunks and decode rows each write their sequence's row."""
        for name in self.base:
            self._same(name, rf.OFF)


if __name__ == "__main__":
    unittest.main()
