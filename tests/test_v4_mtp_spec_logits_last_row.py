"""A mixed MTP step leaves each request's draft and accept state as each half alone.

TERMS. A VERIFY row (MTP, K = 1) is a running request's last emitted token plus
one draft: two token rows. A MIXED step holds verify rows and other requests.
`V4ForCausalLM._forward_paged` runs the other requests, then the verify rows
through `_pairs_into` -> `_decode_pairs`, into one ``[T, vocab]`` tensor.

WHAT IS READ. The model runner samples each request's last row
(`logits[sample_indices]`, model_runner.py; ``sample_indices[row] = end - 1`` in
csrc/core/batch_assembler.cpp). For V4 the accept decision comes from the model
(`take_spec_accept`), so the runner reads no other row of the step's logits.

HISTORY. Until 2026-11-30 the other requests ran as a sub-batch with its own
logits, copied into the step's result. Until 43777361 that copy took every row
(9.15 ms per mixed step at 16,384 rows on a B300); then only each request's last
row. The two tests that pinned the copy went with it.

THE SETUP. The model of `test_v4_spec_sub_batch_host_rows` (A prefilled in slot
1, D prefilled in slot 0). One step, in the assembler's order: A's verify row,
D's one-token row, B's 3-token later chunk (first position 128), C's 24-token
prompt (first position 0).

THE ORACLE. Each half of the step run alone: the logits each request samples,
the draft store and the reject flags must equal those runs exactly.

WHAT THIS DOES NOT COVER. CPU, fp32: the prefill and chunk graphs, the verify
graph and the GPU kernels do not run, and neither does the EP convoy.
"""
from __future__ import annotations

import copy
import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))
sys.path.insert(0, _HERE)

import torch  # noqa: E402

torch.set_grad_enabled(False)

import test_v4_mtp_mixed_step_slots as mixed  # noqa: E402
import test_v4_spec_sub_batch_host_rows as sub  # noqa: E402


def step_rows():
    """A's verify row, D's one-token row, B's later chunk, C's prompt."""
    return [mixed.row_a(), sub.row_d(), mixed.row_b(), sub.row_c()]


def spans(rows):
    """Each row's flat rows ``(lo, hi)``, in batch order."""
    out, lo = [], 0
    for toks, *_ in rows:
        out.append((lo, lo + len(toks)))
        lo += len(toks)
    return out


def spec_state(m):
    """The draft store, the reject flags, and what the verify step hands over."""
    drafts = m.take_spec_drafts()
    accepted, emitted = m.take_spec_accept()
    return (m._spec_draft.clone(), m._spec_reject.clone(),
            None if drafts is None else drafts.tolist(),
            accepted.tolist(), emitted.tolist())


class MixedStepStateTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.base = sub.fixture()["base"]

    def test_spec_state_matches_each_half_run_alone(self):
        rows = step_rows()
        m = copy.deepcopy(self.base)
        out = sub.step(m, rows)
        draft, reject, drafts, accepted, emitted = spec_state(m)

        verify_alone = copy.deepcopy(self.base)
        out_v = sub.step(verify_alone, rows[:1])
        v_draft, v_reject, v_drafts, v_acc, v_emit = spec_state(verify_alone)
        others_alone = copy.deepcopy(self.base)
        out_o = sub.step(others_alone, rows[1:])

        self.assertEqual(v_drafts, drafts)
        self.assertEqual(v_acc, accepted)
        self.assertEqual(v_emit, emitted)
        torch.testing.assert_close(out[:2], out_v)
        slot_a = rows[0][3]
        self.assertEqual(int(v_draft[slot_a]), int(draft[slot_a]))
        self.assertEqual(int(v_reject[slot_a]), int(reject[slot_a]))
        shift = len(rows[0][0])          # out_o starts where A's two rows end in out
        for (lo, hi), r in zip(spans(rows)[1:], rows[1:]):
            slot = r[3]
            self.assertEqual(int(others_alone._spec_draft[slot]), int(draft[slot]),
                             f"slot {slot}: the draft differs from the row run alone")
            self.assertEqual(int(others_alone._spec_reject[slot]), int(reject[slot]),
                             f"slot {slot}: the reject flag differs from the row run alone")
            torch.testing.assert_close(out[hi - 1], out_o[hi - 1 - shift], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
