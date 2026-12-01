"""A mixed MTP step copies one logits row per non-verify request, not every row.

TERMS. A VERIFY row (MTP, K = 1) is a running request's last emitted token plus
one draft: two token rows. A MIXED step holds verify rows and other requests.
`V4ForCausalLM._forward_spec` runs the other requests as one sub-batch through
`_forward_paged`, which returns its own ``[n_rows, vocab]`` logits (``inner``),
then the verify rows through `_verify_paged`. The step returns one ``[T, vocab]``
tensor (``out``).

WHAT IS READ. The model runner samples each request's last row
(`logits[sample_indices]`, model_runner.py; ``sample_indices[row] = end - 1`` in
csrc/core/batch_assembler.cpp). For V4 the accept decision comes from the model
(`take_spec_accept`), so the runner reads no other row of the step's logits.

THE CHANGE THIS PINS (MTP spec logits, last row only,
step 1). Until 43777361 `_forward_spec` copied every row of ``inner`` into
``out``: two `index_put` launches, 9.15 ms per mixed step at 16,384 rows on a
B300. A later chunk writes only its last row of ``inner``, so the copy moved
16,383 unwritten rows. Now it copies the last row of each non-verify request.

THE SETUP. The model of `test_v4_spec_sub_batch_host_rows` (A prefilled in slot
1, D prefilled in slot 0). One step, in the assembler's order: A's verify row,
D's one-token row, B's 3-token later chunk (first position 128), C's 24-token
prompt (first position 0; on CPU it runs the eager route, which writes every
row of ``inner``).

THE ORACLES. (1) The old full copy, rebuilt from the same step: ``out`` with the
other requests' rows replaced by ``inner``. The other requests' last rows must
be bit-identical to it (the verify rows of ``out`` are not part of this oracle:
the rebuilt copy takes them from ``out`` itself). (2) Each half of the step run alone: the draft store and the
reject flags must equal those runs exactly.

WHAT THIS DOES NOT COVER. CPU, fp32: the prefill and chunk graphs, the verify
graph and the GPU kernels do not run, and neither does the EP convoy, the only
source of the rows `_forward_paged` zeroes (``skip``). The time saved is not
measured here.
"""
from __future__ import annotations

import copy
import os
import sys
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))
sys.path.insert(0, _HERE)

import torch  # noqa: E402

torch.set_grad_enabled(False)

import test_v4_mtp_mixed_step_slots as mixed  # noqa: E402
import test_v4_spec_sub_batch_host_rows as sub  # noqa: E402

INNER_FILL = -1234.5    # what the spy writes into inner's non-last rows
OUT_FILL = 4321.25      # what every new float tensor holds before it is written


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


def other_rows(rows):
    """Every flat row of the requests that do not verify, and their last rows."""
    flat, last = [], []
    for (lo, hi), r in zip(spans(rows), rows):
        if not r[4]:
            flat += range(lo, hi)
            last.append(hi - 1)
    return flat, last


def spec_state(m):
    """The draft store, the reject flags, and what the verify step hands over."""
    drafts = m.take_spec_drafts()
    accepted, emitted = m.take_spec_accept()
    return (m._spec_draft.clone(), m._spec_reject.clone(),
            None if drafts is None else drafts.tolist(),
            accepted.tolist(), emitted.tolist())


def run_with_spy(m, rows, spy_body=None):
    """One step through `sub.step`; returns (out, the inner logits)."""
    seen = []
    real = type(m)._forward_paged

    def spy(self_, *a, **kw):
        inner = real(self_, *a, **kw)
        if spy_body is not None:
            inner = spy_body(inner, a)
        seen.append(inner.clone())
        return inner
    with mock.patch.object(type(m), "_forward_paged", spy):
        out = sub.step(m, rows)
    return out, seen


class LastRowCopyTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.base = sub.fixture()["base"]

    def test_read_rows_match_the_old_full_copy(self):
        rows = step_rows()
        out, seen = run_with_spy(copy.deepcopy(self.base), rows)
        self.assertEqual(1, len(seen), "one sub-batch forward per mixed step")
        flat, last = other_rows(rows)
        old = out.clone()
        old[torch.tensor(flat)] = seen[0]              # the statement before the change
        idx = torch.tensor(last)
        torch.testing.assert_close(out[idx], old[idx], rtol=0, atol=0)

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

    def test_only_the_last_rows_are_copied(self):
        """``inner``'s non-last rows hold INNER_FILL, every new float tensor
        starts as OUT_FILL. After the step the non-last rows of the other
        requests still hold OUT_FILL: they were not copied."""
        rows = step_rows()
        _, last = other_rows(rows)
        sub_last = [hi - 1 for hi in _sub_ends(rows)]

        def mark(inner, _args):
            keep = inner[torch.tensor(sub_last)].clone()
            inner.fill_(INNER_FILL)
            inner[torch.tensor(sub_last)] = keep
            return inner

        real_empty = torch.empty

        def empty(*a, **kw):
            t = real_empty(*a, **kw)
            if t.is_floating_point():
                t.fill_(OUT_FILL)
            return t
        with mock.patch.object(torch, "empty", empty):
            out, seen = run_with_spy(copy.deepcopy(self.base), rows, mark)
        inner = seen[0]
        torch.testing.assert_close(out[torch.tensor(last)], inner[torch.tensor(sub_last)],
                                   rtol=0, atol=0)
        for (lo, hi), r in zip(spans(rows), rows):
            if r[4] or hi - lo == 1:
                continue
            body = out[lo:hi - 1]
            self.assertTrue(bool((body == OUT_FILL).all()),
                            f"rows {lo}..{hi - 2} were written; only row {hi - 1} should be")
        self.assertFalse(bool((out == INNER_FILL).any()), "a non-last row of inner was copied")


def _sub_ends(rows):
    """Each non-verify request's end row inside the sub-batch."""
    ends, n = [], 0
    for r in rows:
        if not r[4]:
            n += len(r[0])
            ends.append(n)
    return ends


if __name__ == "__main__":
    unittest.main()
