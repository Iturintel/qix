"""A mixed MTP step hands the rows that do not verify their OWN host rows.

TERMS. The model runner hands DeepSeek-V4 host (numpy) copies of the step's row
offsets and positions (`V4ForCausalLM._host_rows`, `takes_host_rows`), so
`_forward_paged` reads each multi-token row's first position without a device
read. A VERIFY row (MTP, K = 1) is a running request's last emitted token plus
one draft. A MIXED step holds verify rows and other rows; `_forward_spec` runs
the other rows first as a SUB-BATCH through `_forward_paged`, then the verify
rows through `_verify_paged`.

THE BUG THIS PINS (plan M0 step 10). `_forward_spec` left the WHOLE step's host
rows in place for the sub-batch call, which indexed them with the sub-batch's
own offsets. A prompt that came after a verify row in the batch took the verify
row's position as its start and was prefilled at the wrong place. On a B200,
GSM8K-200 with MTP scored 48/200 (194/200 with the host rows hidden).

THE SETUP. The model of `test_v4_mtp_mixed_step_slots` after A's 130-token
prefill (slot 1). D, a 20-token prompt in blocks [6, 7] (slot 0), is prefilled
too, so it can take a 1-token decode row. Every step here sets the host rows
the way `ModelRunner._forward_impl` does, and clears them after.

THE ORACLE. The same model state running the sub-batch's rows alone, as an
ordinary step (no verify row), with that step's own host rows. Logits and the
draft each row seeds must match the mixed step's exactly.

Cases: a prompt after a verify row; a later chunk (first position 128) after a
verify row; a 1-token decode row and a prompt after a verify row; a 1-token
decode row alone beside a verify row (no multi-token row, so no host read).
Also: the mixed step makes no device read of offsets or positions, and a
forward given host rows of another batch raises.

WHAT THIS DOES NOT COVER. CPU, fp32: the verify CUDA graph, the GPU kernels and
the async serve loop do not run. The rows are built by hand, not by the C++
assembler.
"""
from __future__ import annotations

import copy
import os
import sys
import unittest
from unittest import mock

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))
sys.path.insert(0, _HERE)

import torch  # noqa: E402

torch.set_grad_enabled(False)

from test_v4_decode_indexer import VOCAB  # noqa: E402
import test_v4_mtp_mixed_step_slots as mixed  # noqa: E402
from tnd.models.deepseek_v4_runner import host_rows_for, slice_host_rows  # noqa: E402

BT_C, SLOT_C, LEN_C = [4, 5], 2, 24     # a new prompt
BT_D, SLOT_D, LEN_D = [6, 7], 0, 20     # a running request that takes a decode row


def host_rows(rows):
    """What `ModelRunner._forward_impl` hands the model for these rows:
    ``(query_start_loc int32, positions int64)`` of the whole step."""
    qsl, pos = [0], []
    for toks, p0, *_ in rows:
        pos += range(p0, p0 + len(toks))
        qsl.append(qsl[-1] + len(toks))
    return np.asarray(qsl, dtype=np.int32), np.asarray(pos, dtype=np.int64)


def step(m, rows):
    """One step with the runner's host rows set for its duration."""
    m._host_rows = host_rows(rows)
    try:
        return mixed._call(m, rows)
    finally:
        m._host_rows = None


_FIX = {}


def fixture():
    """`mixed.fixture()`'s model after D's prefill too; D's next token; C's prompt."""
    if not _FIX:
        m = copy.deepcopy(mixed.fixture()["base"])
        torch.manual_seed(23)
        prompt_d = torch.randint(0, VOCAB, (LEN_D,)).tolist()
        _FIX["prompt_c"] = torch.randint(0, VOCAB, (LEN_C,)).tolist()
        logits = step(m, [(prompt_d, 0, BT_D, SLOT_D, False)])
        _FIX["tok_d"] = int(logits[-1].argmax())
        _FIX["base"] = m
    return _FIX


def row_c():
    return (fixture()["prompt_c"], 0, BT_C, SLOT_C, False)


def row_d():
    return ([fixture()["tok_d"]], LEN_D, BT_D, SLOT_D, False)


class SubBatchHostRowsTest(unittest.TestCase):

    def _check(self, others):
        """A's verify row first (the assembler puts decode rows first), then
        ``others``. Their logits and drafts equal those of ``others`` alone."""
        base = fixture()["base"]
        m = copy.deepcopy(base)
        out = step(m, [mixed.row_a()] + others)
        alone = copy.deepcopy(base)
        out_alone = step(alone, others)
        # Each request's last row only: a mixed step returns no other row of a
        # request that does not verify (`_forward_spec`), and a later chunk
        # writes no other row even alone. The rows before it are unwritten memory.
        last = torch.tensor(np.cumsum([len(r[0]) for r in others]) - 1)
        torch.testing.assert_close(out[2 + last], out_alone[last], rtol=0, atol=0)
        for r in others:
            self.assertEqual(int(alone._spec_draft[r[3]]), int(m._spec_draft[r[3]]),
                             f"slot {r[3]}: the draft differs from the row run alone")
        self.assertEqual([mixed.fixture()["draft_a"]],
                         [int(d) for d in m.take_spec_drafts()])

    def test_prompt_after_a_verify_row(self):
        self._check([row_c()])

    def test_later_chunk_after_a_verify_row(self):
        self._check([mixed.row_b()])

    def test_decode_row_and_prompt_after_a_verify_row(self):
        self._check([row_d(), row_c()])

    def test_decode_row_alone_beside_a_verify_row(self):
        self._check([row_d()])

    def test_host_rows_restored_after_the_sub_batch(self):
        m = copy.deepcopy(fixture()["base"])
        rows = [mixed.row_a(), row_c()]
        whole = host_rows(rows)
        m._host_rows = whole
        seen = []
        real = type(m)._forward_paged

        def spy(self_, *a, **kw):
            seen.append(self_._host_rows)
            return real(self_, *a, **kw)
        with mock.patch.object(type(m), "_forward_paged", spy):
            mixed._call(m, rows)
        self.assertIs(whole, m._host_rows)
        self.assertEqual(1, len(seen))
        np.testing.assert_array_equal([0, LEN_C], seen[0][0])
        np.testing.assert_array_equal(np.arange(LEN_C), seen[0][1])

    def test_mixed_step_reads_no_rows_from_the_device(self):
        """With host rows the mixed step makes two `.tolist()` reads fewer than
        without: the offsets (`forward`) and the sub-batch's first positions
        (`_forward_paged`). Hiding the host rows from the sub-batch would make
        it one fewer."""
        rows = [mixed.row_a(), row_d(), row_c()]
        base = fixture()["base"]
        reads = {"host": 0, "device": 0}
        who = ["host"]
        real = torch.Tensor.tolist

        def spy(t, *a, **kw):
            reads[who[0]] += 1
            return real(t, *a, **kw)
        with mock.patch.object(torch.Tensor, "tolist", spy):
            step(copy.deepcopy(base), rows)
            who[0] = "device"
            mixed._call(copy.deepcopy(base), rows)
        self.assertEqual(reads["device"] - 2, reads["host"], reads)


class HostRowsGuardTest(unittest.TestCase):

    def test_slice_takes_the_rows_positions(self):
        qsl = np.asarray([0, 2, 5, 6], dtype=np.int32)
        host = (qsl, np.asarray([130, 131, 0, 1, 2, 20], dtype=np.int64))
        sub_qsl, sub_pos = slice_host_rows(host, qsl.tolist(), [1, 2], [0, 3, 4])
        np.testing.assert_array_equal([0, 3, 4], sub_qsl)
        self.assertEqual(np.int32, sub_qsl.dtype)
        np.testing.assert_array_equal([0, 1, 2, 20], sub_pos)
        self.assertIsNone(slice_host_rows(None, qsl.tolist(), [1], [0, 3]))

    def test_matching_rows_pass(self):
        host = host_rows([mixed.row_a(), row_c()])
        self.assertIs(host, host_rows_for(host, [0, 2, 2 + LEN_C], 2 + LEN_C))
        self.assertIsNone(host_rows_for(None, [0, 3], 3))

    def test_other_row_count_raises(self):
        host = host_rows([mixed.row_a(), row_c()])
        with self.assertRaisesRegex(ValueError, "another batch"):
            host_rows_for(host, [0, LEN_C], LEN_C)

    def test_same_token_count_other_offsets_raises(self):
        host = host_rows([mixed.row_a(), row_c()])
        with self.assertRaisesRegex(ValueError, "another batch"):
            host_rows_for(host, [0, LEN_C, 2 + LEN_C], 2 + LEN_C)

    def test_forward_paged_given_the_whole_steps_host_rows_raises(self):
        """The bug's own call: the sub-batch's tensors and offsets, the whole
        step's host rows."""
        m = copy.deepcopy(fixture()["base"])
        m._window(mixed._Cache(), torch.device("cpu"), torch.float32)
        m._host_rows = host_rows([mixed.row_a(), row_c()])
        toks, p0, bt, slot, _ = row_c()
        pos = list(range(p0, p0 + len(toks)))
        with self.assertRaisesRegex(ValueError, "another batch"):
            m._forward_paged(torch.tensor(toks), torch.tensor(pos),
                             torch.tensor(mixed._slots(bt, pos)), torch.tensor([bt]),
                             [0, len(toks)], 1, "cpu", torch.float32,
                             spec_slots=torch.tensor([slot], dtype=torch.int32))


if __name__ == "__main__":
    unittest.main()
