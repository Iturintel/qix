"""A mixed MTP step keeps each request's draft in that request's own slot.

WHAT A MIXED STEP DOES (`V4ForCausalLM._forward_spec`). A step with verify rows
and other rows runs two forwards: `_forward_paged` on the other rows, then
`_verify_paged` on the verify rows. A prompt row seeds its first draft
(`_spec_seed`); next step's verify reads it back (`_spec_key`). Both must use
the same key: the request's slot (`spec_slots`).

THE BUG THIS PINS. `_forward_spec` called `_forward_paged` without
`spec_slots`, so a prompt row seeded its draft at its FIRST BLOCK ID while the
verify read by slot. Under the prefix cache two requests share a first block.
Here request A sits in slot 1, and request B's first block is block 1 (shared
with A). B's seed then overwrote A's draft before A's verify read it, and B's
own slot was never written.

THE SETUP. A has a 130-token prompt in blocks [1, 2]. B shares A's first 128
tokens and block 1 (a prefix-cache hit), so its step is a 3-token chunk from
position 128 in block 3. In one step A verifies and B prefills its chunk.

THE ORACLE. The same model state, running each request's half of the step
alone through `forward` (which passes the slots). The draft each request reads
or seeds in the mixed step equals the one it gets alone.

WHAT THIS DOES NOT COVER. The prefix-cache hit is built by hand (B's block
table and start position), not by the C++ block manager. Whether a chunk that
starts on a shared block computes the same logits as a cold prefill is not
checked here: the oracle runs the same chunk, so both sides share any such
error. It runs on CPU in fp32, so the verify CUDA graph and the GPU kernels do
not run.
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

from test_v4_decode_indexer import BS, VOCAB  # noqa: E402
from test_v4_mtp_spec import _Cache, mtp_model  # noqa: E402
import tnd.models.deepseek_v4_runner as v4r  # noqa: E402
from tnd.step_profile import StepProfile  # noqa: E402

SLOT_A, SLOT_B = 1, 3             # SLOT_A equals the shared first block id
BT_A, BT_B = [1, 2], [1, 3]       # block 1 holds the shared 128-token prefix
LEN_A, LEN_B = 130, 131           # B = A's first 128 tokens + 3 of its own
SENTINEL = VOCAB + 7              # never a token: an unwritten draft keeps it


def _slots(bt, positions):
    return [bt[p // BS] * BS + p % BS for p in positions]


def _call(m, rows):
    """One step. ``rows``: [(tokens, first position, block table, slot,
    is_verify)], in batch order."""
    ids, pos, sm, qsl = [], [], [], [0]
    for toks, p0, bt, _, _ in rows:
        ps = list(range(p0, p0 + len(toks)))
        ids += toks
        pos += ps
        sm += _slots(bt, ps)
        qsl.append(qsl[-1] + len(toks))
    mask = [r[4] for r in rows]
    return m(torch.tensor(ids), torch.tensor(pos), kv_cache=_Cache(),
             slot_mapping=torch.tensor(sm), block_table=torch.tensor([r[2] for r in rows]),
             query_start_loc=torch.tensor(qsl), num_prefills=len(rows), num_decodes=0,
             max_seq_len=max(p0 + len(t) for t, p0, *_ in rows),
             spec_verify_mask=torch.tensor(mask) if any(mask) else None,
             num_verify=sum(mask),
             spec_slots=torch.tensor([r[3] for r in rows], dtype=torch.int32))


_FIX = {}


def fixture():
    """The model after A's prefill (A seeded its draft in slot A; slot B holds
    SENTINEL), A's next token and B's chunk. Built once per process."""
    if not _FIX:
        m = mtp_model()
        m.set_spec_slot_space(4)          # before the first forward builds the arenas
        torch.manual_seed(11)
        prompt_a = torch.randint(0, VOCAB, (LEN_A,)).tolist()
        _FIX["chunk_b"] = torch.randint(0, VOCAB, (LEN_B - 128,)).tolist()
        logits = _call(m, [(prompt_a, 0, BT_A, SLOT_A, False)])
        _FIX["tok_a"] = int(logits[-1].argmax())
        _FIX["draft_a"] = int(m._spec_draft[SLOT_A])
        m._spec_draft[SLOT_B] = SENTINEL
        _FIX["base"] = m
    return _FIX


def row_a():
    """A's verify row. The draft row's token is a placeholder: `_verify_paged`
    takes the draft from `_spec_draft`."""
    return ([fixture()["tok_a"], 0], LEN_A, BT_A, SLOT_A, True)


def row_b():
    """B's 3-token chunk after the shared 128-token prefix."""
    return (fixture()["chunk_b"], 128, BT_B, SLOT_B, False)


class MixedStepSlotTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        f = fixture()
        cls.base, cls.chunk_b, cls.draft_a = f["base"], f["chunk_b"], f["draft_a"]

    def _mixed(self):
        m = copy.deepcopy(self.base)
        out = _call(m, [row_b(), row_a()])
        return m, out, [int(d) for d in m.take_spec_drafts()]

    def test_the_verifying_request_reads_its_own_draft(self):
        m, out, checked = self._mixed()
        alone = copy.deepcopy(self.base)
        out_alone = _call(alone, [row_a()])
        self.assertEqual([self.draft_a], checked,
                         "A verified a draft that is not its own (B seeded over it)")
        self.assertEqual([self.draft_a], [int(d) for d in alone.take_spec_drafts()])
        torch.testing.assert_close(out[len(self.chunk_b):], out_alone)
        self.assertEqual(int(alone._spec_draft[SLOT_A]), int(m._spec_draft[SLOT_A]),
                         "A's next draft differs from A verifying alone")

    def test_the_prefilling_request_seeds_its_own_slot(self):
        m, out, _ = self._mixed()
        alone = copy.deepcopy(self.base)
        out_alone = _call(alone, [row_b()])
        seeded = int(alone._spec_draft[SLOT_B])
        self.assertNotEqual(SENTINEL, seeded)
        self.assertEqual(seeded, int(m._spec_draft[SLOT_B]),
                         "B's draft did not land in B's slot")
        # B's last row only: a later chunk heads its last row alone
        # (`last_only`), and a mixed step returns only each request's last row
        # (`_forward_spec`). The rows before it are unwritten memory.
        torch.testing.assert_close(out[len(self.chunk_b) - 1], out_alone[-1])

    def test_next_step_b_verifies_its_own_draft(self):
        m, out, _ = self._mixed()
        alone = copy.deepcopy(self.base)
        _call(alone, [row_b()])
        tok_b = int(out[len(self.chunk_b) - 1].argmax())
        _call(m, [([tok_b, 0], LEN_B, BT_B, SLOT_B, True)])
        self.assertEqual([int(alone._spec_draft[SLOT_B])],
                         [int(d) for d in m.take_spec_drafts()])


class SpecStepProfileTest(unittest.TestCase):
    """TND_STEP_PROFILE regions of `_forward_spec`: a mixed step records the
    prompt and verify forwards and `v4_spec_step_mixed`; a pure-verify step
    records only the verify forward and `v4_spec_step_verify_only`."""

    def setUp(self):
        self._saved = v4r.STEP_PROFILE
        v4r.STEP_PROFILE = StepProfile(enabled=True, every=10**9)

    def tearDown(self):
        v4r.STEP_PROFILE = self._saved

    def test_mixed_then_pure_verify(self):
        f = fixture()
        n_b = len(f["chunk_b"])
        m = copy.deepcopy(f["base"])
        out = _call(m, [row_b(), row_a()])
        prof = v4r.STEP_PROFILE
        mixed = prof.summary_all()["phases"]
        self.assertEqual(n_b, mixed["v4_spec_prompt"]["rows_total"])
        self.assertEqual(1, mixed["v4_spec_verify"]["n"])
        self.assertEqual(1, mixed["v4_spec_verify_mixed"]["n"])
        self.assertEqual(n_b, mixed["v4_spec_step_mixed"]["rows_total"])
        self.assertNotIn("v4_spec_step_verify_only", mixed)

        tok_b = int(out[n_b - 1].argmax())
        _call(m, [([tok_b, 0], LEN_B, BT_B, SLOT_B, True)])
        after = prof.summary_all()["phases"]
        self.assertEqual(1, after["v4_spec_prompt"]["n"], "a pure-verify step has no prompt forward")
        self.assertEqual(2, after["v4_spec_verify"]["n"])
        self.assertEqual(1, after["v4_spec_verify_mixed"]["n"])
        self.assertEqual(1, after["v4_spec_step_verify_only"]["n"])
        self.assertEqual(1, after["v4_spec_step_verify_only"]["rows_total"])


if __name__ == "__main__":
    unittest.main()
