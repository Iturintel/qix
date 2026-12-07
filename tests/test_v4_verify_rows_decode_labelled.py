"""DeepSeek-V4 gives the same result whether a verify row is labelled prefill or decode.

WHAT CHANGED (phase R build
step 5). A verify row is one confirmed token plus K = 1 draft. The scheduler
used to label it prefill, so the batch put it in the prefill region and an
all-verify step reported `num_decodes = 0`. Now it is labelled decode: the
batch holds 1-token decode rows first, then the verify rows, then the prompt
rows, and `num_decodes` counts the verify rows. DeepSeek-V4 opts in to that
layout (`handles_spec_verify`), so it receives the new counts as they are.

WHAT V4 READS. `V4ForCausalLM.forward` uses `num_decodes` and `num_prefills`
only for its decode-only shortcut: every row one token (`num_prefills == 0
and num_decodes == T`), or under MTP every row a verify row (`num_prefills ==
0 and T == 2 * num_decodes`, `_decode_only_width`). With the new labels an
all-verify step takes that shortcut (`_verify_only_step`); with the old ones
(`num_decodes = 0`) it does not. Every other step goes to
`_forward_paged` under both labels. By default that is one ragged forward over
every row (`_forward_ragged`, then `_ragged_spec_rows` for the verify rows). With
`TND_V4_RAGGED=0` it is the per-kind road: every other row by the step's
`query_start_loc`, then the verify rows, picked by the mask, through
`_pairs_into`.

THE TEST. Each step runs twice from identical model state: once with the old
layout and counts (verify rows in the prefill region, in schedule order among
the prompt rows) and once with the new ones. Per request, the logits the step
writes must be equal (up to the fp32 summation order of the ragged forward,
`_same_logits`), the drafts the step verified (`take_spec_drafts`) identical, and
the stored drafts (`_spec_draft`) and reject flags (`_spec_reject`) identical.
One more verify step on each copy must also give equal logits, which
catches any difference in the compressor shadows or arenas the first step
left. Three steps: (a) verify rows only; (b) verify rows and a prompt row;
(c) a plain 1-token decode row, a verify row and a prompt row.

WHAT THIS DOES NOT COVER. The model runner is not in the loop (its counts are
checked with stubs in tests/test_spec_decode_region_readers.py); CPU fp32 only, so
no GPU kernel or CUDA graph runs.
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

# name: (prompt length, block table, spec slot)
REQS = {"A": (130, [1, 2], 1), "D": (20, [3], 2), "E": (40, [4], 3), "B": (12, [5], 4)}


def _slots(bt, positions):
    return [bt[p // BS] * BS + p % BS for p in positions]


def _call(m, rows, num_decodes, num_prefills):
    """One step. ``rows``: [(name, tokens, first position, is_verify)] in batch
    order. Returns the logits split per request name."""
    ids, pos, sm, qsl = [], [], [], [0]
    for name, toks, p0, _ in rows:
        bt = REQS[name][1]
        ps = list(range(p0, p0 + len(toks)))
        ids += toks
        pos += ps
        sm += _slots(bt, ps)
        qsl.append(qsl[-1] + len(toks))
    width = max(len(REQS[n][1]) for n, *_ in rows)
    bts = [REQS[n][1] + [0] * (width - len(REQS[n][1])) for n, *_ in rows]
    mask = [r[3] for r in rows]
    out = m(torch.tensor(ids), torch.tensor(pos), kv_cache=_Cache(),
            slot_mapping=torch.tensor(sm), block_table=torch.tensor(bts),
            query_start_loc=torch.tensor(qsl), num_decodes=num_decodes,
            num_prefills=num_prefills,
            max_seq_len=max(p0 + len(t) for _, t, p0, _ in rows),
            spec_verify_mask=torch.tensor(mask) if any(mask) else None,
            num_verify=sum(mask),
            spec_slots=torch.tensor([REQS[n][2] for n, *_ in rows], dtype=torch.int32))
    return {name: out[qsl[i]:qsl[i + 1]] for i, (name, *_) in enumerate(rows)}


_FIX: dict = {}


def fixture():
    """The model after A, D and E prefilled (each seeded its draft), each
    request's next token, and B's prompt. Built once per process."""
    if not _FIX:
        m = mtp_model()
        m.set_spec_slot_space(5)
        torch.manual_seed(5)
        tok = {}
        for name in ("A", "D", "E"):
            n = REQS[name][0]
            prompt = torch.randint(0, VOCAB, (n,)).tolist()
            out = _call(m, [(name, prompt, 0, False)], 0, 1)
            tok[name] = int(out[name][-1].argmax())
        _FIX.update(base=m, tok=tok, prompt_b=torch.randint(0, VOCAB, (REQS["B"][0],)).tolist())
    return _FIX


def verify_row(name):
    """A request's verify row: its confirmed token, then a placeholder the
    model replaces with its stored draft."""
    return (name, [fixture()["tok"][name], 0], REQS[name][0], True)


def decode_row(name):
    return (name, [fixture()["tok"][name]], REQS[name][0], False)


def prompt_row():
    return ("B", fixture()["prompt_b"], 0, False)


def _counts(rows, verify_is_decode):
    """(num_decodes, num_prefills) as the batch reports them."""
    one_token = sum(1 for _, t, _, v in rows if len(t) == 1 and not v)
    verify = sum(1 for r in rows if r[3])
    if verify_is_decode:
        return one_token + verify, len(rows) - one_token - verify
    return one_token, len(rows) - one_token


def _written(logits, is_verify):
    """The rows of one request's logits the forward writes: both rows of a verify row,
    the last row of any other row (`a4_fixup_util.flat_rows` states the same rule). The
    other rows of the ``[T, vocab]`` result are never written and hold whatever the
    buffer held."""
    return logits if is_verify else logits[-1:]


LABEL_ATOL = 1e-6    # measured maximum 3.6e-7, see `_same_logits`


def _same_logits(got_old, got_new, what):
    """Equal up to fp32 summation order. A mixed step takes the ragged forward under
    both labels (`TND_V4_RAGGED`, default on), and the two layouts order its segments
    differently (the prompt before or after the verify row). A row's result from the
    CPU fp32 GEMM depends on its position among the rows, so step (c) moves by 3.0e-7
    and its next step by 3.6e-7 (CPU, 2026-12-02; steps (a) and (b) and every step
    with `TND_V4_RAGGED=0` measure 0.0). `LABEL_ATOL` is about 3x that."""
    torch.testing.assert_close(got_old, got_new, rtol=0, atol=LABEL_ATOL, msg=what)


class VerifyRowLabelTest(unittest.TestCase):

    def _run_both(self, old_rows, new_rows):
        """Run the step in both layouts from the same state; compare per request."""
        self.assertEqual(sorted(r[0] for r in old_rows), sorted(r[0] for r in new_rows))
        results = []
        for rows, is_decode in ((old_rows, False), (new_rows, True)):
            m = copy.deepcopy(fixture()["base"])
            nd, npf = _counts(rows, is_decode)
            logits = _call(m, rows, nd, npf)
            drafts = [int(d) for d in m.take_spec_drafts()]
            results.append((m, logits, drafts))
        (m_old, lo_old, d_old), (m_new, lo_new, d_new) = results
        verifying = {r[0] for r in new_rows if r[3]}
        for name in lo_old:
            got_old = _written(lo_old[name], name in verifying)
            got_new = _written(lo_new[name], name in verifying)
            _same_logits(got_old, got_new, f"logits of {name}")
        self.assertEqual(d_old, d_new, "verified drafts")
        self.assertTrue(torch.equal(m_old._spec_draft, m_new._spec_draft), "stored drafts")
        self.assertTrue(torch.equal(m_old._spec_reject, m_new._spec_reject), "reject flags")
        self._next_step_matches(m_old, m_new, lo_new, new_rows)
        return d_new

    def _next_step_matches(self, m_old, m_new, logits, rows):
        """One more verify step for every verifying request, same layout on
        both copies: equal logits mean the shadows and arenas match too."""
        nxt = [(name, [int(logits[name][0].argmax()), 0], REQS[name][0] + 1, True)
               for name, *_, is_verify in rows if is_verify]
        after_old = _call(m_old, nxt, len(nxt), 0)
        after_new = _call(m_new, nxt, len(nxt), 0)
        for name in after_old:
            _same_logits(after_old[name], after_new[name], f"next-step logits of {name}")

    def test_a_verify_only_step(self):
        rows = [verify_row("A"), verify_row("D")]
        self.assertEqual(_counts(rows, False), (0, 2))
        self.assertEqual(_counts(rows, True), (2, 0))
        self.assertEqual(len(self._run_both(rows, rows)), 2)

    def test_verify_rows_and_a_prompt_row(self):
        # Old: the prompt row sat among the prefill-labelled verify rows in
        # schedule order. New: verify rows end the decode region, prompt last.
        old = [prompt_row(), verify_row("A"), verify_row("D")]
        new = [verify_row("A"), verify_row("D"), prompt_row()]
        self.assertEqual(_counts(old, False), (0, 3))
        self.assertEqual(_counts(new, True), (2, 1))
        self._run_both(old, new)

    def test_a_one_token_row_a_verify_row_and_a_prompt_row(self):
        old = [decode_row("E"), prompt_row(), verify_row("A")]
        new = [decode_row("E"), verify_row("A"), prompt_row()]
        self.assertEqual(_counts(old, False), (1, 2))
        self.assertEqual(_counts(new, True), (2, 1))
        self._run_both(old, new)


if __name__ == "__main__":
    unittest.main()
