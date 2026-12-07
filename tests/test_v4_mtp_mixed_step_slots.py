"""A mixed MTP step keeps each request's draft in that request's own slot.

WHAT A MIXED STEP DOES (`V4ForCausalLM._forward_paged`). A step with verify rows
and other rows is one `_forward_paged`: the other rows first, then the verify
rows through `_pairs_into` -> `_decode_pairs`. A prompt row seeds its first draft
(`_spec_seed`); next step's verify reads it back (`_spec_key`). Both must use
the same key: the request's slot (`spec_slots`).

THE BUG THIS PINS. `_forward_spec` (deleted 2026-11-30) called `_forward_paged` without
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
from unittest import mock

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
    """A's verify row. The draft row's token is a placeholder: `_decode_pairs`
    takes the draft from `_spec_draft`."""
    return ([fixture()["tok_a"], 0], LEN_A, BT_A, SLOT_A, True)


def row_b():
    """B's 3-token chunk after the shared 128-token prefix."""
    return (fixture()["chunk_b"], 128, BT_B, SLOT_B, False)


#: `OneDecodeRoadTest` and `SpecStepProfileTest` pin the per-kind road of a mixed
#: step (prompt rows, then `_pairs_into`). The ragged forward, which a mixed step
#: takes by default, is off for them.
PER_KIND = {"TND_V4_RAGGED": "0"}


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
        # (`_forward_paged`). The rows before it are unwritten memory.
        torch.testing.assert_close(out[len(self.chunk_b) - 1], out_alone[-1])

    def test_next_step_b_verifies_its_own_draft(self):
        m, out, _ = self._mixed()
        alone = copy.deepcopy(self.base)
        _call(alone, [row_b()])
        tok_b = int(out[len(self.chunk_b) - 1].argmax())
        _call(m, [([tok_b, 0], LEN_B, BT_B, SLOT_B, True)])
        self.assertEqual([int(alone._spec_draft[SLOT_B])],
                         [int(d) for d in m.take_spec_drafts()])


BT_P, SLOT_P, LEN_P = [4, 5], 2, 24     # a new prompt beside A's verify row


def _verify_reference_rows(m, rows, max_seq_len):
    """The verify ``rows`` (each `_call`'s row form) through `_verify_rows` called
    directly: ``(logits [2B, V] interleaved per row, drafts checked, accepted,
    emitted)``."""
    m._window(_Cache(), torch.device("cpu"), torch.float32)
    pos = [r[1] + j for j in (0, 1) for r in rows]                       # group-major
    sl = [_slots(r[2], [r[1] + j])[0] for j in (0, 1) for r in rows]
    logits, d, acc, emit = m._verify_rows(
        torch.tensor([r[0][0] for r in rows]), torch.tensor(pos), torch.tensor(sl),
        torch.tensor([r[2] for r in rows]), max_seq_len,
        torch.tensor([r[3] for r in rows], dtype=torch.int32))
    B = len(rows)
    return logits.view(2, B, -1).transpose(0, 1).reshape(2 * B, -1), d, acc, emit


def _verify_reference(m, row, max_seq_len):
    """A's verify row through `_verify_rows` (the captured region) called
    directly, as the old verify road ran it on the CPU: ``(logits [2, V],
    drafts checked, accepted, emitted)``. One row, so group-major is the step's
    interleaved order."""
    toks, p0, bt, slot, _ = row
    m._window(_Cache(), torch.device("cpu"), torch.float32)
    pos = [p0, p0 + 1]
    return m._verify_rows(torch.tensor(toks[:1]), torch.tensor(pos),
                          torch.tensor(_slots(bt, pos)), torch.tensor([bt]), max_seq_len,
                          torch.tensor([slot], dtype=torch.int32))


BT_V, SLOT_V, LEN_V = [6, 7], 0, 20     # a second running request that verifies
_ROAD = {}


def _two_verifiers():
    """The fixture's model after a second prompt (slot 0) too, so two requests
    hold a draft; and their verify rows, A's first."""
    if not _ROAD:
        m = copy.deepcopy(fixture()["base"])
        torch.manual_seed(37)
        prompt = torch.randint(0, VOCAB, (LEN_V,)).tolist()
        tok = int(_call(m, [(prompt, 0, BT_V, SLOT_V, False)])[-1].argmax())
        _ROAD["base"] = m
        _ROAD["rows"] = [row_a(), ([tok, 0], LEN_V, BT_V, SLOT_V, True)]
    return _ROAD["base"], _ROAD["rows"]


def _call_mode(m, rows, mode, num_decodes):
    """`_call` with the verify rows labelled decode (``num_decodes``) or prefill
    (0), and a caller mode: "full" ``[T, vocab]``; "compact" (`sample_indices`,
    every row of a verify request); "short" (`sampled_rows_only`)."""
    ids, pos, sm, qsl = [], [], [], [0]
    for toks, p0, bt, _, _ in rows:
        ps = list(range(p0, p0 + len(toks)))
        ids += toks
        pos += ps
        sm += _slots(bt, ps)
        qsl.append(qsl[-1] + len(toks))
    m.sampled_rows_only = mode == "short"
    mask = [r[4] for r in rows]
    return m(torch.tensor(ids), torch.tensor(pos), kv_cache=_Cache(),
             slot_mapping=torch.tensor(sm), block_table=torch.tensor([r[2] for r in rows]),
             query_start_loc=torch.tensor(qsl), num_prefills=len(rows) - num_decodes,
             num_decodes=num_decodes,
             max_seq_len=max(p0 + len(t) for t, p0, *_ in rows),
             spec_verify_mask=torch.tensor(mask), num_verify=sum(mask),
             spec_slots=torch.tensor([r[3] for r in rows], dtype=torch.int32),
             sample_indices=torch.arange(len(ids)) if mode == "compact" else None)


@mock.patch.dict(os.environ, PER_KIND)
class OneDecodeRoadTest(unittest.TestCase):
    """MTP on: the verify rows go `forward` -> `_decode_step` -> `_decode_rows`
    (``groups=2``), and the result equals `_verify_rows` called directly."""

    def _routed(self, m, rows, mode=None, num_decodes=0):
        real = type(m)._decode_rows
        with mock.patch.object(type(m), "_decode_rows", autospec=True,
                               side_effect=real) as dr:
            out = (_call(m, rows) if mode is None
                   else _call_mode(m, rows, mode, num_decodes=num_decodes))
        return out, [c.kwargs.get("groups", 1) for c in dr.call_args_list]

    def _same_verify(self, m, ref, out_v):
        logits, d, acc, emit = _verify_reference(ref, row_a(), LEN_A + 2)
        torch.testing.assert_close(out_v, logits, rtol=0, atol=0)
        got_acc, got_emit = m.take_spec_accept()
        self.assertEqual(acc.tolist(), got_acc.tolist())
        self.assertEqual(emit.tolist(), got_emit.tolist())
        self.assertTrue(torch.equal(ref._spec_draft, m._spec_draft))
        self.assertTrue(torch.equal(ref._spec_reject, m._spec_reject))
        return d

    def test_a_verify_only_step_takes_the_decode_shortcut(self):
        """Two verify rows labelled decode, as the assembler labels them
        (``num_decodes = 2``, ``num_prefills = 0``): `forward`'s decode-only
        shortcut, never `_forward_paged`. The reference is `_verify_rows` called
        directly on both rows. For each caller mode (full, compact,
        `sampled_rows_only`) the logits, the accept decision, the drafts checked
        and the draft store equal it exactly. Two rows with different tokens and
        contexts, so a wrong group-major to interleaved order fails."""
        base, rows = _two_verifiers()
        self.assertNotEqual(rows[0][0][0], rows[1][0][0])
        ref = copy.deepcopy(base)
        full, d, acc, emit = _verify_reference_rows(ref, rows, LEN_A + 2)
        for mode in ("full", "compact", "short"):
            with self.subTest(mode=mode):
                m = copy.deepcopy(base)
                with mock.patch.object(type(m), "_forward_paged") as fp:
                    out, groups = self._routed(m, rows, mode, num_decodes=2)
                fp.assert_not_called()
                want = full[1::2] if mode == "short" else full
                self.assertEqual([2], groups)
                self.assertEqual(want.shape, out.shape)
                self.assertFalse(torch.equal(out[0], out[1]))
                torch.testing.assert_close(out, want, rtol=0, atol=0)
                self.assertEqual(d.tolist(), m._spec_last_drafts.tolist())
                got_acc, got_emit = m.take_spec_accept()
                self.assertEqual(acc.tolist(), got_acc.tolist())
                self.assertEqual(emit.tolist(), got_emit.tolist())
                self.assertTrue(torch.equal(ref._spec_draft, m._spec_draft))
                self.assertTrue(torch.equal(ref._spec_reject, m._spec_reject))

    def test_a_prompt_beside_a_verify_row(self):
        base = fixture()["base"]
        torch.manual_seed(31)
        prompt = (torch.randint(0, VOCAB, (LEN_P,)).tolist(), 0, BT_P, SLOT_P, False)
        m = copy.deepcopy(base)
        out, groups = self._routed(m, [row_a(), prompt])
        self.assertEqual([2], groups, "the prompt row is not a decode row")
        ref = copy.deepcopy(base)
        out_p = _call(ref, [prompt])                  # the other rows run first
        torch.testing.assert_close(out[-1], out_p[-1], rtol=0, atol=0)
        self._same_verify(m, ref, out[:2])


def _padded_call(m, rows, mode, num_decodes):
    """One step of ``rows`` = [(tokens, positions, slots, block table, slot,
    is_verify)] in batch order, ``num_decodes`` of them labelled decode, in a
    caller mode of `_call_mode`. Compact asks for one row per request, two per
    verify request, as `LogitRows.gather` builds them (a padded row's first
    position, the batch assembler's sample index for it)."""
    from tnd.model_runner import LogitRows
    ids, pos, sm, qsl = [], [], [], [0]
    for toks, ps, ss, *_ in rows:
        ids, pos, sm = ids + toks, pos + ps, sm + ss
        qsl.append(qsl[-1] + len(toks))
    m.sampled_rows_only = mode == "short"
    mask = [r[5] for r in rows]
    si = [lo if r[2][-1] == -1 else hi - 1 for r, lo, hi in zip(rows, qsl, qsl[1:])]
    gather = torch.tensor(LogitRows(si, qsl, mask).gather) if any(mask) else torch.tensor(si)
    return m(torch.tensor(ids), torch.tensor(pos), kv_cache=_Cache(),
             slot_mapping=torch.tensor(sm), block_table=torch.tensor([r[3] for r in rows]),
             query_start_loc=torch.tensor(qsl), num_prefills=len(rows) - num_decodes,
             num_decodes=num_decodes, max_seq_len=LEN_A + 2,
             spec_verify_mask=torch.tensor(mask) if any(mask) else None, num_verify=sum(mask),
             spec_slots=torch.tensor([r[4] for r in rows], dtype=torch.int32),
             sample_indices=gather if mode == "compact" else None)


class PaddedDecodeRowTest(unittest.TestCase):
    """Pad mode (`BatchAssembler::set_pad_decode_rows`): a decode row without a
    draft comes as two positions, the second dead (token 0, slot -1, position 0),
    before the verify rows. On the per-kind road it runs in the same decode call as
    the verify row, decode-only and beside a prompt, in the three result layouts.
    With the ragged forward on, a step with a prompt runs it as a 1-token segment
    instead (`test_a_step_with_a_padded_row_takes_the_ragged_forward`; its results
    against this road: `test_v4_ragged_spec.PaddedRowTest`). Its logits
    match `_decode_paged(groups=1)` on its one token to fp32 rounding; it is not
    accepted (its stored draft is set to the token it emits, so an accept test
    without its slot check would accept it), its reject flag stays clear, and
    `take_spec_accept` holds the verify row only."""

    @mock.patch.dict(os.environ, PER_KIND)
    def test_a_padded_row_beside_a_verify_row(self):
        base, (a_row, v_row) = _two_verifiers()
        tok_v = v_row[0][0]
        pad = ([tok_v, 0], [LEN_V, 0], _slots(BT_V, [LEN_V]) + [-1], BT_V, SLOT_V, False)
        a = (a_row[0], [LEN_A, LEN_A + 1], _slots(BT_A, [LEN_A, LEN_A + 1]), BT_A, SLOT_A, True)
        torch.manual_seed(41)
        prompt_toks = torch.randint(0, VOCAB, (LEN_P,)).tolist()
        prompt = (prompt_toks, list(range(LEN_P)), _slots(BT_P, range(LEN_P)), BT_P, SLOT_P,
                  False)
        probe = copy.deepcopy(base)
        probe._window(_Cache(), torch.device("cpu"), torch.float32)
        one = lambda r: r._decode_paged(                       # noqa: E731
            torch.tensor([tok_v]), torch.tensor([LEN_V]), torch.tensor(pad[2][:1]),
            torch.tensor([BT_V]), LEN_A + 2, spec_slots=torch.tensor([SLOT_V], dtype=torch.int32))
        base = copy.deepcopy(base)
        base._spec_draft[SLOT_V] = int(one(probe)[0].argmax())
        cls = type(base)
        for with_prompt in (False, True):
            for mode in ("full", "compact", "short"):
                with self.subTest(prompt=with_prompt, mode=mode):
                    m, ref = copy.deepcopy(base), copy.deepcopy(base)
                    seen, keep = [], cls._keep_verify_tail

                    def snap(self_, B, nv):
                        seen.append(self_._spec_last_accept[0].clone())
                        return keep(self_, B, nv)
                    with mock.patch.object(cls, "_keep_verify_tail", snap), \
                            mock.patch.object(cls, "_decode_paged", autospec=True,
                                              side_effect=cls._decode_paged) as dp, \
                            mock.patch.object(cls, "_forward_paged", autospec=True,
                                              side_effect=cls._forward_paged) as fp:
                        out = _padded_call(m, [pad, a] + ([prompt] if with_prompt else []),
                                           mode, num_decodes=2)
                    self.assertEqual([2], [c.kwargs.get("groups", 1) for c in dp.call_args_list])
                    # one forward for the whole mixed step; none for a decode-only one
                    self.assertEqual(int(with_prompt), fp.call_count)
                    self.assertEqual(1, int(seen[0][0]), "the padded row was accepted")
                    want_p = (_call(ref, [(prompt_toks, 0, BT_P, SLOT_P, False)])[-1]
                              if with_prompt else None)          # the other rows run first
                    want_a = _call_mode(ref, [a_row], "full", num_decodes=1)
                    ref_acc, ref_emit = ref.take_spec_accept()
                    want_v = one(ref)[0]
                    at_a = {"full": slice(2, 4), "compact": slice(1, 3), "short": slice(1, 2)}
                    torch.testing.assert_close(out[0], want_v)
                    torch.testing.assert_close(out[at_a[mode]],
                                               want_a[1:] if mode == "short" else want_a)
                    if with_prompt:       # a short head over the last row only: rounding
                        torch.testing.assert_close(out[-1], want_p)
                    acc, emit = m.take_spec_accept()
                    self.assertEqual(ref_acc.tolist(), acc.tolist(), "the verify row only")
                    self.assertEqual(ref_emit.tolist(), emit.tolist())
                    self.assertEqual(0, int(m._spec_reject[SLOT_V]))
                    self.assertTrue(torch.equal(ref._spec_reject, m._spec_reject))
                    self.assertTrue(torch.equal(ref._spec_draft, m._spec_draft))


    def test_a_step_with_a_padded_row_takes_the_ragged_forward(self):
        """With the ragged forward on (the default), a prompt beside a verify row
        goes ragged, and so does the same step with a padded row added: the forward
        leaves the padded row's dead position out and runs it as a 1-token segment
        (`_forward_ragged`), never the per-kind road (`_pairs_into`). Before E2 of
        the padded row kept the step on the per-kind
        road."""
        base, (a_row, v_row) = _two_verifiers()
        pad = ([v_row[0][0], 0], [LEN_V, 0], _slots(BT_V, [LEN_V]) + [-1], BT_V, SLOT_V, False)
        a = (a_row[0], [LEN_A, LEN_A + 1], _slots(BT_A, [LEN_A, LEN_A + 1]), BT_A, SLOT_A, True)
        torch.manual_seed(41)
        prompt = (torch.randint(0, VOCAB, (LEN_P,)).tolist(), list(range(LEN_P)),
                  _slots(BT_P, range(LEN_P)), BT_P, SLOT_P, False)
        cls = type(base)
        for rows, nd, want in (([a, prompt], 1, 1), ([pad, a, prompt], 2, 1)):
            with self.subTest(padded=nd == 2):
                m = copy.deepcopy(base)
                with mock.patch.dict(os.environ, {"TND_V4_RAGGED": "1"}),                         mock.patch.object(cls, "_forward_ragged", autospec=True,
                                          side_effect=cls._forward_ragged) as fr,                         mock.patch.object(cls, "_pairs_into", autospec=True,
                                          side_effect=cls._pairs_into) as pi:
                    _padded_call(m, rows, "full", num_decodes=nd)
                self.assertEqual(want, fr.call_count)
                self.assertEqual(1 - want, pi.call_count)


class AllPaddedStepTest(unittest.TestCase):
    """A decode-only step of padded rows only (no verify row, no mask)."""

    def test_it_matches_a_one_token_step_and_leaves_no_state_behind(self):
        """Its logits match `_decode_paged(groups=1)` to fp32 rounding in every result
        layout, it hands no accept decision, and the request's NEXT step returns the
        same logits and draft as after the one-token step: the pad left nothing."""
        base, (_, v_row) = _two_verifiers()
        tok_v = v_row[0][0]
        pad = ([tok_v, 0], [LEN_V, 0], _slots(BT_V, [LEN_V]) + [-1], BT_V, SLOT_V, False)

        def one(r, tok, p):
            r._window(_Cache(), torch.device("cpu"), torch.float32)
            return r._decode_paged(torch.tensor([tok]), torch.tensor([p]),
                                   torch.tensor(_slots(BT_V, [p])), torch.tensor([BT_V]),
                                   LEN_A + 2, spec_slots=torch.tensor([SLOT_V], dtype=torch.int32))
        for mode in ("full", "compact", "short"):
            with self.subTest(mode=mode):
                m, ref = copy.deepcopy(base), copy.deepcopy(base)
                out = _padded_call(m, [pad], mode, num_decodes=1)
                want = one(ref, tok_v, LEN_V)
                torch.testing.assert_close(out[0], want[0])
                self.assertIsNone(m.take_spec_accept())
                self.assertEqual(0, int(m._spec_reject[SLOT_V]))
                self.assertTrue(torch.equal(ref._spec_draft, m._spec_draft))
                nxt = int(want[0].argmax())
                torch.testing.assert_close(one(m, nxt, LEN_V + 1), one(ref, nxt, LEN_V + 1))
                self.assertTrue(torch.equal(ref._spec_draft, m._spec_draft))
                self.assertTrue(torch.equal(ref._spec_reject, m._spec_reject))


class RunnerDecodeGraphGuardTest(unittest.TestCase):
    """The model runner's own decode graph takes one token per row. A recorded one is
    never replayed for a step of padded rows (`num_tokens == num_decodes` in
    `use_graph`), even with `_decode_graphs_skipped` off. DeepSeek-V4 always sets
    `_decode_graphs_skipped`; this guard covers a model that records the runner's graphs."""

    def test_a_padded_step_does_not_replay_the_runner_decode_graph(self):
        import numpy as np
        from test_a4_fixup_cpu import CpuIO, _Event, build_cpu_runner
        from tnd.sampler import SamplingParams
        with mock.patch.object(torch.cuda, "Event", _Event):
            r = build_cpu_runner()
            graph = mock.Mock(buckets=[8], _fi_template=None, _collective_forward=False)
            r._graph_runner, r._use_cuda_graph, r._decode_graphs_skipped = graph, True, False
            batch = {"token_ids": np.array([5, 0], np.int32),
                     "positions": np.array([0, 0], np.int32),
                     "slot_mapping": np.array([BS, -1], np.int32),
                     "query_start_loc": np.array([0, 2], np.int32),
                     "sample_indices": np.array([0], np.int32),
                     "block_table": np.array([[1, 2, 3, 4]], np.int32),
                     "seq_lens": np.array([1], np.int32),
                     "req_ids": np.array([100], np.uint64), "req_indices": np.array([0], np.int32),
                     "spec_slots": np.array([0], np.int32), "spec_k": np.array([0], np.int32),
                     "ignore_eos": np.ones(1, np.uint8), "num_reqs": 1, "num_tokens": 2,
                     "max_seq_len": 1, "num_decodes": 1, "num_prefills": 0,
                     "num_decode_tokens": 2, "num_spec_rows": 1}
            out = CpuIO(r, SamplingParams(temperature=0)).sync(batch)
        graph.run.assert_not_called()
        self.assertEqual(1, len(np.asarray(out["tokens"])))


@mock.patch.dict(os.environ, PER_KIND)
class SpecStepProfileTest(unittest.TestCase):
    """TND_STEP_PROFILE regions of an MTP step (`_pairs_into`): a mixed step records the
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
