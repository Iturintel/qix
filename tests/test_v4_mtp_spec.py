"""DeepSeek-V4 speculative decoding with the MTP head is LOSSLESS, and its
rollback leaves the arenas exactly where a plain greedy run leaves them.

WHAT THE VERIFY STEP DOES (`V4ForCausalLM._verify_paged`). For every sequence
the step runs two rows through the stack: the token just emitted (position
p+1) and the MTP block's draft for p+2. The main model's argmax at p+1 either
equals the draft -- then the step emits two tokens -- or not, and the step
emits the main model's own token. Either way every emitted token is the main
model's argmax at its position, so the sequence of tokens is the plain greedy
sequence, token for token. The draft only decides how many tokens a step
yields.

WHAT HAS TO BE UNDONE ON A REJECT. The draft row wrote the window slot at
p+2, fed the compressors' open accumulators, and may have closed and written
a compressed entry. The window slot and the entry are rewritten at the same
address by the corrected token next step; the accumulators cannot be
un-updated, so row group 0 of every step stores its post-update state to a
per-sequence SHADOW and the next step's group 0 reloads it when the flag says
the draft was rejected (`V4PagedCompressor.feed_planned(shadow=...)`).

THE ORACLE is the plain greedy chain on an identical model: same tokens, and
-- after one plain decode step past the speculative run, which is where a
pending rollback is applied -- identical logits and identical compressor
arenas. Three draft regimes: the model's own drafts (whatever they are),
every draft forced right (every step accepts, two tokens a step) and every
draft forced wrong (every step rejects and rolls back). The chain is long
enough to close ratio-4 and ratio-128 entries and to cross a block boundary.
"""
from __future__ import annotations

import copy
import os
import sys
import types
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))
sys.path.insert(0, _HERE)

import torch  # noqa: E402

# Inference only: with autograd on, the arenas' in-place writes make them
# non-leaf tensors and `copy.deepcopy` of a model that has run refuses.
torch.set_grad_enabled(False)

from test_v4_decode_indexer import CFG, BS, VOCAB  # noqa: E402
from tnd.models.deepseek_v4_runner import V4ForCausalLM  # noqa: E402


class _Cache:
    num_blocks, block_size = 8, BS


#: Window planes for the planes variant (`MTPSpecPlanesTest`): blocks 1 and 2 hold
#: planes 7 and 8 for the whole chain, so every block a step reads or writes has one.
PLANES, STAGES = 12, 4
PT = torch.tensor([[7, 8]], dtype=torch.int32)


def mtp_model(planes: bool = False):
    """``planes``: window planes (block size = window, so the window is 128 here)
    with the CSA compressor state on them (W6
    points); the fused writers are patched away so the CPU rule holds on any host."""
    from unittest import mock
    from tnd.models import deepseek_v4_paged_window as pw
    cfg = dict(CFG, sliding_window=BS) if planes else CFG
    os.environ["TND_V4_MTP"] = "1"
    try:
        torch.manual_seed(0)
        m = V4ForCausalLM(types.SimpleNamespace(**cfg), max_seq_len=512, dtype=torch.float32)
    finally:
        os.environ.pop("TND_V4_MTP", None)
    if planes:
        with mock.patch.object(pw, "fused_ring_writers", lambda: ""), \
                mock.patch.dict(os.environ, {"TND_V4_STATE_PLANES": "1"}):
            m.set_window_planes(PLANES, STAGES)
        assert m.state_planes, m._state_planes_why
    return m


BLOCKS = [1, 2]                     # two blocks: the chain crosses position 128
BT = torch.tensor([BLOCKS])


def _slot(p):
    return BLOCKS[p // BS] * BS + p % BS


def _planes(m):
    return {"window_plane_table": PT} if m.uses_window_planes else {}


def prefill(m, tokens):
    n = len(tokens)
    pos = torch.arange(n)
    return m(torch.tensor(tokens), pos, kv_cache=_Cache(),
             slot_mapping=torch.tensor([_slot(int(p)) for p in pos]), block_table=BT,
             query_start_loc=torch.tensor([0, n]), num_prefills=1, **_planes(m))


def decode(m, token, p):
    return m(torch.tensor([token]), torch.tensor([p]), kv_cache=_Cache(),
             slot_mapping=torch.tensor([_slot(p)]), block_table=BT,
             query_start_loc=torch.tensor([0, 1]), num_decodes=1, max_seq_len=p + 1,
             **_planes(m))


def verify(m, token, p):
    """The verify step for one sequence: rows (token @ p, placeholder @ p+1)."""
    return m(torch.tensor([token, 0]), torch.tensor([p, p + 1]), kv_cache=_Cache(),
             slot_mapping=torch.tensor([_slot(p), _slot(p + 1)]), block_table=BT,
             query_start_loc=torch.tensor([0, 2]), num_prefills=1, num_decodes=0,
             max_seq_len=p + 2, spec_verify_mask=torch.tensor([True]), num_verify=1,
             **_planes(m))


def greedy_chain(m, prompt, n_new):
    logits = prefill(m, prompt)
    toks = [int(logits[-1].argmax())]
    p = len(prompt)
    while len(toks) < n_new + 1:
        toks.append(int(decode(m, toks[-1], p)[0].argmax()))
        p += 1
    return toks                                  # n_new + 1 tokens: positions len(prompt) .. +n_new


def spec_chain(m, prompt, n_new, force=None, truth=None):
    """The MTP loop; ``force`` = None (the model's drafts), "right" (the draft
    is the true token) or "wrong" (never the true token)."""
    logits = prefill(m, prompt)
    toks = [int(logits[-1].argmax())]
    p = len(prompt)
    accepts = steps = 0
    while len(toks) < n_new + 1:
        if force is not None:
            true_next = truth[len(toks)] if len(toks) < len(truth) else 0
            m._spec_draft[BLOCKS[0]] = true_next if force == "right" else (true_next + 1) % VOCAB
        out = verify(m, toks[-1], p)             # [2, V], interleaved (row p, row p+1)
        d = int(m.take_spec_drafts()[0])
        a1, a2 = int(out[0].argmax()), int(out[1].argmax())
        steps += 1
        if a1 == d:
            toks += [d, a2]
            p += 2
            accepts += 1
        else:
            toks.append(a1)
            p += 1
    return toks, p, accepts, steps


def arenas(m):
    """Everything the compressors hold for the two blocks, plus the window."""
    out = {}
    for r, c in m._comps.items():
        # a ring on the window planes (W6) is read at the blocks' planes
        rows = PT[0].long().tolist() if getattr(c, "plane_of", None) is not None else BLOCKS
        for name in ("m", "l", "acc"):
            out[f"{r}.{name}"] = getattr(c, name)[:, rows].clone()
        # a lane stored packed (plan-2026-11-17 S2) compares its bytes
        out[f"{r}.entries"] = (c.packed.data[:, BLOCKS].clone() if getattr(c, "packed", None)
                               is not None else c.entries[:, BLOCKS].clone())
    # The window through `read_slots`: VALUES whatever the arena stores. Indexing
    # `pool` gave the raw e4m3 payload under the fp8 window, where `torch.isfinite`
    # raises (plan-2026-10-17 §8.1).
    slots = m._win.store_slots(torch.arange(BLOCKS[0] * BS, (BLOCKS[-1] + 1) * BS))
    out["window"] = torch.stack([m._win.read_slots(i, slots) for i in range(m._win.n_layers)])
    return out


def _assert_entries_close(tc, got, want, msg):
    """An entry lane holds values on the reference's fp8 e4m3 grid: the compressors round
    every finished entry (`V4Compressor._round_entry`) whatever the lane is stored in, since
    2026-11-22 (develop #1006, 70M plan section 9 W5). The verify step computes an entry from
    the same inputs as the plain decode step but in a different order, so a value within an
    ulp of a rounding boundary can land one grid step away (seen: -15/8192 against -14/8192).
    Allowed: at most 1 element in 1,000 apart by more than 1e-5, each by at most one e4m3 step
    at the larger of the two values (2^(floor(log2|v|) - 3)). Anything else fails."""
    d = (got - want).abs()
    off = d > 1e-5
    tc.assertLessEqual(int(off.sum()), max(1, want.numel() // 1000), msg)
    if bool(off.any()):
        mag = torch.maximum(got.abs(), want.abs())[off].clamp_min(2.0 ** -126)
        step = torch.exp2(torch.floor(torch.log2(mag)) - 3)
        tc.assertTrue(bool((d[off] <= step * (1 + 1e-6)).all()),
                      f"{msg}: an entry moved more than one fp8 step")


class MTPSpecTest(unittest.TestCase):

    planes = False

    @classmethod
    def setUpClass(cls):
        cls.base = mtp_model(cls.planes)
        torch.manual_seed(3)
        cls.prompt = torch.randint(0, VOCAB, (10,)).tolist()
        cls.n_new = 135                           # past position 128: an HCA close and a block edge
        cls.plain = copy.deepcopy(cls.base)
        cls.truth = greedy_chain(cls.plain, cls.prompt, cls.n_new)

    def test_the_model_is_built_with_the_mtp_block(self):
        self.assertIsNotNone(self.base.stack.mtp)
        self.assertTrue(self.base.handles_spec_verify)
        self.assertEqual(self.base.stack.mtp.attn.compress_ratio, 0)
        self.assertEqual(self.base.stack.mtp.attn.layer_id, len(self.base.stack.blocks))

    def _run(self, force):
        m = copy.deepcopy(self.base)
        toks, p, accepts, steps = spec_chain(m, self.prompt, self.n_new, force, self.truth)
        n = self.n_new + 1
        self.assertEqual(self.truth[:n], toks[:n],
                         f"speculative tokens differ from plain greedy (force={force})")
        # A step past the speculative run, in both: it applies a pending rollback.
        # Its position is the same in both chains once the spec chain is cut back
        # to n tokens -- so run the plain chain to that point too.
        p_plain = len(self.prompt) + n - 1
        # the spec chain may have emitted one token more (an accepted pair); then
        # its arenas hold p_plain + 1 and the extra token is toks[n]
        extra = len(toks) - n
        ref = copy.deepcopy(self.plain)
        if extra:
            self.assertEqual(1, extra)
            ref_tok = int(decode(ref, toks[n - 1], p_plain)[0].argmax())
            self.assertEqual(toks[n], ref_tok)
            p_plain += 1
        lo_ref = decode(ref, toks[-1], p_plain)
        lo_spec = decode(m, toks[-1], p_plain)
        torch.testing.assert_close(lo_spec, lo_ref, rtol=1e-4, atol=1e-4,
                                   msg=f"logits after the run differ (force={force})")
        a, b = arenas(m), arenas(ref)
        for k in b:
            self.assertTrue(torch.equal(torch.isfinite(a[k]), torch.isfinite(b[k])), k)
            fin = torch.isfinite(b[k])
            if k.endswith(".entries") and a[k].is_floating_point():
                _assert_entries_close(self, a[k][fin], b[k][fin],
                                      f"arena {k} differs after the run (force={force})")
                continue
            torch.testing.assert_close(a[k][fin], b[k][fin], rtol=1e-4, atol=1e-5,
                                       msg=f"arena {k} differs after the run (force={force})")
        return accepts, steps

    def test_the_models_own_drafts_are_lossless(self):
        accepts, steps = self._run(None)
        self.assertGreater(steps, 0)

    def test_every_draft_right_accepts_every_step(self):
        accepts, steps = self._run("right")
        self.assertEqual(accepts, steps, "a correct draft must be accepted")
        self.assertLessEqual(steps, (self.n_new + 2) // 2 + 1)

    def test_every_draft_wrong_rejects_and_rolls_back(self):
        accepts, steps = self._run("wrong")
        self.assertEqual(0, accepts)
        self.assertEqual(self.n_new, steps)


class MTPSpecPlanesTest(MTPSpecTest):
    """The same oracle with window planes and the CSA state on them (W6, I6 of
    ): every draft rejected, across the
    block end at 128, rolls back through the shadow to the plain chain's arenas (the
    ring read at the blocks' planes). Only the reject regime runs here; the other two
    stay with the per-block model above."""

    planes = True
    test_the_models_own_drafts_are_lossless = None
    test_every_draft_right_accepts_every_step = None

    def test_every_draft_wrong_rejects_and_rolls_back(self):
        self.assertTrue(self.base.state_planes)
        super().test_every_draft_wrong_rejects_and_rolls_back()
        self.assertIsNotNone(self.plain._comps[4].plane_of)


class VerifyRowsGraphSafetyTest(unittest.TestCase):
    """The region the verify graph captures makes no device->host read."""

    def test_verify_rows_under_forbid_host_reads(self):
        from test_v4_cuda_graph_safety import forbid_host_reads
        m = mtp_model()
        torch.manual_seed(7)
        prompt = torch.randint(0, VOCAB, (6,)).tolist()   # under the limit (11 tokens)
        prefill(m, prompt)
        p = len(prompt)
        ids0 = torch.tensor([int(prompt[-1])])
        pos_g = torch.tensor([p, p + 1])
        sl_g = torch.tensor([_slot(p), _slot(p + 1)])
        with forbid_host_reads():
            logits, d, accepted, emitted = m._verify_rows(ids0, pos_g, sl_g, BT,
                                                          max_seq_len=p + 2)
        self.assertEqual((2, VOCAB), tuple(logits.shape))
        self.assertEqual((1,), tuple(d.shape))
        self.assertTrue(torch.isfinite(logits).all())
        # M1a: the accept decision is computed inside the same region
        self.assertEqual((1,), tuple(accepted.shape))
        self.assertEqual((1, 2), tuple(emitted.shape))
        self.assertEqual(torch.int32, accepted.dtype)
        self.assertEqual(torch.int32, emitted.dtype)
        a = logits.argmax(-1)
        self.assertEqual(int(emitted[0, 0]), int(a[0]))
        self.assertEqual(int(emitted[0, 1]), int(a[1]))
        self.assertEqual(int(accepted[0]), 2 if int(a[0]) == int(d[0]) else 1)


class MTPDraftConsistencyTest(unittest.TestCase):
    """The draft after a prefill of L tokens equals the draft after a prefill of
    L-1 tokens and one decode step: the MTP block sees the same (stream, next
    token) either way."""

    def test_prefill_and_decode_agree_on_the_draft(self):
        base = mtp_model()
        torch.manual_seed(5)
        prompt = torch.randint(0, VOCAB, (12,)).tolist()
        a = copy.deepcopy(base)
        prefill(a, prompt)
        b = copy.deepcopy(base)
        prefill(b, prompt[:-1])
        decode(b, prompt[-1], len(prompt) - 1)
        self.assertEqual(int(a._spec_draft[BLOCKS[0]]), int(b._spec_draft[BLOCKS[0]]))


class MTPSampledRowsTest(unittest.TestCase):
    """The model runner's narrow head under MTP (`forward(sample_indices=...)`,
    `LogitRows`): a prompt returns its last row only and seeds the same draft, and a
    verify step returns both rows of the window, equal to the full result."""

    def test_prompt_and_verify_rows_equal_the_full_result(self):
        base = mtp_model()
        torch.manual_seed(5)
        prompt = torch.randint(0, VOCAB, (12,)).tolist()
        n = len(prompt)
        a, b = copy.deepcopy(base), copy.deepcopy(base)
        full = prefill(a, prompt)
        pos = torch.arange(n)
        got = b(torch.tensor(prompt), pos, kv_cache=_Cache(),
                slot_mapping=torch.tensor([_slot(int(p)) for p in pos]), block_table=BT,
                query_start_loc=torch.tensor([0, n]), num_prefills=1,
                sample_indices=torch.tensor([n - 1]))
        self.assertEqual((1, VOCAB), tuple(got.shape))
        torch.testing.assert_close(got[0], full[-1], rtol=1e-4, atol=1e-4)
        self.assertEqual(int(a._spec_draft[BLOCKS[0]]), int(b._spec_draft[BLOCKS[0]]))
        tok = int(full[-1].argmax())
        full_v = verify(a, tok, n)
        got_v = b(torch.tensor([tok, 0]), torch.tensor([n, n + 1]), kv_cache=_Cache(),
                  slot_mapping=torch.tensor([_slot(n), _slot(n + 1)]), block_table=BT,
                  query_start_loc=torch.tensor([0, 2]), num_prefills=1, max_seq_len=n + 2,
                  spec_verify_mask=torch.tensor([True]), num_verify=1,
                  sample_indices=torch.tensor([0, 1]))
        self.assertEqual((2, VOCAB), tuple(got_v.shape))
        torch.testing.assert_close(got_v, full_v, rtol=1e-4, atol=1e-4)

    def test_mixed_step_rows_and_drafts_equal_the_full_result(self):
        """Two prompts in one step (A: 12 tokens, B: the first 9 of 15), then a mixed
        step of A's verify row and B's later chunk (6 tokens), in both orders. The
        short result equals the full result at the sampled rows, and both runs store
        the same drafts (A's key is block 1, B's block 3)."""
        bt = torch.tensor([[1, 2], [3, 4]])

        def slot(s, p):
            return int(bt[s, p // BS]) * BS + p % BS

        def step(m, rows, verify_mask=None, short=False):
            ids, pos, sm, qsl = [], [], [], [0]
            for s, toks, p0 in rows:
                ids += toks
                pos += range(p0, p0 + len(toks))
                sm += [slot(s, p) for p in range(p0, p0 + len(toks))]
                qsl.append(qsl[-1] + len(toks))
            kw = {}
            if verify_mask is not None:
                kw = dict(spec_verify_mask=torch.tensor(verify_mask), num_verify=sum(verify_mask))
            sampled = []
            for i in range(len(rows)):
                sampled += ([qsl[i], qsl[i] + 1] if verify_mask and verify_mask[i]
                            else [qsl[i + 1] - 1])
            if short:
                kw["sample_indices"] = torch.tensor(sampled)
            out = m(torch.tensor(ids), torch.tensor(pos), kv_cache=_Cache(),
                    slot_mapping=torch.tensor(sm), block_table=bt[[s for s, _, _ in rows]],
                    query_start_loc=torch.tensor(qsl), num_prefills=len(rows),
                    max_seq_len=max(pos) + 1, **kw)
            return out, sampled

        def drafts(m):
            return [int(m._spec_draft[1]), int(m._spec_draft[3])]

        torch.manual_seed(5)
        pa = torch.randint(0, VOCAB, (12,)).tolist()
        pb = torch.randint(0, VOCAB, (15,)).tolist()
        a, b = mtp_model(), mtp_model()
        full, sampled = step(a, [(0, pa, 0), (1, pb[:9], 0)])
        got, _ = step(b, [(0, pa, 0), (1, pb[:9], 0)], short=True)
        self.assertEqual((2, VOCAB), tuple(got.shape))
        torch.testing.assert_close(got, full[sampled], rtol=1e-4, atol=1e-4)
        self.assertEqual(drafts(a), drafts(b))
        tok = int(full[sampled[0]].argmax())
        for name, rows, mask in (
                ("verify first", [(0, [tok, 0], 12), (1, pb[9:], 9)], [True, False]),
                ("chunk first", [(1, pb[9:], 9), (0, [tok, 0], 12)], [False, True])):
            with self.subTest(name):
                a2, b2 = copy.deepcopy(a), copy.deepcopy(b)
                full2, sampled2 = step(a2, rows, mask)
                got2, _ = step(b2, rows, mask, short=True)
                self.assertEqual((3, VOCAB), tuple(got2.shape))
                torch.testing.assert_close(got2, full2[sampled2], rtol=1e-4, atol=1e-4)
                self.assertEqual(drafts(a2), drafts(b2))
                self.assertEqual(int(a2._spec_reject[1]), int(b2._spec_reject[1]))


if __name__ == "__main__":
    unittest.main()
