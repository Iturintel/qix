"""DeepSeek-V4 MTP: a later chunk runs the MTP block's heavy part on its last row
(phase A), and a new prompt replays a prefill graph that carries the MTP block
(phase B).

TERMS. The *MTP block* is V4's one extra decoder block; at position p it drafts
the token at p+2. A *draft* is stored per request in the draft store
(`_spec_draft`, with a reject flag in `_spec_reject`). A *later chunk* is a
piece of a prompt that starts past position 0. A *prefill graph* is a CUDA graph
of a padded prompt forward, one per bucket ``(B, S)`` (`_PrefillGraphs`). A
*dummy row* is a bucket row with no prompt: length 0, every slot -1.

PHASE A (`LaterChunkKeepTest`). `_mtp_chunk` passes ``keep`` = the last row to
`V4MTPBlock.decode_rows`. The reference is the same call with ``keep`` removed
(today's code), on a copy of the same model. Equal BIT FOR BIT: the chunk's
logits, the draft, every window K/V entry (the MTP block's included) and every
compressor arena, for a chunk that does not end the prompt and for the one that
does. The draft logits of the kept row match the full run's last row to 1e-5: a
CPU GEMM over 1 row and over S rows rounds differently (the same bound as
`MTPBlockKeepTest` in tests/test_v4_mtp_gpu_accept.py); the argmax is equal.

PHASE B. The CPU has no CUDA graph, so `_replay` is stood in by an eager run of
the same static buffers (`_EagerStandIn`, as tests/test_v4_prefill_graphs.py
does). That proves the packing, the dummy rows, the second static output and the
draft store write after the replay. Compared with the eager MTP prefill on a copy
of the same model: the logits of every row the step returns and every arena to
1e-4 (the graph pads each prompt to the bucket's S, so every GEMM sees another
row count; the tolerance of tests/test_v4_prefill_graphs.py), the draft store
and the reject flags exactly. Cases: one prompt; a group of two prompts of
different lengths (each shorter than S); a group of three in a bucket of four (a
dummy row); a prompt beside a verify row (through `_forward_spec`). Plus: the
batched `prefill_paged(last_only=True, with_mtp=True)` makes no device-to-host
read; GRAPH_HITS reasons; `capture_prefill_graphs` under MTP.

NOT COVERED HERE: a real capture and replay; `MtpPrefillGraphGpuTest` below does
that on a GPU and skips without CUDA and Triton.

    PYTHONPATH=python python tests/test_v4_mtp_prefill_graphs.py
"""
from __future__ import annotations

import copy
import logging
import os
import sys
import types
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))
sys.path.insert(0, _HERE)

import torch  # noqa: E402

torch.set_grad_enabled(False)

from test_v4_decode_indexer import CFG, BS, VOCAB  # noqa: E402
import tnd.models.deepseek_v4_runner as R  # noqa: E402
from tnd.models.deepseek_v4_mtp import V4MTPBlock  # noqa: E402

TOL = 1e-4
COLS = 2                            # blocks per request: 1 + 2r and 2 + 2r
MAX_REQS = 6
NB = 1 + COLS * MAX_REQS            # arena blocks; the trash block is NB
SHAPES = [(b, s) for b, s in R.graph_shapes() if s <= 256]
ENV = {"TND_V4_MTP_RAGGED": "0", "TND_V4_RAGGED": "0"}
# The tiny model (dim 64) breaks the FlashInfer and `tiled` expert kernels on a
# CUDA host; any test that could run there pins the gemv route.
GEMV = {"TND_V4_MOE_KERNEL": "gemv"}


class _Cache:
    num_blocks, block_size = NB, BS


def mtp_model(device="cpu", dtype=torch.float32):
    with mock.patch.dict(os.environ, {"TND_V4_MTP": "1", "TND_V4_STACKED_EXPERTS": "1"}):
        torch.manual_seed(0)
        m = R.V4ForCausalLM(types.SimpleNamespace(**CFG), max_seq_len=512, dtype=dtype)
    # the draft store keyed by request slot, as the server keys it: request r
    # holds slot r, and the trash slot is MAX_REQS
    m.set_spec_slot_space(MAX_REQS)
    return m.to(device)


def blocks_of(r: int) -> list:
    return [1 + COLS * r + k for k in range(COLS)]


def slot_of(r: int, p: int) -> int:
    return blocks_of(r)[p // BS] * BS + p % BS


def tokens(n: int, seed: int) -> list:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, VOCAB, (n,), generator=g).tolist()


def _no_clear(self, *args) -> None:
    """`_clear_admitted_reject` switched off (see `step`)."""


def step(m, rows, verify=(), device="cpu"):
    """One forward of ``rows``: ``(request, tokens, first position)`` each, as the
    model runner lays a step out. Requests in ``verify`` are verify rows (two
    tokens: the emitted one and a placeholder for the draft). Returns the logits
    of the rows the step returns: both rows of a verify row, the last of others.

    THE ADMISSION CLEAR IS OFF HERE (`V4ForCausalLM._clear_admitted_reject`).
    This helper labels every row prefill (``num_decodes=0``), so the clear
    would zero the reject flag of every row before the forward. Two things
    would then go unseen: a prefill or chunk road whose own seed stops clearing
    the flag (`warm` sets every flag for that reason), and a running one-token
    row that loses its rollback. The clear has its own tests, with rows
    labelled as the assembler labels them: tests/test_v4_mtp_reject_flag.py."""
    ids, pos, sl, qsl, bt = [], [], [], [0], []
    for r, toks, p0 in rows:
        ps = list(range(p0, p0 + len(toks)))
        ids += toks
        pos += ps
        sl += [slot_of(r, p) for p in ps]
        qsl.append(qsl[-1] + len(toks))
        bt.append(blocks_of(r))
    kw = {}
    if verify:
        kw = {"spec_verify_mask": torch.tensor([r in verify for r, _, _ in rows]),
              "num_verify": len(verify)}
    t = lambda x: torch.tensor(x, device=device)  # noqa: E731
    with mock.patch.dict(os.environ, ENV), \
            mock.patch.object(R.V4ForCausalLM, "_clear_admitted_reject", _no_clear):
        out = m(t(ids), t(pos), kv_cache=_Cache(), slot_mapping=t(sl),
                block_table=torch.tensor(bt, dtype=torch.int32, device=device),
                query_start_loc=t(qsl), num_prefills=len(rows), num_decodes=0,
                max_seq_len=max(p0 + len(toks) for _, toks, p0 in rows),
                spec_slots=torch.tensor([r for r, _, _ in rows], dtype=torch.int32,
                                        device=device), **kw)
    keep = []
    for i, (r, _, _) in enumerate(rows):
        keep += [qsl[i], qsl[i] + 1] if r in verify else [qsl[i + 1] - 1]
    return out[keep]


def state(m) -> dict:
    """What a step persists, the trash block and the trash slot left out: the
    draft store and reject flags, the window K/V of every layer (the MTP block's
    included), every compressor arena and shadow."""
    out = {"draft": m._spec_draft[:MAX_REQS], "reject": m._spec_reject[:MAX_REQS],
           "window": m._win.pool[:, :NB * BS]}
    for k, c in m._comps.items():
        out.update(_arena(k, c))
    return {k: v.clone() for k, v in out.items()}


def _arena(k, c) -> dict:
    """One compressor arena's rings by block, and its shadows by request slot."""
    out = {f"{k}.{f}": getattr(c, f)[:, :NB] for f in ("m", "l", "acc", "entries")}
    shadows = ("shadow_m", "shadow_l", "shadow_acc")
    out.update({f"{k}.{f}": getattr(c, f)[:, :MAX_REQS] for f in shadows
                if getattr(c, f, None) is not None})
    return out


EXACT = ("draft", "reject")


def differences(a: dict, b: dict, tol: float = TOL) -> list:
    """Every key where ``a`` and ``b`` differ: exactly for EXACT and integer
    tensors, past ``tol`` for floats (with the same -inf pattern)."""
    out = [(k, _diff(a[k], b[k], 0 if k in EXACT else tol)) for k in a]
    return [f"{k}: {why}" for k, why in out if why]


def _diff(x, y, tol: float):
    """Why ``x`` and ``y`` differ, or None. ``tol`` 0, or an integer tensor:
    exactly. Otherwise the same -inf pattern and at most ``tol`` apart."""
    exact = tol == 0 or not x.is_floating_point()
    if exact:
        return None if torch.equal(x, y) else f"differs at {int((x != y).sum())} places"
    fx = torch.isfinite(x)
    if not torch.equal(fx, torch.isfinite(y)):
        return "-inf pattern differs"
    d = float((x[fx] - y[fx]).abs().max()) if fx.any() else 0.0
    return None if d <= tol else f"max |diff| {d:.3g}"


class _EagerStandIn(R._PrefillGraphs):
    """`_PrefillGraphs` whose "graph" is an eager run of the static buffers."""

    def _capture(self, model, *where, pad=None):
        Bb, Sb, dev = where
        self._buf[(Bb, Sb, pad)] = self._alloc(model, Bb, Sb, dev)
        self._graphs[(Bb, Sb, pad)] = None

    def _replay(self, model, key):
        self._keep_outputs(self._buf[key], self._run(model, self._buf[key]))


def warm(m):
    """The warmup both copies run: binds the arenas and records the block table's
    shape (request 5, a 3-token prompt). Then every reject flag is set, so a
    seed that does not clear it shows."""
    step(m, [(MAX_REQS - 1, tokens(3, 99), 0)])
    m._spec_reject.fill_(1)


def pair():
    """``(ref, cand)``: two identical warmed MTP models; ``cand`` replays the
    stood-in prefill graphs."""
    ref = mtp_model()
    warm(ref)
    cand = copy.deepcopy(ref)
    cand._pf_graphs = _EagerStandIn(SHAPES, *cand._bt_like)
    cand._pf_graphs.capture_all(cand)
    return ref, cand


# ---- phase A ----------------------------------------------------------------

class LaterChunkKeepTest(unittest.TestCase):
    """`_mtp_chunk` with ``keep`` equals today's call without it."""

    FIRST, MID, LAST = 24, 24, 12      # chunk lengths: 0..23, 24..47, 48..59

    def _chunk(self, m, toks, start):
        ids = torch.tensor([toks])
        sl = torch.tensor([slot_of(0, start + t) for t in range(len(toks))])
        return m.stack.prefill_paged(ids, m._win, torch.tensor(blocks_of(0)), sl,
                                     comps=m._comps, start_pos=start, with_mtp=True)

    def test_keep_on_a_later_chunk_changes_nothing_it_returns_or_writes(self):
        prompt = tokens(self.FIRST + self.MID + self.LAST, 7)
        base = mtp_model()
        step(base, [(0, prompt[:self.FIRST], 0)])
        a, b = copy.deepcopy(base), copy.deepcopy(base)
        real = V4MTPBlock.decode_rows
        seen = {"a": [], "b": []}

        def with_keep(blk, *args, **kw):
            seen["a"].append(kw.get("keep"))
            return real(blk, *args, **kw)

        def without_keep(blk, *args, **kw):           # today's `_mtp_chunk`
            seen["b"].append(kw.pop("keep", None))
            return real(blk, *args, **kw)

        start = self.FIRST
        for n, ends in ((self.MID, False), (self.LAST, True)):
            toks = prompt[start:start + n]
            with mock.patch.object(V4MTPBlock, "decode_rows", with_keep):
                lg_a, d_a = self._chunk(a, toks, start)
            with mock.patch.object(V4MTPBlock, "decode_rows", without_keep):
                lg_b, d_b = self._chunk(b, toks, start)
            what = "the last chunk" if ends else "a chunk that does not end the prompt"
            self.assertEqual([n - 1], seen["a"][-1].tolist(), f"{what}: keep = the last row")
            self.assertTrue(torch.equal(lg_a, lg_b), f"{what}: logits")
            self.assertEqual(d_a.tolist(), d_b.tolist(), f"{what}: draft")
            self.assertEqual([], differences(state(a), state(b), tol=0), what)
            start += n
        layer = len(base.stack.blocks)
        self.assertFalse(torch.equal(a._win.pool[layer], base._win.pool[layer]),
                         "the chunks wrote the MTP block's window")

    def test_the_kept_rows_draft_logits_equal_the_full_runs_last_row(self):
        base = mtp_model()
        prompt = tokens(40, 8)
        step(base, [(0, prompt[:24], 0)])
        S, start = 16, 24
        stream = torch.randn(S, 1, base.stack.hc_mult, base.stack.dim)
        outs = []
        for keep in (None, torch.tensor([S - 1])):
            m = copy.deepcopy(base)
            pos = torch.arange(S) + start
            outs.append((m, m.stack.mtp.decode_rows(
                stream, torch.tensor(prompt[start:start + S]), embed=m.stack.embed,
                lm_head=m.stack.lm_head, freqs_cis=m.stack.mtp_freqs(), window=m._win,
                block_table=torch.tensor(blocks_of(0)).view(1, -1).expand(S, -1),
                positions=pos, slots=torch.tensor([slot_of(0, int(p)) for p in pos]),
                chunk_start=start, keep=keep)))
        (m_full, full), (m_keep, kept) = outs
        self.assertEqual((1, VOCAB), tuple(kept.shape))
        torch.testing.assert_close(kept[0], full[-1], rtol=1e-5, atol=1e-5)
        self.assertEqual(int(kept[0].argmax()), int(full[-1].argmax()))
        layer = len(base.stack.blocks)
        self.assertTrue(torch.equal(m_keep._win.pool[layer], m_full._win.pool[layer]),
                        "every row's window K/V is written either way")

    def test_keep_still_refuses_a_compressor_and_dpa_rows(self):
        from tnd.models.deepseek_v4_attention import _check_keep
        with self.assertRaises(ValueError):
            _check_keep(torch.tensor([0]), object(), None)
        with self.assertRaises(ValueError):
            _check_keep(torch.tensor([0]), None, (0, 1))
        _check_keep(torch.tensor([0]), None, None)


class LaterChunkRoadsUnderMtpTest(unittest.TestCase):
    """Under MTP a later chunk's main layers take the PREFILL road
    (`_chunk_prefill_road`, `_chunk_out`); the decode road
    (``TND_V4_CHUNK_ROAD=decode``) is the reference, on a copy of the same model.

    The prompt is 170 tokens: 0..89 as the prompt step, then 90..130 (starts
    mid-block and mid compression window, crosses the block edge at 128 and
    closes the first ratio-128 entry at 127; does not end the prompt), then
    131..169 (starts mid-block, ends the prompt). Each chunk runs through the
    model's forward as a context row, which seeds the draft. Compared after each
    chunk: every row's logits and the draft the stack returns, and `state` (the
    draft store, reject flags, the main and MTP window K/V, every compressor
    ring, shadow and the indexer arena). Tolerance 1e-4, the bound of
    tests/test_v4_chunk_prefill_road.py: the two roads add the same numbers in
    another order (prefill attention over a table against one query per row;
    one GEMM over S rows against S rows of a decode step). Drafts exactly. Then
    4 verify steps on the model's own drafts give the same tokens on both roads."""

    CUTS = (90, 131, 170)

    def setUp(self):
        p = mock.patch.dict(os.environ, {**GEMV, **ENV})
        p.start()
        self.addCleanup(p.stop)

    def _chunks(self, m, prompt, road):
        """The prompt's later chunks on ``road``; per chunk the stack's return."""
        from tnd.models.deepseek_v4_attention import V4Attention
        got = []
        real = m.stack.prefill_paged

        def spy(*a, **k):
            got.append(real(*a, **k))
            return got[-1]
        with mock.patch.dict(os.environ, {"TND_V4_CHUNK_ROAD": road}),                 mock.patch.object(m.stack, "prefill_paged", side_effect=spy),                 mock.patch.object(V4Attention, "_chunk_attend", autospec=True,
                                  side_effect=V4Attention._chunk_attend) as attend:
            for lo, hi in zip(self.CUTS, self.CUTS[1:]):
                step(m, [(0, prompt[lo:hi], lo)])
                yield got[-1], state(m), attend.call_count

    def _verify_chain(self, m, tok, p, n=4):
        """``n`` verify steps on the model's own drafts; the emitted tokens."""
        out = []
        for _ in range(n):
            lg = step(m, [(0, [tok, 0], p)], verify=(0,))
            d = int(m.take_spec_drafts()[0])
            a1, a2 = int(lg[0].argmax()), int(lg[1].argmax())
            out += [a1, a2] if a1 == d else [a1]
            p += 2 if a1 == d else 1
            tok = out[-1]
        return out

    def test_prefill_road_equals_decode_road_under_mtp(self):
        prompt = tokens(self.CUTS[-1], 21)
        base = mtp_model()
        warm(base)
        step(base, [(0, prompt[:self.CUTS[0]], 0)])
        pre, dec = copy.deepcopy(base), copy.deepcopy(base)
        runs = zip(list(self._chunks(pre, prompt, "prefill")),
                   list(self._chunks(dec, prompt, "decode")))
        for k, ((r_pre, s_pre, n_pre), (r_dec, s_dec, n_dec)) in enumerate(runs):
            what = f"chunk {k} at {self.CUTS[k]}"
            self.assertGreater(n_pre, 0, f"{what}: the prefill road ran")
            self.assertEqual(0, n_dec, f"{what}: the decode road ran")
            (lg_pre, d_pre), (lg_dec, d_dec) = r_pre, r_dec
            self.assertEqual(tuple(lg_dec.shape), tuple(lg_pre.shape), what)
            self.assertEqual((1,), tuple(d_pre.shape), what)
            torch.testing.assert_close(lg_pre, lg_dec, rtol=TOL, atol=TOL, msg=what)
            self.assertEqual(d_dec.tolist(), d_pre.tolist(), f"{what}: draft")
            self.assertEqual([], differences(s_pre, s_dec), what)
        tok = int(r_dec[0][0, -1].argmax())
        p = self.CUTS[-1]
        self.assertEqual(self._verify_chain(dec, tok, p), self._verify_chain(pre, tok, p),
                         "the tokens after the chunked prompt")
        self.assertEqual([], differences(state(pre), state(dec)), "after the verify steps")


# ---- phase B: the stack call ------------------------------------------------

class LastOnlyWithMtpTest(unittest.TestCase):
    """`prefill_paged(last_only=True, with_mtp=True)`, batched form."""

    LENGTHS = [40, 23, 9, 0]                        # the last row is a dummy row

    def _batch(self, m):
        B, S = len(self.LENGTHS), 64
        ids = torch.zeros(B, S, dtype=torch.long)
        slots = torch.full((B, S), -1, dtype=torch.long)
        bt = torch.full((B, COLS), int(m._trash_block), dtype=torch.int32)
        for r, n in enumerate(self.LENGTHS):
            if n:
                ids[r, :n] = torch.tensor(tokens(n, 20 + r))
                slots[r, :n] = torch.tensor([slot_of(r, p) for p in range(n)])
                bt[r] = torch.tensor(blocks_of(r))
        return ids, slots, bt

    def test_equals_the_full_call_at_each_prompts_last_row(self):
        base = mtp_model()
        warm(base)
        a, b = copy.deepcopy(base), copy.deepcopy(base)
        ids, slots, bt = self._batch(base)
        real = [n for n in self.LENGTHS if n]
        R_ = len(real)
        full, d_full = a.stack.prefill_paged(ids[:R_], a._win, bt[:R_], slots[:R_],
                                             comps=a._comps, lengths=real, with_mtp=True)
        last, d_last = b.stack.prefill_paged(ids, b._win, bt, slots, comps=b._comps,
                                             lengths=torch.tensor(self.LENGTHS),
                                             last_only=True, with_mtp=True)
        self.assertEqual((len(self.LENGTHS), VOCAB), tuple(last.shape))
        self.assertEqual((len(self.LENGTHS),), tuple(d_last.shape))
        ref = torch.stack([full[r, n - 1] for r, n in enumerate(real)])
        torch.testing.assert_close(last[:R_], ref, rtol=1e-5, atol=1e-5)
        self.assertEqual(d_full.tolist(), d_last[:R_].tolist())
        # the dummy row wrote only to the trash block and the trash slot
        self.assertEqual([], differences(state(a), state(b)))

    def test_makes_no_device_to_host_read(self):
        # The CPU's torch attention checks its index bounds with one host read
        # (`gather_kv(check=True)`); the CUDA route (the split kernel) has no such
        # check. Turned off here, as `forbid_host_reads` exempts the MoE's CPU
        # fallback, so the test judges the path a capture runs.
        from test_v4_cuda_graph_safety import forbid_host_reads
        from tnd.models import deepseek_v4_attention as attn_mod
        real = attn_mod._sparse_attn_torch

        def unchecked(*a, check=True, **k):
            return real(*a, check=False, **k)
        m = mtp_model()
        warm(m)
        ids, slots, bt = self._batch(m)
        lens = torch.tensor(self.LENGTHS)
        # On a CUDA host the tiny model's expert route otherwise ends in the
        # tiled torch twin, which reads the host (`v4_grouped_moe_tiled.py:101`).
        with mock.patch.dict(os.environ, GEMV),                 mock.patch.object(attn_mod, "_sparse_attn_torch", unchecked), forbid_host_reads():
            logits, draft = m.stack.prefill_paged(ids, m._win, bt, slots, comps=m._comps,
                                                  lengths=lens, last_only=True, with_mtp=True)
        self.assertTrue(torch.isfinite(logits).all())
        self.assertEqual(torch.long, draft.dtype)


# ---- phase B: the runner ----------------------------------------------------

class PromptGraphUnderMtpTest(unittest.TestCase):
    """A prompt step under MTP through the graph arm equals the eager MTP prefill."""

    def _check(self, rows, verify=(), before=()):
        ref, cand = pair()
        for rws, ver in before:
            step(ref, rws, ver)
            step(cand, rws, ver)
        cand._pf_graphs.replays = 0
        s0 = state(cand)
        lg_ref = step(ref, rows, verify)
        lg = step(cand, rows, verify)
        self.assertGreater(cand._pf_graphs.replays, 0, "the graph arm ran")
        torch.testing.assert_close(lg, lg_ref, rtol=TOL, atol=TOL)
        self.assertEqual(lg.argmax(-1).tolist(), lg_ref.argmax(-1).tolist())
        s_cand = state(cand)
        self.assertEqual([], differences(s_cand, state(ref)))
        self._seeded_only(rows, verify, s0, s_cand)
        return cand

    def _seeded_only(self, rows, verify, s0, s1):
        """Each new prompt's reject flag is cleared; no slot outside the step's
        prompts and verify rows has a new draft."""
        seeded = [r for r, _, p0 in rows if p0 == 0 and r not in verify]
        self.assertEqual([0] * len(seeded), s1["reject"][seeded].tolist(),
                         "reject flags cleared")
        others = [k for k in range(MAX_REQS) if k not in seeded and k not in verify]
        self.assertTrue(torch.equal(s1["draft"][others], s0["draft"][others]),
                        "no draft written outside the step's prompts")

    def test_one_prompt(self):
        self._check([(0, tokens(37, 1), 0)])

    def test_a_padded_group_of_different_lengths(self):
        groups, eager = R.plan_graph_groups([(0, 40), (1, 23)], SHAPES)
        self.assertEqual(([([0, 1], 2, 128)], []), (groups, eager), "one bucket, no dummy row")
        cand = self._check([(0, tokens(40, 2), 0), (1, tokens(23, 3), 0)])
        self.assertEqual(1, cand._pf_graphs.replays)

    def test_a_bucket_with_a_dummy_row(self):
        groups, _ = R.plan_graph_groups([(0, 30), (1, 17), (2, 9)], SHAPES)
        self.assertEqual([([0, 1, 2], 4, 128)], groups, "three prompts in a bucket of four")
        self._check([(0, tokens(30, 4), 0), (1, tokens(17, 5), 0), (2, tokens(9, 6), 0)])

    def test_a_prompt_beside_a_verify_row(self):
        # step 1 (both copies, before the graphs matter): request 0's prompt.
        # step 2: request 0's verify row beside request 1's new prompt.
        prompt0 = tokens(20, 9)
        probe = mtp_model()
        warm(probe)
        tok0 = int(step(probe, [(0, prompt0, 0)])[0].argmax())
        spy = mock.patch.object(R.V4ForCausalLM, "_forward_spec", autospec=True,
                                side_effect=R.V4ForCausalLM._forward_spec)
        with spy as fs:
            self._check([(0, [tok0, 0], 20), (1, tokens(30, 10), 0)], verify=(0,),
                        before=[([(0, prompt0, 0)], ())])
        self.assertEqual(2, fs.call_count, "both copies took `_forward_spec`")


class GraphHitsUnderMtpTest(unittest.TestCase):
    """GRAPH_HITS under MTP: a replayed prompt is a hit; a later chunk is eager
    with reason "mtp"; a prompt without a recording says "no_recording"."""

    def _hits(self, m, rows):
        with mock.patch.object(R.GRAPH_HITS, "record") as rec:
            step(m, rows)
        return [c.args for c in rec.call_args_list]

    def test_reasons(self):
        ref, cand = pair()
        prompt0 = tokens(40, 11)
        for m in (ref, cand):
            step(m, [(0, prompt0[:24], 0)])
        rows = [(0, prompt0[24:], 24), (1, tokens(20, 12), 0)]
        hits = self._hits(cand, rows)
        self.assertIn(("first_chunk", True, 20), hits)
        # no chunk graphs in this pair: the later chunk's real reason, not "mtp"
        # (under MTP since the MTP chunk graphs, C1)
        self.assertIn(("later_chunk", False, 16, "no_recording"), hits)
        self.assertIn(("first_chunk", False, 20, "no_recording"), self._hits(ref, rows[1:]))

    def test_a_later_chunk_beside_a_replayed_prompt_matches_eager(self):
        ref, cand = pair()
        prompt0 = tokens(40, 13)
        for m in (ref, cand):
            step(m, [(0, prompt0[:24], 0)])
        rows = [(0, prompt0[24:], 24), (1, tokens(20, 14), 0)]
        cand._pf_graphs.replays = 0
        lg_ref, lg = step(ref, rows), step(cand, rows)
        self.assertEqual(1, cand._pf_graphs.replays)
        torch.testing.assert_close(lg, lg_ref, rtol=TOL, atol=TOL)
        self.assertEqual([], differences(state(cand), state(ref)))


class CaptureUnderMtpTest(unittest.TestCase):
    """`capture_prefill_graphs` captures the prefill family and the chunk graphs,
    with MTP and without."""

    class _Model(R.V4ForCausalLM):
        def __init__(self, mtp):  # noqa: D107 -- no nn.Module init needed
            ffn = types.SimpleNamespace(stacked=True)
            blk = types.SimpleNamespace(ffn=ffn, attn=types.SimpleNamespace(window_size=8))
            w = types.SimpleNamespace(is_cuda=True, dtype=torch.bfloat16)
            for k, v in {"stack": types.SimpleNamespace(
                    lm_head=types.SimpleNamespace(weight=w), blocks=[blk],
                    mtp=types.SimpleNamespace(ffn=ffn) if mtp else None),
                    "_win": types.SimpleNamespace(block_size=BS), "_comps": {4: object()},
                    "_trash_block": NB, "_bt_like": (COLS, torch.int32),
                    "_pf_graphs": None, "_chunk_graphs": None}.items():
                object.__setattr__(self, k, v)

        def _ep_moes(self):
            return []

        def __getattr__(self, name):
            raise AttributeError(name)

        def __setattr__(self, name, value):
            object.__setattr__(self, name, value)

    def _capture(self, mtp):
        import tnd.kernels.v4_decode_fused as fused
        m = self._Model(mtp)
        chunk = mock.Mock(return_value=None)
        with mock.patch.object(R, "prefill_graphs_on", return_value=True), \
                mock.patch.object(fused, "prefill_fused_on", return_value=True), \
                mock.patch.object(R, "chunk_graphs_on", return_value=True), \
                mock.patch.object(R._PrefillGraphs, "capture_all", lambda g, model: None), \
                mock.patch.object(R, "capture_chunk_graph_set", chunk), \
                self.assertLogs(R.logger, logging.INFO) as logs:
            R.logger.info("capture starts")
            m.capture_prefill_graphs()
        return m, chunk, "\n".join(logs.output)

    def test_mtp_captures_both_families(self):
        # the chunk graphs carry the MTP block since the MTP chunk graphs, C1
        m, chunk, log = self._capture(mtp=True)
        self.assertIsInstance(m._pf_graphs, R._PrefillGraphs)
        self.assertEqual(1, chunk.call_count)
        self.assertNotIn("NOT captured", log)

    def test_without_mtp_both_families_are_captured(self):
        m, chunk, log = self._capture(mtp=False)
        self.assertIsInstance(m._pf_graphs, R._PrefillGraphs)
        self.assertEqual(1, chunk.call_count)
        self.assertNotIn("under MTP", log)


# ---- phase B on a GPU (written, run on the GPU node) ------------------------

def _gpu_ready() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        import triton  # noqa: F401
    except ImportError:
        return False
    return True


@unittest.skipUnless(_gpu_ready(), "captures real CUDA graphs: needs CUDA + Triton")
class MtpPrefillGraphGpuTest(unittest.TestCase):
    """A real prefill graph under MTP: captured on the tiny model in bf16, replayed,
    and compared with an eager run of the SAME static buffers (same shapes, same
    kernels), so a stale value or a host read baked into the capture shows."""

    LENGTHS = [40, 23, 9]                           # bucket (4, 128): one dummy row

    def setUp(self):
        # The tiny model (dim 64) breaks the FlashInfer and `tiled` expert kernels
        # on a B300; pin the gemv route, as tests/test_v4_ragged_forward_gpu.py pins
        # its kernel.
        p = mock.patch.dict(os.environ, {"TND_V4_MOE_KERNEL": "gemv",
                                         "TND_V4_PREFILL_GRAPHS": "1", **ENV})
        p.start()
        self.addCleanup(p.stop)

    def _rows(self):
        return [(r, tokens(n, 30 + r), 0) for r, n in enumerate(self.LENGTHS)]

    def test_replay_equals_the_eager_run_of_the_same_buffers(self):
        ref = mtp_model("cuda", torch.bfloat16)
        step(ref, [(MAX_REQS - 1, tokens(3, 99), 0)], device="cuda")
        cand = copy.deepcopy(ref)
        shapes = [(1, 128), (2, 128), (4, 128)]
        ref._pf_graphs = _EagerStandIn(shapes, *ref._bt_like)
        ref._pf_graphs.capture_all(ref)
        cand._pf_graphs = R._PrefillGraphs(shapes, *cand._bt_like)
        cand._pf_graphs.capture_all(cand)
        self.assertEqual(len(shapes), len(cand._pf_graphs._graphs))
        for key, buf in cand._pf_graphs._buf.items():
            self.assertIn("draft", buf, f"{key}: the capture keeps the draft")
        for m in (ref, cand):
            m._spec_reject.fill_(1)
        lg_ref = step(ref, self._rows(), device="cuda")
        lg = step(cand, self._rows(), device="cuda")
        torch.cuda.synchronize()
        self.assertEqual(1, cand._pf_graphs.replays)
        s_ref, s_cand = state(ref), state(cand)
        for k, v in list(s_cand.items()) + [("logits", lg)]:
            if v.is_floating_point():
                self.assertFalse(torch.isnan(v).any(), f"{k}: NaN after the replay")
        self.assertTrue(torch.isfinite(lg).all(), "logits finite")
        torch.testing.assert_close(lg.float(), lg_ref.float(), rtol=2e-2, atol=2e-2)
        keys = list(range(len(self.LENGTHS)))
        self.assertEqual(s_ref["draft"][keys].tolist(), s_cand["draft"][keys].tolist())
        self.assertEqual([0] * len(keys), s_cand["reject"][keys].tolist())
        self.assertEqual([], differences({k: v.float() for k, v in s_cand.items()},
                                         {k: v.float() for k, v in s_ref.items()}, tol=2e-2))


if __name__ == "__main__":
    unittest.main(verbosity=2)
