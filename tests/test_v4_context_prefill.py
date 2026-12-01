"""Mid-sequence ("context") prefill rows for DeepSeek-V4, fed in one pass and
run together.

A context row is a multi-token row whose first position is above 0: the part of
a prompt left after a prefix-cache hit, chunk 2+ of a chunked prefill, or the
replay after a preempt. Two changes are proven here against the code they
replace, which stays in place as the reference:

  * `V4PagedCompressor.feed_chunk_pooled` must leave every arena byte a later
    step reads exactly where `feed_chunk` (entry by entry) leaves it, and
    return the same closed entries.
  * `V4LayerStack.prefill_context_paged` -- several sequences' context rows in
    ONE forward -- must equal running each row alone through
    `prefill_paged(start_pos=...)`.
"""
from __future__ import annotations

import os
import sys
import types
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch                                                            # noqa: E402

from tnd.models.deepseek_v4_paged_compressor import V4PagedCompressor   # noqa: E402

BS, W = 128, 16
ROW = torch.arange(1, 9, dtype=torch.int32)        # 8 blocks: positions 0..1023
TOL = 1e-4


def _arena(ratio):
    return V4PagedCompressor(1, 16, BS, ratio, W, device="cpu",
                             dtype=torch.float32, entry_dtype=torch.float32)


class FeedChunkPooledEqualsFeedChunkTest(unittest.TestCase):
    """Same prefix fed token by token into two arenas, then the same chunk
    through `feed_chunk` (reference) and `feed_chunk_pooled` (candidate)."""

    def _check(self, ratio, n0, s):
        coff = 2 if ratio == 4 else 1
        g = torch.Generator().manual_seed(n0 * 7919 + s * 31 + ratio)
        kv = torch.randn(n0 + s, coff * W, generator=g)
        sc = torch.randn(n0 + s, coff * W, generator=g)
        ape = torch.randn(ratio, coff * W, generator=g)
        ref, cand = _arena(ratio), _arena(ratio)
        for c in (ref, cand):
            for pos in range(n0):
                c.feed(0, ROW, pos, kv[pos], sc[pos], ape)
        js_a, e_a = ref.feed_chunk(0, ROW, n0, kv[n0:], sc[n0:], ape)
        js_b, e_b = cand.feed_chunk_pooled(0, ROW, n0, kv[n0:], sc[n0:], ape)
        tag = f"ratio {ratio}, prefix {n0}, chunk {s}"
        self.assertTrue(torch.equal(js_a, js_b), f"{tag}: closed entries {js_a} vs {js_b}")
        torch.testing.assert_close(e_b, e_a, rtol=TOL, atol=TOL,
                                   msg=lambda m: f"{tag}: closed entry values: {m}")
        end = n0 + s
        # The block of the last token holds the live accumulators: compare the
        # whole ring there.
        live = int(ROW[(end - 1) // BS])
        self._ring_equal(ref, cand, live, slice(None), f"{tag}, live block {live}")
        # Every block end e the chunk crosses keeps the accumulator of the entry
        # that opened there -- what a prefix-cache sharer starting at e carries.
        e = ((n0 + BS - 1) // BS) * BS
        while e < end:
            if e - ratio >= n0:
                blk = int(ROW[e // BS - 1])
                self._ring_equal(ref, cand, blk, (e // ratio) % coff,
                                 f"{tag}, seed at block end {e}")
            e += BS

    def _ring_equal(self, ref, cand, blk, ring, tag):
        for name in ("m", "l", "acc"):
            a = getattr(ref, name)[0, blk, ring]
            b = getattr(cand, name)[0, blk, ring]
            self.assertTrue(torch.equal(torch.isfinite(a), torch.isfinite(b)),
                            f"{tag}: {name} -inf pattern differs")
            fin = torch.isfinite(a)
            torch.testing.assert_close(b[fin], a[fin], rtol=TOL, atol=TOL,
                                       msg=lambda m: f"{tag}: {name}: {m}")

    def test_csa_from_a_block_boundary(self):
        self._check(4, BS, 300)

    def test_csa_from_inside_a_window(self):
        self._check(4, 130, 200)

    def test_csa_chunk_shorter_than_a_window(self):
        self._check(4, 129, 2)
        self._check(4, 256, 3)

    def test_csa_single_token(self):
        self._check(4, 512, 1)

    def test_csa_chunk_ending_on_a_block_boundary(self):
        self._check(4, BS, BS)

    def test_csa_long_chunk_after_a_short_prefix(self):
        self._check(4, 4, 400)

    def test_hca_from_a_block_boundary(self):
        self._check(128, BS, 300)

    def test_hca_from_inside_a_window(self):
        self._check(128, 127, 600)

    def test_hca_chunk_shorter_than_a_window(self):
        self._check(128, 256, 5)

    def test_empty_chunk(self):
        js, e = _arena(4).feed_chunk_pooled(0, ROW, 8, torch.zeros(0, 2 * W),
                                            torch.zeros(0, 2 * W), torch.zeros(4, 2 * W))
        self.assertEqual(js.numel(), 0)
        self.assertEqual(tuple(e.shape), (0, W))



# ---------------------------------------------------------------------------
# Several sequences' context rows in ONE forward
# ---------------------------------------------------------------------------

from test_v4_prefill_paged import (  # noqa: E402
    VOCAB, _rig, _rows, _slot, _stack)


def _ids(n, seed):
    return [(i * 7 + 3 + seed * 11) % VOCAB for i in range(n)]


# (prompt length, first position of the context row) per sequence: a
# prefix-cache-shaped start on a block, an unaligned chunk-2 start, and a short
# replay inside the first block.
_SEQS = [(300, 128), (200, 131), (40, 9)]


def _prefill_prefixes(stack, win, comps, rows):
    with torch.no_grad():
        for b, (n, cut) in enumerate(_SEQS):
            ids = _ids(n, b)
            slots = torch.tensor([_slot(rows[b], p) for p in range(cut)])
            stack.prefill_paged(torch.tensor([ids[:cut]]), win, rows[b], slots,
                                comps=comps)


def _one_call_each(stack):
    win, comps, _ = _rig(stack)
    rows = _rows(len(_SEQS))
    _prefill_prefixes(stack, win, comps, rows)
    out = []
    with torch.no_grad():
        for b, (n, cut) in enumerate(_SEQS):
            ids = _ids(n, b)
            slots = torch.tensor([_slot(rows[b], p) for p in range(cut, n)])
            lg = stack.prefill_paged(torch.tensor([ids[cut:]]), win, rows[b], slots,
                                     comps=comps, start_pos=cut)
            out.append(lg[0])
    return torch.cat(out), win, comps


def _one_call_for_all(stack):
    win, comps, _ = _rig(stack)
    rows = _rows(len(_SEQS))
    _prefill_prefixes(stack, win, comps, rows)
    ids, slots = [], []
    for b, (n, cut) in enumerate(_SEQS):
        ids += _ids(n, b)[cut:]
        slots += [_slot(rows[b], p) for p in range(cut, n)]
    with torch.no_grad():
        lg = stack.prefill_context_paged(
            torch.tensor(ids), win, torch.stack(rows), torch.tensor(slots),
            [cut for _, cut in _SEQS], [n - cut for n, cut in _SEQS], comps=comps)
    return lg, win, comps


class ContextRowsInOneForwardTest(unittest.TestCase):
    """`prefill_context_paged` over three sequences equals three
    `prefill_paged(start_pos=...)` calls: every logit and every arena byte."""

    def _check(self):
        stack = _stack()
        la, wa, ca = _one_call_each(stack)
        lb, wb, cb = _one_call_for_all(stack)
        torch.testing.assert_close(lb, la, rtol=2e-4, atol=2e-4,
                                   msg=lambda m: f"logits: {m}")
        torch.testing.assert_close(wb.pool, wa.pool, rtol=2e-4, atol=2e-4,
                                   msg=lambda m: f"window pool: {m}")
        for r in ca:
            for name in ("entries", "m", "l", "acc"):
                a, b = getattr(ca[r], name), getattr(cb[r], name)
                fin = torch.isfinite(a)
                self.assertTrue(torch.equal(fin, torch.isfinite(b)),
                                f"ratio {r} {name}: -inf pattern differs")
                torch.testing.assert_close(b[fin], a[fin], rtol=2e-4, atol=2e-4,
                                           msg=lambda m, r=r, n=name: f"ratio {r} {n}: {m}")

    def test_sequential_feed(self):
        with mock.patch.dict(os.environ, {"TND_V4_CONTEXT_POOLED": "0"}):
            self._check()

    def test_pooled_feed(self):
        with mock.patch.dict(os.environ, {"TND_V4_CONTEXT_POOLED": "1"}):
            self._check()

    def test_refuses_a_row_at_position_zero(self):
        stack = _stack()
        win, comps, _ = _rig(stack)
        rows = _rows(1)
        with self.assertRaises(ValueError):
            stack.prefill_context_paged(torch.zeros(4, dtype=torch.long), win,
                                        torch.stack(rows), torch.zeros(4, dtype=torch.long),
                                        [0], [4], comps=comps)

    def test_refuses_mismatched_lengths(self):
        stack = _stack()
        win, comps, _ = _rig(stack)
        rows = _rows(2)
        with self.assertRaises(ValueError):
            stack.prefill_context_paged(torch.zeros(5, dtype=torch.long), win,
                                        torch.stack(rows), torch.zeros(5, dtype=torch.long),
                                        [8, 8], [2, 2], comps=comps)


class RunnerRunsContextRowsOnceTest(unittest.TestCase):
    """`V4ForCausalLM._forward_paged` with ``TND_V4_CONTEXT_BATCH=1``: a step
    holding three context rows and one decode batches the rows of one band
    (`context_bands`) into one call, and each row's sampled logits (its last
    position) equal the per-row route's.
    The rows end at 300, 200 and 40: 300 and 200 share a band, 40 ends before
    half of 300 and keeps its own per-row call."""

    def setUp(self):
        # This test drives the per-kind route (prompts / context rows / decode rows
        # as separate calls); P6's ragged route is default ON since 2026-10-13.
        p = mock.patch.dict(os.environ, {"TND_V4_RAGGED": "0"})
        p.start()
        self.addCleanup(p.stop)

    def _step(self, batch_flag):
        from test_v4_prefill_paged import CFG
        from tnd.models.deepseek_v4_runner import V4ForCausalLM
        torch.manual_seed(0)
        model = V4ForCausalLM(types.SimpleNamespace(**CFG), max_seq_len=1024,
                              dtype=torch.float32)
        stack = model.stack
        win, comps, _ = _rig(stack)
        # the arenas `_window` would build, from the test rig (trash block
        # included, as the runner sizes it)
        model._win, model._comps = win, comps
        model._trash_block = next(iter(comps.values())).trash_block
        rows = _rows(len(_SEQS) + 1)
        _prefill_prefixes(stack, win, comps, rows)
        # a fourth sequence decodes one token at position 5 (prefilled to 5)
        with torch.no_grad():
            stack.prefill_paged(torch.tensor([_ids(5, 9)]), win, rows[3],
                                torch.tensor([_slot(rows[3], p) for p in range(5)]),
                                comps=comps)
        tok, pos, slots, qsl = [], [], [], [0]
        for b, (n, cut) in enumerate(_SEQS):
            tok += _ids(n, b)[cut:]
            pos += list(range(cut, n))
            slots += [_slot(rows[b], p) for p in range(cut, n)]
            qsl.append(qsl[-1] + n - cut)
        tok.append(1); pos.append(5); slots.append(_slot(rows[3], 5)); qsl.append(qsl[-1] + 1)
        calls = []
        real = type(stack).prefill_context_paged

        def spy(self_, *a, **kw):
            calls.append(len(a[4]))
            return real(self_, *a, **kw)

        env = {"TND_V4_CONTEXT_BATCH": batch_flag}
        with mock.patch.dict(os.environ, env), \
                mock.patch.object(type(stack), "prefill_context_paged", spy), \
                torch.no_grad():
            out = model._forward_paged(torch.tensor(tok), torch.tensor(pos),
                                       torch.tensor(slots), torch.stack(rows),
                                       qsl, len(qsl) - 1, "cpu", torch.float32)
        return out, calls, qsl

    def test_one_forward_for_every_context_row(self):
        base, calls_off, qsl = self._step("0")
        got, calls_on, _ = self._step("1")
        self.assertEqual(calls_off, [], "the per-row route called the batched one")
        self.assertEqual(calls_on, [2], "the 300/200 band was not run in one call")
        # The per-row route keeps only each context row's last row, the one the
        # sampler reads (`sample_indices[row] = end - 1`,
        # csrc/core/batch_assembler.cpp); the batched route's every row is
        # pinned against per-row stack calls in ContextRowsInOneForwardTest.
        sampled = [qsl[i + 1] - 1 for i in range(len(qsl) - 1)]
        torch.testing.assert_close(got[sampled], base[sampled], rtol=2e-4, atol=2e-4)


class SampledRowsOnlyTest(unittest.TestCase):
    """`V4ForCausalLM.forward(sample_indices=...)` (the model runner's narrow head,
    `takes_sample_indices`) returns [num_reqs, vocab]: request i's sampled row at
    row i, equal to that row of the full [T, vocab] result. On V4-Flash (vocab
    129,280, bf16) a 16,384-row chunk's full logits are 3.95 GiB."""

    def _forward(self, rows_spec, compact, env):
        """``rows_spec``: per request, (prompt length, first position of this step's
        row). A row with first position > 0 is prefilled to it first."""
        from test_v4_prefill_paged import CFG
        from tnd.models.deepseek_v4_runner import V4ForCausalLM
        torch.manual_seed(0)
        model = V4ForCausalLM(types.SimpleNamespace(**CFG), max_seq_len=1024,
                              dtype=torch.float32)
        win, comps, _ = _rig(model.stack)
        model._win, model._comps = win, comps
        model._trash_block = next(iter(comps.values())).trash_block
        rows = _rows(len(rows_spec))
        tok, pos, slots, qsl = [], [], [], [0]
        with torch.no_grad():
            for b, (n, cut) in enumerate(rows_spec):
                ids = _ids(n, b)
                if cut:
                    model.stack.prefill_paged(
                        torch.tensor([ids[:cut]]), win, rows[b],
                        torch.tensor([_slot(rows[b], p) for p in range(cut)]), comps=comps)
                tok += ids[cut:]
                pos += list(range(cut, n))
                slots += [_slot(rows[b], p) for p in range(cut, n)]
                qsl.append(qsl[-1] + n - cut)
        n_dec = sum(1 for n, cut in rows_spec if n - cut == 1)
        kw = {"sample_indices": torch.tensor(qsl[1:]) - 1} if compact else {}
        with mock.patch.dict(os.environ, env), torch.no_grad():
            out = model(torch.tensor(tok), torch.tensor(pos), slot_mapping=torch.tensor(slots),
                        block_table=torch.stack(rows), query_start_loc=torch.tensor(qsl),
                        num_decodes=n_dec, num_prefills=len(rows_spec) - n_dec, **kw)
        return out, qsl

    def test_one_row_per_request_equal_to_the_full_rows(self):
        cases = {
            # two fresh prompts in one chunk: the eager prompt group
            "two prompts": ([(5, 0), (9, 0)], {"TND_V4_RAGGED": "0"}),
            # context rows (one band of two, one alone), a fresh prompt and a decode
            "mixed, per kind": ([(300, 128), (200, 131), (40, 9), (7, 0), (6, 5)],
                                {"TND_V4_RAGGED": "0", "TND_V4_CONTEXT_BATCH": "1"}),
            "mixed, ragged": ([(300, 128), (200, 131), (40, 9), (7, 0), (6, 5)],
                              {"TND_V4_RAGGED": "1", "TND_V4_FEED_FUSED": "1"}),
        }
        for name, (spec, env) in cases.items():
            with self.subTest(name):
                full, qsl = self._forward(spec, False, env)
                got, _ = self._forward(spec, True, env)
                self.assertEqual(tuple(got.shape), (len(spec), VOCAB))
                sampled = full[[q - 1 for q in qsl[1:]]]
                torch.testing.assert_close(got, sampled, rtol=2e-4, atol=2e-4)
                self.assertEqual(got.argmax(-1).tolist(), sampled.argmax(-1).tolist())
        # a runner asking for rows the request layout does not give is refused
        from tnd.models.deepseek_v4_runner import _check_sample_rows
        with self.assertRaisesRegex(ValueError, "one logit row per request"):
            _check_sample_rows(torch.zeros(3, dtype=torch.long), 2)


if __name__ == "__main__":
    unittest.main()
