"""A batched prefill must equal running the prompt token by token.

`V4LayerStack.generate` decoded the prompt one token at a time ON PURPOSE:

    "Prefill and decode use different index spaces, and the compressor's
     rolling state has to be carried across the boundary; running the prompt
     through the decode path keeps one code path responsible for both and is
     what makes the two agree. A prefill fast path is a separate optimisation
     that has to be PROVEN equal to this, not assumed."

This is that proof. Measured on a B300 (2026-09-08) the token-by-token prompt
costs 6.4 tok/s at EVERY length -- 2048 tokens in 319 s, so a 50k-token prompt
would take ~2.2 hours. It is the single thing that makes long inputs impossible,
and it is not a kernel problem.

The batched machinery already existed: `V4Attention.forward` drives its own
compressor from `x`. What it never did was write the PAGED arenas, so decode
could not continue from it. Two things had to be added, and both are the kind of
thing that is invisible until the first decode step after a prefill:

  * the window latents for all s tokens, in one scatter;
  * the accumulators for the still-OPEN compression windows, seeded from the
    compressor's raw `kv`/`score` -- which `forward` used to throw away.

WHAT IS ASSERTED. Not "the prefill runs" and not "the output looks fluent": the
logits from the batched prefill must match the token-by-token logits, and the
compressed entries written into the pool must match too, and decoding onward
from the seeded arena must keep matching. Prompt lengths straddle the window
size (128) and the compression ratios (4, 128) in both directions.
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
from tnd.models.deepseek_v4_paged_window import V4PagedWindow           # noqa: E402
from tnd.models.deepseek_v4_runner import V4ForCausalLM                 # noqa: E402

RATIOS = [0, 0, 4, 128, 0]
NL, DIM, HD, VOCAB, WIN, BS = 4, 64, 32, 64, 8, 128
COLS = 8

CFG = dict(
    compress_ratios=RATIOS, num_hidden_layers=NL, hidden_size=DIM,
    num_attention_heads=4, head_dim=HD, qk_rope_head_dim=8, q_lora_rank=32,
    o_lora_rank=8, o_groups=2, sliding_window=WIN, vocab_size=VOCAB,
    rope_theta=10000, compress_rope_theta=160000,
    rope_scaling={"original_max_position_embeddings": 65536, "factor": 16,
                  "beta_fast": 32, "beta_slow": 1},
    index_n_heads=4, index_head_dim=32, index_topk=512, n_routed_experts=4,
    num_experts_per_tok=2, moe_intermediate_size=64, num_hash_layers=0,
    n_shared_experts=1, scoring_func="sqrtsoftplus", routed_scaling_factor=1.5,
    swiglu_limit=10.0, hc_mult=4, hc_sinkhorn_iters=20, rms_norm_eps=1e-6,
    hc_eps=1e-6,
)


def _stack():
    torch.manual_seed(0)
    return V4ForCausalLM(types.SimpleNamespace(**CFG), max_seq_len=1024,
                         dtype=torch.float32).stack


def _rig(stack, n_blocks=64, trash=True):
    win = V4PagedWindow(NL, n_blocks, BS, HD, device="cpu", dtype=torch.float32)
    comps = {r: V4PagedCompressor(n, n_blocks + (1 if trash else 0), BS, r, HD, device="cpu",
                                  dtype=torch.float32, entry_dtype=torch.float32)
             for r, n in stack.ratio_counts.items() if r}
    if trash:
        # As the runner does: one extra block nothing reads, so the batched
        # prefill writes (write_entries_prefill_batched / seed_prefill_batched)
        # take their sync-free path in these tests too.
        for c in comps.values():
            c.trash_block = n_blocks
    row = torch.tensor([c + 1 for c in range(COLS)], dtype=torch.int32)
    return win, comps, row


def _slot(row, pos):
    return int(row[pos // BS]) * BS + pos % BS


def _rows(n_seq, n_blocks=64):
    """Disjoint block-table rows for ``n_seq`` sequences (COLS blocks each)."""
    if n_seq * COLS + 1 > n_blocks:
        raise ValueError(
            f"{n_seq} sequences x {COLS} blocks exceed the {n_blocks}-block "
            f"arena")
    return [torch.tensor([1 + b * COLS + c for c in range(COLS)],
                         dtype=torch.int32) for b in range(n_seq)]


def _batched_multi(stack, ids_list, lengths, n_after, rows):
    """The candidate: ONE batched prefill, then per-sequence decode.

    ``ids_list[b]`` is prompt ``b`` (length ``lengths[b]``), padded to the
    longest prompt in one ``[B, S]`` call with ``slots ``[B, S]`` -- each
    sequence addressed through its own disjoint block-table ``row``. Returns
    the logits at each VALID position plus the ``n_after`` decoded tokens, per
    sequence, and the shared arenas.
    """
    B = len(ids_list)
    S = max(lengths)
    win, comps, _ = _rig(stack)
    ids = torch.zeros(B, S, dtype=torch.long)
    slots = torch.zeros(B, S, dtype=torch.long)
    for b in range(B):
        ids[b, :lengths[b]] = torch.tensor(ids_list[b])
        for p in range(S):
            slots[b, p] = _slot(rows[b], p)
    logits, gen = [], []
    with torch.no_grad():
        pre = stack.prefill_paged(ids, win, torch.stack(rows), slots,
                                  comps=comps, lengths=lengths)
        for b in range(B):
            lb = [pre[b, i].clone() for i in range(lengths[b])]
            gb = [int(pre[b, lengths[b] - 1].argmax())]
            for k in range(n_after):
                pos = lengths[b] + k
                lg = stack.decode_step_paged(
                    torch.tensor([[gb[-1]]]), win, rows[b].view(1, -1),
                    torch.tensor([pos]), torch.tensor([_slot(rows[b], pos)]),
                    comps=comps)
                lb.append(lg[0, -1].clone())
                gb.append(int(lg[0, -1].argmax()))
            logits.append(lb)
            gen.append(gb)
    return logits, gen, comps, win


def _token_by_token(stack, ids, n_after):
    """The reference: every position through `decode_step_paged`."""
    win, comps, row = _rig(stack)
    logits, gen = [], []
    with torch.no_grad():
        for pos in range(len(ids) + n_after):
            t = ids[pos] if pos < len(ids) else gen[-1]
            lg = stack.decode_step_paged(
                torch.tensor([[t]]), win, row.view(1, -1),
                torch.tensor([pos]), torch.tensor([_slot(row, pos)]),
                comps=comps)
            logits.append(lg[0, -1].clone())
            if pos >= len(ids) - 1:
                gen.append(int(lg[0, -1].argmax()))
    return logits, gen, comps


def _batched(stack, ids, n_after):
    """The candidate: one prefill call, then decode."""
    win, comps, row = _rig(stack)
    s = len(ids)
    with torch.no_grad():
        slots = torch.tensor([_slot(row, p) for p in range(s)])
        pre = stack.prefill_paged(torch.tensor([ids]), win, row, slots,
                                  comps=comps)
        logits = [pre[0, i].clone() for i in range(s)]
        gen = [int(pre[0, -1].argmax())]
        for k in range(n_after):
            pos = s + k
            lg = stack.decode_step_paged(
                torch.tensor([[gen[-1]]]), win, row.view(1, -1),
                torch.tensor([pos]), torch.tensor([_slot(row, pos)]),
                comps=comps)
            logits.append(lg[0, -1].clone())
            gen.append(int(lg[0, -1].argmax()))
    return logits, gen, comps


class BatchedPrefillEqualsTokenByTokenTest(unittest.TestCase):

    def _check(self, s, n_after=6, tol=2e-4):
        stack = _stack()
        ids = [(i * 7 + 3) % VOCAB for i in range(s)]
        la, ga, ca = _token_by_token(stack, ids, n_after)
        lb, gb, cb = _batched(stack, ids, n_after)
        self.assertEqual(len(la), len(lb))
        for i, (a, b) in enumerate(zip(la, lb)):
            torch.testing.assert_close(
                b, a, rtol=tol, atol=tol,
                msg=lambda m, i=i, s=s: f"prompt len {s}, position {i}: {m}")
        self.assertEqual(ga, gb, f"prompt len {s}: generated tokens differ")
        for r in ca:
            torch.testing.assert_close(
                cb[r].entries, ca[r].entries, rtol=tol, atol=tol,
                msg=lambda m, r=r: f"ratio {r} entry pool differs: {m}")

    def test_shorter_than_one_csa_window(self):
        self._check(3)

    def test_exactly_one_csa_window(self):
        """s % ratio == 0 -- the boundary where the open window is empty."""
        self._check(4)

    def test_a_partial_window(self):
        self._check(7)

    def test_inside_the_sliding_window(self):
        self._check(8)

    def test_past_the_sliding_window(self):
        """Beyond `window_size` the compressed entries start being attended."""
        self._check(20)

    def test_straddling_a_block_boundary(self):
        self._check(BS + 5)

    def test_long_enough_for_an_hca_entry(self):
        """ratio 128 emits nothing until 128 tokens, so a shorter prompt leaves
        the HCA layer untested -- it would pass while attending nothing."""
        self._check(BS + 40)
        stack = _stack()
        ids = [(i * 7 + 3) % VOCAB for i in range(BS + 40)]
        _, _, comps = _batched(stack, ids, 2)
        self.assertGreater(float(comps[128].entries.abs().sum()), 0.0,
                           "no HCA entry was produced by the prefill")


def _chunked(stack, ids, split, n_after):
    """The candidate for a MID-SEQUENCE prefill: the prompt's first ``split``
    tokens through `prefill_paged` from 0, the rest through
    `prefill_paged(start_pos=split)` in one call, then decode."""
    win, comps, row = _rig(stack)
    s = len(ids)
    with torch.no_grad():
        slots = torch.tensor([_slot(row, p) for p in range(s)])
        pre = stack.prefill_paged(torch.tensor([ids[:split]]), win, row,
                                  slots[:split], comps=comps)
        rest = stack.prefill_paged(torch.tensor([ids[split:]]), win, row,
                                   slots[split:], comps=comps, start_pos=split)
        logits = [pre[0, i].clone() for i in range(split)]
        logits += [rest[0, i].clone() for i in range(s - split)]
        gen = [int(rest[0, -1].argmax())]
        for k in range(n_after):
            pos = s + k
            lg = stack.decode_step_paged(
                torch.tensor([[gen[-1]]]), win, row.view(1, -1),
                torch.tensor([pos]), torch.tensor([_slot(row, pos)]),
                comps=comps)
            logits.append(lg[0, -1].clone())
            gen.append(int(lg[0, -1].argmax()))
    return logits, gen, comps


class MidSequencePrefillEqualsTokenByTokenTest(unittest.TestCase):
    """`prefill_paged(start_pos=p)` -- the output replay after a preempt/resume,
    or chunk 2+ of a chunked prefill -- must equal feeding the same tokens one
    decode step at a time: the logits at every chunk position, the entries the
    chunk closes, the accumulators it leaves open (the next decode pools from
    them), and the tokens decoded afterwards."""

    def _check(self, s, split, n_after=6, tol=2e-4):
        stack = _stack()
        ids = [(i * 7 + 3) % VOCAB for i in range(s)]
        la, ga, ca = _token_by_token(stack, ids, n_after)
        lb, gb, cb = _chunked(stack, ids, split, n_after)
        self.assertEqual(len(la), len(lb))
        for i, (a, b) in enumerate(zip(la, lb)):
            torch.testing.assert_close(
                b, a, rtol=tol, atol=tol,
                msg=lambda m, i=i: f"len {s} split {split}, position {i}: {m}")
        self.assertEqual(ga, gb, f"len {s} split {split}: generated tokens differ")
        for r in ca:
            torch.testing.assert_close(
                cb[r].entries, ca[r].entries, rtol=tol, atol=tol,
                msg=lambda m, r=r: f"ratio {r} entry pool differs: {m}")
            # The open accumulators live in the block of the LAST token fed;
            # the copies left behind in earlier blocks by `carry_across` are
            # never read again, so only the live block is compared.
            live = int(_rig(stack)[2][(s + n_after - 1) // BS])
            for name in ("m", "l", "acc"):
                a_ = getattr(ca[r], name)[:, live]
                b_ = getattr(cb[r], name)[:, live]
                self.assertTrue(torch.equal(torch.isfinite(a_), torch.isfinite(b_)),
                                f"ratio {r} accumulator {name}: -inf pattern differs")
                fin = torch.isfinite(a_)
                torch.testing.assert_close(
                    b_[fin], a_[fin], rtol=tol, atol=tol,
                    msg=lambda m, r=r, n=name: f"ratio {r} open accumulator {n}: {m}")

    def test_chunk_inside_the_first_csa_window(self):
        self._check(3, 1)

    def test_chunk_closing_the_open_window(self):
        """split is not a multiple of the ratio: entry 1 is half-open at the
        boundary and the chunk finishes it, then closes several more."""
        self._check(20, 7)

    def test_chunk_starting_on_a_window_boundary(self):
        self._check(20, 8)

    def test_one_token_chunk(self):
        self._check(16, 15)

    def test_chunk_past_the_sliding_window(self):
        """Queries in the chunk read window rows from BEFORE the chunk through
        the block table, and compressed entries closed inside the chunk."""
        self._check(40, 9)

    def test_chunk_closing_an_hca_entry_across_a_block_boundary(self):
        """The 128-window closes inside the chunk and the chunk crosses from
        block 0 into block 1: the open accumulators move blocks once."""
        self._check(BS + 12, 100)

    def test_chunk_starting_in_the_second_block(self):
        self._check(BS + 40, BS + 5)

    def test_long_replay_after_a_long_prompt(self):
        """64 replayed tokens after a 300-token prompt: the shape a preempted
        request comes back with."""
        self._check(300 + 64, 300, n_after=2)

    def test_start_pos_takes_one_sequence(self):
        stack = _stack()
        win, comps, row = _rig(stack)
        with self.assertRaises(ValueError):
            stack.prefill_paged(torch.zeros(2, 3, dtype=torch.long), win,
                                torch.stack([row, row]), torch.zeros(2, 3, dtype=torch.long),
                                comps=comps, lengths=[3, 3], start_pos=4)


class MidSequencePooledEqualsTokenByTokenTest(MidSequencePrefillEqualsTokenByTokenTest):
    """The same proof with the compressor fed in one pass
    (``TND_V4_CONTEXT_POOLED=1``, `V4PagedCompressor.feed_chunk_pooled`):
    every case above, plus chunks long enough that pooling, the straddling
    entry and the per-block seeds all matter at once."""

    def setUp(self):
        patcher = mock.patch.dict(os.environ, {"TND_V4_CONTEXT_POOLED": "1"})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_long_chunk_from_a_block_boundary(self):
        """A prefix-cache hit's shape: the chunk starts on a block, crosses
        two more and closes an HCA entry at each crossing."""
        self._check(3 * BS + 40, BS, n_after=3)

    def test_long_chunk_from_inside_a_window(self):
        """Chunk 2 of a budget-split prompt: the start is off every window
        boundary, so 3 tokens go through `feed_chunk` and the rest pool."""
        self._check(2 * BS + 150, 301, n_after=3)

    def test_chunk_ending_on_a_block_boundary(self):
        self._check(3 * BS, BS + 4, n_after=3)

    def test_the_sequential_feed_is_not_used_from_a_window_boundary(self):
        """The one-pass path is really taken: from a window boundary,
        `feed_chunk` (entry by entry) is never called."""
        stack = _stack()
        ids = [(i * 7 + 3) % VOCAB for i in range(2 * BS + 10)]
        calls = []
        real = V4PagedCompressor.feed_chunk

        def spy(self_, *a, **kw):
            calls.append(int(a[3].shape[0]))
            return real(self_, *a, **kw)

        with mock.patch.object(V4PagedCompressor, "feed_chunk", spy):
            _chunked(stack, ids, BS, 1)
        self.assertEqual(calls, [], "the chunk was fed entry by entry")

    def test_an_unaligned_start_feeds_only_its_head_sequentially(self):
        stack = _stack()
        ids = [(i * 7 + 3) % VOCAB for i in range(2 * BS + 10)]
        calls = []
        real = V4PagedCompressor.feed_chunk

        def spy(self_, *a, **kw):
            calls.append((self_.ratio, int(a[3].shape[0])))
            return real(self_, *a, **kw)

        with mock.patch.object(V4PagedCompressor, "feed_chunk", spy):
            _chunked(stack, ids, 130, 1)
        # 130 -> next ratio-4 boundary is 132 (2 tokens), next ratio-128
        # boundary is 256 (126 tokens); everything after pools.
        self.assertTrue(calls)
        for ratio, n in calls:
            self.assertEqual(n, (-130) % ratio, f"ratio {ratio} fed {n} tokens sequentially")


class BatchedPrefillEqualsSerialPrefillTest(unittest.TestCase):
    """The batched arm of `prefill_paged` must equal every prompt run through
    the serial oracle -- the logits at VALID positions, the decode tokens that
    follow, AND the arenas each sequence leaves behind. With disjoint block
    tables, sequence ``b``'s window KV, entry pool and open-window
    accumulators in the batch must match a fresh serial arena for the same
    prompt -- that is what proves the pad rows never bled across.

    The comparison is row-slice-wise: the batch's rig gives each sequence
    blocks ``[1+8b, 9+8b)`` while the serial ``_rig`` always uses ``[1, 9)``;
    the values at those blocks are what must agree."""

    def _check(self, lengths, n_after=4, tol=2e-4):
        stack = _stack()
        rows = _rows(len(lengths))
        ids_list = [[(i * 7 + 3 + b * 11) % VOCAB for i in range(L)]
                    for b, L in enumerate(lengths)]
        lb, gb, cb, _ = _batched_multi(stack, ids_list, lengths, n_after, rows)
        for b in range(len(lengths)):
            la, ga, ca = _token_by_token(stack, ids_list[b], n_after)
            self.assertEqual(len(la), len(lb[b]),
                             f"seq {b}: {len(lb[b])} batched logits vs "
                             f"{len(la)} oracle logits")
            for i, (a, x) in enumerate(zip(la, lb[b])):
                torch.testing.assert_close(
                    x, a, rtol=tol, atol=tol,
                    msg=lambda m, b=b, i=i: f"seq {b} len {lengths[b]}, "
                                            f"position {i}: {m}")
            self.assertEqual(ga, gb[b], f"seq {b} len {lengths[b]}: "
                                        f"generated tokens differ")
            lo_b, lo_s = 1 + 8 * b, 1
            hi_b = lo_b + COLS
            for r in ca:
                torch.testing.assert_close(
                    cb[r].entries[:, lo_b:hi_b], ca[r].entries[:, lo_s:lo_s + COLS],
                    rtol=tol, atol=tol,
                    msg=lambda m, r=r, b=b: f"seq {b} ratio {r} entry pool "
                                            f"differs: {m}")
                # Accumulators: only the block holding the OPEN entries can
                # carry state into the next decode step. A (serial or batched)
                # PREFILL seeds the open windows at the last token's block and
                # never touches the rings of closed blocks -- those stay at
                # the initial -inf. The token-by-token oracle leaves stale
                # finite history there, so comparing every block would report
                # a difference that no future decode can ever observe. Compare
                # the block the next decode step reads.
                end = lengths[b] + n_after - 1
                blk = end // BS
                bblk, sblk = 1 + 8 * b + blk, 1 + blk
                for buf in ("m", "l", "acc"):
                    torch.testing.assert_close(
                        getattr(cb[r], buf)[:, bblk],
                        getattr(ca[r], buf)[:, sblk],
                        rtol=tol, atol=tol,
                        msg=lambda m, r=r, b=b, buf=buf:
                            f"seq {b} ratio {r} accumulator {buf} at the open "
                            f"entry block differs: {m}")

    def test_batched_uniform_lengths(self):
        """Equal-length prompts: the padded batch degenerates to no padding,
        but still exercises the lengths path end to end."""
        self._check([20, 20, 20])

    def test_batched_ragged_lengths(self):
        """Unequal prompts straddling the window (8) and both compression
        ratios (4, 128) in both directions: 3 is below one CSA window, 7 a
        partial one, 20 past the window with CSA entries attended, and 168
        closes the first HCA entry."""
        self._check([3, 7, 20, 168])

    def _disjoint(self, lengths):
        """The arenas of a ragged batch are exactly the serial arenas, block
        by block: no sequence's pads or neighbours wrote any slot it does not
        own. Checked against the serial PREFILL (not the token loop) so the
        window pool comparison covers every valid token of every prompt."""
        stack = _stack()
        rows = _rows(len(lengths))
        B, S = len(lengths), max(lengths)
        ids_list = [[(i * 7 + 3 + b * 11) % VOCAB for i in range(L)]
                    for b, L in enumerate(lengths)]
        ids = torch.zeros(B, S, dtype=torch.long)
        slots = torch.zeros(B, S, dtype=torch.long)
        for b in range(B):
            ids[b, :lengths[b]] = torch.tensor(ids_list[b])
            for p in range(S):
                slots[b, p] = _slot(rows[b], p)
        win_b, comps_b, _ = _rig(stack)
        with torch.no_grad():
            pre = stack.prefill_paged(ids, win_b, torch.stack(rows), slots,
                                      comps=comps_b, lengths=lengths)
        for b in range(B):
            s = _stack()
            win_s, comps_s, row_s = _rig(s)
            slots_s = torch.tensor([_slot(row_s, p)
                                    for p in range(lengths[b])])
            with torch.no_grad():
                s.prefill_paged(torch.tensor([ids_list[b]]), win_s, row_s,
                                slots_s, comps=comps_s)
            b_slots = slots[b, :lengths[b]]
            for li in range(NL):
                torch.testing.assert_close(
                    win_b.read_slots(li, b_slots), win_s.read_slots(li, slots_s),
                    rtol=2e-4, atol=2e-4,
                    msg=lambda m, li=li, b=b:
                        f"seq {b} window pool layer {li} differs: {m}")
            lo_b, lo_s = 1 + 8 * b, 1
            hi_b = lo_b + COLS
            for r in comps_s:
                torch.testing.assert_close(
                    comps_b[r].entries[:, lo_b:hi_b],
                    comps_s[r].entries[:, lo_s:lo_s + COLS],
                    rtol=2e-4, atol=2e-4,
                    msg=lambda m, r=r, b=b: f"seq {b} ratio {r} entry pool "
                                            f"differs: {m}")
                for buf in ("m", "l", "acc"):
                    torch.testing.assert_close(
                        getattr(comps_b[r], buf)[:, lo_b:hi_b],
                        getattr(comps_s[r], buf)[:, lo_s:lo_s + COLS],
                        rtol=2e-4, atol=2e-4,
                        msg=lambda m, r=r, b=b, buf=buf:
                            f"seq {b} ratio {r} accumulator {buf} differs: {m}")
            # Decoding onward from the BATCHED arena must still match the
            # token-by-token oracle.
            la, ga, _ = _token_by_token(stack, ids_list[b], 3)
            with torch.no_grad():
                gen = [int(pre[b, lengths[b] - 1].argmax())]
                for k in range(3):
                    pos = lengths[b] + k
                    lg = stack.decode_step_paged(
                        torch.tensor([[gen[-1]]]), win_b, rows[b].view(1, -1),
                        torch.tensor([pos]),
                        torch.tensor([_slot(rows[b], pos)]), comps=comps_b)
                    torch.testing.assert_close(
                        lg[0, -1], la[len(ids_list[b]) + k],
                        rtol=2e-4, atol=2e-4,
                        msg=lambda m, b=b, k=k:
                            f"seq {b} decode step {k}: {m}")
                    gen.append(int(lg[0, -1].argmax()))
            self.assertEqual(ga, gen, f"seq {b}: decode tokens differ after "
                                      f"a batched prefill")

    def test_batched_arena_disjointness(self):
        self._disjoint([7, 20, 168])

    def test_batched_interior_block_seeds(self):
        """Prompts spanning more than one block (BS = 128): every interior
        block end e must leave entry e // ratio's first half open in the block
        of token e-1 -- `seed_prefill`'s per-block seed (PR #766), which the
        batched path lacked until 2026-09-16. 130: the open window itself starts
        at the block end 128; 300: two interior ends (128, 256); 257: one
        interior end and a one-token tail in the third block."""
        self._disjoint([130, 300, 257])


class PrefillWritesTheArenaTest(unittest.TestCase):

    def test_the_window_holds_every_prompt_token(self):
        stack = _stack()
        win, comps, row = _rig(stack)
        s = 20
        ids = list(range(s))
        slots = torch.tensor([_slot(row, p) for p in range(s)])
        with torch.no_grad():
            stack.prefill_paged(torch.tensor([ids]), win, row, slots, comps=comps)
        for li in range(NL):
            wrote = win.read_slots(li, slots)
            self.assertGreater(float(wrote.abs().sum()), 0.0,
                               f"layer {li} wrote no window KV")

    def test_batch_validation(self):
        """The legacy contract -- a batch WITHOUT `lengths` is refused, because
        without a pad boundary there is nothing that makes a ragged batch
        well-defined -- and the batched arm refuses malformed new arguments
        instead of guessing."""
        stack = _stack()
        win, comps, row = _rig(stack)
        row2 = row + COLS
        with self.assertRaises(ValueError) as cm:
            stack.prefill_paged(torch.zeros(2, 4, dtype=torch.long), win, row,
                                torch.zeros(4, dtype=torch.long), comps=comps)
        self.assertIn("one sequence", str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            stack.prefill_paged(torch.zeros(2, 4, dtype=torch.long), win,
                                torch.stack([row, row2]),
                                torch.zeros(2, 4, dtype=torch.long),
                                comps=comps, lengths=[3, 3, 3])
        self.assertIn("lengths", str(cm.exception))
        # B=0 must fail with a clear ValueError, not a reduction RuntimeError:
        # `length_t.max()` over an empty tensor raises deep inside (review
        # must-fix, 2026-09-08).
        with self.assertRaises(ValueError) as cm:
            stack.prefill_paged(torch.zeros(0, 4, dtype=torch.long), win, row,
                                torch.zeros(0, 4, dtype=torch.long),
                                comps=comps, lengths=[])
        self.assertIn("B >= 1", str(cm.exception))

    def test_it_is_one_call_not_s_calls(self):
        """The property the change exists for."""
        stack = _stack()
        win, comps, row = _rig(stack)
        calls = []
        orig = stack.blocks[0].attn.forward
        stack.blocks[0].attn.forward = (
            lambda *a, _o=orig, **kw: (calls.append(1), _o(*a, **kw))[1])
        s = 32
        slots = torch.tensor([_slot(row, p) for p in range(s)])
        with torch.no_grad():
            stack.prefill_paged(torch.tensor([list(range(s))]), win, row, slots,
                                comps=comps)
        self.assertEqual(1, len(calls),
                         f"layer 0 attention ran {len(calls)} times for {s} "
                         f"tokens; a batched prefill runs it once")


if __name__ == "__main__":
    unittest.main(verbosity=2)
