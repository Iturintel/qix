"""Prefix-block sharing is copy-on-write: a suffix prefill that resumes a
cached prefix READS the shared blocks and never REWRITES them -- rings
included -- and a batched producer leaves the carry state a token-by-token
prefill would, at EVERY block boundary, so the first suffix to resume at an
interior cut finds it.

The contract under test (python/tnd/models/deepseek_v4_paged_compressor.py):

  A. NO destructive resets. ``close_straddling_entry`` and ``seed_prefill``'s
     ``start_pos and cutoff == 0`` straddle branch used to wipe the shared
     prefix block's whole ring after carrying it (``for ring in
     range(coff): reset_slot(src, ring)``). Both loops are gone:
     ``carry_across`` is a plain copy, so the source block keeps its state
     and the prefix owner's next decode is untouched.

  B. ``seed_prefill`` seeds PER-BLOCK. For every full block end ``e`` (a
     multiple of block_size) strictly inside the prefill span, block(e-1)'s
     ring gets a fresh open accumulator for entry ``e // ratio`` pooled from
     window ``[e-ratio, e)``'s FIRST-half dims -- exactly where the
     token-by-token oracle leaves it. The old seed touched only the LAST
     token's block, so a one-shot prefill left interior blocks' rings empty
     and the first interior-cut suffix carried nothing.

  C. ``_assert_carried_state``: carrying from a shared prefix block whose
     ring slot ``l <= 0`` (a block never seeded) raises a loud ValueError
     instead of silently pooling half a window.

The indexer lane (``comp._indexer_lane``) inherits both methods, so one
change covers the KV and indexer lanes; T5 pins the lane side.

T2 is the 75M-TPM agentic shape (bench_server.py --gates 75m; docs/plans/
2026-09-02-deepseek-v4-flash-75m-tpm-8xb300.md: 75M billed TPM, ISL:OSL
29:1): agentic traffic is long shared prefixes with many requests resuming
at INTERIOR, block-aligned cuts. The pre-fix producer never wrote the
interior block's ring, so the FIRST such suffix recomputed entry j0 from
half its window -- every agentic cache hit, silently.

Test inventory:
  T1 SharedPrefixMultiSuffixTest  -- two suffixes, one prefix: EACH tail's
                                    entry j0 + logits equal its OWN one-shot
                                    full prefill (convergence on the oracle;
                                    cross-sharer entry equality is forced by
                                    shared inputs, never asserted)
  T2 InteriorCutParityTest        -- one-shot, then interior-cut suffix on
                                    the SAME arenas: entry j0 + logits match
  T3 OwnerDecodeUnchangedTest     -- the prefix owner's decode trajectory is
                                    unchanged by a sharer's suffix prefill
  T4 ShortSuffixNonDestructionTest-- s < ratio leaves the shared ring
                                    byte-identical (direct seed_prefill)
  T5 IndexerLaneNonDestructionTest-- the lane's pool rows / coverage / ring
                                    over the shared prefix are untouched
  T6 ReuseAndHardeningTest        -- a fresh sequence in a ring-dirty block
                                    matches a no-history control, both at a
                                    position-0 restart and entering the
                                    reused block at a non-zero block-interior
                                    span; a carry from a never-seeded block
                                    raises

Modelled on tests/test_v4_prefix_cache.py and tests/test_v4_indexer_paged.py
(same stack, same arenas, same tolerances).
"""
from __future__ import annotations

import os
import sys
import types
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch                                                            # noqa: E402

from tnd.models.deepseek_v4_paged_compressor import V4PagedCompressor   # noqa: E402
from tnd.models.deepseek_v4_paged_window import V4PagedWindow           # noqa: E402
from tnd.models.deepseek_v4_runner import V4ForCausalLM                 # noqa: E402

# Same small config as tests/test_v4_prefix_cache.py.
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

N_PROMPT = 256
CUT = 128
TOL = 2e-4  # the parity tolerance test_v4_prefill_paged.py uses
R4 = 4                    # the CSA (overlap) ratio -- the straddling one
J0 = CUT // R4            # entry 32: prefix window 31's :d + suffix window 32's d:


def _stack():
    torch.manual_seed(0)
    return V4ForCausalLM(types.SimpleNamespace(**CFG), max_seq_len=1024,
                         dtype=torch.float32).stack


def _rig(stack, n_blocks=64):
    win = V4PagedWindow(NL, n_blocks, BS, HD, device="cpu", dtype=torch.float32)
    comps = {r: V4PagedCompressor(n, n_blocks, BS, r, HD, device="cpu",
                                  dtype=torch.float32, entry_dtype=torch.float32)
             for r, n in stack.ratio_counts.items() if r}
    row = torch.tensor([c + 1 for c in range(COLS)], dtype=torch.int32)
    return win, comps, row


def _row(blocks):
    return torch.tensor(list(blocks), dtype=torch.int32)


def _slot(row, pos):
    return int(row[pos // BS]) * BS + pos % BS


def _slots(row, positions):
    return torch.tensor([_slot(row, p) for p in positions], dtype=torch.long)


def _ids(n):
    return [(i * 7 + 3) % VOCAB for i in range(n)]


def _decode_one(stack, win, comps, row, token, pos):
    """One decode step at absolute position ``pos``; returns its logits."""
    lg = stack.decode_step_paged(
        torch.tensor([[token]]), win, row.view(1, -1),
        torch.tensor([pos]), torch.tensor([_slot(row, pos)]),
        comps=comps)
    return lg[0, -1].clone()


def _entry(comp, brow, j):
    """The stored pool value of entry ``j``, via the sequence's block row."""
    bi = (j * comp.ratio) // comp.block_size
    return comp.entries[:, int(brow[bi]), j % comp.entries_per_block].clone()


def _prefix(stack, win, comps, row, ids, n):
    """One-shot prefill of ``ids[:n]`` at position 0 on ``row``."""
    with torch.no_grad():
        return stack.prefill_paged(torch.tensor([ids[:n]]), win, row,
                                   _slots(row, range(n)), comps=comps)


def _suffix(stack, win, comps, row, tail, start):
    """Suffix prefill of ``tail`` at absolute position ``start`` on ``row``."""
    end = start + len(tail)
    with torch.no_grad():
        return stack.prefill_paged(torch.tensor([tail]), win, row,
                                   _slots(row, range(start, end)),
                                   comps=comps, start_pos=start)


# Block-table rows. The owner's prefix (positions 0..CUT-1) lives in block 1
# (block index 0 of every row below); the sharers reuse that block for the
# prefix and own a FRESH block for the suffix (block index 1).
OWNER = _row(range(1, COLS + 1))                    # blocks 1..8
SHARER_A = _row([1, 9, 10, 11, 12, 13, 14, 15])     # own tail block 9
SHARER_B = _row([1, 16, 17, 18, 19, 20, 21, 22])    # own tail block 16


def _alt_tail(n, keep=R4):
    """A different tail stream sharing its first ``keep`` tokens with the
    owner's, so the straddling window at the cut pools the same slots."""
    base = _ids(N_PROMPT)[CUT:]
    return base[:keep] + [(i * 11 + 5) % VOCAB for i in range(n - keep)]


class SharedPrefixMultiSuffixTest(unittest.TestCase):
    """T1: two suffixes with different tails over the SAME prefix blocks.

    The honest contract is CONVERGENCE ON THE ORACLE, not cross-sharer
    equality. Entry J0 = prefix window J0-1's first-half dims (carried from
    the shared ring) + the suffix's own first window's second-half dims.
    Whatever the first suffix's tail is, sharing its first R4 tokens with
    the owner's forces entry J0's inputs to be identical for both sharers
    -- so a broken or intact carry moves BOTH entries together and their
    equality proves nothing. The load-bearing assertions are therefore
    against one-shot oracles: each suffix's entry J0 AND its logits must
    equal a full prefill of prefix + that tail on a fresh rig.

    The tails are fully different past the shared straddling window, and
    suffix B runs AFTER A over the same arenas: B's carry must find the
    ring in the state A's carry left it -- the non-destructive multi-sharer
    contract -- not the state of a single isolated suffix."""

    def test_each_suffix_matches_its_own_one_shot_prefill(self):
        stack = _stack()
        ids = _ids(N_PROMPT)
        win, comps, _ = _rig(stack)
        _prefix(stack, win, comps, OWNER, ids, CUT)
        # Suffix A: the owner's tail, on a sharer-style row (shared block 1
        # for the prefix, own block 9 for positions CUT..).
        suf_a = _suffix(stack, win, comps, SHARER_A, ids[CUT:], CUT)
        ent_a = _entry(comps[R4], SHARER_A, J0)
        # Suffix B: same straddling window at the cut (the carry is what
        # makes it share the prefix's first-half dims), a fully different
        # tail after it -- past position CUT+R4-1 no token matches A's, so
        # any signal B leaves in the arenas is provably its own.
        tail_b = _alt_tail(N_PROMPT - CUT)
        suf_b = _suffix(stack, win, comps, SHARER_B, tail_b, CUT)
        ent_b = _entry(comps[R4], SHARER_B, J0)
        # Oracle A: a one-shot full prefill of prefix + A's tail.
        win_o, comps_o, row_o = _rig(stack)
        full_a = _prefix(stack, win_o, comps_o, row_o, ids, N_PROMPT)
        torch.testing.assert_close(
            suf_a[0], full_a[0, CUT:], rtol=TOL, atol=TOL,
            msg=lambda m: f"suffix A's logits differ from the one-shot full "
                          f"prefill's at positions {CUT}..{N_PROMPT - 1}: {m}")
        torch.testing.assert_close(
            ent_a, _entry(comps_o[R4], row_o, J0), rtol=TOL, atol=TOL,
            msg=lambda m: f"suffix A's entry {J0} pooled via the shared "
                          f"prefix differs from the one-shot full "
                          f"prefill's: {m}")
        # Oracle B: a one-shot full prefill of prefix + B's tail.
        win_o2, comps_o2, row_o2 = _rig(stack)
        full_b = _prefix(stack, win_o2, comps_o2, row_o2,
                         ids[:CUT] + tail_b, N_PROMPT)
        torch.testing.assert_close(
            suf_b[0], full_b[0, CUT:], rtol=TOL, atol=TOL,
            msg=lambda m: f"suffix B's logits differ from the one-shot full "
                          f"prefill's at positions {CUT}..{N_PROMPT - 1}: {m}")
        torch.testing.assert_close(
            ent_b, _entry(comps_o2[R4], row_o2, J0), rtol=TOL, atol=TOL,
            msg=lambda m: f"suffix B's entry {J0} pooled via the shared "
                          f"prefix differs from the one-shot full "
                          f"prefill's: {m}")


class InteriorCutParityTest(unittest.TestCase):
    """T2 -- decisive interior-cut parity; the 75M-TPM agentic shape.

    The engagement target is 75M billed TPM at ISL:OSL 29:1
    (bench_server.py --gates 75m): agentic traffic is long shared prefixes
    with many requests resuming at INTERIOR, block-aligned cuts. This test
    is that shape in miniature: a one-shot 256-token prefill spans two
    blocks, and the suffix resumes at the interior boundary CUT -- carrying
    from block(cut-1), whose ring the producer's batched seed must have
    written at the block end (contract B).

    This is the test that failed pre-fix: the batched seed touched only the
    LAST token's block, so block(cut-1)'s ring was empty and the suffix
    recomputed entry J0 from half its window."""

    def test_interior_suffix_matches_the_one_shot(self):
        stack = _stack()
        ids = _ids(N_PROMPT)
        win, comps, row = _rig(stack)
        one = _prefix(stack, win, comps, row, ids, N_PROMPT)
        ent_one = _entry(comps[R4], row, J0)
        # The suffix re-prefills positions CUT.. on the SAME arenas and the
        # SAME row: entry J0 straddles the cut, so it is recomputed by
        # carrying block(cut-1)'s ring and closing it with the suffix's
        # first window.
        suf = _suffix(stack, win, comps, row, ids[CUT:], CUT)
        torch.testing.assert_close(
            _entry(comps[R4], row, J0), ent_one, rtol=TOL, atol=TOL,
            msg=lambda m: f"entry {J0} recomputed by the interior-cut "
                          f"suffix differs from the one-shot prefill's: {m}")
        torch.testing.assert_close(
            suf[0], one[0, CUT:], rtol=TOL, atol=TOL,
            msg=lambda m: f"interior-cut suffix logits differ from the "
                          f"one-shot's at positions {CUT}..{N_PROMPT - 1}: "
                          f"{m}")


class OwnerDecodeUnchangedTest(unittest.TestCase):
    """T3: a sharer's suffix prefill must not perturb the prefix OWNER.

    The owner's decode at position CUT carries block(cut-1)'s ring into its
    next block -- the very ring the pre-fix sharer wiped after carrying it
    away. The corruption surfaces when the owner's straddling entry closes
    (position CUT+ratio-1) and is read from CUT+ratio on, so a trajectory
    of decode steps is compared, not just the first."""

    def test_owner_decode_after_sharer_suffix(self):
        stack = _stack()
        ids = _ids(N_PROMPT)
        K = 8
        tail = [(i * 11 + 5) % VOCAB for i in range(N_PROMPT - CUT)]

        def run_owner(with_sharer):
            win, comps, _ = _rig(stack)
            _prefix(stack, win, comps, OWNER, ids, CUT)
            if with_sharer:
                _suffix(stack, win, comps, SHARER_A, tail, CUT)
            with torch.no_grad():
                return [_decode_one(stack, win, comps, OWNER, t, CUT + k)
                        for k, t in enumerate(ids[CUT:CUT + K])]

        alone = run_owner(False)
        after = run_owner(True)
        for k in range(K):
            torch.testing.assert_close(
                after[k], alone[k], rtol=TOL, atol=TOL,
                msg=lambda m, k=k: f"owner decode at position {CUT + k} "
                                   f"changed because a sharer prefilled a "
                                   f"suffix over the shared prefix: {m}")


class ShortSuffixNonDestructionTest(unittest.TestCase):
    """T4: a short suffix (s < ratio) must not clear the shared ring.

    seed_prefill's straddle branch (``start_pos and cutoff == 0``) carries
    the shared block's ring into the suffix's own block and continues the
    straddling entry there; it used to reset the SOURCE block's whole ring
    after the carry. Called directly on the compressor because the stack
    path refuses s < ratio earlier (close_straddling_entry needs
    s >= ratio to close the straddling entry)."""

    def test_short_suffix_leaves_shared_ring_byte_identical(self):
        stack = _stack()
        ids = _ids(N_PROMPT)
        layer_row = 0                    # one CSA layer in this config
        for s in (1, 2, 3):
            with self.subTest(s=s):
                win, comps, _ = _rig(stack)
                comp = comps[R4]
                _prefix(stack, win, comps, OWNER, ids, CUT)
                shared = int(OWNER[0])   # block 1: the cached prefix block
                pre = (comp.m[:, shared].clone(), comp.l[:, shared].clone(),
                       comp.acc[:, shared].clone())
                torch.manual_seed(123 + s)
                kv = torch.randn(s, comp.coff * HD)
                score = torch.randn(s, comp.coff * HD)
                ape = torch.randn(comp.ratio, comp.coff * HD)
                comp.seed_prefill(layer_row, SHARER_A, kv, score, ape, s,
                                  start_pos=CUT)
                for name, was in zip(("m", "l", "acc"), pre):
                    torch.testing.assert_close(
                        getattr(comp, name)[:, shared], was, rtol=0, atol=0,
                        msg=lambda m, s=s, name=name:
                            f"seed_prefill(s={s}) rewrote the shared prefix "
                            f"block's ring {name}: {m}")


class IndexerLaneNonDestructionTest(unittest.TestCase):
    """T5: the indexer lane inherits the straddle/seed methods -- one change,
    both lanes -- so the lane side is pinned separately: a sharer's suffix
    prefill must not rewrite the shared prefix's indexer pool rows, its
    coverage bits, or its ring."""

    def test_lane_leaves_shared_prefix_intact(self):
        stack = _stack()
        ids = _ids(N_PROMPT)
        win, comps, _ = _rig(stack)
        comp = comps[R4]
        _prefix(stack, win, comps, OWNER, ids, CUT)
        lane = comp.indexer_lane
        self.assertIsNotNone(
            lane, "the prefix prefill must have created the indexer lane")
        shared = OWNER[: CUT // BS].long()          # block 1
        self.assertTrue(bool(lane._indexer_keyed[shared].all()),
                        "the prefix prefill must have keyed the shared block")
        ent_pre = lane.entries[:, shared].clone()
        keyed_pre = lane._indexer_keyed[shared].clone()
        ring_pre = (lane.m[:, shared].clone(), lane.l[:, shared].clone(),
                    lane.acc[:, shared].clone())
        _suffix(stack, win, comps, SHARER_A,
                [(i * 11 + 5) % VOCAB for i in range(N_PROMPT - CUT)], CUT)
        torch.testing.assert_close(
            lane.entries[:, shared], ent_pre, rtol=0, atol=0,
            msg=lambda m: f"the sharer rewrote the shared prefix's indexer "
                          f"pool rows: {m}")
        self.assertTrue(
            torch.equal(lane._indexer_keyed[shared], keyed_pre),
            "the sharer changed the shared prefix blocks' indexer coverage")
        for name, was in zip(("m", "l", "acc"), ring_pre):
            torch.testing.assert_close(
                getattr(lane, name)[:, shared], was, rtol=0, atol=0,
                msg=lambda m, name=name: f"the sharer rewrote the shared "
                                         f"prefix block's lane ring {name}: "
                                         f"{m}")


class ReuseAndHardeningTest(unittest.TestCase):
    """T6: dirty rings must be harmless to a fresh sequence (block reuse),
    and a carry from a genuinely-empty block must fail loudly (hardening).

    Two reuse shapes: a position-0 restart into a dirty block -- whose own
    first block resets every ring slot it goes on to read -- and a fresh
    sequence entering the dirty block at a NON-ZERO, block-interior span,
    where the previous owner's per-block seed, closed entries and window
    rows sit in exactly the slots the newcomer reads, and only
    content-addressing (every write landing before any read of the same
    slot) keeps them out of its outputs."""

    def test_fresh_sequence_in_dirty_block_matches_no_history(self):
        stack = _stack()
        ids = _ids(N_PROMPT)
        # Long enough to close CSA entries, short enough to stay in ONE
        # block -- the reused block is the whole story.
        fresh_ids = [(i * 13 + 7) % VOCAB for i in range(16)]
        # Dirty rig: a one-shot 256-token prefill leaves block 1's ring
        # seeded by the per-block seed (contract B); a FRESH position-0
        # sequence is then allocated into that very block.
        win, comps, _ = _rig(stack)
        _prefix(stack, win, comps, OWNER, ids, N_PROMPT)
        dirty = _prefix(stack, win, comps, SHARER_A, fresh_ids,
                        len(fresh_ids))
        # Control: identical block ids, identical prompt, no history.
        win_c, comps_c, _ = _rig(stack)
        clean = _prefix(stack, win_c, comps_c, SHARER_A, fresh_ids,
                        len(fresh_ids))
        torch.testing.assert_close(
            dirty[0], clean[0], rtol=TOL, atol=TOL,
            msg=lambda m: f"a fresh sequence in a ring-dirty block produced "
                          f"different logits than a no-history control: {m}")
        blk = int(SHARER_A[0])
        n_closed = len(fresh_ids) // R4
        torch.testing.assert_close(
            comps[R4].entries[:, blk, :n_closed],
            comps_c[R4].entries[:, blk, :n_closed], rtol=TOL, atol=TOL,
            msg=lambda m: f"a fresh sequence in a ring-dirty block produced "
                          f"a different first entry than a no-history "
                          f"control: {m}")
        for r, c in comps.items():
            for name in ("m", "l", "acc"):
                torch.testing.assert_close(
                    getattr(c, name)[:, blk],
                    getattr(comps_c[r], name)[:, blk], rtol=TOL, atol=TOL,
                    msg=lambda m, r=r, name=name: f"ratio {r} ring {name} in "
                          f"the reused block differs from the no-history "
                          f"control's: {m}")

    def test_block_interior_entry_into_reused_dirty_block(self):
        """A regression net for reuse (CowReview finding 7), recorded as
        MITIGATED-BY-CONSTRUCTION rather than test-proven. Verified against
        the REAL pre-fix tree (worktree at 9d1eeb43, this file copied in):
        of the 8 tests, T1/T2/T3/T4/T5 FAIL pre-fix (the proven
        discriminators — T1's multi-sharer entry-J0 diff 3.78) while BOTH
        reuse tests pass, because a one-shot prefill writes every slot it
        later reads in the reused block (seed's j/j+1 resets, pool writes,
        window rows) — the pre-fix corruption is invisible to this shape.
        What this test pins is that the fix did not OPEN a new reuse hazard:
        the newcomer's outputs and the reused block's post-state still match
        an all-clean control. Stale-but-unread pool offsets (4..31 of the
        reused block) are excluded from the entry comparison: nothing in the
        newcomer's read set touches them.
        """
        stack = _stack()
        # Previous owner: one-shot 256 tokens -- dirties blocks 1 AND 2
        # (entries 32..63, ring slots, window rows in block 2).
        win, comps, _ = _rig(stack)
        _prefix(stack, win, comps, OWNER, _ids(N_PROMPT), N_PROMPT)
        # Newcomer: 144 tokens -- first block CLEAN (5), second block the
        # OWNER-DIRTIED block 2, entered at position BS=128, ending interior.
        fresh_ids = [(i * 13 + 7) % VOCAB for i in range(144)]
        dirty_row = _row([5, 2, 7, 8, 9, 10, 11, 12])
        # Control: identical prompt, identical geometry, all-clean blocks.
        clean_row = _row([5, 6, 7, 8, 9, 10, 11, 12])
        win_c, comps_c, _ = _rig(stack)
        with torch.no_grad():
            dirty = stack.prefill_paged(torch.tensor([fresh_ids]), win,
                                        dirty_row,
                                        _slots(dirty_row, range(144)),
                                        comps=comps)
            clean = stack.prefill_paged(torch.tensor([fresh_ids]), win_c,
                                        clean_row,
                                        _slots(clean_row, range(144)),
                                        comps=comps_c)
        torch.testing.assert_close(
            dirty[0], clean[0], rtol=TOL, atol=TOL,
            msg=lambda m: f"a block-interior entry into a ring-dirty reused "
                          f"block changed the prefill logits vs the "
                          f"all-clean control: {m}")
        # The read set the newcomer's attention used: compressed entries it
        # closed in the reused block (R4 offsets 0..3 = entries 32..35).
        torch.testing.assert_close(
            comps[R4].entries[:, 2, :4], comps_c[R4].entries[:, 6, :4],
            rtol=TOL, atol=TOL,
            msg=lambda m: f"entries the newcomer closed in the reused dirty "
                          f"block differ from the clean control's: {m}")
        # The ring slots it opened in the reused block (seed's j/j+1 opens
        # both) must be its own content-addressed values, not the owner's.
        for r, c in comps.items():
            for name in ("m", "l", "acc"):
                torch.testing.assert_close(
                    getattr(c, name)[:, 2], getattr(comps_c[r], name)[:, 6],
                    rtol=TOL, atol=TOL,
                    msg=lambda m, r=r, name=name: f"ratio {r} ring {name} in "
                          f"the reused dirty block differs from the clean "
                          f"control's: {m}")
        # Window rows the newcomer wrote into the reused block (128..143).
        torch.testing.assert_close(
            win.read_slots(slice(None), slice(int(dirty_row[1]) * BS, int(dirty_row[1]) * BS + 16)),
            win_c.read_slots(slice(None), slice(int(clean_row[1]) * BS, int(clean_row[1]) * BS + 16)),
            rtol=TOL, atol=TOL,
            msg=lambda m: f"window rows the newcomer wrote in the reused "
                          f"dirty block differ from the control's: {m}")
        # Decode onward from the interior end -- the plan reads the reused
        # block's ring and gathers its entries; any staleness surfaces here.
        nxt = int(dirty[0, -1].argmax())
        for step in range(4):
            pos = 144 + step
            d = _decode_one(stack, win, comps, dirty_row, nxt, pos)
            c = _decode_one(stack, win_c, comps_c, clean_row, nxt, pos)
            torch.testing.assert_close(
                d, c, rtol=TOL, atol=TOL,
                msg=lambda m, pos=pos: f"decode at position {pos} reading "
                      f"the reused dirty block differs from the clean "
                      f"control's: {m}")
            nxt = int(d.argmax())

    def test_carry_from_never_seeded_block_raises(self):
        stack = _stack()
        win, comps, _ = _rig(stack)     # NO prefill: every ring is empty
        comp = comps[R4]
        torch.manual_seed(321)
        kv = torch.randn(CUT, comp.coff * HD)
        score = torch.randn(CUT, comp.coff * HD)
        ape = torch.randn(comp.ratio, comp.coff * HD)
        with self.assertRaises(ValueError) as cm:
            comp.close_straddling_entry(0, OWNER, CUT, kv, score, ape)
        self.assertIn(
            "no open accumulator", str(cm.exception),
            f"carrying from a never-seeded block must fail loudly, got: "
            f"{cm.exception!r}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
