"""The persisted lightning-indexer arena lifts the index_topk ceiling.

Phase 2e (docs/plans/Roughdraft-2026-09-11-v4-indexer-arena-storage.md): every
ratio-4 (CSA) KV entry gets its indexer's scoring key persisted alongside it,
addressed by the SAME block/entry math, so a sequence whose closed-entry count
passes ``index_topk`` can still SELECT its top-k blocks instead of silently
attending the oldest ones (decode) or raising (suffix prefill).

    V4PagedCompressor.indexer_entries
        [n_csa_layers, num_blocks, entries_per_block, index_head_dim]

    None until the first write; then the indexer lane's entry pool, with the
    lane's dtype following ``comp.entries.dtype``. Written at every KV-entry
    close point -- ``write_entries_prefill``, ``close_straddling_entry`` and
    the decode ``feed_planned``/``write_planned`` pair -- holding the key post
    norm + strided RoPE + Hadamard + fp4, i.e. exactly what
    ``V4Indexer.compressor`` pools from the layer input.

CROSSING THE THRESHOLD ON CPU. ``index_topk`` is pure config (it flows
``CFG -> V4Attention -> V4Indexer.index_topk`` and the read-path guards compare
against it), so this file sets ``index_topk = TOPK = 4`` and prefills 256
tokens: 64 ratio-4 entries, two full physical blocks of them, 16x over the
threshold. Everything else mirrors tests/test_v4_prefix_cache.py (same stack,
same arenas, same tolerances).

HOW SELECTION IS OBSERVED. The attended index list and the assembled KV are
captured at the ``sparse_attn`` call of the CSA layer (one call per layer per
forward, in layer order, so layer 2's is the third). A compressed column holds
the bytes of the arena entry it was gathered from, so the attended entry ids
are recovered by VALUE-MATCHING attended columns against the KV entry pool --
no assumption about where the compressed region starts in the assembled row.
The reference selection is recomputed from first principles: the layer's own
indexer query pipeline (wq_b, RoPE, Hadamard, fp4 -- mirroring
``V4Indexer.forward``) scored with ``index_scores``/``select_blocks`` against
the PERSISTED keys read back out of the arena in entry order.
"""
from __future__ import annotations

import os
import sys
import types
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch                                                            # noqa: E402

import tnd.models.deepseek_v4_attention as attn_mod                     # noqa: E402
from tnd.dsa_index import index_scores, select_blocks                   # noqa: E402
from tnd.models.deepseek_v4_attention import apply_rotary_emb           # noqa: E402
from tnd.models.deepseek_v4_compressor import FP4_BLOCK                 # noqa: E402
from tnd.models.deepseek_v4_paged_compressor import V4PagedCompressor   # noqa: E402
from tnd.models.deepseek_v4_paged_window import V4PagedWindow           # noqa: E402
from tnd.models.deepseek_v4_quant import fp4_act_quant                  # noqa: E402
from tnd.models.deepseek_v4_runner import V4ForCausalLM                 # noqa: E402
from tnd.kernels.v4_rotate import rotate_activation                     # noqa: E402

# Same small config as tests/test_v4_prefill_paged.py, ONE deliberate change:
# index_topk 512 -> TOPK, so 64 closed ratio-4 entries cross the threshold.
RATIOS = [0, 0, 4, 128, 0]
NL, DIM, HD, VOCAB, WIN, BS = 4, 64, 32, 64, 8, 128
COLS = 8
TOPK = 4

CFG = dict(
    compress_ratios=RATIOS, num_hidden_layers=NL, hidden_size=DIM,
    num_attention_heads=4, head_dim=HD, qk_rope_head_dim=8, q_lora_rank=32,
    o_lora_rank=8, o_groups=2, sliding_window=WIN, vocab_size=VOCAB,
    rope_theta=10000, compress_rope_theta=160000,
    rope_scaling={"original_max_position_embeddings": 65536, "factor": 16,
                  "beta_fast": 32, "beta_slow": 1},
    index_n_heads=4, index_head_dim=32, index_topk=TOPK, n_routed_experts=4,
    num_experts_per_tok=2, moe_intermediate_size=64, num_hash_layers=0,
    n_shared_experts=1, scoring_func="sqrtsoftplus", routed_scaling_factor=1.5,
    swiglu_limit=10.0, hc_mult=4, hc_sinkhorn_iters=20, rms_norm_eps=1e-6,
    hc_eps=1e-6,
)

# Layer 2 is the only CSA (ratio-4) layer; layer 3 is HCA (ratio-128). 256
# tokens close 64 ratio-4 entries -- exactly two 32-entry physical blocks --
# and the cut sits on the HCA boundary, as a real cache hit always is.
CSA, CSA_RATIO, HCA_RATIO = 2, 4, 128
IDX_DIM = CFG["index_head_dim"]
N_PROMPT = 256
CUT = 128
N_ENTRIES = N_PROMPT // CSA_RATIO          # 64 closed entries, > TOPK
EPB = BS // CSA_RATIO                      # 32 entries per physical block
TOL = 2e-4  # the parity tolerance test_v4_prefill_paged.py uses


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


def _entry_addr(comp, brow, j):
    """``(block_id, offset)`` of entry ``j`` -- the SAME addressing the KV
    entries use (``V4PagedCompressor.entry_block`` / ``entry_offset``)."""
    bi = (j * comp.ratio) // comp.block_size
    return int(brow[bi]), j % comp.entries_per_block


def _read_indexer_arena(comp, comp_row, brow, n):
    """Persisted indexer keys for entries ``0..n-1``, in entry order.

    Gathered rather than sliced for the same reason ``read_entries`` is: a
    sequence's blocks are wherever the allocator put them. ``[n, idx_dim]``.
    """
    js = torch.arange(n)
    bi = (js * comp.ratio) // comp.block_size
    blocks = brow[bi].long()
    return comp.indexer_entries[comp_row, blocks, js % comp.entries_per_block]


def _ref_indexer_keys(stack, layer, x):
    """The indexer's own compressed entries pooled from a WHOLE-sequence layer
    input -- post norm, strided RoPE, Hadamard and fp4. This is what the write
    path must persist, per the contract. ``x``: ``[1, s, dim]``."""
    attn = stack.blocks[layer].attn
    idx_kv = attn.indexer.compressor(x, stack.freqs_for(layer))
    if idx_kv is None:
        raise RuntimeError("no indexer entries pooled -- prompt too short")
    return idx_kv[0]                                            # [n, idx_dim]


def _indexer_query_side(stack, layer, x, pos0):
    """The indexer's query-side tensors for the tokens in ``x``, mirroring
    ``V4Indexer.forward``: wq_b on the attention's ``qr``, RoPE at the tokens'
    absolute positions, Hadamard, fp4, and the scaled head weights."""
    attn = stack.blocks[layer].attn
    idx = attn.indexer
    rd = attn.rope_head_dim
    qr = attn._norm(attn.wq_a(x), attn.q_norm_weight)
    q = idx.wq_b(qr).unflatten(-1, (idx.n_heads, idx.head_dim))
    f = stack.freqs_for(layer)[pos0:pos0 + x.shape[1]]
    q = torch.cat([q[..., :-rd], apply_rotary_emb(q[..., -rd:], f)], dim=-1)
    q = fp4_act_quant(rotate_activation(q), FP4_BLOCK)
    return q.float(), idx.head_weights(x).float()


def _attended_entry_ids(comp, comp_row, brow, n, cache, idx_row):
    """Which closed KV entries one ``sparse_attn`` call actually read.

    ``cache`` is the call's assembled kv tensor ``[K, width]`` and ``idx_row``
    its attended column ids. A compressed column is a gathered copy of an
    arena entry row, so a column holding entry j's bytes IS entry j -- no
    assumption about where the compressed region starts. (A window row
    colliding byte-for-byte with a pooled entry is a measure-zero event, and
    would fail loudly here, not silently.)
    """
    cols = idx_row[idx_row >= 0].long()
    vals = cache[cols]                                          # [k, width]
    js = torch.arange(n)
    bi = (js * comp.ratio) // comp.block_size
    pool = comp.entries[comp_row, brow[bi].long(), js % comp.entries_per_block]
    hit = (vals.unsqueeze(1) == pool.unsqueeze(0)).all(-1).any(0)
    return {int(j) for j in js[hit].tolist()}


class _Spies:
    """Capture the CSA layer's input and every ``sparse_attn`` call.

    ``attn.forward`` / ``attn.decode_step_paged`` are invoked explicitly by
    the stack, so an instance-attribute wrapper intercepts them without
    touching the class. ``sparse_attn`` is a module-level function the layers
    resolve at call time; patching the module global records every layer's
    call in order, so the CSA layer's call is ``calls[CSA]``.

    ROUTE NOTE (2026-09-16). A prefill that starts mid-sequence
    (``prefill_paged(start_pos > 0)``: a prefix-cache suffix, chunk 2+) may run
    through ``attn.forward(start_pos)`` -- ``x`` ``[1, s, dim]``, one
    ``sparse_attn`` call with ``kv`` ``[1, K, w]`` / ``idxs`` ``[1, s, k]`` --
    or through ``attn.decode_step_paged(chunk_start)`` with the s tokens as s
    rows -- ``x`` ``[s, 1, dim]``, ``kv`` ``[s, K, w]`` / ``idxs`` ``[s, 1, k]``.
    The contracts below are about WHAT was persisted and attended, not which
    entry point ran, so the spy hooks both and normalises ``x`` to
    ``[1, s, dim]``; `_query_view` gives a query's ``(cache, idx_row)`` in
    either layout.
    """

    def __init__(self, stack, layer, method):
        self.x = []
        self.calls = []
        attn = stack.blocks[layer].attn
        self._attn = attn
        self._origs = {m: getattr(attn, m) for m in ("forward", "decode_step_paged")}

        def make_x_spy(name):
            orig = self._origs[name]

            def x_spy(x, *args, **kwargs):
                xc = x.detach().clone()
                if xc.dim() == 3 and xc.shape[1] == 1 and xc.shape[0] > 1:
                    xc = xc.transpose(0, 1)          # s rows of one token -> [1, s, dim]
                self.x.append(xc)
                return orig(x, *args, **kwargs)
            return x_spy

        self._orig_sparse = attn_mod.sparse_attn

        def sparse_spy(q, kv, sink, idxs, scale=None, check=True):
            self.calls.append(types.SimpleNamespace(q=q, kv=kv, idxs=idxs))
            return self._orig_sparse(q, kv, sink, idxs, scale, check=check)

        for name in self._origs:
            setattr(attn, name, make_x_spy(name))
        attn_mod.sparse_attn = sparse_spy

    def restore(self):
        for name, orig in self._origs.items():
            setattr(self._attn, name, orig)
        attn_mod.sparse_attn = self._orig_sparse


def _query_view(call, i):
    """Query ``i``'s ``(cache [K, w], idx_row [k])`` from a recorded
    ``sparse_attn`` call, in either route's layout (see `_Spies`)."""
    if call.kv.shape[0] == 1:
        return call.kv[0], call.idxs[0, i]          # prefill layout
    return call.kv[i], call.idxs[i, 0]              # one row per token


class IndexerArenaPersistenceTest(unittest.TestCase):
    """Contract 1: a prefill that closes ratio-4 entries persists the
    indexer's scoring key for every one of them, at the same block/entry
    address as the KV entry -- prefix and suffix alike, including the
    straddling entry the cache cut lands on."""

    def test_prefill_persists_indexer_keys_at_kv_addresses(self):
        stack = _stack()
        win, comps, row = _rig(stack)
        ids = _ids(N_PROMPT)
        comp = comps[CSA_RATIO]
        c_row = stack._comp_row(CSA)
        spies = _Spies(stack, CSA, "forward")
        try:
            with torch.no_grad():
                # The lane is lazy: no arena exists before the first write.
                self.assertIsNone(comp.indexer_entries,
                                  "indexer arena should not exist before any "
                                  "ratio-4 entry closes")
                # HCA (ratio-128) layers select nothing -- no arena there.
                self.assertIsNone(getattr(comps[HCA_RATIO], "indexer_entries",
                                          None),
                                  "an HCA layer must not grow an indexer arena")

                stack.prefill_paged(torch.tensor([ids[:CUT]]), win, row,
                                    _slots(row, range(CUT)), comps=comps,
                                    start_pos=0)

                arena = comp.indexer_entries
                self.assertIsNotNone(arena,
                                     "closing ratio-4 entries must create the "
                                     "indexer arena")
                self.assertEqual(
                    tuple(arena.shape),
                    (stack.ratio_counts[CSA_RATIO], 64, EPB, IDX_DIM),
                    "indexer arena must be [n_csa_layers, num_blocks, "
                    "entries_per_block, index_head_dim]")
                self.assertEqual(arena.dtype, comp.entries.dtype,
                                 "the indexer lane shares the KV entry pool's "
                                 "dtype")
                pre = arena.clone()

                # The prefix closed entries 0..31 (block row[0]); block row[1]
                # (entries 32..63) must be untouched.
                ref_pre = _ref_indexer_keys(stack, CSA, spies.x[0])
                for j in range(CUT // CSA_RATIO):
                    blk, off = _entry_addr(comp, row, j)
                    self.assertTrue(
                        bool(arena[c_row, blk, off].abs().max() > 0),
                        f"indexer key for prefix entry {j} was not written")
                    torch.testing.assert_close(
                        arena[c_row, blk, off].float(), ref_pre[j].float(),
                        rtol=TOL, atol=TOL,
                        msg=lambda m, j=j: f"persisted indexer key for "
                                           f"prefix entry {j} differs from "
                                           f"the indexer's own pooled key: {m}")
                torch.testing.assert_close(
                    arena[c_row, int(row[1])],
                    torch.zeros_like(arena[c_row, int(row[1])]),
                    rtol=0, atol=0,
                    msg=lambda m: f"the prefix prefill wrote indexer keys "
                                  f"past the cut (block {int(row[1])} holds "
                                  f"suffix entries 32..63): {m}")

                stack.prefill_paged(torch.tensor([ids[CUT:]]), win, row,
                                    _slots(row, range(CUT, N_PROMPT)),
                                    comps=comps, start_pos=CUT)

                # Reference: pool the whole sequence's layer input in one
                # shot. The split run's hidden states equal the one-shot
                # run's (tests/test_v4_prefix_cache.py proves the arenas and
                # logits agree), so concatenating the two captured layer
                # inputs IS the one-shot input.
                x_full = torch.cat(spies.x, dim=1)
                ref = _ref_indexer_keys(stack, CSA, x_full)
                self.assertEqual(ref.shape[0], N_ENTRIES)
                for j in range(N_ENTRIES):
                    blk, off = _entry_addr(comp, row, j)
                    # The KV entry at this address was written too -- the two
                    # arenas must be addressed identically.
                    self.assertTrue(
                        bool(comp.entries[c_row, blk, off].abs().max() > 0),
                        f"no KV entry at the address indexer key {j} claims")
                    self.assertTrue(
                        bool(arena[c_row, blk, off].abs().max() > 0),
                        f"indexer key for entry {j} (spanning the cache cut) "
                        f"was not written")
                    torch.testing.assert_close(
                        arena[c_row, blk, off].float(), ref[j].float(),
                        rtol=TOL, atol=TOL,
                        msg=lambda m, j=j: f"persisted indexer key for entry "
                                           f"{j} differs from the one-shot "
                                           f"pooled key: {m}")
                # The suffix call attended the cached prefix but must not have
                # rewritten one byte of its indexer keys.
                torch.testing.assert_close(
                    arena[c_row, int(row[0])], pre[c_row, int(row[0])],
                    rtol=0, atol=0,
                    msg=lambda m: f"the suffix prefill rewrote prefix indexer "
                                  f"keys: {m}")
        finally:
            spies.restore()


class DecodeSelectionPastTopKTest(unittest.TestCase):
    """Contract 2 (the headline): with MORE closed ratio-4 entries than
    index_topk, decode must run the lightning indexer over the persisted keys
    and attend the top-k selection -- not the oldest-k gather the pre-feature
    code silently served, and not a raise."""

    def test_decode_past_index_topk_attends_the_selected_entries(self):
        stack = _stack()
        win, comps, row = _rig(stack)
        ids = _ids(N_PROMPT)
        comp = comps[CSA_RATIO]
        c_row = stack._comp_row(CSA)
        with torch.no_grad():
            logits = stack.prefill_paged(torch.tensor([ids]), win, row,
                                         _slots(row, range(N_PROMPT)),
                                         comps=comps)
            nxt = int(logits[0, -1].argmax())
            # At decode position N_PROMPT the sequence has
            # (N_PROMPT + 1) // 4 = 64 closed entries > TOPK = 4, and this
            # step itself closes none ((N_PROMPT + 1) % 4 == 1), so every
            # selectable key came from the prefill's writes.
            n = (N_PROMPT + 1) // CSA_RATIO
            self.assertGreater(n, TOPK)
            spies = _Spies(stack, CSA, "decode_step_paged")
            try:
                _decode_one(stack, win, comps, row, nxt, N_PROMPT)
            finally:
                spies.restore()

            # What the CSA layer actually attended, as entry ids.
            call = spies.calls[CSA]
            got = _attended_entry_ids(comp, c_row, row, n,
                                      *_query_view(call, 0))

            # Reference: the layer's own query at this step, scored against
            # the PERSISTED keys, decode-mode top-k (no causal mask).
            q, hw = _indexer_query_side(stack, CSA, spies.x[0], N_PROMPT)
            ikv = _read_indexer_arena(comp, c_row, row, n) \
                .unsqueeze(0).float()
            sel = select_blocks(index_scores(q, ikv, hw), TOPK, CSA_RATIO,
                                prefill=False)
            ref = {int(j) for j in sel[0, 0].tolist() if j >= 0}

            self.assertEqual(len(ref), TOPK,
                             f"decode-mode selection must return exactly "
                             f"index_topk={TOPK} entries when {n} are "
                             f"available, got {sorted(ref)}")
            self.assertNotEqual(
                ref, set(range(TOPK)),
                f"the reference selection IS the oldest-{TOPK} prefix "
                f"{sorted(ref)} at this seed -- the test cannot discriminate "
                f"selection from the oldest-k gather; change the prompt "
                f"pattern")
            self.assertEqual(
                got, ref,
                f"decode past index_topk attended compressed entries "
                f"{sorted(got)} but the indexer over the persisted keys "
                f"selects {sorted(ref)} -- the oldest-k gather attends "
                f"{list(range(TOPK))}")


class SuffixPrefillScoresPrefixTest(unittest.TestCase):
    """Contract 3: a split prefill past the threshold (prefix cached, then
    suffix) must score the PERSISTED keys of prefix and suffix together. The
    suffix's per-query selections must equal the reference indexer's top-k
    over all closed entries -- the prefix's keys used, not skipped."""

    def test_suffix_selection_matches_reference_over_prefix_and_suffix(self):
        stack = _stack()
        win, comps, row = _rig(stack)
        ids = _ids(N_PROMPT)
        comp = comps[CSA_RATIO]
        c_row = stack._comp_row(CSA)
        spies = _Spies(stack, CSA, "forward")
        try:
            with torch.no_grad():
                stack.prefill_paged(torch.tensor([ids[:CUT]]), win, row,
                                    _slots(row, range(CUT)), comps=comps,
                                    start_pos=0)
                spies.calls.clear()  # only the suffix call is under test
                spies.x.clear()
                stack.prefill_paged(torch.tensor([ids[CUT:]]), win, row,
                                    _slots(row, range(CUT, N_PROMPT)),
                                    comps=comps, start_pos=CUT)
        finally:
            spies.restore()

        # end = N_PROMPT closes 64 entries; every one must be scorable.
        n = N_PROMPT // CSA_RATIO
        self.assertGreater(n, TOPK)
        x_suf = spies.x[0]                     # the suffix call's layer input
        call = spies.calls[CSA]
        s = x_suf.shape[1]
        self.assertEqual(s, N_PROMPT - CUT)

        with torch.no_grad():
            q, hw = _indexer_query_side(stack, CSA, x_suf, CUT)
            ikv = _read_indexer_arena(comp, c_row, row, n) \
                .unsqueeze(0).float()
            # prefill=True with q_offset=CUT: the query at absolute position
            # P sees entries t < (P + 1) // ratio -- the same visibility rule
            # the one-shot full prefill applies.
            sel = select_blocks(index_scores(q, ikv, hw), TOPK, CSA_RATIO,
                                prefill=True, q_offset=CUT)   # [1, s, TOPK]

            saw_prefix = False
            for i in range(s):
                ref = {int(j) for j in sel[0, i].tolist() if j >= 0}
                got = _attended_entry_ids(comp, c_row, row, n,
                                          *_query_view(call, i))
                self.assertEqual(
                    got, ref,
                    f"suffix query {i} (absolute position {CUT + i}) attended "
                    f"compressed entries {sorted(got)} but the indexer over "
                    f"the persisted prefix+suffix keys selects "
                    f"{sorted(ref)}")
                saw_prefix |= any(j < CUT // CSA_RATIO for j in ref)
            # The earliest suffix queries can ONLY pick prefix entries: at
            # absolute position CUT, visibility is (CUT + 1) // 4 = 32 entries
            # and every one of them is cached prefix. If the prefix's
            # persisted keys were skipped, this could never hold.
            self.assertTrue(
                saw_prefix,
                "no prefix entry was ever selected -- the suffix prefill is "
                "not scoring the prefix's persisted indexer keys")


class MissingIndexerLaneRaisesTest(unittest.TestCase):
    """Contract 4 (the loud guard): when the closed-entry count is past
    index_topk and the history was written WITHOUT indexer keys (no indexer
    lane on the compressor), selection is impossible. Decode must raise
    NotImplementedError -- the honest boundary -- rather than silently gather
    the oldest blocks, which is the bug this change exists to remove.

    The pre-feature code raised on ANY past-topk decode; the feature replaces
    that with true selection where the keys are persisted. This pins that the
    refusal survives where they are not."""

    def test_decode_past_topk_without_persisted_indexer_keys_raises(self):
        stack = _stack()
        win, comps, row = _rig(stack)
        comp = comps[CSA_RATIO]
        with torch.no_grad():
            # A complete KV history written WITHOUT going through the
            # attention layer, so no indexer lane was ever created -- e.g. a
            # cache filled by an older engine version.
            comp.write_entries_prefill(
                stack._comp_row(CSA), row,
                torch.randn(N_ENTRIES, HD,
                            generator=torch.Generator().manual_seed(0)))
            self.assertIsNone(comp.indexer_lane,
                              "writing KV entries directly must not create "
                              "the indexer lane")
            # A decode position with (pos + 1) // 4 = 64 closed entries
            # (> TOPK) that closes no entry itself, so the write path has no
            # reason to create the lane mid-step.
            self.assertEqual((N_PROMPT + 1) % CSA_RATIO, 1)
            with self.assertRaises(NotImplementedError):
                _decode_one(stack, win, comps, row, 0, N_PROMPT)


class UnkeyedSecondSequenceRaisesTest(unittest.TestCase):
    """Contract 5: indexer coverage is PER BLOCK, not a process-global latch.

    Sequence A prefills and persists its indexer keys. Sequence B's closed
    blocks are then filled WITHOUT the indexer write path -- a prefix injected
    by a writer that did not key it. B decodes past index_topk over its own,
    unkeyed blocks: the guard must RAISE. The old scalar latch ("some write
    happened somewhere") was already True from A, so B would have scored
    unkeyed arena rows silently."""

    def test_decode_past_topk_for_unkeyed_second_sequence_raises(self):
        stack = _stack()
        win, comps, row = _rig(stack)
        comp = comps[CSA_RATIO]
        c_row = stack._comp_row(CSA)
        ids = _ids(N_PROMPT)
        with torch.no_grad():
            # A: a normal prefill writes keys into A's own blocks -- entries
            # 0..63 land in row[0] and row[1].
            stack.prefill_paged(torch.tensor([ids]), win, row,
                                _slots(row, range(N_PROMPT)), comps=comps)
            self.assertTrue(
                bool(comp.indexer_coverage(row[:2].long()).all()),
                "A's prefilled blocks must be keyed")
            # A's own decode past topk must still score: the guard is
            # per BLOCK, not a blanket refusal once one sequence is keyed.
            _decode_one(stack, win, comps, row, 0, N_PROMPT)

            # B: a DISTINCT block row whose closed history arrives without the
            # indexer write path (e.g. a prefix cached by an engine that did
            # not key it). Its KV entries are present so the read has a real
            # history to score -- only the keys are missing.
            row_b = torch.tensor([c + 1 + COLS for c in range(COLS)],
                                 dtype=torch.int32)
            comp.write_entries_prefill(
                c_row, row_b,
                torch.randn(N_ENTRIES, HD,
                            generator=torch.Generator().manual_seed(0)))
            self.assertFalse(
                bool(comp.indexer_coverage(row_b[:2].long()).any()),
                "writing KV entries directly must not mark indexer coverage")
            # (pos + 1) // 4 = 64 > TOPK, and this step closes no entry, so the
            # write path has no reason to key B's blocks mid-step.
            self.assertEqual((N_PROMPT + 1) % CSA_RATIO, 1)
            with self.assertRaises(NotImplementedError):
                _decode_one(stack, win, comps, row_b, 0, N_PROMPT)


if __name__ == "__main__":
    unittest.main(verbosity=2)
