"""Batched V4 decode must produce the serial path's logits, exactly.

WHAT WAS WRONG. `_forward_paged` ran a full 43-layer forward for every
(sequence, token) pair:

    for i in range(n_seqs):
        for t in range(hi - lo):
            logits = self.stack.decode_step_paged(token_ids[lo+t].view(1,1), ...)

At the measured 270 ms/step that is 32 x 270 ms = 8.6 s per step and 3.7 tok/s
in total for 32 concurrent sequences, against a target of 250,000 tok/s
(15M tok/min). No kernel closes a 67,500x gap. The batch dimension does.

WHERE BATCHED DECODE GOES QUIETLY WRONG, and what each test here pins:

  * ROTARY. `apply_rotary_emb` used to do `f.view(1, s, ...)`, broadcasting one
    sequence's frequencies across the batch. Correct for prefill and for a batch
    of one, wrong for 32 sequences at 32 positions -- and it leaves every shape
    right, every number wrong, and the text fluent.
  * PADDING. Sequences at different positions have different history lengths, so
    the window and the compressed entries are read padded. `sparse_attn` already
    documents `-1` as "attend nothing", so the padding needs no new masking --
    but it does need the index to actually be -1 and not 0.
  * COMPRESSOR RINGS. The accumulators are addressed `[layer, block, ring]` with
    a per-sequence block, so the batched update is a scatter. Sequences close
    windows on different steps, which makes `closed` a mask rather than a
    branch.

THE ORACLE IS THE SERIAL PATH. It is slow, it is tested, and it is right, so
every assertion here is equality with it rather than a plausible-looking output.
That makes the change verifiable without a GPU: no accelerator is needed to know
whether batching is correct, only to know what it costs.
"""
from __future__ import annotations

import os
import sys
import types
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch                                                             # noqa: E402

from tnd.models.deepseek_v4_paged_compressor import V4PagedCompressor    # noqa: E402
from tnd.models.deepseek_v4_paged_window import V4PagedWindow            # noqa: E402
from tnd.models.deepseek_v4_runner import V4ForCausalLM                  # noqa: E402

RATIOS = [0, 0, 4, 128, 0]
NL, DIM, HD, VOCAB, WIN = 4, 64, 32, 64, 8
BLOCK_SIZE = 128

CFG = dict(
    compress_ratios=RATIOS, num_hidden_layers=NL, hidden_size=DIM,
    num_attention_heads=4, head_dim=HD, qk_rope_head_dim=8, q_lora_rank=32,
    o_lora_rank=8, o_groups=2, sliding_window=WIN, vocab_size=VOCAB,
    rope_theta=10000, compress_rope_theta=160000,
    rope_scaling={"original_max_position_embeddings": 65536, "factor": 16,
                  "beta_fast": 32, "beta_slow": 1},
    index_n_heads=4, index_head_dim=32, index_topk=512, n_routed_experts=4,
    num_experts_per_tok=2, moe_intermediate_size=64, num_hash_layers=3,
    n_shared_experts=1, scoring_func="sqrtsoftplus", routed_scaling_factor=1.5,
    swiglu_limit=10.0, hc_mult=4, hc_sinkhorn_iters=20, rms_norm_eps=1e-6,
    hc_eps=1e-6,
)


def _stack():
    torch.manual_seed(0)
    return V4ForCausalLM(types.SimpleNamespace(**CFG), max_seq_len=512,
                         dtype=torch.float32).stack


def _pieces(stack, n_blocks=8):
    win = V4PagedWindow(NL, n_blocks, BLOCK_SIZE, HD, device="cpu",
                        dtype=torch.float32)
    comps = {}
    for r, n in stack.ratio_counts.items():
        if r:
            comps[r] = V4PagedCompressor(n, n_blocks, BLOCK_SIZE, r, HD,
                                         device="cpu", dtype=torch.float32,
                                         entry_dtype=torch.float32)
    return win, comps


def _table(B: int) -> torch.Tensor:
    """DISJOINT block ids. A real allocator never gives two sequences the same
    block, and a table that does makes two sequences share one accumulator."""
    return torch.tensor([[b * 2 + 1, b * 2 + 2] for b in range(B)],
                        dtype=torch.int32)


def _slot(row: torch.Tensor, pos: int) -> int:
    return int(row[pos // BLOCK_SIZE]) * BLOCK_SIZE + pos % BLOCK_SIZE


def _run(starts, steps):
    """Same tokens through the serial and the batched path."""
    stack = _stack()
    B = len(starts)
    bt = _table(B)
    # The arena must cover the largest block id the table names, not the
    # sequence count -- ids are disjoint, so B sequences need 2B+1 blocks.
    n_blocks = int(bt.max()) + 1
    toks = [(torch.arange(B) + 7 * t) % VOCAB for t in range(steps)]

    win_s, comps_s = _pieces(stack, n_blocks)
    serial = []
    for t in range(steps):
        row_out = []
        for b in range(B):
            pos = starts[b] + t
            row_out.append(stack.decode_step_paged(
                toks[t][b].view(1, 1), win_s, bt[b], pos, _slot(bt[b], pos),
                comps=comps_s)[0, -1])
        serial.append(torch.stack(row_out))

    win_b, comps_b = _pieces(stack, n_blocks)
    batched = []
    for t in range(steps):
        pos = torch.tensor([p + t for p in starts])
        slots = torch.tensor([_slot(bt[b], int(pos[b])) for b in range(B)])
        batched.append(stack.decode_step_paged(
            toks[t].view(B, 1), win_b, bt, pos, slots, comps=comps_b)[:, -1])
    return serial, batched, comps_s, comps_b


class BatchedEqualsSerialTest(unittest.TestCase):

    def _assert(self, starts, steps, tol=2e-4):
        ser, bat, cs, cb = _run(starts, steps)
        for t in range(steps):
            torch.testing.assert_close(
                bat[t], ser[t], rtol=tol, atol=tol,
                msg=lambda m, t=t: f"step {t}, starts={starts}: {m}")
        for r in cs:
            torch.testing.assert_close(cb[r].entries, cs[r].entries,
                                       rtol=tol, atol=tol)

    def test_batch_of_one_is_unchanged(self):
        """The scalar callers must keep working through the batched code."""
        self._assert([0], 6)

    def test_two_sequences_at_the_same_position(self):
        self._assert([0, 0], 6)

    def test_MIXED_positions(self):
        """THE CASE THAT BROKE. Different positions per sequence is what
        broadcasting rotary and slicing the window both get wrong."""
        self._assert([0, 3, 5], 6)

    def test_eight_sequences_mixed(self):
        self._assert([0, 1, 2, 3, 4, 5, 6, 7], 5)

    def test_past_the_sliding_window(self):
        """Beyond `window_size` the compressed entries enter, and sequences
        cross that line on different steps."""
        self._assert([0, 4, 9], 14)

    def test_sequences_that_close_windows_on_different_steps(self):
        """`closed` is a mask, not a branch: at ratio 4 a sequence starting at 3
        closes on its first step and one starting at 0 closes on its fourth."""
        ser, bat, cs, cb = _run([0, 3, 2], 8)
        for t in range(8):
            torch.testing.assert_close(bat[t], ser[t], rtol=2e-4, atol=2e-4)
        self.assertGreater(float(cs[4].entries.abs().sum()), 0.0,
                           "no ratio-4 entry was ever produced")


class PaddingTest(unittest.TestCase):
    """Shorter histories are padded, and padding must contribute nothing."""

    def test_the_window_read_pads_with_minus_one_not_zero(self):
        win = V4PagedWindow(1, 8, BLOCK_SIZE, HD, device="cpu",
                            dtype=torch.float32)
        # Seed through `write`, not into `pool`: the arena may hold an fp8
        # payload, which has no `randn_like` and no arithmetic.
        n_slots = win.pool.shape[1]
        win.write(0, torch.arange(n_slots - 1),
                  torch.randn(n_slots - 1, HD, dtype=torch.float32))
        bt = _table(2)
        # slot 0 of the pool holds real KV, so a 0 index would silently attend it
        kv, valid = win.read_window_batched(0, bt, torch.tensor([1, 5]), WIN)
        self.assertEqual([2, 6], valid.sum(1).tolist())
        self.assertTrue(bool((kv[0, 2:] == 0).all()), "padded rows must be zero")

    def test_slots_for_padding_are_minus_one(self):
        win = V4PagedWindow(1, 8, BLOCK_SIZE, HD, device="cpu",
                            dtype=torch.float32)
        p = torch.tensor([[0, 1, -1], [0, 1, 2]])
        slots = win.slots_for_positions_batched(_table(2), p)
        self.assertEqual(-1, int(slots[0, 2]))
        self.assertGreater(int(slots[1, 2]), 0)

    def test_a_position_past_the_block_table_is_refused(self):
        win = V4PagedWindow(1, 8, BLOCK_SIZE, HD, device="cpu",
                            dtype=torch.float32)
        with self.assertRaises(IndexError):
            win.slots_for_positions_batched(
                _table(1), torch.tensor([[3 * BLOCK_SIZE]]))


class RotaryTest(unittest.TestCase):
    """The bug that leaves every shape right and every number wrong."""

    def setUp(self):
        from tnd.models.deepseek_v4_attention import (apply_rotary_emb,
                                                      precompute_freqs_cis)
        self.rot, self.f = apply_rotary_emb, precompute_freqs_cis(8, 64, 64, 1e4)
        torch.manual_seed(0)

    def test_per_sequence_frequencies_equal_the_serial_result(self):
        pos = torch.tensor([0, 5, 17, 63])
        x = torch.randn(4, 1, 8)
        got = self.rot(x, self.f[pos].unsqueeze(1))
        want = torch.cat([self.rot(x[i:i + 1], self.f[p:p + 1])
                          for i, p in enumerate(pos.tolist())], 0)
        torch.testing.assert_close(got, want)

    def test_broadcasting_one_position_over_the_batch_differs(self):
        """Guards the test above from being vacuous."""
        pos = torch.tensor([0, 5, 17, 63])
        x = torch.randn(4, 1, 8)
        per_seq = self.rot(x, self.f[pos].unsqueeze(1))
        broadcast = self.rot(x, self.f[0:1])
        self.assertFalse(torch.allclose(per_seq, broadcast, atol=1e-4))

    def test_a_mismatched_per_sequence_table_is_refused(self):
        with self.assertRaises(ValueError):
            self.rot(torch.randn(4, 1, 8), self.f[torch.tensor([0, 1])].unsqueeze(1))

    def test_the_shared_path_still_works(self):
        """Prefill passes `[s, d/2]` and must be untouched."""
        x = torch.randn(2, 3, 8)
        out = self.rot(x, self.f[:3])
        self.assertEqual(x.shape, out.shape)


class RunnerBatchesTest(unittest.TestCase):

    def test_pure_decode_is_one_forward_for_the_whole_batch(self):
        """The property the change exists for: 4 sequences, 1 call, not 4."""
        calls = []
        m = V4ForCausalLM(types.SimpleNamespace(**CFG), max_seq_len=512,
                          dtype=torch.float32)
        orig = m.stack.decode_step_paged

        def spy(token_ids, *a, **kw):
            calls.append(int(token_ids.shape[0]))
            return orig(token_ids, *a, **kw)

        m.stack.decode_step_paged = spy

        class _C:
            num_blocks, block_size = 8, BLOCK_SIZE
        B = 4
        m(torch.arange(B) % VOCAB, torch.zeros(B, dtype=torch.long),
          kv_cache=_C(), slot_mapping=torch.tensor([0, BLOCK_SIZE, 2 * BLOCK_SIZE,
                                                    3 * BLOCK_SIZE]),
          block_table=torch.tensor([[0, 1], [1, 2], [2, 3], [3, 4]]),
          query_start_loc=torch.tensor([0, 1, 2, 3, 4]), num_decodes=B)
        self.assertEqual([B], calls,
                         f"expected one call of batch {B}, got {calls}")


class ShapeStabilityTest(unittest.TestCase):
    """CUDA-graph capture replays ONE recorded step, so every step at a given
    batch size must present the SAME shapes. Before kmax_comp the compressed
    gather was sized int(n_comp.max()), which grows as sequences close windows
    -- a shape change per step, and the reason capture re-recorded every step.
    """

    def _shapes_across_steps(self, starts, steps):
        """Record the shape of every tensor decode_step_paged touches."""
        stack = _stack()
        B = len(starts)
        bt = _table(B)
        n_blocks = int(bt.max()) + 1
        win, comps = _pieces(stack, n_blocks)
        toks = [(torch.arange(B) + 7 * t) % VOCAB for t in range(steps)]

        seen = []
        orig = stack.decode_step_paged

        def spy(token_ids, window, block_table, positions, slots, **kw):
            seen.append((
                tuple(token_ids.shape),
                tuple(positions.shape),
                tuple(slots.shape),
                tuple(block_table.shape),
            ))
            return orig(token_ids, window, block_table, positions, slots, **kw)

        stack.decode_step_paged = spy
        for t in range(steps):
            pos = torch.tensor([p + t for p in starts])
            slots = torch.tensor([_slot(bt[b], int(pos[b])) for b in range(B)])
            stack.decode_step_paged(
                toks[t].view(B, 1), win, bt, pos, slots, comps=comps)
        return seen

    def test_input_shapes_are_static(self):
        """token_ids / positions / slots / block_table shapes never change."""
        seen = self._shapes_across_steps([0, 3, 5], 8)
        self.assertEqual(len(seen), 8)
        first = seen[0]
        for t, s in enumerate(seen):
            self.assertEqual(s, first,
                             f"step {t} changed shape: {s} != {first}")

    def test_cache_shape_is_static_with_kmax_comp(self):
        """The compressed-entry gather is padded to kmax_comp AND the window
        gather is the full static window width (S1), so the cat in
        decode_step_paged produces the SAME cache shape every step -- not
        just the same plan['Kc']. The old test recorded plan['Kc'] only, which
        passes over a growing window gather (the window was
        [B, min(pos+1, window_size)] before S1). The post-cat cache width is
        the shape a captured graph actually replays; this is what must be
        static."""
        stack = _stack()
        B = 3
        starts = [0, 3, 5]
        steps = 8
        bt = _table(B)
        n_blocks = int(bt.max()) + 1
        win, comps = _pieces(stack, n_blocks)
        # The runner passes kmax_comp=index_topk; the test builds compressors
        # directly, so set it here to exercise the padded path.
        for c in comps.values():
            c.kmax_comp = 512
        toks = [(torch.arange(B) + 7 * t) % VOCAB for t in range(steps)]

        cache_shapes = []
        seen_cache = []
        orig_attn = stack.blocks[2].attn.decode_step_paged  # a ratio-4 layer
        import tnd.models.deepseek_v4_attention as _attn_mod
        _real_sparse = _attn_mod.sparse_attn

        def spy_sparse(q, cache, sink, idxs, scale=None, check=True):
            seen_cache.append(cache.shape[1])
            return _real_sparse(q, cache, sink, idxs, scale=scale, check=check)

        def spy(x, freqs_cis, window, block_table, positions, slots, **kw):
            out = orig_attn(x, freqs_cis, window, block_table, positions,
                            slots, **kw)
            # The spy runs AFTER the cat; record via the plan instead.
            plan = kw.get("plan")
            if plan is not None:
                cache_shapes.append(plan["Kc"])
            return out

        try:
            _attn_mod.sparse_attn = spy_sparse
            stack.blocks[2].attn.decode_step_paged = spy
            for t in range(steps):
                pos = torch.tensor([p + t for p in starts])
                slots = torch.tensor([_slot(bt[b], int(pos[b])) for b in range(B)])
                stack.decode_step_paged(
                    toks[t].view(B, 1), win, bt, pos, slots, comps=comps)
        finally:
            _attn_mod.sparse_attn = _real_sparse
        self.assertEqual(len(cache_shapes), steps)
        self.assertTrue(all(k == 512 for k in cache_shapes),
                        f"Kc varied across steps: {cache_shapes}")
        # THE REAL ASSERTION: the attended cache width (window + compressed
        # entries) is identical every step. Before S1 the window gather grew
        # as sequences approached window_size, so this was step-dependent;
        # with static window width + pinned Kc it must be constant.
        # module-level sparse_attn is invoked once per layer per step. The rig
        # layers differ: ratio-0 layers attend the window ONLY (width = WIN),
        # compressing layers attend window + pinned Kc (8 + 512 = 520). The
        # invariant is per-layer-type across steps -- not one uniform width.
        self.assertTrue(len(seen_cache) >= steps,
                        f"expected >= {steps} sparse_attn calls, got "
                        f"{len(seen_cache)}")
        allowed = {WIN, WIN + 512}
        widths = set(seen_cache)
        self.assertTrue(
            widths <= allowed,
            f"unexpected attended cache widths: {widths} "
            f"(allowed {{window_only {WIN}, window+Kc {WIN + 512}}})")
        # Window-only layers must report exactly WIN every call.
        win_only = [w for w in seen_cache if w != WIN + 512]
        self.assertTrue(all(w == WIN for w in win_only),
                        f"window-only layers varied: {win_only}")
        # Compressing layers must report exactly WIN + Kc every call -- the
        # post-cat width a captured graph replays. A growing window gather
        # (pre-S1) or a dropped compressed cat both break this.
        comp = [w for w in seen_cache if w == WIN + 512]
        self.assertTrue(len(comp) > 0,
                        "no compressing-layer cache recording reached "
                        "window + Kc -- the compressed cat produced nothing")


if __name__ == "__main__":
    unittest.main(verbosity=2)
