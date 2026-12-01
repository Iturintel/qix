"""V4 under ModelRunner's forward contract.

ModelRunner drives every model with one flat vLLM-style batch and expects
logits for EVERY token:

    forward(token_ids[T], positions[T], kv_cache, slot_mapping, block_table[S,..],
            seq_lens[S], query_start_loc[S+1], num_decodes, num_prefills)
      -> [T, vocab]

with DECODES FIRST: sequences [0, num_decodes) are single-token steps.

The output has a row for every token, but ModelRunner reads one row per
sequence (`logits[sample_indices]`, the sequence's last token) plus every row of
an MTP verify sequence. So without MTP V4 fills only the last row of a prefill
row that starts past position 0 (P1b).

WHAT IS DELIBERATELY NOT DONE, and is asserted here so it cannot be forgotten:
V4 keeps its OWN per-sequence caches and ignores `kv_cache`/`slot_mapping` for
storage, using `block_table` only as a stable handle. V4's KV therefore lives
outside BlockManager -- no paged accounting, no eviction, no prefix reuse. That
is the remaining seam, and closing it means putting the window ring and
compressed entries into 2c's pools and building the index list from the block
table.

The handle-reuse rule is the subtle part. A block id can be recycled for a
different sequence, so state is reset whenever a sequence starts at position 0.
Without that, a new request would inherit the previous one's window ring and
compressor state -- and produce plausible, wrong continuations.
"""
from __future__ import annotations

import inspect
import json
import os
import sys
import types
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

from tnd.models.deepseek_v4_runner import V4ForCausalLM  # noqa: E402

VOCAB = 64
CFG = dict(
    architectures=["DeepseekV4ForCausalLM"],
    compress_ratios=[0, 0, 4, 128, 0], num_hidden_layers=4,
    hidden_size=64, num_attention_heads=4, head_dim=32, qk_rope_head_dim=8,
    q_lora_rank=32, o_lora_rank=8, o_groups=2, sliding_window=8,
    vocab_size=VOCAB, rope_theta=10000, compress_rope_theta=160000,
    rope_scaling={"original_max_position_embeddings": 65536, "factor": 16,
                  "beta_fast": 32, "beta_slow": 1},
    # index_head_dim is a multiple of the fp4 block (32) and a power of two
    # (Hadamard), as the real model's 128 is: the decode-side indexer rounds
    # its entries to fp4 and refuses a width it cannot block.
    index_n_heads=4, index_head_dim=32, index_topk=8,
    n_routed_experts=4, num_experts_per_tok=2, moe_intermediate_size=64,
    num_hash_layers=3, n_shared_experts=1, scoring_func="sqrtsoftplus",
    routed_scaling_factor=1.5, swiglu_limit=10.0, hc_mult=4,
    hc_sinkhorn_iters=20, rms_norm_eps=1e-6, hc_eps=1e-6,
    num_nextn_predict_layers=1,
)


def model():
    torch.manual_seed(0)
    return V4ForCausalLM(types.SimpleNamespace(**CFG), max_seq_len=128,
                         dtype=torch.bfloat16)


class ContractTest(unittest.TestCase):

    def test_the_signature_accepts_everything_model_runner_passes(self):
        sig = inspect.signature(V4ForCausalLM.forward).parameters
        for n in ("token_ids", "positions", "kv_cache", "slot_mapping",
                  "block_table", "seq_lens", "query_start_loc", "num_decodes",
                  "num_prefills", "max_seq_len", "return_hidden_states",
                  "skip_lm_head", "spec_verify_mask", "num_verify"):
            self.assertIn(n, sig, f"ModelRunner passes {n}")

    def test_logits_for_every_token(self):
        m = model()
        out = m(torch.tensor([1, 2, 3, 4]), torch.tensor([0, 1, 2, 3]),
                block_table=torch.tensor([[5]]),
                query_start_loc=torch.tensor([0, 4]), num_prefills=1)
        self.assertEqual((4, VOCAB), tuple(out.shape))
        self.assertTrue(torch.isfinite(out).all())

    def test_a_non_flat_batch_is_refused(self):
        m = model()
        with self.assertRaises(ValueError) as cm:
            m(torch.tensor([[1, 2]]), torch.tensor([[0, 1]]))
        self.assertIn("FLAT batch", str(cm.exception))

    def test_mixed_decode_and_prefill_with_decodes_first(self):
        m = model()
        tok = torch.tensor([7, 1, 2, 3, 4, 5])
        pos = torch.tensor([3, 0, 1, 2, 3, 4])
        out = m(tok, pos, block_table=torch.tensor([[11], [22]]),
                query_start_loc=torch.tensor([0, 1, 6]),
                num_decodes=1, num_prefills=1)
        self.assertEqual((6, VOCAB), tuple(out.shape))
        self.assertTrue(torch.isfinite(out).all())

    def test_return_hidden_states_returns_a_pair(self):
        m = model()
        r = m(torch.tensor([1, 2]), torch.tensor([0, 1]),
              block_table=torch.tensor([[3]]),
              query_start_loc=torch.tensor([0, 2]), num_prefills=1,
              return_hidden_states=True)
        self.assertIsInstance(r, tuple)
        self.assertEqual(2, len(r))


class StateTest(unittest.TestCase):

    def test_state_is_keyed_on_the_block_handle(self):
        m = model()
        m(torch.tensor([1, 2, 3]), torch.tensor([0, 1, 2]),
          block_table=torch.tensor([[11]]),
          query_start_loc=torch.tensor([0, 3]), num_prefills=1)
        self.assertEqual([11], sorted(m._states))

    def test_a_sequence_starting_at_position_zero_resets_its_state(self):
        """THE HANDLE-REUSE RULE. A recycled block id must not inherit the
        previous sequence's window ring and compressor state."""
        m = model()
        bt = torch.tensor([[11]])
        m(torch.tensor([1, 2, 3, 4]), torch.tensor([0, 1, 2, 3]),
          block_table=bt, query_start_loc=torch.tensor([0, 4]), num_prefills=1)
        first = m._states[11]
        m(torch.tensor([9]), torch.tensor([0]), block_table=bt,
          query_start_loc=torch.tensor([0, 1]), num_prefills=1)
        self.assertIsNot(first, m._states[11], "position 0 must start fresh")

    def test_a_continuing_sequence_keeps_its_state(self):
        m = model()
        bt = torch.tensor([[11]])
        m(torch.tensor([1, 2]), torch.tensor([0, 1]), block_table=bt,
          query_start_loc=torch.tensor([0, 2]), num_prefills=1)
        kept = m._states[11]
        m(torch.tensor([3]), torch.tensor([2]), block_table=bt,
          query_start_loc=torch.tensor([0, 1]), num_decodes=1)
        self.assertIs(kept, m._states[11], "a decode must continue, not restart")

    def test_two_sequences_in_one_batch_do_not_leak(self):
        """Each sequence must see only its own history. Run A alone, then A
        beside B, and A's logits must be identical."""
        m = model()
        tok = torch.tensor([1, 2, 3])
        pos = torch.tensor([0, 1, 2])
        alone = m(tok, pos, block_table=torch.tensor([[11]]),
                  query_start_loc=torch.tensor([0, 3]), num_prefills=1)
        m.reset()
        both = m(torch.cat([tok, torch.tensor([8, 9])]),
                 torch.cat([pos, torch.tensor([0, 1])]),
                 block_table=torch.tensor([[11], [22]]),
                 query_start_loc=torch.tensor([0, 3, 5]), num_prefills=2)
        self.assertTrue(torch.equal(alone, both[:3]),
                        "sequence A changed when B joined the batch")

    def test_release_and_reset_drop_state(self):
        m = model()
        m(torch.tensor([1]), torch.tensor([0]), block_table=torch.tensor([[11]]),
          query_start_loc=torch.tensor([0, 1]), num_prefills=1)
        m.release(11)
        self.assertEqual([], sorted(m._states))
        m(torch.tensor([1]), torch.tensor([0]), block_table=torch.tensor([[11]]),
          query_start_loc=torch.tensor([0, 1]), num_prefills=1)
        m.reset()
        self.assertEqual([], sorted(m._states))


class StatelessPathTest(unittest.TestCase):
    """With slot_mapping AND block_table, V4 keeps no Python-side state.

    That is not an optimisation, it is a requirement. A live server interleaves
    warmup calls at position 0 using the same block ids as a running sequence:

        [probe 6] tok=[671,6102,294,8760,344] pos=[0,1,2,3,4] np=1   <- prompt
        [probe 7] tok=[1]                     pos=[0]         nd=1   <- dummy

    The old per-sequence state was keyed on block_table[i,0] and reset whenever
    positions[0] == 0, so the dummy call WIPED the prompt's window and every
    decode step attended only its own token -- degenerate repetition from
    correctly-loaded weights. There is no keying fix, because the identity is
    not in the arguments; the model has to stop keeping state.
    """

    class _Cache:
        # 128, not TND's default 16: a ratio-128 layer's compression window
        # must fit inside one block, which is the same rule V4PagedKVCache
        # enforces for the entry pools. The adapter now refuses 16 rather than
        # serving a compressing layer with no compressed blocks.
        num_blocks, block_size = 8, 128

    def test_slot_mapping_and_block_table_select_the_stateless_path(self):
        m = model()
        out = m(torch.tensor([1, 2, 3]), torch.tensor([0, 1, 2]),
                kv_cache=self._Cache(), slot_mapping=torch.tensor([0, 1, 2]),
                block_table=torch.tensor([[0]]),
                query_start_loc=torch.tensor([0, 3]), num_prefills=1)
        self.assertEqual((3, VOCAB), tuple(out.shape))
        self.assertTrue(torch.isfinite(out).all())
        self.assertEqual({}, m._states, "the stateless path must keep no state")

    def test_an_interleaved_position_zero_call_cannot_wipe_history(self):
        """THE REGRESSION, in the shape the server actually produces."""
        m = model()
        c, bt = self._Cache(), torch.tensor([[0]])
        common = dict(kv_cache=c, block_table=bt, num_prefills=1)
        a = m(torch.tensor([1, 2, 3]), torch.tensor([0, 1, 2]),
              slot_mapping=torch.tensor([0, 1, 2]),
              query_start_loc=torch.tensor([0, 3]), **common)
        # a dummy warmup at position 0, exactly as the server issues
        m(torch.tensor([1]), torch.tensor([0]), slot_mapping=torch.tensor([0]),
          query_start_loc=torch.tensor([0, 1]), **common)
        b = m(torch.tensor([1, 2, 3]), torch.tensor([0, 1, 2]),
              slot_mapping=torch.tensor([0, 1, 2]),
              query_start_loc=torch.tensor([0, 3]), **common)
        self.assertTrue(torch.equal(a, b),
                        "an interleaved position-0 call changed the result")

    def test_a_block_size_too_small_for_the_ratios_is_refused(self):
        """Serving without the compressor is the defect, not a fallback: 41 of
        V4-Flash's 43 layers compress, so the answers come out fluent and
        wrong. The refusal names the knob to change."""
        class _Small:
            num_blocks, block_size = 8, 16
        m = model()
        with self.assertRaises(ValueError) as cm:
            m(torch.tensor([1, 2, 3]), torch.tensor([0, 1, 2]),
              kv_cache=_Small(), slot_mapping=torch.tensor([0, 1, 2]),
              block_table=torch.tensor([[0]]),
              query_start_loc=torch.tensor([0, 3]), num_prefills=1)
        msg = str(cm.exception)
        self.assertIn("block_size", msg)
        self.assertIn("128", msg)

    def test_a_prefill_row_not_starting_at_zero_runs_token_by_token(self):
        """`prefill_paged` runs a prompt with start_pos=0. A chunked prefill
        (chunk 2+) or the output replay after a preempt/resume hands the
        adapter a multi-token row whose first position is not 0. Computing it
        as if it were 0 gives finite, fluent, wrong output; refusing it kills
        the server on the first preemption under KV pressure (2026-09-09,
        pressure matrix). So the row takes the token loop, and it must equal
        the same tokens decoded one at a time.

        Through the adapter only the chunk's last row is compared. It is the
        row the sampler reads (`sample_indices[row] = end - 1`,
        csrc/core/batch_assembler.cpp), and the only row whose logits the
        runner computes for a chunk without MTP
        (P1b). Every row is compared
        on the stack's `prefill_paged(start_pos=4)`, the call the adapter
        makes."""
        def prompt(m):
            return m(torch.tensor([1, 2, 3, 4]), torch.tensor([0, 1, 2, 3]),
                     kv_cache=self._Cache(), slot_mapping=torch.tensor([0, 1, 2, 3]),
                     block_table=torch.tensor([[0]]),
                     query_start_loc=torch.tensor([0, 4]), num_prefills=1)

        def close(got, want):
            self.assertTrue(torch.allclose(got.float(), want.float(), atol=1e-2, rtol=1e-2),
                            f"max |diff| {(got.float() - want.float()).abs().max():.3e}")
        a = model()
        prompt(a)
        chunk = a(torch.tensor([5, 6, 7]), torch.tensor([4, 5, 6]),
                  kv_cache=self._Cache(), slot_mapping=torch.tensor([4, 5, 6]),
                  block_table=torch.tensor([[0]]),
                  query_start_loc=torch.tensor([0, 3]), num_prefills=1)
        self.assertEqual((3, VOCAB), tuple(chunk.shape))
        b = model()
        prompt(b)
        steps = [b(torch.tensor([t]), torch.tensor([p]), kv_cache=self._Cache(),
                   slot_mapping=torch.tensor([p]), block_table=torch.tensor([[0]]),
                   query_start_loc=torch.tensor([0, 1]), num_decodes=1)
                 for t, p in ((5, 4), (6, 5), (7, 6))]
        want = torch.cat(steps)
        close(chunk[-1], want[-1])
        d = model()
        prompt(d)
        with torch.no_grad():
            rows = d.stack.prefill_paged(torch.tensor([[5, 6, 7]]), d._win, torch.tensor([0]),
                                         torch.tensor([4, 5, 6]), comps=d._comps,
                                         start_pos=4)[0]
        close(rows, want)
        # and a prompt row in the same step still takes prefill_paged: the
        # two kinds of row coexist
        c = model()
        prompt(c)
        both = c(torch.tensor([5, 6, 7, 9, 9]), torch.tensor([4, 5, 6, 0, 1]),
                 kv_cache=self._Cache(), slot_mapping=torch.tensor([4, 5, 6, 16, 17]),
                 block_table=torch.tensor([[0], [1]]),
                 query_start_loc=torch.tensor([0, 3, 5]), num_prefills=2)
        close(both[2], want[-1])

    def test_several_prompts_in_one_step_take_one_prefill_call(self):
        """Three ragged prompts in one step must equal each prompt alone, and
        go through ONE `prefill_paged` call (padded, with `lengths`), not
        three. Before 2026-09-09 a step with 16 new prompts cost 16 calls and
        10.0 s."""
        import unittest.mock
        toks = {0: [1, 2, 3, 4, 5], 1: [7, 8, 9, 10, 11, 12, 13, 14, 15], 2: [20, 21, 22]}
        alone = {}
        for r, t in toks.items():
            m = model()
            alone[r] = m(torch.tensor(t), torch.arange(len(t)),
                         kv_cache=self._Cache(), slot_mapping=torch.arange(len(t)) + 16 * r,
                         block_table=torch.tensor([[r]]),
                         query_start_loc=torch.tensor([0, len(t)]), num_prefills=1)
        m = model()
        flat = torch.tensor(sum((toks[r] for r in range(3)), []))
        pos = torch.cat([torch.arange(len(toks[r])) for r in range(3)])
        slots = torch.cat([torch.arange(len(toks[r])) + 16 * r for r in range(3)])
        qsl = torch.tensor([0, 5, 14, 17])
        with unittest.mock.patch.object(m.stack, "prefill_paged",
                                        wraps=m.stack.prefill_paged) as pp:
            out = m(flat, pos, kv_cache=self._Cache(), slot_mapping=slots,
                    block_table=torch.tensor([[0], [1], [2]]),
                    query_start_loc=qsl, num_prefills=3)
        self.assertEqual(1, pp.call_count, "three prompts must be one padded call")
        self.assertEqual([9, 5, 3], list(pp.call_args.kwargs["lengths"]), "longest first")
        for r in range(3):
            lo, hi = int(qsl[r]), int(qsl[r + 1])
            self.assertTrue(
                torch.allclose(out[lo:hi].float(), alone[r].float(), atol=2e-2, rtol=2e-2),
                f"prompt {r}: max |diff| {(out[lo:hi].float() - alone[r].float()).abs().max():.3e}")

    def test_prompt_grouping_pays_at_most_a_few_pad_tokens(self):
        """A prompt joins a batch only while it needs at most `pad` pad tokens.
        The default moved with the measurement: 16 when a token cost 7.2 ms and a
        call 150 ms (2026-09-09), 512 when a token costs 0.22-0.34 ms and a call
        ~200 ms (ladder v93, 2026-09-14) -- a ragged 60-300-token wave is now one
        group instead of ~10 calls."""
        from tnd.models.deepseek_v4_runner import _prefill_groups, _PREFILL_PAD_TOKENS
        self.assertEqual(512, _PREFILL_PAD_TOKENS)
        # sixteen equal prompts: one group, no padding
        self.assertEqual(1, len(_prefill_groups([(i, 128) for i in range(16)])))
        # lengths 15 apart under the OLD 16-pad rule: pairs (15 pads <= 16), never triples
        rows = [(i, 60 + 15 * i) for i in range(16)]
        g = _prefill_groups(rows, pad=16)
        self.assertEqual(8, len(g))
        self.assertTrue(all(len(x) == 2 for x in g), g)
        # the same ragged wave under the default: one call
        self.assertEqual(1, len(_prefill_groups(rows)))
        # a 2,048-token prompt does not drag 100-token prompts to 2,048 pads
        g = _prefill_groups([(0, 2048)] + [(i, 100) for i in range(1, 16)])
        self.assertEqual([[0]], g[:1]); self.assertEqual(15, len(g[1]))
        # one 8,000-token prompt beside fifteen 100-token ones: alone, then the 15
        rows = [(0, 8000)] + [(i, 100) for i in range(1, 16)]
        g = _prefill_groups(rows)
        self.assertEqual([[0]], g[:1])
        self.assertEqual(15, len(g[1]))
        # the token cap splits a group that would exceed it
        self.assertEqual(2, len(_prefill_groups([(i, 1000) for i in range(10)], cap=5000)))
        # a wider allowance is a parameter, not a code change
        self.assertEqual(1, len(_prefill_groups([(i, 60 + 15 * i) for i in range(16)], pad=300)))
        self.assertEqual([], _prefill_groups([]))

    def test_without_slots_it_uses_the_stateful_path(self):
        """Direct callers that pass no slot_mapping still work."""
        m = model()
        out = m(torch.tensor([1, 2, 3]), torch.tensor([0, 1, 2]),
                block_table=torch.tensor([[11]]),
                query_start_loc=torch.tensor([0, 3]), num_prefills=1)
        self.assertEqual((3, VOCAB), tuple(out.shape))
        self.assertIn(11, m._states)


if __name__ == "__main__":
    unittest.main(verbosity=2)
