"""The lightning indexer runs in paged DECODE, so a sequence keeps generating
past `index_topk` compressed entries.

WHAT WAS WRONG. `V4Attention.decode_step_paged` attended every compressed entry
and raised `NotImplementedError` once a CSA layer had more of them than
`index_topk`: the 513th entry forms at 513 x 4 = 2,052 tokens of context on V4-Flash (the
window coexists with the entries; it does not add to the count). A 50,000-
token prefill therefore could not emit its first token. Prefill has run the
indexer all along; decode did not, because the indexer's own compressed cache
had no paged home.

THE ORACLE IS PREFILL, WHICH WAS CHECKED AGAINST DEEPSEEK'S REFERENCE. On a
prompt of L tokens followed by t decode steps, the decode step at position
L+t must produce the logits `prefill_paged` produces for the last query of the
prompt of L+t+1 tokens. Prefill selects with the causal per-block rule, so at
the last query it sees exactly the `(L+t+1)//4` entries decode sees, and picks
the same top-k from them.

The model here is tiny but has the structure that matters: a ratio-4 layer with
an indexer whose `index_topk` (2) is far below the number of entries a 48-token
prompt produces (12), so selection is live, not a pass-through.
"""
from __future__ import annotations

import os
import sys
import types
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

from tnd.models.deepseek_v4_runner import V4ForCausalLM  # noqa: E402

VOCAB = 64
# index_head_dim must be a multiple of the fp4 block (32) and a power of two
# (Hadamard); 32 is the smallest such value.
CFG = dict(
    architectures=["DeepseekV4ForCausalLM"],
    compress_ratios=[0, 4, 128, 4, 0], num_hidden_layers=4,
    hidden_size=64, num_attention_heads=4, head_dim=32, qk_rope_head_dim=8,
    q_lora_rank=32, o_lora_rank=8, o_groups=2, sliding_window=8,
    vocab_size=VOCAB, rope_theta=10000, compress_rope_theta=160000,
    rope_scaling={"original_max_position_embeddings": 65536, "factor": 16,
                  "beta_fast": 32, "beta_slow": 1},
    index_n_heads=4, index_head_dim=32, index_topk=2,
    n_routed_experts=4, num_experts_per_tok=2, moe_intermediate_size=64,
    num_hash_layers=1, n_shared_experts=1, scoring_func="sqrtsoftplus",
    routed_scaling_factor=1.5, swiglu_limit=10.0, hc_mult=4,
    hc_sinkhorn_iters=20, rms_norm_eps=1e-6, hc_eps=1e-6,
    num_nextn_predict_layers=1,
)
BS = 128


class _Cache:
    num_blocks, block_size = 8, BS


def model():
    torch.manual_seed(0)
    return V4ForCausalLM(types.SimpleNamespace(**CFG), max_seq_len=512,
                         dtype=torch.float32)


def prefill_logits(m, tokens, block_id=1):
    n = len(tokens)
    pos = torch.arange(n)
    return m(torch.tensor(tokens), pos, kv_cache=_Cache(),
             slot_mapping=block_id * BS + pos, block_table=torch.tensor([[block_id]]),
             query_start_loc=torch.tensor([0, n]), num_prefills=1)


def decode_logits(m, token, position, block_id=1):
    return m(torch.tensor([token]), torch.tensor([position]), kv_cache=_Cache(),
             slot_mapping=torch.tensor([block_id * BS + position]),
             block_table=torch.tensor([[block_id]]),
             query_start_loc=torch.tensor([0, 1]), num_decodes=1)


class DecodeIndexerTest(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(1)
        self.tokens = torch.randint(0, VOCAB, (64,)).tolist()

    def test_the_runner_builds_an_indexer_arena(self):
        m = model()
        prefill_logits(m, self.tokens[:8])
        self.assertIn("index", m._comps)
        self.assertEqual(m._comps["index"].width, CFG["index_head_dim"])
        self.assertEqual(m._comps["index"].ratio, 4)
        # one row per CSA layer, same as the ratio-4 arena
        self.assertEqual(m._comps["index"].n_layers, m._comps[4].n_layers)

    def test_decode_past_index_topk_no_longer_refuses(self):
        m = model()
        L = 48                                    # 12 entries > index_topk = 2
        prefill_logits(m, self.tokens[:L])
        out = decode_logits(m, self.tokens[L], L)
        self.assertEqual((1, VOCAB), tuple(out.shape))
        self.assertTrue(torch.isfinite(out).all())

    def test_decode_matches_prefill_at_every_step_past_topk(self):
        """The oracle: decode at position L+t == prefill of L+t+1 tokens, last row."""
        m = model()
        L, steps = 44, 8
        prefill_logits(m, self.tokens[:L])
        for t in range(steps):
            got = decode_logits(m, self.tokens[L + t], L + t)[0]
            want = prefill_logits(model(), self.tokens[: L + t + 1])[-1]
            self.assertTrue(
                torch.allclose(got, want, atol=2e-3, rtol=2e-3),
                f"step {t} (position {L + t}): max |diff| = "
                f"{(got - want).abs().max().item():.3e}")

    def test_decode_selects_the_same_entries_prefill_selects(self):
        """Not just the logits: the SELECTED SETS, per CSA layer, per step."""
        import tnd.dsa_index as dsa
        from tnd.models.deepseek_v4_compressor import V4Indexer
        L, steps = 44, 6
        dec_sel, pre_sel = [], []
        orig_dec, orig_pre = dsa.select_blocks_decode, V4Indexer.forward

        def rec_dec(score, valid, k):
            out = orig_dec(score, valid, k)
            dec_sel.append(sorted(int(v) for v in out[0].tolist() if v >= 0))
            return out

        def rec_pre(self_, x, qr, freqs, offset=0, start_pos=0, **kw):
            idxs, kv = orig_pre(self_, x, qr, freqs, offset=offset, start_pos=start_pos,
                                **kw)
            if idxs is not None:                 # last query's ids, minus the offset
                pre_sel.append(sorted(int(v) - offset for v in idxs[0, -1].tolist() if v >= 0))
            return idxs, kv
        dsa.select_blocks_decode, V4Indexer.forward = rec_dec, rec_pre
        try:
            m = model()
            prefill_logits(m, self.tokens[:L])
            n_csa = sum(1 for r in CFG["compress_ratios"][:CFG["num_hidden_layers"]] if r == 4)
            for t in range(steps):
                dec_sel.clear(); pre_sel.clear()
                decode_logits(m, self.tokens[L + t], L + t)
                prefill_logits(model(), self.tokens[: L + t + 1])
                self.assertEqual(n_csa, len(dec_sel), "one decode selection per CSA layer")
                self.assertEqual(n_csa, len(pre_sel))
                for li, (d, p) in enumerate(zip(dec_sel, pre_sel)):
                    self.assertEqual(CFG["index_topk"], len(d))
                    self.assertEqual(p, d, f"step {t}, CSA layer {li}: decode {d} vs prefill {p}")
        finally:
            dsa.select_blocks_decode, V4Indexer.forward = orig_dec, orig_pre

    def test_below_index_topk_the_selection_is_a_pass_through(self):
        """With k >= entries the top-k is every entry: bit-equal to attending all."""
        from tnd.dsa_index import select_blocks_decode
        score = torch.randn(3, 5)
        valid = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 0, 0, 0], [0, 0, 0, 0, 0]]).bool()
        sel = select_blocks_decode(score, valid, index_topk=8)
        self.assertEqual((3, 5), tuple(sel.shape))
        self.assertEqual(set(range(5)), set(sel[0].tolist()))
        self.assertEqual({0, 1}, set(v for v in sel[1].tolist() if v >= 0))
        self.assertEqual(3, int((sel[1] < 0).sum()))
        self.assertTrue(bool((sel[2] < 0).all()), "a row with no entries selects nothing")

    def test_selection_keeps_the_k_highest_scores_only(self):
        from tnd.dsa_index import select_blocks_decode
        score = torch.tensor([[0.1, 5.0, 0.3, 4.0, 2.0]])
        valid = torch.ones(1, 5, dtype=torch.bool)
        sel = select_blocks_decode(score, valid, index_topk=2)
        self.assertEqual({1, 3}, set(sel[0].tolist()))
        # an invalid entry never wins, however large its stale score
        valid[0, 1] = False
        sel = select_blocks_decode(score, valid, index_topk=2)
        self.assertEqual({3, 4}, set(sel[0].tolist()))

    def test_batched_decode_equals_per_sequence_decode(self):
        """Two sequences, one past index_topk and one not, in ONE call."""
        m = model()
        a, b = self.tokens[:48], self.tokens[10:20]        # 12 entries vs 2
        pa = torch.arange(48); pb = torch.arange(10)
        m(torch.tensor(a), pa, kv_cache=_Cache(), slot_mapping=1 * BS + pa,
          block_table=torch.tensor([[1]]), query_start_loc=torch.tensor([0, 48]), num_prefills=1)
        m(torch.tensor(b), pb, kv_cache=_Cache(), slot_mapping=2 * BS + pb,
          block_table=torch.tensor([[2]]), query_start_loc=torch.tensor([0, 10]), num_prefills=1)
        both = m(torch.tensor([self.tokens[48], self.tokens[20]]), torch.tensor([48, 10]),
                 kv_cache=_Cache(), slot_mapping=torch.tensor([1 * BS + 48, 2 * BS + 10]),
                 block_table=torch.tensor([[1], [2]]),
                 query_start_loc=torch.tensor([0, 1, 2]), num_decodes=2)
        # per-sequence, on fresh copies of the same state
        m2 = model()
        m2(torch.tensor(a), pa, kv_cache=_Cache(), slot_mapping=1 * BS + pa,
           block_table=torch.tensor([[1]]), query_start_loc=torch.tensor([0, 48]), num_prefills=1)
        m2(torch.tensor(b), pb, kv_cache=_Cache(), slot_mapping=2 * BS + pb,
           block_table=torch.tensor([[2]]), query_start_loc=torch.tensor([0, 10]), num_prefills=1)
        one_a = decode_logits(m2, self.tokens[48], 48, block_id=1)[0]
        one_b = decode_logits(m2, self.tokens[20], 10, block_id=2)[0]
        self.assertTrue(torch.allclose(both[0], one_a, atol=1e-4, rtol=1e-4))
        self.assertTrue(torch.allclose(both[1], one_b, atol=1e-4, rtol=1e-4))


if __name__ == "__main__":
    unittest.main()
