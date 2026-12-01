"""Chunk 2+ of a chunked prefill scores the indexer against ONE copy of the keys.

The rows of a mid-sequence chunk are consecutive tokens of one sequence, so every
row reads the same entry order; only how far each row may look differs. The
decode-path call gathered that list once per row and up-cast every copy --
`[B, Kc, d]` bf16 + fp32 of the same `[Kc, d]` keys, per CSA layer -- before
scoring. `select_blocks_shared_keys` gathers once (Phase 3a of
).

Two oracles. The unit test pins the shared form to the per-row form
(`select_blocks_decode_chunked` on the B-fold gather) on random data. The model
test runs a 48-token prompt (12 CSA entries, index_topk=2, so selection is
live) as one chunk and as two, and requires the same logits at every position
of the second chunk -- and that the second chunk actually took the shared-key
path. The first chunk runs through the runner; the second calls the stack's
`prefill_paged(start_pos=24)`, the runner's call for a context row, because
the runner keeps only a chunk's last row.
"""
from __future__ import annotations

import os
import sys
import types
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

from tnd import dsa_index  # noqa: E402
from tnd.dsa_index import select_blocks_decode_chunked, select_blocks_shared_keys  # noqa: E402
from tnd.models import deepseek_v4_attention  # noqa: E402
from tnd.models.deepseek_v4_runner import V4ForCausalLM  # noqa: E402

VOCAB = 64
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


def _model():
    torch.manual_seed(0)
    return V4ForCausalLM(types.SimpleNamespace(**CFG), max_seq_len=512,
                         dtype=torch.float32)


def _prefill(m, tokens, start, block_id=1):
    """Tokens ``start .. start+n-1`` of the sequence in block ``block_id``: a
    first chunk when ``start == 0``, else a context row (chunk 2+)."""
    n = len(tokens)
    pos = torch.arange(n) + start
    return m(torch.tensor(tokens), pos, kv_cache=_Cache(),
             slot_mapping=block_id * BS + pos, block_table=torch.tensor([[block_id]]),
             query_start_loc=torch.tensor([0, n]), num_prefills=1)


def _chunk_two(m, tokens, start, block_id=1):
    """Tokens ``start .. start+n-1`` as chunk 2+, every row's logits ``[n, V]``:
    the `prefill_paged(start_pos=start)` call the runner makes for a context
    row. The runner itself keeps only the last row, the one the sampler reads
    (P1b)."""
    pos = torch.arange(len(tokens)) + start
    with torch.no_grad():
        return m.stack.prefill_paged(torch.tensor([tokens]), m._win,
                                     torch.tensor([block_id]), block_id * BS + pos,
                                     comps=m._comps, start_pos=start)[0]


class SharedKeysEqualsPerRowTest(unittest.TestCase):

    def _data(self, B=7, H=4, d=32, Kc=23):
        torch.manual_seed(3)
        q = torch.randn(B, 1, H, d)
        keys = torch.randn(Kc, d)
        hw = torch.rand(B, 1, H)
        n_valid = torch.randint(1, Kc + 1, (B,))
        valid = torch.arange(Kc).view(1, Kc) < n_valid.view(B, 1)
        return q, keys, hw, valid

    def test_selected_sets_equal(self):
        q, keys, hw, valid = self._data()
        per_row = keys.view(1, -1, keys.shape[-1]).expand(q.shape[0], -1, -1)
        per_row = per_row * valid.unsqueeze(-1).to(per_row.dtype)   # as read_planned does
        want = select_blocks_decode_chunked(q, per_row, hw, valid, 5)
        got = select_blocks_shared_keys(q, keys, hw, valid, 5)
        self.assertEqual(got.shape, want.shape)
        for b in range(q.shape[0]):
            self.assertEqual(sorted(got[b].tolist()), sorted(want[b].tolist()), f"row {b}")

    def test_chunked_over_rows_under_the_cap(self):
        q, keys, hw, valid = self._data(B=9)
        want = select_blocks_shared_keys(q, keys, hw, valid, 4)
        calls = []
        orig = torch.matmul

        def spy(a, b):
            calls.append(a.shape[0])
            return orig(a, b)
        H, Kc = q.shape[2], keys.shape[0]
        with mock.patch.object(torch, "matmul", spy):
            got = select_blocks_shared_keys(q, keys, hw, valid, 4, max_score_elems=2 * H * Kc)
        self.assertTrue(torch.equal(got, want))
        self.assertGreater(len(calls), 1, "the cap did not split the batch")
        self.assertTrue(all(c <= 2 * H for c in calls), calls)


class ChunkTwoScoresSharedKeysTest(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(1)
        self.tokens = torch.randint(0, VOCAB, (48,)).tolist()

    def test_two_chunks_equal_one_and_take_the_shared_path(self):
        one = _prefill(_model(), self.tokens, 0)
        m = _model()
        _prefill(m, self.tokens[:24], 0)
        with mock.patch.object(dsa_index,
                               "select_blocks_shared_keys",
                               wraps=dsa_index.select_blocks_shared_keys) as shared, \
                mock.patch.object(dsa_index, "select_blocks_decode_chunked",
                                  wraps=dsa_index.select_blocks_decode_chunked) as per_row:
            two = _chunk_two(m, self.tokens[24:], 24)
        self.assertGreater(shared.call_count, 0, "chunk 2 did not score shared keys")
        self.assertEqual(per_row.call_count, 0, "chunk 2 still gathered keys per row")
        torch.testing.assert_close(two, one[24:], rtol=1e-4, atol=1e-4)


class ContextRowsOfTwoSequencesTest(unittest.TestCase):
    """One forward carrying two sequences' context rows (``TND_V4_CONTEXT_BATCH=1``,
    PR #831) takes the shared-key path once per sequence. Each sequence must
    score ITS OWN keys: the two block tables differ, so keys gathered from row
    0's blocks would give the second sequence the first one's history."""

    def setUp(self):
        # This test drives the per-kind route (prompts / context rows / decode rows
        # as separate calls); P6's ragged route is default ON since 2026-10-13.
        p = mock.patch.dict(os.environ, {"TND_V4_RAGGED": "0"})
        p.start()
        self.addCleanup(p.stop)

    def test_each_sequence_scores_its_own_keys(self):
        torch.manual_seed(1)
        a = torch.randint(0, VOCAB, (48,)).tolist()
        b = torch.randint(0, VOCAB, (48,)).tolist()
        want_a = _prefill(_model(), a, 0, block_id=1)[24:]
        want_b = _prefill(_model(), b, 0, block_id=2)[24:]

        m = _model()
        _prefill(m, a[:24], 0, block_id=1)
        _prefill(m, b[:24], 0, block_id=2)
        pos = torch.cat([torch.arange(24, 48), torch.arange(24, 48)])
        slots = torch.cat([1 * BS + torch.arange(24, 48), 2 * BS + torch.arange(24, 48)])
        with mock.patch.dict(os.environ, {"TND_V4_CONTEXT_BATCH": "1"}), \
                mock.patch.object(dsa_index, "select_blocks_shared_keys",
                                  wraps=dsa_index.select_blocks_shared_keys) as shared:
            got = m(torch.tensor(a[24:] + b[24:]), pos, kv_cache=_Cache(),
                    slot_mapping=slots, block_table=torch.tensor([[1], [2]]),
                    query_start_loc=torch.tensor([0, 24, 48]), num_prefills=2)
        self.assertGreater(shared.call_count, 0, "the context rows did not score shared keys")
        torch.testing.assert_close(got[:24], want_a, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(got[24:], want_b, rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
