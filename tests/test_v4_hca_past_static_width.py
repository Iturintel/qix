"""An eager decode step past the HCA arena's static width attends EVERY HCA
entry, not the first `index_topk` of them.

Every attention arena is built with ``kmax_comp = index_topk`` (512 on
V4-Flash) so the decode gather has a static shape for CUDA graphs. A CSA layer
past that count selects with its indexer. An HCA layer has no indexer: its
plan gathered the first 512 entries and masked the rest off, so every eager
step past 512 x 128 = 65,536 tokens attended a truncated history, silently
(Phase 7 of). The eager plan
of a non-overlap arena now widens to the real entry count.

Oracle: prefill, which attends every HCA entry. Here ``index_topk = 2`` so the
HCA arena's static width is 2 entries = 256 tokens; a 400-token prompt closes
3, and the decode step at position 400 must give prefill's last-query logits.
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
    return V4ForCausalLM(types.SimpleNamespace(**CFG), max_seq_len=1024,
                         dtype=torch.float32)


def _prefill(m, tokens, block_table):
    n = len(tokens)
    pos = torch.arange(n)
    slots = block_table.view(-1)[pos // BS] * BS + pos % BS
    return m(torch.tensor(tokens), pos, kv_cache=_Cache(), slot_mapping=slots,
             block_table=block_table, query_start_loc=torch.tensor([0, n]), num_prefills=1)


def _decode(m, token, position, block_table):
    slot = block_table.view(-1)[position // BS] * BS + position % BS
    return m(torch.tensor([token]), torch.tensor([position]), kv_cache=_Cache(),
             slot_mapping=slot.view(1), block_table=block_table,
             query_start_loc=torch.tensor([0, 1]), num_decodes=1)


class HcaPastStaticWidthTest(unittest.TestCase):

    def test_decode_attends_every_hca_entry(self):
        torch.manual_seed(1)
        L = 400                                       # 3 HCA entries > kmax_comp = 2
        tokens = torch.randint(0, VOCAB, (L + 1,)).tolist()
        bt = torch.tensor([[1, 2, 3, 4]])
        m = _model()
        oracle = _prefill(_model(), tokens, bt)[-1]
        _prefill(m, tokens[:L], bt)
        self.assertEqual(m._comps[128].kmax_comp, 2)
        got = _decode(m, tokens[L], L, bt)[0]
        torch.testing.assert_close(got, oracle, rtol=1e-4, atol=1e-4)

    def test_the_eager_hca_plan_widens(self):
        m = _model()
        bt = torch.tensor([[1, 2, 3, 4]])
        _prefill(m, [1, 2, 3], bt)                    # builds the arenas
        c = m._comps[128]
        plan = c.plan(bt, torch.tensor([400]))
        self.assertEqual(plan["Kc"], 3)
        self.assertEqual(int(plan["ent_valid"].sum()), 3)
        # the CSA arena keeps its static width: selection replaces ids past it
        self.assertEqual(m._comps[4].plan(bt, torch.tensor([400]))["Kc"], 2)


if __name__ == "__main__":
    unittest.main()
