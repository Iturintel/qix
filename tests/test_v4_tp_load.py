"""The V4 loader under tensor parallelism, against the same synthetic checkpoint
`tests/test_v4_weight_loading.py` writes: a rank's stack, filled by the real
`load_v4_weights`, must hold exactly what `tp_slice_state_dict` cuts from the
full stack loaded from the same files. This is the test that would have caught
the first GPU failure (2026-10-19, 4xB200, TP=2): `attn_sink`, a bare tensor,
was sliced twice and rank 1 refused the load.
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))
sys.path.insert(0, _HERE)

import torch  # noqa: E402

from tnd.config import V4TpShard  # noqa: E402
from tnd.models.deepseek_v4_stack import V4LayerStack  # noqa: E402
from tnd.models.deepseek_v4_weights import load_v4_weights, tp_slice_state_dict  # noqa: E402
from test_v4_weight_loading import (D, HD, INTER, NE, NH, OG, OL,  # noqa: E402
                                    build, write_checkpoint)


def shard(world: int, rank: int) -> V4TpShard:
    return V4TpShard(
        world=world, rank=rank, hidden_size=D, head_dim=HD, o_lora_rank=OL,
        n_heads_global=NH, n_heads_local=NH // world, head_lo=rank * (NH // world),
        o_groups_global=OG, o_groups_local=OG // world, group_lo=rank * (OG // world),
        n_routed_global=NE, n_routed_local=NE // world, expert_lo=rank * (NE // world),
        shared_inter_global=INTER, shared_inter_local=INTER // world,
        inter_lo=rank * (INTER // world), quant_block=None)


class TpLoadTest(unittest.TestCase):

    def test_each_rank_loads_its_slice_of_the_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            idx = write_checkpoint(d, packed=False)
            full = build(packed=False)
            rep = load_v4_weights(full, idx, d, dtype=torch.bfloat16)
            self.assertEqual(([], []), (rep["errors"], rep["unfilled"]))
            full_sd = full.state_dict()
            for rank in range(2):
                tp = shard(2, rank)
                torch.manual_seed(0)
                st = V4LayerStack(**{**_kwargs(), "tp": tp})   # the same tiny stack at this rank's dims
                rep = load_v4_weights(st, idx, d, dtype=torch.bfloat16)
                self.assertEqual(([], []), (rep["errors"], rep["unfilled"]), f"rank {rank}")
                want = tp_slice_state_dict(full_sd, tp)
                got = st.state_dict()
                self.assertEqual(sorted(want), sorted(got), f"rank {rank}: key sets differ")
                for k in want:
                    self.assertTrue(torch.equal(want[k].to(got[k].dtype), got[k]),
                                    f"rank {rank}: {k} differs from the full model's slice")
                # the bare tensor that broke on the GPU
                a = st.blocks[0].attn
                self.assertEqual(NH // 2, a.attn_sink.numel())
                self.assertTrue(torch.equal(full.blocks[0].attn.attn_sink[rank * 2:(rank + 1) * 2],
                                            a.attn_sink))


def _kwargs():
    from test_v4_weight_loading import (HC, IDX_D, IDX_H, NHASH, NLAYERS, QL, RATIOS,
                                        RD, TOPK, VOCAB, WIN)
    return dict(compress_ratios=RATIOS, num_layers=NLAYERS, dim=D, n_heads=NH,
                head_dim=HD, rope_head_dim=RD, q_lora_rank=QL, o_lora_rank=OL,
                o_groups=OG, window_size=WIN, max_seq_len=128, vocab_size=VOCAB,
                hc_mult=HC, index_n_heads=IDX_H, index_head_dim=IDX_D, index_topk=8,
                n_routed_experts=NE, n_activated_experts=TOPK, moe_inter_dim=INTER,
                num_hash_layers=NHASH, dtype=torch.bfloat16, packed_experts=False,
                stacked_experts=False)


if __name__ == "__main__":
    unittest.main()
