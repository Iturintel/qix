"""On the formula path, the KV auto-sizer holds back what a model allocates
outside the block pool (`prefill_reserve_bytes`: DeepSeek-V4.1's window-plane
pool), and an explicit block count is honoured verbatim.

DeepSeek-V4's own reserves (25 GiB for one prefill step, 8 + 8 GiB for its graph
pools) are gone: the generation runner measures both at startup
(`tests/test_memory_probe.py`).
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

from tnd.model_runner_base import BaseModelRunner  # noqa: E402
from tnd.models.deepseek_v4_runner import V4ForCausalLM  # noqa: E402

GIB = 1 << 30
PER_BLOCK = 4 * (1 << 20)
TOTAL, FREE = 100 * GIB, 60 * GIB

CFG = dict(
    architectures=["DeepseekV4ForCausalLM"],
    compress_ratios=[0, 4, 128, 4, 0], num_hidden_layers=4,
    hidden_size=64, num_attention_heads=4, head_dim=32, qk_rope_head_dim=8,
    q_lora_rank=32, o_lora_rank=8, o_groups=2, sliding_window=8,
    vocab_size=64, rope_theta=10000, compress_rope_theta=160000,
    rope_scaling={"original_max_position_embeddings": 65536, "factor": 16,
                  "beta_fast": 32, "beta_slow": 1},
    index_n_heads=4, index_head_dim=32, index_topk=2,
    n_routed_experts=4, num_experts_per_tok=2, moe_intermediate_size=64,
    num_hash_layers=1, n_shared_experts=1, scoring_func="sqrtsoftplus",
    routed_scaling_factor=1.5, swiglu_limit=10.0, hc_mult=4,
    hc_sinkhorn_iters=20, rms_norm_eps=1e-6, hc_eps=1e-6,
    num_nextn_predict_layers=1,
)


def _fake_self(model):
    return types.SimpleNamespace(model=model, gpu_memory_utilization=0.9, device="cuda",
                                 max_batch_size=8, max_blocks_per_seq=64,
                                 config=types.SimpleNamespace(),
                                 # V4 keeps no window ring (only gpt-oss does): nothing held back
                                 _window_ring_bytes=lambda: 0)


def _blocks(model, tokens=2048) -> int:
    with mock.patch("torch.cuda.is_available", return_value=True), \
         mock.patch("torch.cuda.synchronize"), \
         mock.patch("torch.cuda.mem_get_info", return_value=(FREE, TOTAL)), \
         mock.patch("tnd.model_runner_base.log_gpu_memory"), \
         mock.patch("tnd.model_runner_base.ep_reserve_bytes", return_value=0):
        return BaseModelRunner._resolve_num_gpu_blocks(
            _fake_self(model), requested=None, block_size=16, dtype=torch.float16,
            max_num_batched_tokens=tokens, hf_config=types.SimpleNamespace(),
            per_block_bytes=PER_BLOCK)


class PrefillReserveTest(unittest.TestCase):

    def test_the_reserve_comes_out_of_the_kv_budget_block_for_block(self):
        plain = types.SimpleNamespace()
        seen = []

        def reserve(tokens):
            seen.append(tokens)
            return 10 * GIB
        reserving = types.SimpleNamespace(prefill_reserve_bytes=reserve)
        self.assertEqual(_blocks(plain) - _blocks(reserving), 10 * GIB // PER_BLOCK)
        self.assertEqual(seen, [2048], "the hook is told the per-step token budget")

    def test_an_explicit_block_count_is_honoured_verbatim(self):
        reserving = types.SimpleNamespace(prefill_reserve_bytes=lambda t: 10 * GIB)
        self.assertEqual(BaseModelRunner._resolve_num_gpu_blocks(
            _fake_self(reserving), requested=777, block_size=16, dtype=torch.float16,
            max_num_batched_tokens=0), 777)

    def test_v4_holds_no_reserve_of_its_own(self):
        m = V4ForCausalLM(types.SimpleNamespace(**CFG), max_seq_len=512, dtype=torch.float32)
        self.assertFalse(hasattr(m, "prefill_reserve_bytes"))
        self.assertFalse(hasattr(m, "graph_reserve_bytes"))


if __name__ == "__main__":
    unittest.main()
