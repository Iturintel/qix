"""Hybrid (linear + full attention) KV sizing in `tnd.serve`: the weight bytes the loader keeps.

Qwen3.6-35B-A3B on one 80 GB H100 (build 48673281227): the start-up estimate counted the
checkpoint's vision tower and MTP layer as resident weights, which the loader drops. With
65.39 GiB of weights and 6.47 GiB of linear state, the pool then priced out at the floor.
These tests call the sizing functions directly on CPU, with the byte counts of that run.

    PYTHONPATH=python python3 -m pytest tests/test_hybrid_kv_sizing.py -v
"""
from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
import types
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

from tnd.model_loader import dropped_tensor_prefixes  # noqa: E402
from tnd.serve import (_checkpoint_weight_bytes, _estimate_pool_tokens,  # noqa: E402
                       _weight_bytes_per_gpu)

GIB = 1024 ** 3
H100_BYTES = 85_017_000_000          # `torch.cuda.get_device_properties(0).total_memory`, 80 GB class
KV_PER_TOKEN = 20_480                # 10 full-attention layers x 2 (K, V) x 2 KV heads x 256 x 2 B


def _tensor(n_bytes: int, start: int) -> dict:
    return {"dtype": "U8", "shape": [n_bytes], "data_offsets": [start, start + n_bytes]}


def _wrapper_config():
    return types.SimpleNamespace(
        architectures=["Qwen3_5MoeForConditionalGeneration"],
        text_config=types.SimpleNamespace(num_hidden_layers=40, layer_types=[]),
    )


class HybridKvSizing(unittest.TestCase):

    def test_the_wrapper_names_the_towers_the_loader_drops(self):
        self.assertEqual(dropped_tensor_prefixes(_wrapper_config()), ("model.visual.", "mtp."))
        plain = types.SimpleNamespace(architectures=["LlamaForCausalLM"])
        self.assertEqual(dropped_tensor_prefixes(plain), ())

    def test_dropped_tensors_are_not_counted_even_when_the_mtp_flag_is_set(self):
        header = {
            "__metadata__": {},
            "model.language_model.layers.0.mlp.experts.0.w": _tensor(1000, 0),
            "model.language_model.embed_tokens.weight": _tensor(400, 1000),
            "model.visual.blocks.0.w": _tensor(300, 1400),
            "mtp.layers.0.w": _tensor(200, 1700),
        }
        drop = dropped_tensor_prefixes(_wrapper_config())
        self.assertEqual(_weight_bytes_per_gpu([header], 1, drop_prefixes=drop), 1400)
        self.assertEqual(_weight_bytes_per_gpu([header], 1, include_mtp=True, drop_prefixes=drop), 1400)
        # No drop list: a non-hybrid model counts as before.
        self.assertEqual(_weight_bytes_per_gpu([header], 1), 1700)
        self.assertEqual(_weight_bytes_per_gpu([header], 1, include_mtp=True), 1900)

    def test_block_fp8_weights_are_counted_at_their_width_on_the_gpu(self):
        """Qwen3.6-35B-A3B-FP8: resident experts stay e4m3 (1 B); dense FP8 weights
        dequantize to bf16 (2 B) unless TND_DENSE_FP8_RESIDENT=1."""
        from unittest import mock

        def f8(n, start):
            return {"dtype": "F8_E4M3", "shape": [n], "data_offsets": [start, start + n]}
        attn = "model.language_model.layers.0.self_attn.o_proj.weight"
        expert = "model.language_model.layers.0.mlp.experts.0.down_proj.weight"
        header = {attn: f8(1000, 0), attn + "_scale_inv": _tensor(4, 1000),
                  expert: f8(3000, 1004), expert + "_scale_inv": _tensor(4, 4004),
                  "model.language_model.norm.weight": _tensor(100, 4008)}
        env = {k: v for k, v in os.environ.items()
               if k not in ("TND_EXPERT_FP8_RESIDENT", "TND_DENSE_FP8_RESIDENT")}
        with mock.patch.dict(os.environ, env, clear=True):
            # auto: experts resident at 1 B, the dense FP8 weight doubles, scales and bf16 as is
            self.assertEqual(_weight_bytes_per_gpu([header], 1), 2000 + 4 + 3000 + 4 + 100)
        with mock.patch.dict(os.environ, dict(env, TND_EXPERT_FP8_RESIDENT="0"), clear=True):
            self.assertEqual(_weight_bytes_per_gpu([header], 1), 2000 + 4 + 6000 + 4 + 100)
        with mock.patch.dict(os.environ, dict(env, TND_DENSE_FP8_RESIDENT="1"), clear=True):
            self.assertEqual(_weight_bytes_per_gpu([header], 1), 1000 + 4 + 3000 + 4 + 100)

    def test_a_checkpoint_on_disk_is_counted_at_the_bytes_the_loader_keeps(self):
        header = {"model.language_model.lm.w": _tensor(5000, 0),
                  "model.visual.proj.w": _tensor(700, 5000)}
        raw = json.dumps(header).encode()
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "model.safetensors"), "wb") as f:
                f.write(struct.pack("<Q", len(raw)) + raw + bytes(5700))
            self.assertEqual(_checkpoint_weight_bytes(d, None, 1), 5700)
            self.assertEqual(_checkpoint_weight_bytes(d, None, 1, ("model.visual.",)), 5000)

    def test_the_pool_is_not_at_the_floor_once_the_dropped_towers_are_left_out(self):
        args = types.SimpleNamespace(gpu_memory_utilization=None, expert_parallel_size=1,
                                     tensor_parallel_size=1)
        listed = int(65.39 * GIB)             # headers summed whole: vision tower and MTP included
        kept = listed - 2_580_000_000          # lane F4: the dropped towers weigh 2.58 GB
        state = int(6.47 * GIB)                # 107 request slots x 61.9 MiB of linear state
        counted_whole = _estimate_pool_tokens(args, listed + state, KV_PER_TOKEN, H100_BYTES,
                                              engine_share=True)
        counted_kept = _estimate_pool_tokens(args, kept + state, KV_PER_TOKEN, H100_BYTES,
                                             engine_share=True)
        self.assertGreater(counted_kept, counted_whole)
        # The 2.58 GB it no longer counts goes to the pool, at 20,480 B per token.
        self.assertAlmostEqual(counted_kept - counted_whole, 2_580_000_000 / KV_PER_TOKEN, delta=1)
        # 512 blocks of 16 tokens is the floor `compute_auto_num_gpu_blocks` raises a starved pool to.
        self.assertGreater(counted_kept, 512 * 16)
        self.assertGreater(counted_kept, 100_000)

    def test_the_pool_estimate_is_within_5_percent_of_the_pool_the_h100_start_grew_to(self):
        """Gate F4 on the second H100 screen (DEB, zero-flag start): weights
        64.56 GiB, linear state 7.13 GiB held back, a 79.22 GiB card. The start logged
        `est pool=145667` and then grew the pool to 11,446 blocks = 183,136 tokens (-20.5 %)."""
        args = types.SimpleNamespace(gpu_memory_utilization=None, expert_parallel_size=1,
                                     tensor_parallel_size=1)
        card = int(79.22 * GIB)
        est = _estimate_pool_tokens(args, int(64.56 * GIB) + int(7.13 * GIB), KV_PER_TOKEN, card,
                                    engine_share=True)
        self.assertLess(abs(est - 183_136) / 183_136, 0.05)
        self.assertLessEqual(est, 183_136)       # the safe side: rows are sized from a pool it reaches


if __name__ == "__main__":
    unittest.main()
