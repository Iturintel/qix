"""The KV pool estimate bounds a dense model's per-sequence cap.

`--auto-config` prices a KV pool for every model. The DeepSeek-V4 and V4.1 branches leave it on
``args._auto_pool_tokens`` and `per_seq_cap_blocks` bounds ``max_blocks_per_seq`` by it. The
generic (dense) branch left nothing there, so a dense model kept its declared window however
small the pool. On a 12 GB RTX 5070 (2026-12-17, DEB run1514) Qwen3-4B kept 40,960 tokens
against an estimate of 15,594, and Llama-3.2-3B kept 131,072 against 34,170. Both starts died,
and `--max-blocks-per-seq 1576` let both serve.

The cases run `_apply_auto_config` on CPU with a header-only checkpoint (the weight bytes the
logs name) and a typed-in device profile, then resolve the cap as `_serve_tnd` does.
"""

import json
import os
import struct
import types
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import tnd.serve as serve

GIB = 2**30

QWEN3_4B = dict(num_hidden_layers=36, num_key_value_heads=8, head_dim=128, hidden_size=2560,
                num_attention_heads=32, intermediate_size=9728, vocab_size=151936,
                max_position_embeddings=40960)
LLAMA32_3B = dict(num_hidden_layers=28, num_key_value_heads=8, head_dim=128, hidden_size=3072,
                  num_attention_heads=24, intermediate_size=8192, vocab_size=128256,
                  max_position_embeddings=131072)
LLAMA31_8B = dict(LLAMA32_3B, num_hidden_layers=32, hidden_size=4096, num_attention_heads=32,
                  intermediate_size=14336)
QWEN25_7B = dict(num_hidden_layers=28, num_key_value_heads=4, head_dim=128, hidden_size=3584,
                 num_attention_heads=28, intermediate_size=18944, vocab_size=152064,
                 max_position_embeddings=32768)

# The weights are the logs' `weights ... GiB/GPU (checkpoint headers)`. The RTX totals are the
# logs' `GPU total` (torch); the H100 is's, the B200 is UNMEASURED here.
RTX_5070 = ("NVIDIA GeForce RTX 5070", int(11.50 * GIB), "12.0", 672.0, 48)
RTX_5080 = ("NVIDIA GeForce RTX 5080", int(15.47 * GIB), "12.0", 960.0, 84)
H100 = ("NVIDIA H100 80GB HBM3", 85.08e9, "9.0", 3350.0, 132)
B200 = ("NVIDIA B200", 191.5e9, "10.0", 8000.0, 148)


def _checkpoint(directory: Path, weight_bytes: int) -> None:
    header = {"__metadata__": {"format": "pt"},
              "model.embed_tokens.weight": {"dtype": "U8", "shape": [weight_bytes],
                                            "data_offsets": [0, weight_bytes]}}
    blob = json.dumps(header).encode()
    (directory / "model.safetensors").write_bytes(struct.pack("<Q", len(blob)) + blob)


def _auto(hf_fields, weight_bytes, card, **flags):
    """``(args, hf)`` after `_apply_auto_config` on ``card``."""
    name, total, cc, bw, sms = card
    hf = types.SimpleNamespace(**hf_fields)
    profile = {"name": name, "vram_gb": total / 1e9, "bandwidth_gbs": bw, "sms": sms, "cc": cc}
    env = {k: v for k, v in os.environ.items()
           if k not in ("TND_MAX_PREFILL_TOKENS", "TND_AUTOCONFIG_ARGS",
                        "TND_EP_WORLD_SIZE", "TND_TP_WORLD_SIZE")}
    with TemporaryDirectory() as d, mock.patch.dict(os.environ, env, clear=True), \
            mock.patch.object(serve, "_device_profile", return_value=profile), \
            mock.patch.object(serve, "_v41_hf_config", return_value=hf):
        _checkpoint(Path(d), weight_bytes)
        base = dict(model=d, model_revision=None, expert_parallel_size=1,
                    tensor_parallel_size=1, gpu_memory_utilization=None, max_num_seqs=64,
                    expected_seq_len=0, max_prefill_tokens=None, quantization="skip",
                    trust_remote_code=False, block_size=None, max_blocks_per_seq=None,
                    kv_cache_dtype="auto")
        base.update(flags)
        args = types.SimpleNamespace(**base)
        serve._apply_auto_config(args, explicit_max_num_seqs=False)
    return args, hf


def _cap_tokens(args, hf):
    return serve.per_seq_cap_blocks(args, hf, 16) * 16


class DenseContextCapTest(unittest.TestCase):
    def test_qwen3_4b_on_a_12_gb_card_is_capped_to_its_pool(self):
        args, hf = _auto(QWEN3_4B, int(7.49 * GIB), RTX_5070)
        pool = args._auto_pool_tokens
        self.assertLess(pool, 40960)
        self.assertLessEqual(_cap_tokens(args, hf), pool)
        self.assertGreater(_cap_tokens(args, hf), pool - 16)

    def test_the_cap_is_logged_with_the_numbers(self):
        with self.assertLogs("tnd.serve", level="INFO") as logs:
            args, _ = _auto(QWEN3_4B, int(7.49 * GIB), RTX_5070)
        line = next(m for m in logs.output if "per-sequence context" in m)
        self.assertIn(f"({args._auto_pool_tokens} tokens)", line)
        self.assertIn("declared window (40960 tokens)", line)
        self.assertIn("--max-blocks-per-seq overrides it", line)

    def test_llama32_3b_on_12_and_16_gb_cards_is_capped_below_131072(self):
        for card in (RTX_5070, RTX_5080):
            with self.subTest(card[0]):
                args, hf = _auto(LLAMA32_3B, int(5.98 * GIB), card)
                self.assertLess(_cap_tokens(args, hf), 131072)
                self.assertLessEqual(_cap_tokens(args, hf), args._auto_pool_tokens)

    def test_the_operators_max_blocks_per_seq_wins(self):
        args, hf = _auto(QWEN3_4B, int(7.49 * GIB), RTX_5070, max_blocks_per_seq=2560)
        self.assertEqual(serve.per_seq_cap_blocks(args, hf, 16), 2560)

    def test_h100_and_b200_keep_the_declared_window(self):
        for fields, weights, window in ((LLAMA31_8B, int(14.96 * GIB), 131072),
                                        (QWEN25_7B, int(14.19 * GIB), 32768),
                                        (QWEN3_4B, int(7.49 * GIB), 40960)):
            for card in (H100, B200):
                with self.subTest(card=card[0], window=window):
                    args, hf = _auto(fields, weights, card)
                    self.assertGreater(args._auto_pool_tokens, window)
                    self.assertEqual(_cap_tokens(args, hf), window)

    def test_tensor_parallelism_hands_no_pool_over(self):
        """Under TP the branch counts weights and KV whole on each rank, so its pool is low."""
        args, hf = _auto(LLAMA32_3B, int(5.98 * GIB), RTX_5070, tensor_parallel_size=2)
        self.assertIsNone(getattr(args, "_auto_pool_tokens", None))
        self.assertEqual(_cap_tokens(args, hf), 131072)


class DensePoolBoundTest(unittest.TestCase):
    def _args(self, **kw):
        base = dict(tensor_parallel_size=1)
        base.update(kw)
        return types.SimpleNamespace(**base)

    def test_a_pool_below_the_engine_floor_is_raised_to_it(self):
        bound, why = serve._dense_pool_bound_tokens(
            self._args(), 3000, weight_src="checkpoint headers", block_size=16)
        self.assertEqual(bound, 512 * 16)
        self.assertIn("floor", why)

    def test_the_dense_formula_hands_no_pool_over(self):
        bound, why = serve._dense_pool_bound_tokens(
            self._args(), 30000, weight_src="dense formula, checkpoint not on disk",
            block_size=16)
        self.assertIsNone(bound)
        self.assertIn("dense formula", why)

    def test_no_pool_says_nothing(self):
        self.assertEqual(serve._dense_pool_bound_tokens(
            self._args(), 0, weight_src="checkpoint headers", block_size=16), (None, ""))


if __name__ == "__main__":
    unittest.main()
