"""`TND_V4_WO_A=deepgemm`: V4 attention's `wo_a` kept in FP8 (plan P2), without a GPU.

Part of the DeepGEMM integration (P2). The DeepGEMM
path (`V4Attention._o_proj_fp8`) needs an sm_100 GPU and runs in
`tests/test_deepgemm_gpu.py` (`WoAAttentionTest`, `WoAEinsumTest`); the loader keeping
the bytes is `test_v4_fp8_linear.MxLoaderTest`. What runs here:

1. The flag parses ``bf16`` (unset) and ``deepgemm``; anything else raises.
2. Under the flag `wo_a` is an `Fp8BlockLinear` of the same shape; without it, the
   bf16 `nn.Linear` it always was.
3. On the CPU the FP8 layer computes with its dequantised weight: given the same
   weight values, the attention output equals the bf16 layer's bit for bit.
4. The runner's `_warm_wo_a` does nothing when no layer holds an FP8 `wo_a` on CUDA.

    python3 -m pytest tests/test_v4_wo_a_fp8.py -v
"""
from __future__ import annotations

import os
import sys
import types
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from tnd.models.deepseek_v4_fp8_linear import Fp8BlockLinear, wo_a_backend  # noqa: E402
from test_v4_fp8_linear import _attn, _env  # noqa: E402


def _freqs(rd: int, s: int) -> torch.Tensor:
    t = torch.arange(s).float()
    inv = 1.0 / (10000 ** (torch.arange(0, rd, 2).float() / rd))
    return torch.polar(torch.ones(s, rd // 2), torch.outer(t, inv))


class FlagTest(unittest.TestCase):

    def test_values(self):
        with _env():
            self.assertEqual("bf16", wo_a_backend())
        with _env(TND_V4_WO_A=""):
            self.assertEqual("bf16", wo_a_backend())
        for v in ("bf16", "deepgemm"):
            with _env(TND_V4_WO_A=v):
                self.assertEqual(v, wo_a_backend())
        with _env(TND_V4_WO_A="fp8"):
            with self.assertRaises(ValueError):
                wo_a_backend()

    def test_module_type(self):
        plain, fp8 = _attn(), _attn(TND_V4_WO_A="deepgemm")
        self.assertIsInstance(plain.wo_a, nn.Linear)
        self.assertFalse(plain.wo_a_fp8)
        self.assertIsInstance(fp8.wo_a, Fp8BlockLinear)
        self.assertTrue(fp8.wo_a_fp8)
        self.assertEqual(tuple(plain.wo_a.weight.shape), tuple(fp8.wo_a.weight.shape))
        self.assertEqual(torch.uint8, fp8.wo_a.weight.dtype)


class CpuForwardTest(unittest.TestCase):

    def test_equals_the_bf16_layer_with_the_same_weight(self):
        plain, fp8 = _attn(), _attn(TND_V4_WO_A="deepgemm")
        # every other parameter equal; wo_a: the FP8 layer's exact dequantisation
        rest = {k: v for k, v in plain.state_dict().items() if not k.startswith("wo_a.")}
        missing, unexpected = fp8.load_state_dict(rest, strict=False)
        self.assertEqual([], unexpected)
        self.assertEqual({"wo_a.weight", "wo_a.scale"}, set(missing))
        with torch.no_grad():
            plain.wo_a.weight.copy_(fp8.wo_a.dequantised(torch.float32))
        g = torch.Generator().manual_seed(3)
        x = torch.randn(2, 8, 256, generator=g)
        kvc = torch.randn(2, 8 // 4, 128, generator=g)
        f = _freqs(64, 8)
        self.assertTrue(torch.equal(plain(x, f, kv_compressed=kvc), fp8(x, f, kv_compressed=kvc)))

    def test_grouped_weight_is_the_dequantisation(self):
        fp8 = _attn(TND_V4_WO_A="deepgemm")
        w = fp8._wo_a_grouped(torch.float32)
        self.assertEqual((fp8.n_groups, fp8.o_lora_rank, fp8.wo_a.in_features), tuple(w.shape))
        self.assertTrue(torch.equal(w.reshape(fp8.wo_a.out_features, -1),
                                    fp8.wo_a.dequantised(torch.float32)))
        self.assertFalse(fp8._wo_a_fp8_ok(torch.zeros(1, dtype=torch.bfloat16)))   # CPU: twin


class RunnerHookTest(unittest.TestCase):

    def test_no_fp8_layer_no_work(self):
        from tnd.models.deepseek_v4_runner import V4ForCausalLM
        V4ForCausalLM._warm_wo_a(types.SimpleNamespace(modules=lambda: []))
        cpu = _attn(TND_V4_WO_A="deepgemm")                      # FP8, but not on CUDA
        V4ForCausalLM._warm_wo_a(types.SimpleNamespace(modules=lambda: [cpu]))


if __name__ == "__main__":
    unittest.main()
