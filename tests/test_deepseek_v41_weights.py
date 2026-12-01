"""Loading a DeepSeek-V4.1 checkpoint into TND's V4.1 tree (``deepseek_v41_weights``).

1. The format rules against the REAL checkpoint. ``header_patterns.json`` holds
   one entry per key pattern, read from the shards' safetensors headers (range
   reads, no weights). Every FP8 weight has a scale grid of one entry per 32x32
   block. Every packed FP4 expert has one scale per row and 32 inputs. The Engram
   tables have one scale per row and 32 columns. These are the grids the loader
   checks.
2. A synthetic checkpoint in those formats, built from a small V4.1 tree, loads
   into a fresh tree. Every parameter then equals its expected value:
   - FP8 32x32 for the dense projections;
   - packed FP4 for the experts;
   - the Engram table kept as FP8;
   - the rest cast.
   The same checkpoint written as safetensors shards, with weights and scales in
   different shards, loads the same way.
3. Refusals: a key with no parameter, an FP8 weight without its scale, a wrong
   scale grid, a shape mismatch, a parameter the checkpoint does not fill.

    python3 -m pytest tests/test_deepseek_v41_weights.py -v
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

_FIX = os.path.join(_HERE, "fixtures", "deepseek_v41")
_FP8_DENSE = ("attn.wq_a.weight", "attn.wq_b.weight", "attn.wkv.weight", "attn.wo_a.weight",
              "attn.wo_b.weight", "attn.indexer.wq_b.weight", "engram.wkv.weight",
              "ffn.shared_experts.w1.weight", "ffn.shared_experts.w2.weight",
              "ffn.shared_experts.w3.weight")


class TheRealCheckpointsFormats(unittest.TestCase):
    def test_scale_grids(self):
        with open(os.path.join(_FIX, "header_patterns.json")) as fh:
            pats = json.load(fh)["patterns"]
        cdiv = lambda a, b: -(-a // b)
        checked = 0
        for pat, v in pats.items():
            if not pat.endswith(".weight"):
                continue
            sc = pats.get(pat[: -len(".weight")] + ".scale")
            if v["dtype"] == "F8_E4M3" and "engram.embed" not in pat:
                self.assertEqual(sc["dtype"], "F8_E8M0", pat)
                self.assertEqual(sc["shape"], [cdiv(v["shape"][0], 32), cdiv(v["shape"][1], 32)], pat)
                checked += 1
            elif v["dtype"] == "I8":
                self.assertIn(".experts.", pat)
                self.assertEqual(sc["shape"], [v["shape"][0], v["shape"][1] * 2 // 32], pat)
                checked += 1
            elif "engram.embed" in pat:
                self.assertEqual(v["dtype"], "F8_E4M3")
                self.assertEqual(sc["shape"], [v["shape"][0], v["shape"][1] // 32], pat)
                checked += 1
            else:
                self.assertIsNone(sc, f"{pat} is {v['dtype']} but has a scale")
        self.assertGreaterEqual(checked, 20)


def _pack_fp4(codes: "torch.Tensor") -> "torch.Tensor":
    """``[rows, cols]`` 4-bit codes -> ``[rows, cols/2]`` int8, low nibble first."""
    c = codes.to(torch.uint8)
    return (c[:, 0::2] | (c[:, 1::2] << 4)).view(torch.int8)


@unittest.skipIf(torch is None, "torch not installed")
class SyntheticCheckpoint(unittest.TestCase):
    def setUp(self):
        from deepseek_v41_reference import tiny_hf_config
        from tnd.kernels.v4_fp8_linear import quantise_fp8_block
        from tnd.models.deepseek_v41 import V41Config
        from tnd.models.deepseek_v41_engram import EngramLayout, NgramHasher
        from tnd.models.deepseek_v41_model import V41Model
        from tnd.models.deepseek_v4_quant import dequant_fp8_block_e8m0, dequant_mxfp4

        cfg = V41Config.from_dict(tiny_hf_config())
        hasher = NgramHasher(EngramLayout.from_config(cfg), list(range(cfg.vocab_size)), 2,
                             cfg.vocab_size)
        self.build = lambda: V41Model(cfg, hasher, max_batch_size=1, max_seq_len=64)
        src = self.build()
        g = torch.Generator().manual_seed(21)
        self.ckpt, self.want = {}, {}
        for name, p in src.named_parameters():
            if p.dtype in (torch.float8_e4m3fn, torch.float8_e8m0fnu):
                if p.dtype == torch.float8_e4m3fn:
                    v = (torch.randn(p.shape, generator=g) * 4).to(p.dtype)
                else:
                    v = torch.randint(120, 134, p.shape, generator=g).to(torch.uint8).view(p.dtype)
                self.ckpt[name] = v
                self.want[name] = v
            elif name.endswith(_FP8_DENSE):
                w = torch.randn(p.shape, generator=g) * 0.1
                q, s = quantise_fp8_block(w, 32)
                s = s.view(torch.float8_e8m0fnu)
                self.ckpt[name], self.ckpt[name[:-6] + "scale"] = q, s
                self.want[name] = dequant_fp8_block_e8m0(q, s, block=(32, 32),
                                                         out_dtype=torch.float32).to(p.dtype)
            elif ".ffn.experts." in name:
                rows, cols = p.shape
                codes = torch.randint(0, 16, (rows, cols), generator=g)
                pk = _pack_fp4(codes)
                s = torch.randint(118, 128, (rows, cols // 32), generator=g).to(torch.uint8)
                s = s.view(torch.float8_e8m0fnu)
                self.ckpt[name], self.ckpt[name[:-6] + "scale"] = pk, s
                self.want[name] = dequant_mxfp4(pk, s, out_dtype=torch.float32).to(p.dtype)
            else:
                stored = torch.float32 if p.dtype == torch.float32 else torch.bfloat16
                v = (torch.randn(p.shape, generator=g) * 0.1).to(stored)
                self.ckpt[name] = v
                self.want[name] = v.to(p.dtype)
        # Keys the tree skips.
        self.ckpt["vision.blocks.0.attn.qkv.weight"] = torch.zeros(4, 4, dtype=torch.bfloat16)
        self.ckpt["layers.0.ffn.gate.bias_vl"] = torch.zeros(cfg.n_routed_experts)
        self.ckpt["mtp.0.attn_norm.weight"] = torch.ones(cfg.dim, dtype=torch.bfloat16)

    def _check(self, model):
        for name, p in model.named_parameters():
            if p.dtype in (torch.float8_e4m3fn, torch.float8_e8m0fnu):
                self.assertTrue(torch.equal(p.view(torch.uint8), self.want[name].view(torch.uint8)), name)
            else:
                self.assertTrue(torch.equal(p, self.want[name]), name)

    def test_from_a_mapping(self):
        from tnd.models.deepseek_v41_loader import SKIP_VISION, SKIP_VL_BIAS
        from tnd.models.deepseek_v41_weights import SKIP_DRAFT, load_v41_state
        m = self.build()
        rep = load_v41_state(m, self.ckpt, self.ckpt.__getitem__)
        self.assertEqual(rep["skipped"], {SKIP_VISION: 1, SKIP_VL_BIAS: 1, SKIP_DRAFT: 1})
        self.assertEqual(rep["loaded"], len(dict(m.named_parameters())))
        self._check(m)

    def test_from_safetensors_shards(self):
        from safetensors.torch import save_file
        from tnd.models.deepseek_v41_weights import load_v41_checkpoint
        keys = sorted(self.ckpt)
        # Scales and weights deliberately in different shards.
        shards = {"model-00001-of-00002.safetensors": [k for k in keys if not k.endswith(".scale")],
                  "model-00002-of-00002.safetensors": [k for k in keys if k.endswith(".scale")]}
        with tempfile.TemporaryDirectory() as d:
            where = {}
            for fn, ks in shards.items():
                save_file({k: self.ckpt[k].contiguous() for k in ks}, os.path.join(d, fn))
                where.update({k: fn for k in ks})
            with open(os.path.join(d, "model.safetensors.index.json"), "w") as fh:
                json.dump({"weight_map": where}, fh)
            m = self.build()
            load_v41_checkpoint(m, d)
        self._check(m)

    def test_refusals(self):
        from tnd.models.deepseek_v41_weights import load_v41_state
        bad = dict(self.ckpt)
        bad["layers.0.attn.nonsense.weight"] = torch.zeros(1)
        with self.assertRaises(KeyError):
            load_v41_state(self.build(), bad, bad.__getitem__)
        bad = dict(self.ckpt)
        del bad["layers.0.attn.wq_a.scale"]
        with self.assertRaisesRegex(ValueError, "without its scale"):
            load_v41_state(self.build(), bad, bad.__getitem__)
        bad = dict(self.ckpt)
        bad["layers.0.attn.wq_a.scale"] = bad["layers.0.attn.wq_a.scale"][:, :1].contiguous()
        with self.assertRaisesRegex(ValueError, "scale grid"):
            load_v41_state(self.build(), bad, bad.__getitem__)
        bad = dict(self.ckpt)
        bad["layers.0.attn_norm.weight"] = torch.ones(3, dtype=torch.bfloat16)
        with self.assertRaisesRegex(ValueError, "the parameter is"):
            load_v41_state(self.build(), bad, bad.__getitem__)
        bad = dict(self.ckpt)
        del bad["layers.0.attn_norm.weight"]
        with self.assertRaisesRegex(RuntimeError, "not in the checkpoint"):
            load_v41_state(self.build(), bad, bad.__getitem__)


if __name__ == "__main__":
    unittest.main()
