"""DeepSeek-V4.1's Engram gate kernel ( row 4), on CPU.

`engram_gate_torch` is the kernel's arithmetic in its order; it must equal the chain
`V41Engram.forward` runs after `wkv` bit for bit (they are the same fp32 ops), with
and without a token mask, on the tiny model's Engram layer. The kernel runs in
test_deepseek_v41_engram_fused_gpu.py.
"""
from __future__ import annotations

import os
import sys
import unittest
import unittest.mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
sys.path.insert(0, os.path.dirname(__file__))

import torch  # noqa: E402

from tnd.kernels.v41_engram_triton import engram_fused, engram_gate_torch, gate_block  # noqa: E402


def _engram_layer():
    from test_deepseek_v41_model import _pair
    _, args, _, eager = _pair()
    blk = next(b for b in eager.layers if b.engram is not None)
    return blk.engram, args


class TwinIsTheChain(unittest.TestCase):
    def _chain_after_wkv(self, eng, x, kv, token_mask):
        """`V41Engram.forward` from its `kv` on, as written there."""
        key, value = kv.split([eng.hc_mult * eng.dim, eng.dim], dim=-1)
        key = key.float().unflatten(-1, (eng.hc_mult, eng.dim))
        weight = eng.q_weight.float() * eng.k_weight.float()
        h = x.float()
        rstd = (torch.rsqrt(h.square().mean(-1) + eng.eps)
                * torch.rsqrt(key.square().mean(-1) + eng.eps))
        dot = (h * weight * key).sum(-1) * rstd * eng.dim ** -0.5
        gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
        if token_mask is not None:
            gate = gate.masked_fill(~token_mask.unsqueeze(-1), 0)
        return (h + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(x.dtype)

    def test_bit_equal_with_and_without_mask(self):
        eng, args = _engram_layer()
        g = torch.Generator().manual_seed(2)
        with torch.no_grad():
            eng.q_weight.copy_(torch.rand(eng.q_weight.shape, generator=g) + 0.5)
            eng.k_weight.copy_(torch.rand(eng.k_weight.shape, generator=g) + 0.5)
        for B, L in ((1, 1), (2, 7), (3, 40)):
            x = torch.randn(B, L, eng.hc_mult, eng.dim, generator=g).to(torch.bfloat16)
            kv = torch.randn(B, L, eng.dim * (eng.hc_mult + 1), generator=g).to(torch.bfloat16)
            mask = torch.rand(B, L, generator=g) > 0.3
            w = eng.q_weight.float() * eng.k_weight.float()
            for m in (None, mask):
                with self.subTest(B=B, L=L, mask=m is not None):
                    want = self._chain_after_wkv(eng, x, kv, m)
                    got = engram_gate_torch(x, kv, w, eng.eps, m)
                    self.assertTrue(torch.equal(got, want))

    def test_forward_is_the_chain_on_cpu(self):
        """On CPU `V41Engram.forward` takes the chain whatever the flag says."""
        eng, args = _engram_layer()
        g = torch.Generator().manual_seed(4)
        x = torch.randn(2, 5, eng.hc_mult, eng.dim, generator=g).to(torch.bfloat16)
        ids = torch.randint(0, eng.embed.num_embeddings, (2, 5, eng.n_hash_cols), generator=g)
        with torch.inference_mode():
            a = eng(x, ids)
            with unittest.mock.patch.dict(os.environ, {"TND_V41_ENGRAM_FUSED": "0"}):
                b = eng(x, ids)
        self.assertTrue(torch.equal(a, b))
        self.assertFalse(engram_fused(x))


class BlockRuleTest(unittest.TestCase):
    def test_steps(self):
        self.assertEqual(gate_block(5120), 1024, "V4.1-Flash: 5 steps of 1,024")
        self.assertEqual(gate_block(128), 128)
        self.assertEqual(gate_block(4096), 1024)
        with self.assertRaises(ValueError):
            gate_block(40)


if __name__ == "__main__":
    unittest.main()
