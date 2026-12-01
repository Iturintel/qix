"""DeepSeek-V4.1's dense projections on the checkpoint's FP8 bytes
(``V41Model(dense_fp8=True)``, ``Fp8BlockLinear(block=32)``).

Part of running V4.1 on V4's kernels, step B.

What is pinned:
1. The loader copies the stored E4M3 bytes and 32x32 E8M0 scales into each
   ``Fp8BlockLinear`` unchanged. Dequantised, they equal the bf16 weight the
   dequantising load gives, bit for bit.
2. The MX route's twin with 1x32 activation scales equals the block twin at
   block 32. That twin is the reference's ``act_quant(x, 32)`` followed by the
   32x32-dequantised GEMM.
3. A whole model on FP8 projections stays close to the bf16 one. FP8 activations
   are coarser than bf16, so the check is a cosine bound, not equality.
4. (CUDA, sm_100 family) ``act_quant_mxfp8(x, 32)`` writes the twin's bytes in
   cuBLASLt's layout, and ``mxfp8_block_linear(act_block=32)`` equals the twin.

    python3 -m pytest tests/test_deepseek_v41_fp8_dense.py -v
"""
from __future__ import annotations

import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


def _checkpoint(bf16_model):
    """The tiny model's weights as a V4.1 checkpoint: every projection an FP8
    model holds as ``Fp8BlockLinear`` is stored E4M3 + 32x32 E8M0, the rest as is."""
    from tnd.kernels.v4_fp8_linear import quantise_fp8_block
    from tnd.models.deepseek_v4_fp8_linear import Fp8BlockLinear
    names = set()
    for n, m in _fp8_model(bf16_model).named_modules():
        if isinstance(m, Fp8BlockLinear):
            names.add(n)
    ck = {}
    for k, v in bf16_model.state_dict().items():
        owner = k.rsplit(".", 1)[0]
        if owner in names and k.endswith(".weight"):
            q, s = quantise_fp8_block(v.float(), 32)
            ck[k] = q
            ck[owner + ".scale"] = s.view(torch.float8_e8m0fnu)
        else:
            ck[k] = v
    return ck


def _fp8_model(like, _cache={}):
    from tnd.models.deepseek_v41_model import V41Model
    key = id(like)
    if key not in _cache:
        _cache[key] = V41Model(like.cfg, like.hasher, like.max_batch_size, like.max_seq_len,
                               dense_fp8=True)
    return _cache[key]


@unittest.skipIf(torch is None, "torch not installed")
class Fp8Dense(unittest.TestCase):
    def setUp(self):
        from test_deepseek_v41_model import _pair
        from tnd.models.deepseek_v41_model import V41Model
        _, self.args, _, src = _pair()
        self.ck = _checkpoint(src)
        self.bf = V41Model(src.cfg, src.hasher, src.max_batch_size, src.max_seq_len)
        self.f8 = V41Model(src.cfg, src.hasher, src.max_batch_size, src.max_seq_len,
                           dense_fp8=True)
        from tnd.models.deepseek_v41_weights import load_v41_state
        for m in (self.bf, self.f8):
            load_v41_state(m, list(self.ck), self.ck.__getitem__)

    def test_bytes_are_kept_and_equal_the_dequantised_load(self):
        from tnd.models.deepseek_v4_fp8_linear import Fp8BlockLinear
        bf = dict(self.bf.named_parameters())
        n = 0
        for name, m in self.f8.named_modules():
            if not isinstance(m, Fp8BlockLinear):
                continue
            n += 1
            self.assertTrue(torch.equal(m.weight, self.ck[name + ".weight"].view(torch.uint8)))
            self.assertTrue(torch.equal(m.scale, self.ck[name + ".scale"].view(torch.uint8)))
            self.assertTrue(torch.equal(m.dequantised(torch.bfloat16), bf[name + ".weight"]), name)
        # wq_a, wq_b, wkv, wo_b per layer, plus the indexer's wq_b on index sources
        roles = self.f8.roles
        self.assertEqual(n, 4 * len(roles) + sum(r.index_source for r in roles))

    def test_mx_twin_at_32_equals_the_block_twin(self):
        from tnd.kernels.v4_fp8_linear import (expand_block_scale_mx, fp8_block_linear_torch,
                                               mxfp8_block_linear_torch, quantise_fp8_block)
        g = torch.Generator().manual_seed(1)
        N, K = 96, 256
        w = torch.randn(N, K, generator=g)
        x = torch.randn(5, K, generator=g)
        x[:, ::128] *= 1000            # one outlier per 128 columns: a 1x128 scale
        x = x.bfloat16()               # flushes its neighbours, a 1x32 one does not
        q, s = quantise_fp8_block(w, 32)
        want = fp8_block_linear_torch(x, q, s, 32, out_dtype=torch.float32)
        got = mxfp8_block_linear_torch(x, q, expand_block_scale_mx(s, N, K, 32),
                                       out_dtype=torch.float32, act_block=32)
        torch.testing.assert_close(got, want, rtol=1e-6, atol=1e-5)
        # and 1x32 activation scales are not 1x128 ones
        coarse = mxfp8_block_linear_torch(x, q, expand_block_scale_mx(s, N, K, 32),
                                          out_dtype=torch.float32, act_block=128)
        self.assertFalse(torch.equal(coarse, got))

    def test_whole_model_computes_the_reference_arithmetic(self):
        """The oracle: the bf16 model with every FP8 projection's input rounded
        through ``act_quant(x, 32)`` first, which is what the reference's ``linear``
        does before its FP8 GEMM. The FP8 model must match it to accumulation
        rounding, and be further from the plain bf16 model."""
        from tnd.kernels.v4_fp8_linear import fp8_round_trip
        from tnd.models.deepseek_v4_fp8_linear import Fp8BlockLinear
        fp8_names = {n for n, m in self.f8.named_modules() if isinstance(m, Fp8BlockLinear)}
        x = torch.randint(0, self.args.vocab_size, (2, 24),
                          generator=torch.Generator().manual_seed(5))
        with torch.inference_mode():
            plain = self.bf(x, 0).float()
            hooks = [m.register_forward_pre_hook(lambda _m, a: (fp8_round_trip(a[0], 32),))
                     for n, m in self.bf.named_modules() if n in fp8_names]
            self.bf.reset_caches()
            try:
                oracle = self.bf(x, 0).float()
            finally:
                for h in hooks:
                    h.remove()
            got = self.f8(x, 0).float()
        cos = torch.nn.functional.cosine_similarity
        self.assertGreater(float(cos(got, oracle, dim=-1).min()), 0.9999)
        self.assertLess(float((got - oracle).abs().max()), float((got - plain).abs().max()))


@unittest.skipIf(torch is None or not torch.cuda.is_available(), "needs CUDA")
class Fp8DenseGPU(unittest.TestCase):
    def setUp(self):
        from tnd.models.deepseek_v4_fp8_linear import mx_gemm_supported
        if not mx_gemm_supported():
            self.skipTest("the MXFP8 route needs an sm_100-family GPU")

    def test_act_quant_32_bytes_and_layout(self):
        from tnd.kernels.v4_fp8_linear import act_quant_mxfp8, act_quant_mxfp8_torch
        from tnd.kernels.v4_moe_mx4 import blocked_scales
        x = torch.randn(200, 1280, device="cuda").bfloat16()
        q, s = act_quant_mxfp8(x, 32)
        tq, ts = act_quant_mxfp8_torch(x, 32)
        self.assertTrue(torch.equal(q.view(torch.uint8), tq.view(torch.uint8)))
        self.assertTrue(torch.equal(s, blocked_scales(ts)))

    def test_linear_equals_the_twin(self):
        from tnd.kernels.v4_fp8_linear import (expand_block_scale_mx, mx_weight_scales,
                                               mxfp8_block_linear, mxfp8_block_linear_torch,
                                               quantise_fp8_block)
        for N, K in ((1280, 5120), (32768, 1280), (5120, 8192), (512, 5120)):
            w = torch.randn(N, K, device="cuda")
            x = torch.randn(33, K, device="cuda").bfloat16()
            q, s = quantise_fp8_block(w, 32)
            got = mxfp8_block_linear(x, q, mx_weight_scales(s, N, K, 32), act_block=32)
            want = mxfp8_block_linear_torch(x, q, expand_block_scale_mx(s, N, K, 32),
                                            act_block=32)
            torch.testing.assert_close(got.float(), want.float(), rtol=2e-2, atol=2e-2)


if __name__ == "__main__":
    unittest.main()
