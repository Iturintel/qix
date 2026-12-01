"""NVFP4 (W4A16) expert-GEMM arm — Phase 5 groundwork.

TND's NVFP4 bundle: e2m1 nibbles packed two per byte (lo = even k, hi =
odd k), one e4m3 scale per 16 K-elements, one fp32 scale per expert
(`s2 = amax / (6 * 448)`, the ModelOpt two-level convention). The kernel
decodes in-register; the expert weight stream drops to ~4.5 bits/element
against W8A16's ~8.25 — the decode-ceiling lever for NVFP4 checkpoints.

CPU-runnable: quantizer gates and the pack/dequant oracle round-trip (pure
torch). GPU-gated: the kernel against the oracle. This container has no
torch — everything collects and skips; the VM wave executes.

    python -m unittest tests.test_nvfp4_moe_gemm -v
"""
from __future__ import annotations

import os
import sys
import unittest

_HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(_HERE, "..", "python"))


def _capabilities() -> tuple[bool, str]:
    try:
        import torch  # noqa: F401
        import tnd.kernels.fused_moe_triton  # noqa: F401
        return True, ""
    except Exception as e:
        return False, f"setup error: {e}"


_HAVE_STACK, _WHY = _capabilities()


def _cuda() -> bool:
    if not _HAVE_STACK:
        return False
    import torch
    return torch.cuda.is_available()


@unittest.skipUnless(_HAVE_STACK, _WHY)
class QuantizerTest(unittest.TestCase):
    def test_gates(self):
        import torch
        from tnd.kernels.fused_moe_triton import quantize_expert_tensor_nvfp4
        with self.assertRaises(RuntimeError):
            quantize_expert_tensor_nvfp4(torch.zeros(8))          # 1-D
        with self.assertRaises(RuntimeError):
            quantize_expert_tensor_nvfp4(torch.zeros((4, 24)))    # K % 16

    def test_shapes_and_dtypes(self):
        import torch
        from tnd.kernels.fused_moe_triton import quantize_expert_tensor_nvfp4
        w = torch.randn((2, 8, 64))
        p, s16, s2 = quantize_expert_tensor_nvfp4(w)
        self.assertEqual((p.dtype, tuple(p.shape)), (torch.uint8, (2, 8, 32)))
        self.assertEqual((s16.dtype, tuple(s16.shape)),
                         (torch.float8_e4m3fn, (2, 8, 4)))
        self.assertEqual((s2.dtype, tuple(s2.shape)), (torch.float32, (2,)))

    def test_exact_grid_values_survive_the_round_trip(self):
        # A tensor built from e2m1 grid points times a power-of-two scale
        # must reconstruct EXACTLY: every step (s2, s16, grid snap) is exact
        # arithmetic for this input.
        import torch
        from tnd.kernels.fused_moe_triton import (
            dequant_nvfp4_reference, quantize_expert_tensor_nvfp4)
        grid = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
        w = grid.repeat(2, 4, 4) * 0.25                       # [2, 4, 32]
        w[1] = -w[1]
        p, s16, s2 = quantize_expert_tensor_nvfp4(w)
        back = dequant_nvfp4_reference(p, s16, s2)
        self.assertTrue(torch.equal(back, w),
                        f"max err {(back - w).abs().max().item()}")

    def test_random_round_trip_error_is_bounded(self):
        # e2m1's worst-case relative step within a group is large (the grid
        # is coarse); the group-relative bound is what matters: every
        # reconstructed value within max(|group|) * largest half-step ratio.
        import torch
        from tnd.kernels.fused_moe_triton import (
            dequant_nvfp4_reference, quantize_expert_tensor_nvfp4)
        torch.manual_seed(0)
        w = torch.randn((2, 16, 128))
        p, s16, s2 = quantize_expert_tensor_nvfp4(w)
        back = dequant_nvfp4_reference(p, s16, s2)
        gmax = w.abs().view(2, 16, 8, 16).amax(dim=3, keepdim=True)
        bound = gmax.repeat_interleave(16, dim=3).view_as(w) / 6.0 + 1e-6
        # half the largest grid gap (6-4)/2 = 1, in units of gmax/6, plus
        # e4m3 scale rounding slack.
        self.assertTrue(((back - w).abs() <= 1.10 * bound).all())

    def test_zero_group_stores_scale_one_and_zeros(self):
        import torch
        from tnd.kernels.fused_moe_triton import (
            dequant_nvfp4_reference, quantize_expert_tensor_nvfp4)
        w = torch.zeros((1, 2, 32))
        p, s16, s2 = quantize_expert_tensor_nvfp4(w)
        self.assertTrue((p == 0).all())
        self.assertTrue((s16.float() == 1.0).all())
        self.assertTrue(torch.equal(dequant_nvfp4_reference(p, s16, s2), w))

    def test_2d_input_matches_3d(self):
        import torch
        from tnd.kernels.fused_moe_triton import quantize_expert_tensor_nvfp4
        w = torch.randn((8, 64))
        p2, s2_16, s2_2 = quantize_expert_tensor_nvfp4(w)
        p3, s3_16, s3_2 = quantize_expert_tensor_nvfp4(w[None])
        self.assertTrue(torch.equal(p2, p3[0]))
        self.assertTrue(torch.equal(s2_16.float(), s3_16[0].float()))
        self.assertTrue(torch.equal(s2_2, s3_2))


@unittest.skipUnless(_HAVE_STACK, _WHY)
class LaunchGateTest(unittest.TestCase):
    def test_each_refusal_is_named(self):
        import torch
        from tnd.kernels.fused_moe_triton import assert_nvfp4_launch
        ok_cfg = {"BLOCK_SIZE_K": 16}
        B = torch.zeros((2, 8, 32), dtype=torch.uint8)
        s16 = torch.zeros((2, 8, 4), dtype=torch.float8_e4m3fn)
        s2 = torch.zeros((2,), dtype=torch.float32)
        cases = [
            ({"BLOCK_SIZE_K": 64}, B, s16, s2, "BLOCK_SIZE_K must be 16"),
            (ok_cfg, B.to(torch.int8), s16, s2, "uint8"),
            (ok_cfg, torch.zeros((2, 8, 12), dtype=torch.uint8),
             torch.zeros((2, 8, 1), dtype=torch.float8_e4m3fn), s2,
             "multiple of 8"),
            (ok_cfg, B, s16.float(), s2, "e4m3"),
            (ok_cfg, B, s16, s2.half(), "fp32"),
        ]
        for cfg, b, s, g, needle in cases:
            with self.subTest(needle=needle):
                with self.assertRaises(RuntimeError) as ctx:
                    assert_nvfp4_launch(cfg, b, s, g)
                self.assertIn(needle, str(ctx.exception))
        assert_nvfp4_launch(ok_cfg, B, s16, s2)  # the well-formed bundle

    def test_driver_forces_block_k_16(self):
        import inspect
        from tnd.kernels import fused_moe_triton as m
        src = inspect.getsource(m.fused_experts_nvfp4)
        self.assertIn('config["BLOCK_SIZE_K"] = 16', src)
        # and on a COPY, not the cached tuned dict:
        self.assertIn("dict(get_default_config", src)


@unittest.skipUnless(_HAVE_STACK, _WHY)
class ModelOptAdapterTest(unittest.TestCase):
    """SGLang/ModelOpt tensors -> TND bundle. Payload and grid are
    byte-identical (verified against v0.5.17 ModelOptNvFp4FusedMoEMethod);
    the adapter's real work is the scale_2 shape normalization."""

    def _tensors(self, s2_shape=(4,)):
        import torch
        w = torch.zeros((4, 8, 32), dtype=torch.uint8)
        s = torch.zeros((4, 8, 4), dtype=torch.float8_e4m3fn)
        g = torch.ones(s2_shape, dtype=torch.float32)
        return w, s, g

    def test_per_expert_scale_passes_through(self):
        import torch
        from tnd.kernels.fused_moe_triton import map_modelopt_nvfp4_bundle
        w, s, g = self._tensors((4,))
        p, s16, s2 = map_modelopt_nvfp4_bundle(w, s, g)
        self.assertTrue(torch.equal(p, w))
        self.assertTrue(torch.equal(s16.view(torch.uint8), s.view(torch.uint8)))
        self.assertTrue(torch.equal(s2, g))

    def test_per_half_scale_expands_gate_then_up(self):
        import torch
        from tnd.kernels.fused_moe_triton import map_modelopt_nvfp4_bundle
        w, s, _ = self._tensors()
        g = torch.tensor([[2.0, 3.0]] * 4)
        _, _, s2 = map_modelopt_nvfp4_bundle(w, s, g)
        self.assertEqual(tuple(s2.shape), (4, 8))
        # gate rows [0, N/2) take column 0; up rows [N/2, N) take column 1.
        self.assertTrue((s2[:, :4] == 2.0).all())
        self.assertTrue((s2[:, 4:] == 3.0).all())

    def test_refusals_are_named(self):
        import torch
        from tnd.kernels.fused_moe_triton import map_modelopt_nvfp4_bundle
        w, s, g = self._tensors()
        cases = [
            ((w.to(torch.int8), s, g), "uint8"),
            ((w, s.float(), g), "e4m3"),
            ((w, s, g.half()), "fp32"),
            ((w, s, torch.ones((4, 3))), "neither [E] nor [E, 2]"),
        ]
        for args, needle in cases:
            with self.subTest(needle=needle):
                with self.assertRaises(RuntimeError) as ctx:
                    map_modelopt_nvfp4_bundle(*args)
                self.assertIn(needle, str(ctx.exception))

    def test_input_scales_are_not_an_argument(self):
        # W4A16: stock's activation-side input_scale has no counterpart and
        # must not silently become one.
        import inspect
        from tnd.kernels.fused_moe_triton import map_modelopt_nvfp4_bundle
        params = inspect.signature(map_modelopt_nvfp4_bundle).parameters
        self.assertNotIn("input_scale", params)


@unittest.skipUnless(_cuda(), "CUDA required (VM wave)")
class NvFp4GpuTest(unittest.TestCase):
    def test_kernel_matches_the_dequant_oracle(self):
        # fused_experts_nvfp4 vs fused_experts run on the oracle-dequantized
        # bf16 weights: same pipeline, so the only difference is the
        # in-register decode — which must match the oracle's arithmetic.
        import torch
        from tnd.kernels.fused_moe_triton import (
            dequant_nvfp4_reference, fused_experts, fused_experts_nvfp4,
            quantize_expert_tensor_nvfp4)
        g = torch.Generator(device="cuda").manual_seed(7)
        T, K, I, E, top_k = 33, 256, 128, 4, 2
        x = torch.randn((T, K), dtype=torch.bfloat16, device="cuda",
                        generator=g)
        w1 = torch.randn((E, 2 * I, K), dtype=torch.bfloat16, device="cuda",
                         generator=g) * 0.05
        w2 = torch.randn((E, K, I), dtype=torch.bfloat16, device="cuda",
                         generator=g) * 0.05
        logits = torch.randn((T, E), device="cuda", generator=g)
        tw, ti = torch.topk(torch.softmax(logits, -1), top_k)
        tw, ti = tw.float(), ti.to(torch.int32)

        p1, s1_16, s1_2 = quantize_expert_tensor_nvfp4(w1)
        p2, s2_16, s2_2 = quantize_expert_tensor_nvfp4(w2)
        out = fused_experts_nvfp4(x, p1, s1_16, s1_2, p2, s2_16, s2_2, tw, ti)

        w1_deq = dequant_nvfp4_reference(p1, s1_16, s1_2).to(torch.bfloat16)
        w2_deq = dequant_nvfp4_reference(p2, s2_16, s2_2).to(torch.bfloat16)
        ref = fused_experts(x, w1_deq, w2_deq, tw, ti)

        cos = torch.nn.functional.cosine_similarity(
            ref.float().flatten(), out.float().flatten(), dim=0).item()
        self.assertGreaterEqual(cos, 0.999,
                                f"nvfp4 decode diverged from oracle: {cos}")

    def test_per_row_scale2_matches_per_expert_bitwise(self):
        # An [E, N] scale_2 whose rows all equal the per-expert scalar must
        # produce a BIT-IDENTICAL result — pins the stride_b2n addressing.
        import torch
        from tnd.kernels.fused_moe_triton import (
            fused_experts_nvfp4, quantize_expert_tensor_nvfp4)
        g = torch.Generator(device="cuda").manual_seed(3)
        T, K, I, E, top_k = 9, 128, 128, 2, 2
        x = torch.randn((T, K), dtype=torch.bfloat16, device="cuda",
                        generator=g)
        w1 = torch.randn((E, 2 * I, K), dtype=torch.bfloat16, device="cuda",
                         generator=g) * 0.05
        w2 = torch.randn((E, K, I), dtype=torch.bfloat16, device="cuda",
                         generator=g) * 0.05
        logits = torch.randn((T, E), device="cuda", generator=g)
        tw, ti = torch.topk(torch.softmax(logits, -1), top_k)
        tw, ti = tw.float(), ti.to(torch.int32)
        p1, s1_16, s1_2 = quantize_expert_tensor_nvfp4(w1)
        p2, s2_16, s2_2 = quantize_expert_tensor_nvfp4(w2)
        a = fused_experts_nvfp4(x, p1, s1_16, s1_2, p2, s2_16, s2_2, tw, ti)
        b = fused_experts_nvfp4(
            x, p1, s1_16, s1_2[:, None].expand(E, 2 * I).contiguous(),
            p2, s2_16, s2_2[:, None].expand(E, K).contiguous(), tw, ti)
        self.assertTrue(torch.equal(a, b))

    def test_quantization_quality_vs_bf16(self):
        # The end-to-end nvfp4 result against the ORIGINAL bf16 weights —
        # the quantization error itself, not the decode. Looser bar.
        import torch
        from tnd.kernels.fused_moe_triton import (
            fused_experts, fused_experts_nvfp4, quantize_expert_tensor_nvfp4)
        g = torch.Generator(device="cuda").manual_seed(11)
        T, K, I, E, top_k = 17, 256, 128, 4, 2
        x = torch.randn((T, K), dtype=torch.bfloat16, device="cuda",
                        generator=g)
        w1 = torch.randn((E, 2 * I, K), dtype=torch.bfloat16, device="cuda",
                         generator=g) * 0.05
        w2 = torch.randn((E, K, I), dtype=torch.bfloat16, device="cuda",
                         generator=g) * 0.05
        logits = torch.randn((T, E), device="cuda", generator=g)
        tw, ti = torch.topk(torch.softmax(logits, -1), top_k)
        tw, ti = tw.float(), ti.to(torch.int32)
        p1, s1_16, s1_2 = quantize_expert_tensor_nvfp4(w1)
        p2, s2_16, s2_2 = quantize_expert_tensor_nvfp4(w2)
        out = fused_experts_nvfp4(x, p1, s1_16, s1_2, p2, s2_16, s2_2, tw, ti)
        ref = fused_experts(x, w1, w2, tw, ti)
        cos = torch.nn.functional.cosine_similarity(
            ref.float().flatten(), out.float().flatten(), dim=0).item()
        self.assertGreaterEqual(cos, 0.98,
                                f"nvfp4 quantization loss too high: {cos}")


if __name__ == "__main__":
    unittest.main()
