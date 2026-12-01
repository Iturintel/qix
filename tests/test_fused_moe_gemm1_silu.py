"""GEMM1 + SiLU-mul fusion in the fused-MoE pipeline (Phase 4a).

The unfused pipeline materialises cache1 [rows, 2I] in HBM between GEMM1 and
the activation kernel — written in full, read back in full, per MoE layer per
step. ``fused_moe_gemm1_silu_kernel`` computes matching gate/up tiles in one
program and applies the SiLU-mul in the epilogue, so cache1 is never
allocated. The contract that makes this safe to default ON:

  BIT-IDENTICAL OUTPUT. Both accumulators are rounded to the compute dtype
  before the fp32 SiLU-mul (reproducing the unfused path's cache1 store/load
  rounding) and the final store casts f32 exactly as the standalone
  activation kernel's store does. The GPU tests assert torch.equal, not
  allclose.

CPU-runnable here: the env knob, the fp8 I-alignment launch gate (host-side,
raises before any device work), and the once-per-shape warning memo. The
bitwise parity tests are GPU-gated and run on the VM wave.

    python -m unittest tests.test_fused_moe_gemm1_silu -v
"""
from __future__ import annotations

import os
import sys
import unittest
from unittest import mock

_HERE = os.path.dirname(__file__)
_PYTHON_DIR = os.path.join(_HERE, "..", "python")
sys.path.insert(0, _PYTHON_DIR)


def _capabilities() -> tuple[bool, str]:
    try:
        import torch  # noqa: F401
        import triton  # noqa: F401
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
class EnvKnobTest(unittest.TestCase):
    def test_default_is_fused(self):
        from tnd.kernels.fused_moe_triton import gemm1_silu_fused_enabled
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TND_MOE_FUSED_GEMM1", None)
            self.assertTrue(gemm1_silu_fused_enabled())

    def test_opt_out(self):
        from tnd.kernels.fused_moe_triton import gemm1_silu_fused_enabled
        with mock.patch.dict(os.environ, {"TND_MOE_FUSED_GEMM1": "0"}):
            self.assertFalse(gemm1_silu_fused_enabled())


@unittest.skipUnless(_HAVE_STACK, _WHY)
class TunedRowFitTest(unittest.TestCase):
    def test_a_single_tile_tuned_row_is_narrowed_to_fit_two_weight_tiles(self):
        """SGLang's H200 E=128,N=768 M=64 row (BN 256, BK 128, 2 stages) needs
        270,336 B with the gate and up tiles; an H100/H200 program gets 232,448 B."""
        from tnd.kernels.fused_moe_triton import fit_gemm1_silu_config
        row = {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 256, "BLOCK_SIZE_K": 128,
               "GROUP_SIZE_M": 1, "num_warps": 8, "num_stages": 2}
        fitted = fit_gemm1_silu_config(row, 2, 2, 232448)
        self.assertEqual(fitted["BLOCK_SIZE_N"], 128)
        self.assertEqual(fitted["BLOCK_SIZE_M"], 16)       # routing alignment unchanged
        self.assertEqual(row["BLOCK_SIZE_N"], 256)         # the cached table row is not mutated
        self.assertIs(fit_gemm1_silu_config(row, 2, 2, 0), row)   # no device: unchanged


@unittest.skipUnless(_HAVE_STACK, _WHY)
class Fp8LaunchGateTest(unittest.TestCase):
    """The up half's scale row is (n + I)/128 — exact only when I % 128 == 0.

    2I % 128 == 0 (the shared operand gate) does NOT imply it: 2I = 384
    passes the operand gate with I = 192. The invoker must refuse that shape
    on the host, before any device work.
    """

    def _operands(self, two_i):
        import torch
        e, k = 1, 256
        w = torch.zeros((e, two_i, k), dtype=torch.float8_e4m3fn)
        s = torch.ones((e, two_i // 128, k // 128), dtype=torch.float32)
        return w, s

    def _config(self):
        return {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 1}

    def test_odd_I_raises_before_any_device_work(self):
        import torch
        from tnd.kernels import fused_moe_triton as m
        w, s = self._operands(384)  # 2I % 128 == 0, I = 192 % 128 != 0
        with self.assertRaises(RuntimeError) as ctx:
            m.invoke_fused_moe_gemm1_silu(
                A=torch.zeros((4, 256), dtype=torch.bfloat16),
                B=w,
                C=torch.zeros((4, 192), dtype=torch.bfloat16),
                sorted_token_ids=torch.zeros(4, dtype=torch.int32),
                expert_ids=torch.zeros(1, dtype=torch.int32),
                num_tokens_post_padded=torch.tensor([4], dtype=torch.int32),
                num_valid_tokens=4,
                top_k=1,
                config=self._config(),
                compute_type=None,
                b_scale=s,
            )
        self.assertIn("I=192", str(ctx.exception))
        self.assertIn("unfused", str(ctx.exception))

    def test_fp8_driver_falls_back_for_odd_I_instead_of_raising(self):
        # fused_experts_fp8 must route the shape to the unfused pipeline (a
        # correct slower path), not surface the invoker's refusal.
        import inspect
        from tnd.kernels import fused_moe_triton as m
        src = inspect.getsource(m.fused_experts_fp8)
        self.assertIn("inter % FP8_MOE_BLOCK == 0", src)
        self.assertIn("_warn_fp8_fused_gemm1_shape", src)

    def test_shape_warning_is_memoized(self):
        from tnd.kernels import fused_moe_triton as m
        m._warn_fp8_fused_gemm1_shape.cache_clear()
        with self.assertLogs(m.logger, level="WARNING") as logs:
            m._warn_fp8_fused_gemm1_shape(192)
            m._warn_fp8_fused_gemm1_shape(192)
        self.assertEqual(len(logs.output), 1, "once per shape, not per call")


@unittest.skipUnless(_cuda(), "CUDA required (VM wave)")
class BitwiseParityGpuTest(unittest.TestCase):
    """torch.equal — the fusion claims identical rounding sites, not
    'close enough'."""

    def _route(self, T=33, K=256, I=128, E=4, top_k=2, seed=0):
        import torch
        g = torch.Generator(device="cuda").manual_seed(seed)
        x = torch.randn((T, K), dtype=torch.bfloat16, device="cuda",
                        generator=g)
        w1 = torch.randn((E, 2 * I, K), dtype=torch.bfloat16, device="cuda",
                         generator=g) * 0.05
        w2 = torch.randn((E, K, I), dtype=torch.bfloat16, device="cuda",
                         generator=g) * 0.05
        logits = torch.randn((T, E), device="cuda", generator=g)
        weights, ids = torch.topk(torch.softmax(logits, -1), top_k)
        return x, w1, w2, weights.float(), ids.to(torch.int32)

    def _run_both(self, fn, *args, **kw):
        import torch
        with mock.patch.dict(os.environ, {"TND_MOE_FUSED_GEMM1": "0"}):
            ref = fn(*args, **kw)
        torch.cuda.synchronize()
        with mock.patch.dict(os.environ, {"TND_MOE_FUSED_GEMM1": "1"}):
            out = fn(*args, **kw)
        torch.cuda.synchronize()
        return ref, out

    def test_bf16_bitwise(self):
        import torch
        from tnd.kernels.fused_moe_triton import fused_experts
        for T, I in ((7, 128), (33, 256), (256, 512)):
            with self.subTest(T=T, I=I):
                x, w1, w2, tw, ti = self._route(T=T, I=I)
                ref, out = self._run_both(fused_experts, x, w1, w2, tw, ti)
                self.assertTrue(torch.equal(ref, out),
                                "fused GEMM1+SiLU must be bit-identical")

    def test_fp8_bitwise(self):
        import torch
        from tnd.kernels.fp8_moe_quant import quantize_expert_tensor
        from tnd.kernels.fused_moe_triton import fused_experts
        x, w1, w2, tw, ti = self._route(T=33, I=128)
        q1, s1, _ = quantize_expert_tensor(w1)
        q2, s2, _ = quantize_expert_tensor(w2)
        ref, out = self._run_both(
            fused_experts, x, q1.cuda(), q2.cuda(), tw, ti,
            scales=(s1.cuda(), s2.cuda()))
        self.assertTrue(torch.equal(ref, out))

    def test_output_matches_manual_reference(self):
        # Not just self-consistent: silu(x@w1_g) * (x@w1_u) @ w2 summed over
        # top_k, computed with torch at fp32, within bf16 tolerance.
        import torch
        from tnd.kernels.fused_moe_triton import fused_experts
        x, w1, w2, tw, ti = self._route(T=17, I=128, top_k=2)
        out = fused_experts(x, w1, w2, tw, ti)
        xf = x.float()
        acc = torch.zeros_like(xf)
        for t in range(x.shape[0]):
            for j in range(ti.shape[1]):
                e = int(ti[t, j])
                h = xf[t] @ w1[e].float().T
                I = w1.shape[1] // 2
                a = torch.nn.functional.silu(h[:I]) * h[I:]
                acc[t] += tw[t, j] * (a @ w2[e].float().T)
        self.assertLess((out.float() - acc).abs().max().item(), 0.15)


@unittest.skipUnless(_HAVE_STACK, _WHY)
class ActFp8GateTest(unittest.TestCase):
    """Phase 4b (W8A8) host-side contracts. The arm is OPT-IN: it changes
    numerics (per-128-group e4m3 activations — stock block-FP8's W8A8 —
    where TND's default is W8A16), so the default may flip only after the
    accuracy + sibling-parity reads."""

    def test_default_is_off(self):
        from tnd.kernels.fused_moe_triton import act_fp8_enabled
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TND_MOE_ACT_FP8", None)
            self.assertFalse(act_fp8_enabled())
        with mock.patch.dict(os.environ, {"TND_MOE_ACT_FP8": "1"}):
            self.assertTrue(act_fp8_enabled())

    def test_launch_gate_names_each_refusal(self):
        import torch
        from tnd.kernels import fused_moe_triton as m
        aq = torch.zeros((4, 256), dtype=torch.float8_e4m3fn)
        asc = torch.ones((4, 2), dtype=torch.float32)
        bsc = torch.ones((1, 2, 2), dtype=torch.float32)
        cases = [
            (dict(A=aq, a_scale=asc, b_scale=None), "weight scales"),
            (dict(A=aq.to(torch.uint8), a_scale=asc, b_scale=bsc), "e4m3"),
            (dict(A=aq, a_scale=asc.to(torch.float16), b_scale=bsc), "fp32"),
            (dict(A=aq, a_scale=torch.ones((4, 3)), b_scale=bsc),
             "does not match"),
        ]
        for kw, needle in cases:
            with self.subTest(needle=needle):
                with self.assertRaises(RuntimeError) as ctx:
                    m.assert_act_fp8_launch(**kw)
                self.assertIn(needle, str(ctx.exception))

    def test_launch_gate_requires_sm89(self):
        import torch
        from tnd.kernels import fused_moe_triton as m
        aq = torch.zeros((4, 256), dtype=torch.float8_e4m3fn)
        asc = torch.ones((4, 2), dtype=torch.float32)
        bsc = torch.ones((1, 2, 2), dtype=torch.float32)
        m._act_fp8_device_ok.cache_clear()
        with mock.patch.object(m.torch.cuda, "is_available",
                               return_value=False):
            with self.assertRaises(RuntimeError) as ctx:
                m.assert_act_fp8_launch(aq, asc, bsc)
        m._act_fp8_device_ok.cache_clear()
        self.assertIn("sm_89", str(ctx.exception))

    def test_quant_host_gate(self):
        import torch
        from tnd.kernels.fused_moe_triton import quant_act_e4m3_group128
        with self.assertRaises(RuntimeError):
            quant_act_e4m3_group128(torch.zeros((2, 3, 4)))       # 3-D
        with self.assertRaises(RuntimeError):
            quant_act_e4m3_group128(torch.zeros((4, 100)))        # K % 128
        with self.assertRaises(RuntimeError):
            quant_act_e4m3_group128(torch.zeros((4, 256)).t())    # non-contig

    def test_driver_degrades_with_named_reasons_not_exceptions(self):
        # Every gate miss in fused_experts_fp8 must route to W8A16, warning
        # once — never raise on the hot path (a raise would latch the sglang
        # wedge off for the process).
        import inspect
        from tnd.kernels import fused_moe_triton as m
        src = inspect.getsource(m.fused_experts_fp8)
        for reason in ("device below sm_89", "-aligned", "W8A8 rides it",
                       "non-contiguous activations"):
            self.assertIn(reason, src)
        self.assertIn("_warn_act_fp8_unavailable", src)
        # and the misses set use_act_fp8 False rather than raising:
        self.assertIn("use_act_fp8 = False", src)

    def test_unavailability_warning_is_memoized(self):
        from tnd.kernels import fused_moe_triton as m
        m._warn_act_fp8_unavailable.cache_clear()
        with self.assertLogs(m.logger, level="WARNING") as logs:
            m._warn_act_fp8_unavailable("device below sm_89")
            m._warn_act_fp8_unavailable("device below sm_89")
        self.assertEqual(len(logs.output), 1)


@unittest.skipUnless(_cuda(), "CUDA required (VM wave)")
class ActFp8GpuTest(unittest.TestCase):
    def _sm89(self):
        import torch
        return torch.cuda.get_device_capability() >= (8, 9)

    def test_quant_roundtrip_within_e4m3_eps(self):
        import torch
        from tnd.kernels.fused_moe_triton import quant_act_e4m3_group128
        x = torch.randn((64, 512), dtype=torch.bfloat16, device="cuda")
        q, s = quant_act_e4m3_group128(x)
        self.assertEqual(q.dtype, torch.float8_e4m3fn)
        self.assertEqual(tuple(s.shape), (64, 4))
        deq = q.float().view(64, 4, 128) * s[:, :, None]
        rel = (deq - x.float().view(64, 4, 128)).abs() / (
            x.float().abs().view(64, 4, 128) + 1e-6)
        # e4m3 has a 3-bit mantissa: worst-case relative step ~2^-3.
        self.assertLess(rel.median().item(), 0.07)

    def test_w8a8_close_to_w8a16(self):
        if not self._sm89():
            self.skipTest("sm_89+ required for native fp8 MMA")
        import torch
        from tnd.kernels.fp8_moe_quant import quantize_expert_tensor
        from tnd.kernels.fused_moe_triton import fused_experts
        g = torch.Generator(device="cuda").manual_seed(1)
        T, K, I, E, top_k = 33, 256, 128, 4, 2
        x = torch.randn((T, K), dtype=torch.bfloat16, device="cuda",
                        generator=g)
        w1 = torch.randn((E, 2 * I, K), dtype=torch.bfloat16, device="cuda",
                         generator=g) * 0.05
        w2 = torch.randn((E, K, I), dtype=torch.bfloat16, device="cuda",
                         generator=g) * 0.05
        logits = torch.randn((T, E), device="cuda", generator=g)
        tw, ti = torch.topk(torch.softmax(logits, -1), top_k)
        q1, s1, _ = quantize_expert_tensor(w1)
        q2, s2, _ = quantize_expert_tensor(w2)
        args = (x, q1.cuda(), q2.cuda(), tw.float(), ti.to(torch.int32))
        with mock.patch.dict(os.environ, {"TND_MOE_ACT_FP8": "0"}):
            ref = fused_experts(*args, scales=(s1.cuda(), s2.cuda()))
        with mock.patch.dict(os.environ, {"TND_MOE_ACT_FP8": "1"}):
            out = fused_experts(*args, scales=(s1.cuda(), s2.cuda()))
        cos = torch.nn.functional.cosine_similarity(
            ref.float().flatten(), out.float().flatten(), dim=0).item()
        self.assertGreaterEqual(cos, 0.999,
                                f"W8A8 diverged from W8A16: cos={cos}")


if __name__ == "__main__":
    unittest.main()
