"""Dense block-FP8 W8A16 linear GEMM (`tnd.kernels.fp8_linear_triton`).

A checkpoint that ARRIVES block-quantized (GLM-5.2-FP8, DeepSeek-V3-FP8:
e4m3 payload + fp32 [N/128, K/128] `weight_scale_inv`) was refused by every
TND linear path — the existing FP8 kernels quantize a bf16 weight themselves.
On such a checkpoint the sglang linear wedge therefore wrapped ZERO modules:
every MLA projection of GLM-5.2-FP8 ran stock. This kernel consumes the
shipped bundle in place.

CPU-runnable here: the eligibility predicate and the loud host gate (they run
before any device work). The numeric parity tests are CUDA-gated and execute
on the VM wave — this container has neither torch nor a GPU.

    python -m unittest tests.test_fp8_blockfp8_linear -v
"""
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import _blockfp8_source_extract  # noqa: E402


def _capabilities() -> tuple[bool, str]:
    try:
        import torch  # noqa: F401
        import triton  # noqa: F401
        import tnd.kernels.fp8_linear_triton  # noqa: F401
        return True, ""
    except Exception as e:
        return False, f"setup error: {e}"


_HAVE_STACK, _WHY = _capabilities()


def _cuda() -> bool:
    if not _HAVE_STACK:
        return False
    import torch
    return torch.cuda.is_available()


class TileConfigTest(unittest.TestCase):
    """Runs WITHOUT torch or triton, deliberately.

    The scale-exactness property is pure integer arithmetic, and it is the
    property whose violation is silently wrong (a [BN, BK] tile straddling two
    128x128 scale blocks reads one scale for values that need two). Gating it
    behind an import of the kernel module would mean it never executes on a
    CPU box — which is every CI host here — so `_config` is extracted from the
    source with `ast` and executed standalone.
    """

    @staticmethod
    def _extract_config():
        """`FP8_BLOCK` is re-exported here, not assigned — see the helper.

        This used to look for a module-level `FP8_BLOCK = 128` with `next(...)`
        and died on a bare `StopIteration` once #758 moved the constant to the
        triton-free sibling. The helper follows the re-export and names what it
        cannot find.
        """
        ns = _blockfp8_source_extract.namespace(assigns={"FP8_BLOCK"},
                                           funcs={"_config"})
        return ns["_config"], ns["FP8_BLOCK"]

    def test_every_tile_lies_inside_one_scale_block(self):
        config, block = self._extract_config()
        for M in (1, 2, 8, 16, 17, 33, 64, 127, 128, 129, 512, 4096, 32768,
                  50000):
            for N, K in ((4096, 4096), (7168, 2048), (128, 128)):
                with self.subTest(M=M, N=N, K=K):
                    cfg = config(M, N, K)
                    self.assertEqual(
                        block % cfg["BLOCK_N"], 0,
                        f"BLOCK_N={cfg['BLOCK_N']} straddles scale blocks")
                    self.assertEqual(
                        block % cfg["BLOCK_K"], 0,
                        f"BLOCK_K={cfg['BLOCK_K']} straddles scale blocks")

    def test_config_returns_the_keys_the_launcher_reads(self):
        config, _ = self._extract_config()
        cfg = config(64, 4096, 4096)
        for key in ("BLOCK_M", "BLOCK_N", "BLOCK_K", "GROUP_M", "num_warps",
                    "num_stages"):
            self.assertIn(key, cfg)


@unittest.skipUnless(_HAVE_STACK, _WHY)
class EligibilityTest(unittest.TestCase):
    """Every refusal names the property that is wrong. The wedge turns these
    into per-module named skips; the kernel turns them into loud aborts."""

    def _w(self, n=256, k=256, dtype=None):
        import torch
        return torch.zeros((n, k),
                           dtype=dtype or torch.float8_e4m3fn)

    def _s(self, n=256, k=256, dtype=None, shape=None):
        import torch
        return torch.ones(shape or (n // 128, k // 128),
                          dtype=dtype or torch.float32)

    def test_well_formed_bundle_is_eligible(self):
        from tnd.kernels.fp8_linear_triton import blockfp8_linear_eligible
        ok, reason = blockfp8_linear_eligible(self._w(), self._s())
        self.assertTrue(ok, reason)

    def test_refusals(self):
        import torch
        from tnd.kernels.fp8_linear_triton import blockfp8_linear_eligible
        cases = [
            ((self._w(dtype=torch.bfloat16), self._s()), "not e4m3"),
            ((self._w(), None), "missing"),
            ((self._w(), self._s(dtype=torch.float16)), "not fp32"),
            ((self._w(), self._s(shape=(2,))), "2-D"),
            ((self._w(n=200), self._s(shape=(2, 2))), "128-aligned"),
            ((self._w(), self._s(shape=(3, 2))), "does not match the exact"),
        ]
        for args, needle in cases:
            with self.subTest(needle=needle):
                ok, reason = blockfp8_linear_eligible(*args)
                self.assertFalse(ok)
                self.assertIn(needle, reason)

    def test_host_gate_raises_before_device_work(self):
        from tnd.kernels.fp8_linear_triton import assert_blockfp8_linear
        with self.assertRaises(RuntimeError) as ctx:
            assert_blockfp8_linear(self._w(), None)
        self.assertIn("missing", str(ctx.exception))

    def test_config_is_a_pure_function_of_host_ints(self):
        # No device reads / .item() — the path must stay CUDA-graph-capturable.
        import inspect
        from tnd.kernels import fp8_linear_triton as m
        src = inspect.getsource(m._config)
        for forbidden in (".item()", "torch.cuda", "cuda.current"):
            self.assertNotIn(forbidden, src)


@unittest.skipUnless(_HAVE_STACK, _WHY)
class Ue8m0ScaleRefusalTest(unittest.TestCase):
    """The Blackwell blocker, pinned as a test.

    On 2026-08-19 a 1x B200 run reached the per-weight decision and refused every
    projection with "weight_scale_inv is torch.int32, not fp32". The checkpoint on
    disk was fine. SGLang v0.5.17 rewrites weight AND scale in place to ue8m0
    (packed int32) during load whenever it selected its DeepGEMM runner:

        environ.py:724             SGLANG_ENABLE_JIT_DEEPGEMM = EnvBool(True)
        configurer.py:37-39        DEEPGEMM_SCALE_UE8M0 = ENABLE_JIT_DEEPGEMM
                                                          and is_sm100_supported()
        fp8_utils.py               requant_block_scale_ue8m0_for_deepgemm(...)

    ue8m0 stores a bare 8-bit EXPONENT -- every scale is a power of two -- so the
    int32 words are a packed exponent grid, not small integers. Reading them as if
    they were fp32 magnitudes would produce silent garbage, which is why the
    refusal is the correct behaviour and must not be "helpfully" relaxed to a cast.
    """

    def _bundle(self, scale_dtype):
        import torch
        return (torch.zeros((256, 256), dtype=torch.float8_e4m3fn),
                torch.ones((2, 2), dtype=scale_dtype))

    def test_a_packed_ue8m0_int32_grid_is_refused(self):
        import torch
        from tnd.kernels.fp8_linear_triton import blockfp8_linear_eligible
        ok, reason = blockfp8_linear_eligible(*self._bundle(torch.int32))
        self.assertFalse(ok)
        self.assertIn("torch.int32", reason)

    def test_the_reason_names_ue8m0_so_an_operator_can_act_on_it(self):
        """A bare "wrong dtype" would send someone hunting the checkpoint, which
        is not where the problem is. The fix is --fp8-gemm-backend."""
        import torch
        from tnd.kernels.fp8_linear_triton import blockfp8_linear_eligible
        _, reason = blockfp8_linear_eligible(*self._bundle(torch.int32))
        self.assertIn("ue8m0", reason)

    def test_uint8_and_int8_grids_are_refused_too(self):
        """SGLang has carried the exponent grid as u8 as well as packed int32."""
        import torch
        from tnd.kernels.fp8_linear_triton import blockfp8_linear_eligible
        for dt in (torch.uint8, torch.int8):
            with self.subTest(dtype=dt):
                ok, _ = blockfp8_linear_eligible(*self._bundle(dt))
                self.assertFalse(ok)

    def test_fp32_is_still_the_one_accepted_grid(self):
        import torch
        from tnd.kernels.fp8_linear_triton import blockfp8_linear_eligible
        ok, reason = blockfp8_linear_eligible(*self._bundle(torch.float32))
        self.assertTrue(ok, reason)


class NvFp4PlainLayoutTest(unittest.TestCase):
    """Runs WITHOUT torch, deliberately — and this is the test that matters.

    The predicate's job is to REFUSE sglang's swizzled `weight_scale_interleaved`
    grid, because consuming a permuted layout as a plain one is silently wrong
    arithmetic. Gating that behind an import of the kernel module means it never
    executes on a CPU host, which is where this suite actually runs (the first
    version of this file made exactly that mistake and a mutation deleting the
    shape gate survived). So the function is extracted with `ast` and executed
    against a stub torch whose dtypes are plain strings.
    """

    @staticmethod
    def _extract():
        import ast
        import types as _t
        src = os.path.join(os.path.dirname(__file__), "..", "python", "tnd",
                           "kernels", "fp8_linear_triton.py")
        tree = ast.parse(open(src, encoding="utf-8").read())
        want = {"nvfp4_linear_eligible"}
        fns = [n for n in tree.body
               if isinstance(n, ast.FunctionDef) and n.name in want]
        consts = [n for n in tree.body
                  if isinstance(n, ast.Assign)
                  and getattr(n.targets[0], "id", "") == "NVFP4_GROUP"]
        torch_stub = _t.SimpleNamespace(
            uint8="uint8", float32="float32", float8_e4m3fn="e4m3")
        ns = {"torch": torch_stub}
        exec(compile(ast.Module(body=consts + fns, type_ignores=[]),
                     "<nvfp4>", "exec"), ns)
        return ns["nvfp4_linear_eligible"]

    class _T:
        def __init__(self, shape, dtype, numel=None):
            self.shape = tuple(shape)
            self.dtype = dtype
            self._numel = numel

        def dim(self):
            return len(self.shape)

        def numel(self):
            if self._numel is not None:
                return self._numel
            n = 1
            for d in self.shape:
                n *= d
            return n

    def _bundle(self, n=256, kb=256, s_shape=None, s_dtype="e4m3",
                s2_shape=(1,), s2_dtype="float32", w_dtype="uint8"):
        return (self._T((n, kb), w_dtype),
                self._T(s_shape or (n, kb // 8), s_dtype),
                self._T(s2_shape, s2_dtype))

    def test_plain_grid_is_eligible(self):
        elig = self._extract()
        ok, reason = elig(*self._bundle())
        self.assertTrue(ok, reason)

    def test_swizzled_grid_is_refused_by_name(self):
        # sglang's NVFP4 linear path reshapes to
        # (batches, rows//128, 4, 32, cols//4, 4) and permutes — a 4-D/6-D
        # tensor, never the plain [N, K/16].
        elig = self._extract()
        for bad in ((2, 4, 32, 8), (2, 2, 4, 32, 8, 4), (256, 33), (128, 32)):
            with self.subTest(shape=bad):
                ok, reason = elig(*self._bundle(s_shape=bad))
                self.assertFalse(ok, f"{bad} must be refused")
                self.assertIn("swizzled", reason)

    def test_per_tensor_and_per_row_scale2_both_pass(self):
        elig = self._extract()
        self.assertTrue(elig(*self._bundle(s2_shape=(1,)))[0])
        self.assertTrue(elig(*self._bundle(s2_shape=(256,)))[0])
        self.assertFalse(elig(*self._bundle(s2_shape=(7,)))[0])

    def test_dtype_and_packing_refusals(self):
        elig = self._extract()
        cases = [
            (dict(w_dtype="int8"), "expected packed"),
            (dict(s_dtype="float32"), "not e4m3"),
            (dict(s2_dtype="float16"), "not fp32"),
            (dict(kb=12, s_shape=(256, 1)), "multiple of 8"),
        ]
        for kw, needle in cases:
            with self.subTest(needle=needle):
                ok, reason = elig(*self._bundle(**kw))
                self.assertFalse(ok)
                self.assertIn(needle, reason)


@unittest.skipUnless(_HAVE_STACK, _WHY)
class NvFp4LinearEligibilityTest(unittest.TestCase):
    """The plain-layout gate. sglang's NVFP4 LINEAR path swizzles its scale
    grid (`weight_scale_interleaved`, a 128x4x32 permute) and pads the weight
    columns; consuming that as a plain grid would be silently wrong, so the
    predicate must refuse anything whose shape is not exactly [N, K/16]."""

    def _bundle(self, n=256, kb=256, s_shape=None, s_dtype=None,
                s2_numel=1, s2_dtype=None, w_dtype=None):
        import torch
        w = torch.zeros((n, kb), dtype=w_dtype or torch.uint8)
        s = torch.zeros(s_shape or (n, kb // 8),
                        dtype=s_dtype or torch.float8_e4m3fn)
        s2 = torch.ones((s2_numel,), dtype=s2_dtype or torch.float32)
        return w, s, s2

    def test_plain_bundle_is_eligible(self):
        from tnd.kernels.fp8_linear_triton import nvfp4_linear_eligible
        ok, reason = nvfp4_linear_eligible(*self._bundle())
        self.assertTrue(ok, reason)

    def test_per_row_scale2_is_eligible(self):
        from tnd.kernels.fp8_linear_triton import nvfp4_linear_eligible
        ok, reason = nvfp4_linear_eligible(*self._bundle(s2_numel=256))
        self.assertTrue(ok, reason)

    def test_swizzled_grid_is_refused_and_names_the_layout(self):
        import torch
        from tnd.kernels.fp8_linear_triton import nvfp4_linear_eligible
        # The interleaved layout has a different rank/shape entirely.
        ok, reason = nvfp4_linear_eligible(
            *self._bundle(s_shape=(2, 4, 32, 8)))
        self.assertFalse(ok)
        self.assertIn("swizzled", reason)
        self.assertIn("weight_scale_interleaved", reason)

    def test_other_refusals(self):
        import torch
        from tnd.kernels.fp8_linear_triton import nvfp4_linear_eligible
        cases = [
            (dict(w_dtype=torch.int8), "expected packed"),
            (dict(s_dtype=torch.float32), "not e4m3"),
            (dict(s2_dtype=torch.float16), "not fp32"),
            (dict(kb=12, s_shape=(256, 1)), "multiple of 8"),
            (dict(s2_numel=7), "expected 1"),
        ]
        for kw, needle in cases:
            with self.subTest(needle=needle):
                ok, reason = nvfp4_linear_eligible(*self._bundle(**kw))
                self.assertFalse(ok)
                self.assertIn(needle, reason)

    def test_missing_scales_refused(self):
        from tnd.kernels.fp8_linear_triton import nvfp4_linear_eligible
        w, s, s2 = self._bundle()
        self.assertFalse(nvfp4_linear_eligible(w, None, s2)[0])
        self.assertFalse(nvfp4_linear_eligible(w, s, None)[0])

    def test_host_gate_raises(self):
        from tnd.kernels.fp8_linear_triton import assert_nvfp4_linear
        w, s, s2 = self._bundle()
        with self.assertRaises(RuntimeError):
            assert_nvfp4_linear(w, None, s2)


@unittest.skipUnless(_cuda(), "CUDA required (VM wave)")
class NvFp4LinearGpuTest(unittest.TestCase):
    def test_matches_the_dequant_oracle(self):
        import torch
        from tnd.kernels.fp8_linear_triton import nvfp4_linear
        from tnd.kernels.fused_moe_triton import (
            dequant_nvfp4_reference, quantize_expert_tensor_nvfp4)
        g = torch.Generator(device="cuda").manual_seed(5)
        N, K = 256, 512
        w = torch.randn((N, K), dtype=torch.bfloat16, device="cuda",
                        generator=g) * 0.05
        packed, s16, s2 = quantize_expert_tensor_nvfp4(w)
        ref_w = dequant_nvfp4_reference(packed[None], s16[None], s2)[0]
        for M in (1, 8, 64, 256):
            with self.subTest(M=M):
                x = torch.randn((M, K), dtype=torch.bfloat16, device="cuda")
                out = nvfp4_linear(x, packed, s16, s2)
                ref = x.float() @ ref_w.float().T
                cos = torch.nn.functional.cosine_similarity(
                    out.float().flatten(), ref.flatten(), dim=0).item()
                self.assertGreaterEqual(cos, 0.999, f"cos={cos}")

    def test_per_row_scale2_matches_per_tensor_bitwise(self):
        import torch
        from tnd.kernels.fp8_linear_triton import nvfp4_linear
        from tnd.kernels.fused_moe_triton import quantize_expert_tensor_nvfp4
        g = torch.Generator(device="cuda").manual_seed(6)
        w = torch.randn((256, 512), dtype=torch.bfloat16, device="cuda",
                        generator=g) * 0.05
        packed, s16, s2 = quantize_expert_tensor_nvfp4(w)
        x = torch.randn((16, 512), dtype=torch.bfloat16, device="cuda")
        a = nvfp4_linear(x, packed, s16, s2)
        b = nvfp4_linear(x, packed, s16, s2.expand(256).contiguous())
        self.assertTrue(torch.equal(a, b))


@unittest.skipUnless(_cuda(), "CUDA required (VM wave)")
class NumericParityGpuTest(unittest.TestCase):
    def _bundle(self, N=256, K=512, seed=0):
        import torch
        from tnd.kernels.fp8_moe_quant import quantize_expert_tensor
        g = torch.Generator(device="cuda").manual_seed(seed)
        w = torch.randn((N, K), dtype=torch.bfloat16, device="cuda",
                        generator=g) * 0.05
        q, s, _ = quantize_expert_tensor(w)
        return w, q, s

    def test_matches_the_dequantized_reference(self):
        # The kernel's in-register decode must agree with the loader's
        # dequant, computed by torch: same weights, same arithmetic path.
        import torch
        from tnd.kernels.fp8_linear_triton import blockfp8_linear
        from tnd.kernels.fp8_moe_quant import dequant_probe
        for M in (1, 7, 64, 512):
            with self.subTest(M=M):
                _, q, s = self._bundle()
                x = torch.randn((M, 512), dtype=torch.bfloat16, device="cuda")
                out = blockfp8_linear(x, q, s)
                ref = x.float() @ dequant_probe(q, s).float().T
                cos = torch.nn.functional.cosine_similarity(
                    out.float().flatten(), ref.flatten(), dim=0).item()
                self.assertGreaterEqual(cos, 0.999, f"cos={cos}")

    def test_bias_is_added_once(self):
        import torch
        from tnd.kernels.fp8_linear_triton import blockfp8_linear
        _, q, s = self._bundle()
        x = torch.randn((8, 512), dtype=torch.bfloat16, device="cuda")
        bias = torch.randn((256,), dtype=torch.bfloat16, device="cuda")
        a = blockfp8_linear(x, q, s)
        b = blockfp8_linear(x, q, s, bias)
        self.assertLess(((b - a).float() - bias.float()).abs().max().item(),
                        0.05)

    def test_leading_dims_are_preserved(self):
        import torch
        from tnd.kernels.fp8_linear_triton import blockfp8_linear
        _, q, s = self._bundle()
        x = torch.randn((3, 5, 512), dtype=torch.bfloat16, device="cuda")
        self.assertEqual(tuple(blockfp8_linear(x, q, s).shape), (3, 5, 256))

    def test_quality_vs_the_original_bf16_weight(self):
        # End-to-end quantization loss (not just decode fidelity).
        import torch
        from tnd.kernels.fp8_linear_triton import blockfp8_linear
        w, q, s = self._bundle(seed=3)
        x = torch.randn((32, 512), dtype=torch.bfloat16, device="cuda")
        out = blockfp8_linear(x, q, s)
        ref = x.float() @ w.float().T
        cos = torch.nn.functional.cosine_similarity(
            out.float().flatten(), ref.flatten(), dim=0).item()
        self.assertGreaterEqual(cos, 0.999, f"cos={cos}")


if __name__ == "__main__":
    unittest.main()
