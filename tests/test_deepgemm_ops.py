"""DeepGEMM's dense FP8 / FP8 x FP4 GEMM backend, without DeepGEMM.

Part of the DeepGEMM integration. What runs here
needs no Hopper or Blackwell GPU and no `deep_gemm` install:

1. `e8m0_to_fp32` is exact for all 256 bytes (byte 0 -> 0.0).
2. `shape_reason` and `unavailable_reason` refuse with a named reason: a missing
   import, a GPU outside sm_90 / sm_100.
3. `fp8_fp4_linear_torch` (the FP4 twin) equals TND's own MXFP4 reference
   (`v4_mxfp4_gemm.mxfp4_gemm_torch`) on a fp8-rounded activation: the nibble
   order and the per-32 scales are the ones TND's checkpoints use.
4. The call contract, through a stand-in `deep_gemm` that records its arguments
   and computes the product from them (CUDA tensors, any GPU): the activation is
   e4m3 with fp32 power-of-two scales per 128, the weight is passed untouched,
   the FP4 call names recipes (1, 128) and (1, 32), leading dims and empty rows
   work. This checks TND's side of the call, not DeepGEMM's arithmetic -- that is
   `test_deepgemm_gpu.py`.
5. `Fp8BlockLinear(gemm="deepgemm")`: the flag parses, the CPU path is the twin,
   a CUDA call where DeepGEMM cannot run raises with the reason, and the joint
   `wq_a | wkv` layer keeps the backend.

    python3 -m pytest tests/test_deepgemm_ops.py -v
"""
from __future__ import annotations

import os
import sys
import types
import unittest
import unittest.mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

from tnd.kernels import deepgemm_ops as dgo  # noqa: E402
from tnd.kernels.v4_fp8_linear import (  # noqa: E402
    act_quant_fp8_torch, fp8_block_linear_torch, quantise_fp8_block,
)
from tnd.models.deepseek_v4_fp8_linear import Fp8BlockLinear  # noqa: E402
from test_v4_fp8_linear import _env, blocky  # noqa: E402

CUDA = torch.cuda.is_available()


def rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp(min=1e-30))


def random_mxfp4(N: int, K: int, g: torch.Generator):
    """Random MXFP4 bytes ``[N, K/2]`` and E8M0 scales ``[N, K/32]`` in 120..134."""
    packed = torch.randint(0, 256, (N, K // 2), generator=g, dtype=torch.int64).to(torch.uint8)
    scale = torch.randint(120, 135, (N, K // 32), generator=g, dtype=torch.int64).to(torch.uint8)
    return packed, scale


class ScaleTest(unittest.TestCase):

    def test_every_byte_converts_exactly(self):
        b = torch.arange(256, dtype=torch.int64).to(torch.uint8)
        got = dgo.e8m0_to_fp32(b)
        self.assertEqual(0.0, float(got[0]))
        for i in range(1, 255):
            self.assertEqual(2.0 ** (i - 127), float(got[i]), i)

    def test_refuses_non_bytes(self):
        with self.assertRaises(ValueError):
            dgo.e8m0_to_fp32(torch.zeros(4, dtype=torch.float32))


class RefusalTest(unittest.TestCase):

    def test_shape_reasons(self):
        self.assertEqual("", dgo.shape_reason(4096, 8192))
        self.assertIn("K=100", dgo.shape_reason(256, 100))
        self.assertIn("N=12", dgo.shape_reason(12, 256))
        self.assertEqual("", dgo.shape_reason(256, 256, fp4=True))

    def test_missing_import_is_the_reason(self):
        with unittest.mock.patch.object(dgo, "_module", return_value=(None, "import deep_gemm failed (X)")), \
                unittest.mock.patch.object(torch.cuda, "is_available", return_value=True), \
                unittest.mock.patch.object(dgo, "_device_index", return_value=0):
            dgo._reason_for.cache_clear()
            try:
                self.assertIn("import deep_gemm failed", dgo.unavailable_reason())
            finally:
                dgo._reason_for.cache_clear()

    def test_wrong_arch_is_the_reason(self):
        fake = types.SimpleNamespace()
        for cap, refused in (((7, 5), True), ((8, 0), True), ((8, 9), True),
                             ((9, 0), False), ((10, 0), False), ((10, 3), False), ((12, 0), True)):
            with unittest.mock.patch.object(dgo, "_module", return_value=(fake, None)), \
                    unittest.mock.patch.object(torch.cuda, "get_device_capability", return_value=cap), \
                    unittest.mock.patch.object(dgo, "_probe", return_value=""):
                dgo._reason_for.cache_clear()
                try:
                    reason = dgo._reason_for(0)
                finally:
                    dgo._reason_for.cache_clear()
            self.assertEqual(refused, bool(reason), (cap, reason))
            if refused:
                self.assertIn(f"sm_{cap[0]}{cap[1]}", reason)

    def test_no_cuda_is_the_reason(self):
        with unittest.mock.patch.object(torch.cuda, "is_available", return_value=False):
            self.assertEqual("no CUDA device", dgo.unavailable_reason())


def unpack_bytes(packed: torch.Tensor) -> torch.Tensor:
    """Packed int32 scales -> their E8M0 bytes [M, 4 * cols]. An explicit
    row-major copy: a one-column view counts as contiguous whatever its stride,
    so `.contiguous()` would hand it back unchanged."""
    rows = torch.empty(tuple(packed.shape), dtype=torch.int32, device=packed.device)
    rows.copy_(packed)
    return rows.view(torch.uint8)


def deepgemm_pack_reference(sf: torch.Tensor) -> torch.Tensor:
    """DeepGEMM's own `get_mn_major_tma_aligned_packed_ue8m0_tensor_torch`
    (csrc/jit_kernels/impls/smxx_layout.hpp, 5081f851), transcribed line by line:
    fp32 scales [mn, k] -> int32 [mn, ceil(k/4)], M-major, stride align(mn, 4)."""
    mn, k = sf.shape
    ue8m0 = (sf.contiguous().view(torch.int32) >> 23).to(torch.uint8)
    aligned_mn, aligned_k = -(-mn // 4) * 4, -(-k // 4) * 4
    padded = torch.zeros(aligned_mn, aligned_k, dtype=torch.uint8)
    padded[:mn, :k] = ue8m0
    padded = padded.view(-1).view(torch.int32).view(aligned_mn, aligned_k // 4)
    out = torch.empty_strided((aligned_mn, aligned_k // 4), (1, aligned_mn), dtype=torch.int32)
    out.copy_(padded)
    return out[:mn]


class FusedQuantTwinTest(unittest.TestCase):
    """`act_quant_fp8_dg_torch`: `act_quant_fp8_torch`'s values, packed exactly as
    DeepGEMM packs fp32 scales itself."""

    SHAPES = [(M, K) for M in (1, 3, 4, 5, 64, 130) for K in (128, 512, 640, 1024, 4096)]

    def test_values_are_act_quant(self):
        g = torch.Generator().manual_seed(7)
        for M, K in self.SHAPES:
            x = blocky(M, K, g, rows=1)
            q, packed = dgo.act_quant_fp8_dg_torch(x)
            q_ref, s_ref = act_quant_fp8_torch(x, 128)
            self.assertTrue(torch.equal(q.view(torch.uint8), q_ref.view(torch.uint8)), (M, K))
            self.assertTrue(torch.equal(unpack_bytes(packed)[:, :K // 128], s_ref),
                            (M, K))

    def test_layout_is_deepgemms(self):
        g = torch.Generator().manual_seed(8)
        for M, K in self.SHAPES:
            x = blocky(M, K, g, rows=1)
            _, packed = dgo.act_quant_fp8_dg_torch(x)
            _, s_ref = act_quant_fp8_torch(x, 128)
            want = deepgemm_pack_reference(dgo.e8m0_to_fp32(s_ref))
            self.assertEqual(torch.int32, packed.dtype)
            self.assertEqual(tuple(want.shape), tuple(packed.shape), (M, K))
            self.assertEqual(want.stride(), packed.stride(), (M, K))
            self.assertTrue(torch.equal(want, packed), (M, K))
            # the storage behind the view: pad rows and pad groups are zero
            a_m = -(-M // 4) * 4
            full = torch.as_strided(packed, (packed.shape[1], a_m), (a_m, 1))
            self.assertTrue(bool((full[:, M:] == 0).all()), (M, K))

    def test_refuses_k_off_the_group(self):
        with self.assertRaises(ValueError):
            dgo.act_quant_fp8_dg_torch(torch.randn(4, 100))
        with self.assertRaises(ValueError):
            dgo.act_quant_fp8_dg(torch.randn(4, 100))


class Fp4TwinTest(unittest.TestCase):

    def test_equals_tnds_mxfp4_reference(self):
        from tnd.kernels.v4_mxfp4_gemm import mxfp4_gemm_torch
        g = torch.Generator().manual_seed(0)
        for N, K, M in ((64, 256, 3), (128, 1024, 5)):
            packed, scale = random_mxfp4(N, K, g)
            x = torch.randn(M, K, generator=g)
            q, s = act_quant_fp8_torch(x, 128)
            xq = (q.float().reshape(M, K // 128, 128)
                  * dgo.e8m0_to_fp32(s).reshape(M, K // 128, 1)).reshape(M, K)
            want = mxfp4_gemm_torch(xq, packed, scale, 32).float()
            got = dgo.fp8_fp4_linear_torch(x, packed, scale, out_dtype=torch.float32)
            self.assertLess(rel(got, want), 1e-5, (N, K))

    def test_leading_dims(self):
        g = torch.Generator().manual_seed(1)
        packed, scale = random_mxfp4(64, 256, g)
        x = torch.randn(2, 3, 256, generator=g)
        y = dgo.fp8_fp4_linear_torch(x, packed, scale)
        self.assertEqual((2, 3, 64), tuple(y.shape))
        self.assertTrue(torch.allclose(y.reshape(6, -1),
                                       dgo.fp8_fp4_linear_torch(x.reshape(6, -1), packed, scale)))


class _FakeDeepGemm:
    """Stands in for `deep_gemm`: `transform_sf_into_required_layout` returns the
    fp32 scales unchanged, `fp8_fp4_gemm_nt` records its arguments and writes the
    product computed from them. Enough to check what TND passes; nothing about
    DeepGEMM's kernels."""

    def __init__(self):
        self.calls = []

    def transform_sf_into_required_layout(self, sf, mn, k, recipe, num_groups=None,
                                          is_sfa=None, disable_ue8m0_cast=False):
        self.calls.append(("transform", tuple(sf.shape), sf.dtype, mn, k, recipe, is_sfa))
        return sf

    def fp8_fp4_gemm_nt(self, a, b, d, c=None, recipe=None, recipe_a=None, recipe_b=None, **kw):
        (qa, sa), (wb, sb) = a, b
        self.calls.append(("gemm", qa.dtype, sa.dtype, tuple(sa.shape), wb.dtype, tuple(wb.shape),
                           recipe, recipe_a, recipe_b, d.dtype, tuple(d.shape)))
        self.last_sfa_stride = tuple(sa.stride())
        M, K = qa.shape
        if sa.dtype == torch.int32:                     # sm_100 packed UE8M0, M-major
            sa = dgo.e8m0_to_fp32(unpack_bytes(sa)[:, :K // 128])
        xa = (qa.float().reshape(M, K // 128, 128) * sa.reshape(M, K // 128, 1)).reshape(M, K)
        if wb.dtype == torch.int8:                      # MXFP4, per-32 scales
            N = wb.shape[0]
            bb = wb.view(torch.uint8).to(torch.int64)
            codes = torch.stack((bb & 0xF, (bb >> 4) & 0xF), dim=-1).reshape(N, K)
            lut = torch.tensor(dgo._E2M1, device=wb.device)
            mag = lut[codes & 7]
            val = torch.where((codes & 8) != 0, -mag, mag)
            wf = (val.reshape(N, K // 32, 32) * sb.reshape(N, K // 32, 1)).reshape(N, K)
        else:                                           # FP8, 128x128 block grid
            N = wb.shape[0]
            nb, kb = sb.shape
            wf = torch.zeros(nb * 128, kb * 128, device=wb.device)
            wf[:N, :K] = wb.float()
            wf = (wf.reshape(nb, 128, kb, 128) * sb[:, None, :, None]).reshape(nb * 128, kb * 128)[:N, :K]
        d.copy_((xa @ wf.t()).to(d.dtype))


@unittest.skipUnless(CUDA, "the DeepGEMM entry points take CUDA tensors")
class CallContractTest(unittest.TestCase):

    def setUp(self):
        self.fake = _FakeDeepGemm()
        self.patch = unittest.mock.patch.object(dgo, "_module", return_value=(self.fake, None))
        self.patch.start()

    def tearDown(self):
        self.patch.stop()

    def test_fp8_call(self):
        """The sm_90 contract: fp32 activation scales, DeepGEMM lays them out.
        Pinned to arch 9 -- on an sm_100 GPU the fused path runs instead
        (`test_sm100_passes_the_fused_packed_scales`)."""
        g = torch.Generator(device="cuda").manual_seed(2)
        N, K = 384, 512
        wq, ws = quantise_fp8_block(blocky(N, K, g, device="cuda") * 0.05, 128)
        sw = dgo.fp8_weight_scales(ws, N, K)
        self.assertEqual(("transform", (3, 4), torch.float32, N, K, (1, 128, 128), False),
                         self.fake.calls[-1])
        x = blocky(7, K, g, device="cuda", rows=1).to(torch.bfloat16)
        with unittest.mock.patch.object(dgo, "_arch_major", return_value=9):
            got = dgo.fp8_block_linear_dg(x, wq, sw)
        call = self.fake.calls[-1]
        self.assertEqual(("gemm", torch.float8_e4m3fn, torch.float32, (7, K // 128),
                          torch.float8_e4m3fn, (N, K), None, None, None, torch.bfloat16, (7, N)),
                         call)
        want = fp8_block_linear_torch(x, wq, ws, 128, out_dtype=torch.float32)
        self.assertLess(rel(got, want), 5e-3)
        self.assertEqual(torch.bfloat16, got.dtype)

    def test_fp8_leading_dims_empty_rows_and_out_dtype(self):
        N, K = 256, 256
        wq, ws = quantise_fp8_block(torch.randn(N, K, device="cuda") * 0.05, 128)
        sw = dgo.fp8_weight_scales(ws, N, K)
        x = torch.randn(2, 3, K, device="cuda").to(torch.bfloat16)
        y = dgo.fp8_block_linear_dg(x, wq, sw)
        self.assertEqual((2, 3, N), tuple(y.shape))
        n = len(self.fake.calls)
        self.assertEqual((0, N), tuple(dgo.fp8_block_linear_dg(x[0, :0], wq, sw).shape))
        self.assertEqual(n, len(self.fake.calls))          # no GEMM for zero rows
        self.assertEqual(torch.float32, dgo.fp8_block_linear_dg(x.float(), wq, sw).dtype)

    def test_fp8_refusals(self):
        wq, ws = quantise_fp8_block(torch.randn(256, 256, device="cuda"), 128)
        sw = dgo.fp8_weight_scales(ws, 256, 256)
        with self.assertRaises(ValueError):
            dgo.fp8_block_linear_dg(torch.randn(4, 128, device="cuda"), wq, sw)     # K mismatch
        with self.assertRaises(ValueError):
            dgo.fp8_block_linear_dg(torch.randn(4, 256), wq, sw)                     # CPU
        with self.assertRaises(ValueError):
            dgo.fp8_block_linear_dg(torch.randn(4, 256, device="cuda"), wq.float(), sw)
        with self.assertRaises(ValueError):
            dgo.fp8_weight_scales(ws[:1], 256, 256)                                  # wrong grid

    def test_fp4_call(self):
        """The fp32-scale contract of the FP4 call, pinned off sm_100 as `test_fp8_call`
        (DeepGEMM's FP4 GEMM itself needs sm_100; this checks only TND's arguments)."""
        g = torch.Generator().manual_seed(3)
        N, K = 128, 512
        packed, scale = random_mxfp4(N, K, g)
        packed, scale = packed.cuda(), scale.cuda()
        with unittest.mock.patch.object(torch.cuda, "get_device_capability", return_value=(10, 0)):
            sw = dgo.fp4_weight_scales(scale, N, K)
        self.assertEqual(("transform", (N, K // 32), torch.float32, N, K, (1, 32), None),
                         self.fake.calls[-1])
        x = torch.randn(5, K, device="cuda").to(torch.bfloat16)
        with unittest.mock.patch.object(dgo, "_arch_major", return_value=9):
            got = dgo.fp8_fp4_linear_dg(x, packed, sw)
        call = self.fake.calls[-1]
        self.assertEqual(("gemm", torch.float8_e4m3fn, torch.float32, (5, K // 128), torch.int8,
                          (N, K // 2), None, (1, 128), (1, 32), torch.bfloat16, (5, N)), call)
        want = dgo.fp8_fp4_linear_torch(x.cpu(), packed.cpu(), scale.cpu(), out_dtype=torch.float32)
        self.assertLess(rel(got.cpu(), want), 5e-3)

    def test_sm100_passes_the_fused_packed_scales(self):
        """On the sm_100 family the activation goes in as `act_quant_fp8_dg`'s int32
        [M, ceil(K/512)], M-major, column stride align(M, 4): DeepGEMM only checks it."""
        g = torch.Generator(device="cuda").manual_seed(5)
        for M, N, K in ((7, 384, 640), (1, 256, 512), (130, 256, 1024)):
            wq, ws = quantise_fp8_block(blocky(N, K, g, device="cuda") * 0.05, 128)
            sw = dgo.fp8_weight_scales(ws, N, K)
            x = blocky(M, K, g, device="cuda", rows=1).to(torch.bfloat16)
            with unittest.mock.patch.object(dgo, "_arch_major", return_value=10):
                got = dgo.fp8_block_linear_dg(x, wq, sw)
            call = self.fake.calls[-1]
            cols = -(-(K // 128) // 4)
            self.assertEqual((torch.int32, (M, cols)), (call[2], call[3]), (M, K))
            self.assertEqual((1, -(-M // 4) * 4), self.fake.last_sfa_stride, (M, K))
            want = fp8_block_linear_torch(x, wq, ws, 128, out_dtype=torch.float32)
            self.assertLess(rel(got, want), 5e-3, (M, K))

    def test_sm100_fp4_passes_the_fused_packed_scales(self):
        g = torch.Generator().manual_seed(6)
        N, K = 128, 512
        packed, scale = random_mxfp4(N, K, g)
        packed, scale = packed.cuda(), scale.cuda()
        with unittest.mock.patch.object(torch.cuda, "get_device_capability", return_value=(10, 0)):
            sw = dgo.fp4_weight_scales(scale, N, K)
        x = torch.randn(5, K, device="cuda").to(torch.bfloat16)
        with unittest.mock.patch.object(dgo, "_arch_major", return_value=10):
            got = dgo.fp8_fp4_linear_dg(x, packed, sw)
        call = self.fake.calls[-1]
        self.assertEqual((torch.int32, (5, 1), (1, 128), (1, 32)), (call[2], call[3], call[7], call[8]))
        want = dgo.fp8_fp4_linear_torch(x.cpu(), packed.cpu(), scale.cpu(), out_dtype=torch.float32)
        self.assertLess(rel(got.cpu(), want), 5e-3)

    def test_fp4_scales_refuse_hopper(self):
        scale = torch.full((64, 8), 127, dtype=torch.uint8, device="cuda")
        with unittest.mock.patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)):
            with self.assertRaises(RuntimeError):
                dgo.fp4_weight_scales(scale, 64, 256)


class ModuleTest(unittest.TestCase):

    def test_flag_names_the_backend(self):
        from tnd.models.deepseek_v4_fp8_linear import FP8_GEMMS, fp8_gemm_backend
        self.assertIn("deepgemm", FP8_GEMMS)
        with _env(TND_V4_FP8_GEMM="deepgemm"):
            self.assertEqual("deepgemm", fp8_gemm_backend())
            self.assertEqual("deepgemm", Fp8BlockLinear(256, 256).gemm)

    def test_cpu_path_is_the_twin(self):
        torch.manual_seed(4)
        lin = Fp8BlockLinear(256, 384, gemm="deepgemm")
        lin.load_dense(torch.randn(384, 256) * 0.05)
        x = torch.randn(5, 256)
        self.assertTrue(torch.equal(lin(x), fp8_block_linear_torch(x, lin.weight_fp8, lin.scale)))
        self.assertIn("gemm=deepgemm", lin.extra_repr())

    @unittest.skipUnless(CUDA, "needs a CUDA tensor")
    def test_cuda_call_where_deepgemm_cannot_run_names_the_reason(self):
        lin = Fp8BlockLinear(256, 256, gemm="deepgemm").cuda()
        lin.load_dense(torch.randn(256, 256, device="cuda"))
        with unittest.mock.patch.object(dgo, "unavailable_reason", return_value="the reason"):
            with self.assertRaisesRegex(RuntimeError, "gemm=deepgemm: the reason"):
                lin(torch.randn(2, 256, device="cuda").to(torch.bfloat16))

    @unittest.skipUnless(CUDA, "needs a CUDA tensor")
    def test_module_scales_are_built_once_and_rebuilt_on_new_weights(self):
        fake = _FakeDeepGemm()
        with unittest.mock.patch.object(dgo, "_module", return_value=(fake, None)), \
                unittest.mock.patch.object(dgo, "unavailable_reason", return_value=""):
            lin = Fp8BlockLinear(256, 256, gemm="deepgemm").cuda()
            lin.load_dense(torch.randn(256, 256, device="cuda") * 0.05)
            x = torch.randn(3, 256, device="cuda").to(torch.bfloat16)
            lin(x); lin(x)
            self.assertEqual(1, sum(c[0] == "transform" for c in fake.calls))
            lin.load_dense(torch.randn(256, 256, device="cuda") * 0.05)
            lin(x)
            self.assertEqual(2, sum(c[0] == "transform" for c in fake.calls))

    def test_joint_layer_keeps_the_backend(self):
        from tnd.kernels.v4_decode_fused import concat_fp8_linears
        from tnd.models.deepseek_v4_attention import _JOINT_FP8_GEMMS
        self.assertIn("deepgemm", _JOINT_FP8_GEMMS)
        a, b = Fp8BlockLinear(256, 256, gemm="deepgemm"), Fp8BlockLinear(256, 128, gemm="deepgemm")
        joint = concat_fp8_linears([a, b])
        self.assertEqual(("deepgemm", 384), (joint.gemm, joint.out_features))


if __name__ == "__main__":
    unittest.main()
