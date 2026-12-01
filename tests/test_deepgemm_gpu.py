"""DeepGEMM's dense FP8 x FP8 and FP8 x FP4 GEMMs on an sm_90 / sm_100-family GPU.

Part of the DeepGEMM integration. Every case skips
with `deepgemm_ops.unavailable_reason()` -- no CUDA, no `deep_gemm`, a GPU
outside sm_90 / arch major 10, or a failed probe -- so a skip names its cause.

1. `fp8_block_linear_dg` against `fp8_block_linear_torch` on the 7 V4-Flash dense
   shapes at M = 1, 64 and 2,048 rows (the bounds `test_v4_fp8_linear_gpu.py`
   holds the MX route to).
2. Leading dims, zero rows, and `Fp8BlockLinear(gemm="deepgemm")` agreeing with
   the Triton and (on sm_100) MX routes.
3. The split joint projection under ``TND_V4_FP8_GEMM=deepgemm`` equals the
   separate modules.
4. A captured CUDA graph of the DeepGEMM linear replays to the eager result, bit
   for bit, once the eager call has compiled the shape.
5. sm_100 family only: `fp8_fp4_linear_dg` on MXFP4 weights against
   `fp8_fp4_linear_torch`.

    python3 -m pytest tests/test_deepgemm_gpu.py -v
"""
from __future__ import annotations

import os
import sys
import unittest
import unittest.mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

from tnd.kernels import deepgemm_ops as dgo  # noqa: E402
from tnd.kernels.v4_fp8_linear import fp8_block_linear_torch, quantise_fp8_block  # noqa: E402
from tnd.models.deepseek_v4_fp8_linear import Fp8BlockLinear  # noqa: E402
from test_deepgemm_ops import random_mxfp4  # noqa: E402
from test_v4_fp8_linear import _env, blocky  # noqa: E402
from test_v4_fp8_linear_gpu import MX, ROWS, SHAPES, _capture, rel  # noqa: E402

REASON = dgo.unavailable_reason() if torch.cuda.is_available() else "no CUDA device"
DG = REASON == ""
SM100 = DG and torch.cuda.get_device_capability(0)[0] == 10


@unittest.skipUnless(DG, f"DeepGEMM unavailable: {REASON}")
class Fp8LinearTest(unittest.TestCase):

    def test_the_seven_shapes(self):
        g = torch.Generator(device="cuda").manual_seed(1)
        for name, (N, K) in SHAPES.items():
            # every 128x128 weight block and every (row, 128) activation block on
            # its own power of two, so a misplaced scale shows in the product
            w = blocky(N, K, g, device="cuda") * 0.05
            wq, ws = quantise_fp8_block(w, 128)
            sw = dgo.fp8_weight_scales(ws, N, K)
            for M in ROWS:
                x = blocky(M, K, g, device="cuda", rows=1).to(torch.bfloat16)
                got = dgo.fp8_block_linear_dg(x, wq, sw)
                self.assertEqual((torch.bfloat16, (M, N)), (got.dtype, tuple(got.shape)))
                want = fp8_block_linear_torch(x, wq, ws, 128, out_dtype=torch.float32)
                self.assertLess(rel(got, want.to(torch.bfloat16)), 1e-3, f"{name} M={M}")
                self.assertLess(rel(got, want), 5e-3, f"{name} M={M}")
            del w, wq, ws, sw
            torch.cuda.empty_cache()

    def test_leading_dims_and_empty_rows(self):
        wq, ws = quantise_fp8_block(torch.randn(1536, 4096, device="cuda") * 0.05, 128)
        sw = dgo.fp8_weight_scales(ws, 1536, 4096)
        x = torch.randn(2, 3, 4096, device="cuda").to(torch.bfloat16)
        y = dgo.fp8_block_linear_dg(x, wq, sw)
        self.assertEqual((2, 3, 1536), tuple(y.shape))
        self.assertTrue(torch.equal(y.reshape(6, -1), dgo.fp8_block_linear_dg(x.reshape(6, -1), wq, sw)))
        self.assertEqual((0, 1536), tuple(dgo.fp8_block_linear_dg(x[0, :0], wq, sw).shape))

    def test_the_module_agrees_with_the_other_routes(self):
        torch.manual_seed(2)
        w = torch.randn(4096, 8192, device="cuda") * 0.05
        dg = Fp8BlockLinear(8192, 4096, gemm="deepgemm").cuda()
        tr = Fp8BlockLinear(8192, 4096, gemm="triton").cuda()
        dg.load_dense(w); tr.load_dense(w)
        x = torch.randn(64, 8192, device="cuda").to(torch.bfloat16)
        got = dg(x)
        self.assertTrue(torch.equal(got, dgo.fp8_block_linear_dg(x, dg.weight_fp8, dg.dg_scale())))
        self.assertLess(rel(got, tr(x)), 5e-3)
        if MX:
            mx = Fp8BlockLinear(8192, 4096, gemm="mx").cuda()
            mx.load_dense(w)
            self.assertLess(rel(got, mx(x)), 5e-3)


def _attn_cuda_dg():
    """`test_v4_fp8_linear_gpu._attn_cuda` under the DeepGEMM route."""
    from tnd.models.deepseek_v4_attention import V4Attention
    with _env(TND_V4_FP8_GEMM="deepgemm"):
        torch.manual_seed(3)
        a = V4Attention(layer_id=0, dim=4096, n_heads=2, head_dim=512, rope_head_dim=64,
                        q_lora_rank=1024, o_lora_rank=1024, o_groups=2, window_size=128,
                        compress_ratio=4, max_seq_len=4096, index_n_heads=2, index_head_dim=128,
                        index_topk=8, dtype=torch.bfloat16).cuda()
    g = torch.Generator(device="cuda").manual_seed(4)
    for m in a.modules():
        if isinstance(m, Fp8BlockLinear):
            m.load_dense(blocky(m.out_features, m.in_features, g, device="cuda") * 0.02)
        elif isinstance(m, torch.nn.Linear):
            with torch.no_grad():
                m.weight.copy_(torch.randn(m.weight.shape, device="cuda", generator=g) * 0.02)
    return a


@unittest.skipUnless(DG, f"DeepGEMM unavailable: {REASON}")
class SplitJointGemmTest(unittest.TestCase):

    def test_split_joint_equals_the_separate_modules(self):
        a = _attn_cuda_dg()
        self.assertEqual("deepgemm", a.wq_a.gemm)
        ic = a.indexer.compressor
        mods = {"wq_a": a.wq_a, "wkv": a.wkv, "c_wkv": a.compressor.wkv,
                "c_wgate": a.compressor.wgate, "i_wkv": ic.wkv, "i_wgate": ic.wgate}
        g = torch.Generator(device="cuda").manual_seed(5)
        xs = [torch.randn(M, 4096, device="cuda", generator=g).to(torch.bfloat16) for M in ROWS]
        with torch.no_grad():
            refs = [{n: m(x) for n, m in mods.items()} for x in xs]
            fp8, _tail = a._in_proj()
            self.assertEqual(("deepgemm", 1536), (fp8.gemm, fp8.out_features))
            for x, ref in zip(xs, refs):
                proj = a._in_proj_mm(x)
                for n, want in ref.items():
                    lo, hi = a._in_proj_cols[n]
                    self.assertLess(rel(proj[:, lo:hi], want), 1e-2, f"{n} M={x.shape[0]}")


@unittest.skipUnless(DG, f"DeepGEMM unavailable: {REASON}")
class CaptureTest(unittest.TestCase):

    def test_linear_replays_to_the_eager_result(self):
        lin = Fp8BlockLinear(4096, 1536, gemm="deepgemm").cuda()
        lin.load_dense(torch.randn(1536, 4096, device="cuda") * 0.05)
        g = torch.Generator(device="cuda").manual_seed(6)
        for M in ROWS:
            x_static = torch.randn(M, 4096, device="cuda", generator=g).to(torch.bfloat16)
            graph, out = _capture(lin, x_static)
            x_new = torch.randn(M, 4096, device="cuda", generator=g).to(torch.bfloat16)
            x_static.copy_(x_new)
            graph.replay()
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(out, lin(x_new)), f"M={M}")

    def test_scales_refuse_to_build_inside_a_capture(self):
        lin = Fp8BlockLinear(4096, 1536, gemm="deepgemm").cuda()
        lin.load_dense(torch.randn(1536, 4096, device="cuda") * 0.05)
        x = torch.randn(8, 4096, device="cuda").to(torch.bfloat16)
        graph = torch.cuda.CUDAGraph()
        with self.assertRaises(RuntimeError):
            with torch.cuda.graph(graph):
                lin(x)


FUSED = (torch.cuda.is_available() and dgo.HAVE_TRITON
         and torch.cuda.get_device_capability(0)[0] >= 9)


@unittest.skipUnless(FUSED, "needs CUDA, Triton and an sm_90+ GPU (e4m3 stores)")
class FusedQuantKernelTest(unittest.TestCase):
    """`act_quant_fp8_dg`'s Triton kernel writes its twin's bytes: the same e4m3
    values, and the same int32 words at the same strides, pad rows included.
    Needs no DeepGEMM."""

    def test_kernel_equals_the_twin(self):
        g = torch.Generator(device="cuda").manual_seed(9)
        for M in (1, 3, 4, 5, 31, 32, 33, 130, 2048):
            for K in (128, 512, 640, 1024, 4096, 8192):
                x = blocky(M, K, g, device="cuda", rows=1).to(torch.bfloat16)
                q, packed = dgo.act_quant_fp8_dg(x)
                q_ref, packed_ref = dgo.act_quant_fp8_dg_torch(x)
                self.assertTrue(torch.equal(q.view(torch.uint8), q_ref.view(torch.uint8)), (M, K))
                self.assertEqual(packed_ref.stride(), packed.stride(), (M, K))
                self.assertTrue(torch.equal(packed, packed_ref), (M, K))
                a_m = -(-M // 4) * 4
                cols = packed.shape[1]
                full = torch.as_strided(packed, (cols, a_m), (a_m, 1))
                full_ref = torch.as_strided(packed_ref, (cols, a_m), (a_m, 1))
                self.assertTrue(torch.equal(full, full_ref), f"pad rows differ, M={M} K={K}")

    def test_empty_rows(self):
        q, packed = dgo.act_quant_fp8_dg(torch.empty(0, 512, device="cuda", dtype=torch.bfloat16))
        self.assertEqual(((0, 512), (0, 1)), (tuple(q.shape), tuple(packed.shape)))


def _rope_table(P: int, rd: int, device="cuda") -> torch.Tensor:
    """A complex64 ``[P, rd/2]`` rotary table, as V4's `precompute_freqs_cis` lays it out."""
    inv = 1.0 / (10000.0 ** (torch.arange(0, rd, 2, device=device).float() / rd))
    ang = torch.outer(torch.arange(P, device=device).float(), inv)
    return torch.polar(torch.ones_like(ang), ang).contiguous()


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA (Triton)")
class FusedRopeQuantTest(unittest.TestCase):
    """`heads_rope_fp8_dg` writes the bytes of `heads_rope` followed by
    `act_quant_fp8_dg`: the same e4m3 values and the same packed words, pad rows
    included (plan P2, `wo_a`'s input). Needs no DeepGEMM."""

    def test_equals_the_two_kernels(self):
        from tnd.kernels.v4_decode_fused import heads_rope, heads_rope_fp8_dg
        g = torch.Generator(device="cuda").manual_seed(21)
        freqs = _rope_table(4096, 64)
        for B in (1, 3, 4, 5, 33, 130, 1024):
            for H, HD, rd in ((64, 512, 64), (8, 512, 64), (4, 128, 64)):
                x = (torch.randn(B, H, HD, device="cuda", generator=g) * 3).to(torch.bfloat16)
                pos = torch.randint(0, 4096, (B,), device="cuda", generator=g)
                o = heads_rope(x, freqs, pos, rd, inverse=True).reshape(B, H * HD)
                q_ref, s_ref = dgo.act_quant_fp8_dg(o)
                for tiled, hpp in ((False, 8), (True, 4), (True, 8), (True, 16)):
                    if tiled and H % hpp:
                        continue
                    q, s = heads_rope_fp8_dg(x, freqs, pos, rd, inverse=True, tiled=tiled, tile_heads=hpp)
                    key = (B, H, HD, tiled, hpp)
                    self.assertTrue(torch.equal(q.view(torch.uint8), q_ref.view(torch.uint8)), key)
                    self.assertEqual(s_ref.stride(), s.stride(), key)
                    a_m, cols = -(-B // 4) * 4, s.shape[1]
                    full = torch.as_strided(s, (cols, a_m), (a_m, 1))
                    full_ref = torch.as_strided(s_ref, (cols, a_m), (a_m, 1))
                    self.assertTrue(torch.equal(full, full_ref), f"scale words (pad rows included) differ, {key}")

    def test_rejects_shapes_it_cannot_pack(self):
        from tnd.kernels.v4_decode_fused import heads_rope_fp8_dg
        freqs = _rope_table(16, 64)
        pos = torch.zeros(2, dtype=torch.long, device="cuda")
        with self.assertRaises(ValueError):
            heads_rope_fp8_dg(torch.zeros(2, 3, 128, device="cuda", dtype=torch.bfloat16), freqs, pos, 64)


@unittest.skipUnless(SM100, f"needs DeepGEMM on the sm_100 family ({REASON or 'not sm_100'})")
class WoAEinsumTest(unittest.TestCase):
    """`wo_a` as DeepGEMM's ``fp8_einsum("bhr,hdr->bhd")`` (plan P2): the fused
    rope+quantiser input gives the unfused path's output bit for bit, and the
    weight scales built once (``recipe=(1, 1, 128)``) give the fp32-block-scale
    call's output bit for bit."""

    def test_fused_input_and_prebuilt_weight_scales(self):
        from tnd.kernels.v4_decode_fused import heads_rope, heads_rope_fp8_dg
        dg = dgo._module()[0]
        G, R, D = 8, 4096, 1024
        g = torch.Generator(device="cuda").manual_seed(22)
        w = torch.randn(G, D, R, device="cuda", generator=g) * 0.02
        blk = w.view(G, D // 128, 128, R // 128, 128)
        sf = torch.exp2(torch.ceil(torch.log2(blk.abs().amax(dim=(2, 4), keepdim=True).clamp_min(1e-12) / 448)))
        w8 = (blk / sf).to(torch.float8_e4m3fn).view(G, D, R)
        sf = sf.view(G, D // 128, R // 128).contiguous()
        sw = dg.transform_sf_into_required_layout(sf, D, R, (1, 128, 128), G, is_sfa=False)
        freqs = _rope_table(4096, 64)
        for B in (1, 7, 64, 1024):
            x = torch.randn(B, 64, 512, device="cuda", generator=g).to(torch.bfloat16)
            pos = torch.randint(0, 4096, (B,), device="cuda", generator=g)

            def per_group(q, s):
                ld = s.stride(1)
                return q.view(B, G, R), s.as_strided((B, G, R // 512), (1, (R // 512) * ld, ld))
            fused = per_group(*heads_rope_fp8_dg(x, freqs, pos, 64))
            two = per_group(*dgo.act_quant_fp8_dg(heads_rope(x, freqs, pos, 64, inverse=True).reshape(B, -1)))
            z_fused = torch.empty(B, G, D, device="cuda", dtype=torch.bfloat16)
            z_two, z_fp32 = torch.empty_like(z_fused), torch.empty_like(z_fused)
            dg.fp8_einsum("bhr,hdr->bhd", fused, (w8, sw), z_fused, recipe=(1, 1, 128))
            dg.fp8_einsum("bhr,hdr->bhd", two, (w8, sw), z_two, recipe=(1, 1, 128))
            dg.fp8_einsum("bhr,hdr->bhd", two, (w8, sf), z_fp32)
            self.assertTrue(torch.equal(z_fused, z_two), B)
            self.assertTrue(torch.equal(z_two, z_fp32), B)
            ref = torch.einsum("bhr,hdr->bhd",
                               heads_rope(x, freqs, pos, 64, inverse=True).reshape(B, G, R).float(),
                               w8.float() * sf.repeat_interleave(128, 1).repeat_interleave(128, 2))
            self.assertLess(rel(z_fused.float(), ref), 5e-2, B)


@unittest.skipUnless(SM100, f"needs DeepGEMM on the sm_100 family ({REASON or 'not sm_100'})")
class WoAAttentionTest(unittest.TestCase):
    """`V4Attention` under ``TND_V4_WO_A=deepgemm``: `_o_proj_fp8` equals the
    de-rotation + the dequantised einsum within the FP8 rounding, captures into a
    CUDA graph that replays to the eager result bit for bit, and the prefill
    `_o_path` takes it."""

    def _attn(self):
        from tnd.models.deepseek_v4_attention import V4Attention
        with _env(TND_V4_WO_A="deepgemm", TND_V4_FP8_GEMM="0"):
            torch.manual_seed(31)
            a = V4Attention(layer_id=0, dim=256, n_heads=8, head_dim=512, rope_head_dim=64,
                            q_lora_rank=256, o_lora_rank=128, o_groups=2, window_size=8,
                            compress_ratio=0, max_seq_len=64, dtype=torch.bfloat16)
        g = torch.Generator().manual_seed(32)
        a.wo_a.load_dense(blocky(a.wo_a.out_features, a.wo_a.in_features, g) * 0.02)
        return a.cuda()

    def test_o_proj_fp8(self):
        from tnd.kernels.v4_decode_fused import heads_rope
        a = self._attn()
        self.assertTrue(a.wo_a_fp8)
        freqs = _rope_table(4096, 64)
        g = torch.Generator(device="cuda").manual_seed(33)
        for N in (1, 5, 64, 777):
            o = torch.randn(N, 8, 512, device="cuda", generator=g).to(torch.bfloat16)
            pos = torch.randint(0, 4096, (N,), device="cuda", generator=g)
            y = a._o_proj_fp8(o, freqs, pos)
            self.assertEqual((N, 256), tuple(y.shape))
            r = heads_rope(o, freqs, pos, 64, inverse=True).view(N, 2, -1).float()
            ref = torch.einsum("bgd,grd->bgr", r, a._wo_a_grouped(torch.float32)).reshape(N, -1)
            self.assertLess(rel(y.float(), ref), 5e-2, N)

    def test_captures_and_replays(self):
        a = self._attn()
        freqs = _rope_table(4096, 64)
        o = torch.randn(16, 8, 512, device="cuda").to(torch.bfloat16)
        pos = torch.arange(16, device="cuda")
        eager = a._o_proj_fp8(o, freqs, pos).clone()            # builds the scales, compiles
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = a._o_proj_fp8(o, freqs, pos)
        g.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(eager, out))

    def test_prefill_o_path_takes_it(self):
        a = self._attn()
        freqs = _rope_table(4096, 64)
        o = torch.randn(1, 12, 8, 512, device="cuda").to(torch.bfloat16)
        pos = torch.arange(12, device="cuda")
        with unittest.mock.patch.object(a, "_o_proj_fp8", wraps=a._o_proj_fp8) as spy:
            y = a._o_path(o, 1, 12, True, freqs, pos, None, torch.bfloat16)
        spy.assert_called_once()
        self.assertEqual((1, 12, 256), tuple(y.shape))


@unittest.skipUnless(SM100, f"needs DeepGEMM on the sm_100 family ({REASON or 'not sm_100'})")
class FusedQuantDeepGemmTest(unittest.TestCase):
    """DeepGEMM takes the fused scales as they are: the product equals the
    unfused path's (same bytes, so bit-identical) and the reference."""

    def test_fused_equals_unfused_and_the_reference(self):
        dg = dgo._module()[0]
        g = torch.Generator(device="cuda").manual_seed(10)
        for N, K in ((1536, 4096), (4096, 2048), (256, 640)):
            wq, ws = quantise_fp8_block(blocky(N, K, g, device="cuda") * 0.05, 128)
            sw = dgo.fp8_weight_scales(ws, N, K)
            for M in (1, 3, 64, 2048):
                x = blocky(M, K, g, device="cuda", rows=1).to(torch.bfloat16)
                fused = dgo.fp8_block_linear_dg(x, wq, sw)
                q, s = dgo.act_quant_fp8(x, 128)
                unfused = torch.empty(M, N, dtype=torch.bfloat16, device="cuda")
                dg.fp8_fp4_gemm_nt((q, dgo.e8m0_to_fp32(s)), (wq, sw), unfused)
                self.assertTrue(torch.equal(fused, unfused), f"[{N}, {K}] M={M}")
                want = fp8_block_linear_torch(x, wq, ws, 128, out_dtype=torch.float32)
                self.assertLess(rel(fused, want), 5e-3, f"[{N}, {K}] M={M}")


@unittest.skipUnless(SM100 and MX, f"needs DeepGEMM and MXFP8 on the sm_100 family ({REASON or 'not sm_100'})")
class AutoRouteTest(unittest.TestCase):
    """``TND_V4_FP8_GEMM=auto`` on a real GPU: the calibration measures both routes at
    every size, an ``auto`` layer runs the route its table names (bit-identical to
    calling that route), and a captured graph at a bucket replays to the eager result."""

    def test_calibration_and_routing(self):
        from tnd.kernels import v4_dense_select as sel
        from tnd.kernels.v4_fp8_linear import mxfp8_block_linear
        N, K = 1536, 4096
        sel._TABLE.pop((N, K), None)
        t = sel.calibrate_shape(N, K, torch.device("cuda"))
        self.assertEqual(set(sel.CALIBRATE_ROWS), set(t))
        self.assertTrue(set(t.values()) <= {"mx", "deepgemm"}, t)
        self.assertEqual(set(sel._TIMES[(N, K)][1]), {"mx", "deepgemm"})
        lin = Fp8BlockLinear(K, N, gemm="auto").cuda()
        lin.load_dense(torch.randn(N, K, device="cuda") * 0.05)
        g = torch.Generator(device="cuda").manual_seed(11)
        for M in (1, 8, 64, 512, 2048):
            x = torch.randn(M, K, device="cuda", generator=g).to(torch.bfloat16)
            got = lin(x)
            route = sel.choose(N, K, M)
            want = (mxfp8_block_linear(x, lin.weight_fp8, lin.mx_scale()) if route == "mx"
                    else dgo.fp8_block_linear_dg(x, lin.weight_fp8, lin.dg_scale()))
            self.assertTrue(torch.equal(got, want), f"M={M} route={route}")
            ref = fp8_block_linear_torch(x, lin.weight_fp8, lin.scale, 128, out_dtype=torch.float32)
            self.assertLess(rel(got, ref), 5e-3, f"M={M}")

    def test_capture_at_buckets_replays_the_eager_result(self):
        lin = Fp8BlockLinear(4096, 1536, gemm="auto").cuda()
        lin.load_dense(torch.randn(1536, 4096, device="cuda") * 0.05)
        g = torch.Generator(device="cuda").manual_seed(12)
        lin(torch.randn(2, 4096, device="cuda").to(torch.bfloat16))      # eager: calibrate + layouts
        for M in (1, 8, 128, 1024):
            x_static = torch.randn(M, 4096, device="cuda", generator=g).to(torch.bfloat16)
            graph, out = _capture(lin, x_static)
            x_new = torch.randn(M, 4096, device="cuda", generator=g).to(torch.bfloat16)
            x_static.copy_(x_new)
            graph.replay()
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(out, lin(x_new)), f"M={M}")


@unittest.skipUnless(SM100, f"needs DeepGEMM on the sm_100 family ({REASON or 'not sm_100'})")
class Fp4LinearTest(unittest.TestCase):

    def test_mxfp4_weights(self):
        g = torch.Generator().manual_seed(7)
        for N, K in ((2048, 4096), (4096, 2048), (7168, 2048)):
            packed, scale = random_mxfp4(N, K, g)
            packed_c, scale_c = packed.cuda(), scale.cuda()
            sw = dgo.fp4_weight_scales(scale_c, N, K)
            for M in ROWS:
                x = torch.randn(M, K, device="cuda").to(torch.bfloat16)
                got = dgo.fp8_fp4_linear_dg(x, packed_c, sw)
                want = dgo.fp8_fp4_linear_torch(x, packed_c, scale_c, out_dtype=torch.float32)
                self.assertLess(rel(got, want), 5e-3, f"[{N}, {K}] M={M}")


if __name__ == "__main__":
    unittest.main()
