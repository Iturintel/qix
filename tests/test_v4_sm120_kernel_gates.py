"""DeepSeek-V4's kernel gates follow the GPU family, not "capability major >= 10".

sm_120 (RTX 50-series, RTX PRO 6000) has a larger major than B200 but no tcgen05,
so the three gates below sent it into B200-only kernels and the engine did not
start without three hand-set switches (2026-11-23). Each test runs the real
gate with the CUDA capability patched, on a CPU-only host.
"""
from __future__ import annotations

import os
import sys
import types
import unittest
import unittest.mock as mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

from tnd.kernels import v4_index_score_tc as tc  # noqa: E402
from tnd.kernels import v4_moe_mx4  # noqa: E402
from tnd.kernels.v4_grouped_moe_tiled import grouped_mxfp4_gemm_tiled  # noqa: E402
from tnd.models import deepseek_v4_stacked_experts as se  # noqa: E402

# (major, minor) -> what each gate must answer
GPUS = {
    "sm_120 (RTX PRO 6000)": (12, 0),
    "sm_100 (B200)": (10, 0),
    "sm_103 (B300)": (10, 3),
    "sm_90 (H100/H200)": (9, 0),
    "sm_89 (L4)": (8, 9),
}
SM100 = {(10, 0), (10, 3)}


def _on_gpu(cap):
    """Patch torch so this CPU host reports one CUDA device of capability ``cap``."""
    return mock.patch.multiple(torch.cuda, is_available=mock.Mock(return_value=True),
                               get_device_capability=mock.Mock(return_value=cap),
                               is_current_stream_capturing=mock.Mock(return_value=False))


def _fake_flashinfer(sm12x: bool = False):
    """Stand-in modules for every FlashInfer symbol the MoE gates import, so the
    capability test, not the import, decides. ``sm12x``: FlashInfer 0.7.6's
    ``cute_dsl_sm12x_moe_gemm_mxfp8_mxfp4`` is there too (0.6.18 has none)."""
    fi = types.ModuleType("flashinfer")
    fi.__version__ = "0.7.6.post1" if sm12x else "0.6.18"
    fi.mxfp8_quantize = object()
    moe = types.ModuleType("flashinfer.fused_moe")
    moe.cute_dsl_fused_moe_mxfp8_mxfp4 = object()
    moe.trtllm_fp4_block_scale_routed_moe = object()
    if sm12x:
        moe.cute_dsl_sm12x_moe_gemm_mxfp8_mxfp4 = object()
    cute = types.ModuleType("flashinfer.cute_dsl")
    utils = types.ModuleType("flashinfer.cute_dsl.utils")
    utils.convert_sf_to_mma_layout = object()
    fi.fused_moe, fi.cute_dsl, cute.utils = moe, cute, utils
    return mock.patch.dict(sys.modules, {"flashinfer": fi, "flashinfer.fused_moe": moe,
                                         "flashinfer.cute_dsl": cute,
                                         "flashinfer.cute_dsl.utils": utils})


class _Fresh(unittest.TestCase):
    """Every gate decides once per process; clear those caches around each test."""

    def setUp(self):
        self._clear()
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        for k in ("TND_V4_MOE_KERNEL", "TND_V4_W13_LAYOUT"):
            os.environ.pop(k, None)
        # The FlashInfer image check and the mxfp8_quantize launch
        # (tnd.flashinfer_toolchain) pass here, so the capability alone decides;
        # tests/test_v4_moe_trtllm.py covers a GPU they refuse.
        from tnd import flashinfer_toolchain as ft
        for name, ret in (("module_has_image", (True, "stub: image present")),
                          ("mxfp8_quantize_usable", (True, "stub: one launch ran"))):
            p = mock.patch.object(ft, name, return_value=ret)
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(self._clear)

    @staticmethod
    def _clear():
        tc.tc_supported.cache_clear()
        se._FI_AVAILABLE = None
        se._NO_FI_KERNEL = None
        se._TRTLLM_PROBE = None
        se._MX4_OP_WARNED = False
        se._FI_SM12X = None
        se._SM120_GPU = None
        se._FI_SM12X_OPTIN_LOGGED = False


class IndexScoreGateTest(_Fresh):
    """`tc_supported` picks the Gluon tcgen05 index score. Replaces TND_V4_INDEX_KERNEL=0
    and TND_V4_FUSED_PREFILL_INDEX=0, which avoided it on sm_120 by turning off the
    fused routes that reach it (LLVM: Cannot select tcgen05.wait.ld / .st)."""

    def test_tcgen05_score_only_on_the_sm100_family(self):
        for name, cap in GPUS.items():
            with self.subTest(name), _on_gpu(cap), mock.patch.object(tc, "_HAS_GLUON", True):
                tc.tc_supported.cache_clear()
                self.assertEqual(cap in SM100, tc.tc_supported(0))


class ExpertRouteGateTest(_Fresh):
    """The expert route with no TND_V4_MOE_KERNEL set. Replaces TND_V4_MOE_KERNEL=tiled
    on sm_120: there FlashInfer's CuTe DSL MoE has no cubins ("No supported CUDA
    architectures found for major versions [10]") and torch's scaled_grouped_mm
    refuses the card ("compute capability = [9.0, 10.0]")."""

    def test_fused_moe_only_on_the_sm100_family(self):
        for name, cap in GPUS.items():
            with self.subTest(name), _on_gpu(cap), _fake_flashinfer():
                self._clear()
                self.assertEqual(cap in SM100, se._fi_available())

    def test_mx4_op_only_where_torch_runs_it(self):
        for name, cap in GPUS.items():
            with self.subTest(name), _on_gpu(cap), \
                    mock.patch.object(v4_moe_mx4, "HAVE_SCALED_GROUPED_MM", True):
                self._clear()
                self.assertEqual(cap[0] in (9, 10), se._mx4_op_available())

    def test_default_route_per_gpu(self):
        # the tile where torch's grouped FP4 matmul refuses the GPU: under the name
        # "mx4" the first forward also builds the blocked scales only mx4 and fi
        # read, and on sm_120 that ran the LLM flow out of memory (2026-11-23)
        want = {(12, 0): "tiled", (10, 0): "trtllm", (10, 3): "trtllm", (9, 0): "mx4",
                (8, 9): "tiled"}
        for name, cap in GPUS.items():
            with self.subTest(name), _on_gpu(cap), _fake_flashinfer(), \
                    mock.patch.object(v4_moe_mx4, "HAVE_SCALED_GROUPED_MM", True):
                self._clear()
                self.assertEqual(want[cap], se.moe_kernel_name())

    def test_sm100_without_trtllm_takes_fi(self):
        for cap in SM100:
            with self.subTest(cap), _on_gpu(cap), _fake_flashinfer():
                self._clear()
                os.environ["TND_V4_W13_LAYOUT"] = "interleave64"   # trtllm is not the default
                self.assertEqual("fi", se.moe_kernel_name())

    def test_sm120_serves_the_tile(self):
        """With no switch and a FlashInfer without the sm_120 kernel, sm_120 serves the
        experts on the tile, as TND_V4_MOE_KERNEL=tiled did: a captured-width call, a
        prefill-width call, and batch 1 too (the sm_120 switch-over is 0 pairs,
        SM120_TILED_MIN_PAIRS_RUN). Hopper keeps mx4, and the pair-GEMV at batch 1."""
        from tnd.kernels.v4_grouped_moe import grouped_mxfp4_gemm
        with mock.patch.object(v4_moe_mx4, "HAVE_SCALED_GROUPED_MM", True), _fake_flashinfer():
            with _on_gpu((12, 0)):
                for pairs in (192, 4096):
                    self.assertIs(grouped_mxfp4_gemm_tiled, se._moe_gemm(pairs, cuda=True))
                    with se.captured_route():
                        self.assertIs(grouped_mxfp4_gemm_tiled, se._moe_gemm(pairs, cuda=True))
                self.assertIs(grouped_mxfp4_gemm_tiled, se._moe_gemm(6, cuda=True))
                os.environ["TND_V4_MOE_KERNEL"] = "tiled"
                self.assertIs(grouped_mxfp4_gemm_tiled, se._moe_gemm(4096, cuda=True))
            os.environ.pop("TND_V4_MOE_KERNEL")
            self._clear()
            with _on_gpu((9, 0)):
                self.assertEqual("mx4", se._moe_gemm(4096, cuda=True))
                self.assertIs(grouped_mxfp4_gemm, se._moe_gemm(6, cuda=True))

    def test_the_switch_still_overrides(self):
        with _on_gpu((12, 0)), _fake_flashinfer():
            for name in ("gemv", "tiled", "mx4", "fi"):
                os.environ["TND_V4_MOE_KERNEL"] = name
                self.assertEqual(name, se.moe_kernel_name())


def _sm12x_launch(result: str = "exact"):
    """The one probe launch of `v4_moe_fi_sm12x.unavailable_reason`, stubbed for a CPU host:
    it returns `_probe_case`'s exact products (``exact``), products that are too large or too
    small, or raises as a kernel without an image would (``raise``)."""
    from tnd.kernels import v4_moe_fi_sm12x as k
    from tnd import flashinfer_toolchain as ft
    want = k._probe_case(torch.device("cpu"))[-1]
    got = {"exact": want, "large": want * 2, "small": want * 0.5}.get(result)
    probe = (mock.Mock(side_effect=RuntimeError("cudaErrorNoKernelImageForDevice"))
             if result == "raise" else mock.Mock(return_value=(got, want)))
    stack = [mock.patch.object(k, "_probe_launch", probe),
             mock.patch.object(torch.cuda, "device", mock.MagicMock()),
             mock.patch.object(torch.cuda, "current_device", mock.Mock(return_value=0)),
             mock.patch.object(torch.cuda, "synchronize", mock.Mock()),
             mock.patch.object(ft, "_cuda_last_error", mock.Mock(return_value=0))]
    return stack, probe


def _stack(**kw):
    """A small stacked-expert layer on the CPU (construction runs the route checks)."""
    from tnd.models.deepseek_v4_stacked_experts import V4StackedExperts
    return V4StackedExperts(2, 512, 256, swiglu_limit=10.0, layout="halves", **kw)


class FlashInferSm12xRouteTest(_Fresh):
    """FlashInfer's sm_120 expert GEMM (`fi-sm12x`): opt-in only (`TND_V4_MOE_KERNEL=fi-sm12x`),
    refused at construction where it cannot serve; the sm_120 default is the tile at every
    pair count; never asked on any other GPU."""

    def _with(self, cap, sm12x=True, launch="exact"):
        stack, probe = _sm12x_launch(launch)
        for p in [_on_gpu(cap), _fake_flashinfer(sm12x=sm12x),
                  mock.patch.object(v4_moe_mx4, "HAVE_SCALED_GROUPED_MM", True)] + stack:
            p.start()
            self.addCleanup(p.stop)
        self._clear()
        return probe

    def test_sm120_default_is_the_tile_even_with_the_kernel(self):
        from tnd.kernels.v4_grouped_moe import grouped_mxfp4_gemm
        probe = self._with((12, 0))
        self.assertFalse(se.FI_SM12X_DEFAULT)
        self.assertIn("UNMEASURED: served correctness on the real model", se.FI_SM12X_DEFAULT_REASON)
        self.assertIn("results/R1, 2026-12-04", se.FI_SM12X_DEFAULT_REASON)
        with self.assertLogs(se.__name__, "INFO") as logs:
            self.assertEqual("tiled", se.moe_kernel_name())
        text = "\n".join(logs.output)
        self.assertIn("[TND-V4-MOE] sm_120: DeepSeek-V4's experts take the tiled route", text)
        self.assertIn("Opt in with TND_V4_MOE_KERNEL=fi-sm12x", text)
        probe.assert_not_called()
        for pairs in (1, 6, 192, 4096):
            self.assertIs(grouped_mxfp4_gemm_tiled, se._moe_gemm(pairs, cuda=True))
        self.assertIsNot(grouped_mxfp4_gemm, se._moe_gemm(1, cuda=True), "the pair-GEMV never on sm_120")

    def test_opt_in_takes_fi_sm12x_at_every_size(self):
        probe = self._with((12, 0))
        os.environ["TND_V4_MOE_KERNEL"] = "fi-sm12x"
        with self.assertLogs(se.__name__, "INFO") as logs:
            _stack()
        self.assertIn("set by TND_V4_MOE_KERNEL=fi-sm12x", "\n".join(logs.output))
        self.assertEqual(1, probe.call_count, "one probe launch per process")
        for pairs in (None, 1, 5, 6, 31, 32, 192, 768, 4096, 49152, 98304):
            self.assertEqual("fi-sm12x", se._moe_gemm(pairs, cuda=True))
            with se.captured_route():
                self.assertEqual("fi-sm12x", se._moe_gemm(pairs, cuda=True))
            with se.decode_step_route():
                self.assertEqual("fi-sm12x", se._moe_gemm(pairs, cuda=True))
        self.assertIs(grouped_mxfp4_gemm_tiled, se._moe_gemm(192, cuda=False), "CPU twin: the tile")
        self.assertEqual("halves", se.w13_layout_name(4096, 2048), "the checkpoint's row order")
        _stack()
        self.assertEqual(1, probe.call_count, "decided once")

    def test_opt_in_refused_at_construction_where_it_cannot_serve(self):
        cases = {
            "sm_90": dict(cap=(9, 0)),
            "sm_100": dict(cap=(10, 0)),
            "no symbol": dict(cap=(12, 0), sm12x=False),
            "launch fails": dict(cap=(12, 0), launch="raise"),
            "product too large": dict(cap=(12, 0), launch="large"),
            "product too small": dict(cap=(12, 0), launch="small"),
        }
        want = {"sm_90": "the GPU is sm_90", "sm_100": "the GPU is sm_100",
                "no symbol": "FlashInfer 0.6.18 has no flashinfer.fused_moe.cute_dsl_sm12x",
                "launch fails": "one launch failed: cudaErrorNoKernelImageForDevice",
                "product too large": "the probe launch returned",
                "product too small": "the probe launch returned"}
        for name, kw in cases.items():
            with self.subTest(name):
                self._with(**kw)
                os.environ["TND_V4_MOE_KERNEL"] = "fi-sm12x"
                with self.assertRaises(RuntimeError) as cm:
                    _stack()
                self.assertIn("TND_V4_MOE_KERNEL=fi-sm12x cannot run on this host", str(cm.exception))
                self.assertIn(want[name], str(cm.exception))
                os.environ.pop("TND_V4_MOE_KERNEL")

    def test_the_one_line_default_switch_and_no_verdict_while_capturing(self):
        from tnd.kernels import v4_moe_fi_sm12x as k
        self._with((12, 0))
        with mock.patch.object(se, "FI_SM12X_DEFAULT", True):
            with mock.patch.object(k, "unavailable_reason",
                                   mock.Mock(return_value="a CUDA graph is capturing; not decided")):
                self.assertEqual("tiled", se._no_fi_kernel())
                self.assertIsNone(se._NO_FI_KERNEL, "nothing cached during a capture")
                self.assertIsNone(se._FI_SM12X)
            self.assertEqual("fi-sm12x", se._no_fi_kernel(), "decided outside the capture")
            self.assertEqual("fi-sm12x", se._NO_FI_KERNEL)

    def test_other_families_unchanged_and_never_probed(self):
        want = {(10, 0): "trtllm", (10, 3): "trtllm", (9, 0): "mx4", (8, 9): "tiled"}
        for cap, name in want.items():
            with self.subTest(cap):
                probe = self._with(cap)
                self.assertEqual(name, se.moe_kernel_name())
                probe.assert_not_called()
                self.assertIsNone(se._FI_SM12X, "the sm_120 gate is not asked")
                self.assertEqual(se._TILED_MIN_PAIRS, se._tiled_min_pairs())
        with mock.patch.object(torch.cuda, "is_available", mock.Mock(return_value=False)):
            self._clear()
            self.assertEqual("mx4", se.moe_kernel_name(), "no CUDA: the CPU twins' default")
            self.assertEqual(se._TILED_MIN_PAIRS, se._tiled_min_pairs())

    def test_small_batch_switch_over_per_family(self):
        self._with((12, 0), sm12x=False)
        self.assertEqual(se.SM120_TILED_MIN_PAIRS, se._tiled_min_pairs())
        self.assertNotIn("UNMEASURED", se.SM120_TILED_MIN_PAIRS_RUN, "the value names its run")
        with mock.patch.object(torch.cuda, "get_device_capability", mock.Mock(side_effect=AssertionError)):
            self.assertEqual(se.SM120_TILED_MIN_PAIRS, se._tiled_min_pairs(), "the family is read once")
        os.environ["TND_V4_MOE_TILED_MIN_PAIRS"] = "7"
        self.assertEqual(7, se._tiled_min_pairs(), "the variable's value, read where it is tested")
        from tnd.kernels.v4_grouped_moe import grouped_mxfp4_gemm
        os.environ["TND_V4_MOE_KERNEL"] = "tiled"
        self.assertIs(grouped_mxfp4_gemm, se._moe_gemm(6, cuda=True))
        self.assertIs(grouped_mxfp4_gemm_tiled, se._moe_gemm(7, cuda=True))

    def test_after_the_scale_rewrite_other_routes_and_assign_refuse(self):
        layer = _stack()                       # CPU host, no route checks
        layer._fi_sm12x_scales()
        with self.assertRaises(RuntimeError) as cm:
            layer.assign(0, "w1", torch.zeros(256, 256, dtype=torch.uint8),
                         torch.zeros(256, 16, dtype=torch.uint8))
        self.assertIn("moved to FlashInfer's sm_120 layout", str(cm.exception))
        os.environ["TND_V4_MOE_KERNEL"] = "tiled"
        with self.assertRaises(RuntimeError) as cm:
            layer(torch.zeros(1, 512, dtype=torch.bfloat16), torch.zeros(1, 2, dtype=torch.int64),
                  torch.ones(1, 2))
        self.assertIn("scales are in FlashInfer's sm_120 layout", str(cm.exception))

    def test_the_runner_warms_fi_sm12x_only_for_that_route(self):
        from tnd.models.deepseek_v4_runner import V4ForCausalLM
        for kernel in ("fi-sm12x", "tiled", "mx4", "fi", "trtllm", "gemv"):
            with self.subTest(kernel):
                runner = types.SimpleNamespace(_warm_fi_sm12x=mock.Mock())
                ran = V4ForCausalLM._warm_sm12x_if_chosen(runner, [1, 2], kernel)
                self.assertEqual(kernel == "fi-sm12x", ran)
                self.assertEqual(kernel == "fi-sm12x", runner._warm_fi_sm12x.called)


class Sm12xProbeTest(unittest.TestCase):
    """The probe's case and verdict (`v4_moe_fi_sm12x._probe_case`, `_probe_verdict`)."""

    def test_expected_products_are_the_operands_product(self):
        from tnd.kernels import v4_moe_fi_sm12x as k
        a, sa, w, sw, ids, want = k._probe_case(torch.device("cpu"))
        lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=torch.float64)
        av = a.double() * torch.pow(2.0, sa.double() - 127).repeat_interleave(128, 1)
        ref = torch.zeros(2, w.shape[1], dtype=torch.float64)
        for r in range(2):
            e = int(ids[r, 0])
            wv = torch.stack([lut[(w[e] & 0xF).long()], lut[(w[e] >> 4).long()]], -1).reshape(w.shape[1], -1)
            wv = wv * torch.pow(2.0, sw[e].double() - 127).repeat_interleave(32, 1)
            ref[r] = wv @ av[r]
        self.assertTrue(torch.equal(ref.float(), want.float()))
        self.assertTrue(torch.equal(want.to(torch.bfloat16).float(), want.float()), "exact in bf16")
        self.assertEqual(4, len(set(want.flatten().tolist())), "rows and columns differ")

    def test_verdict_refuses_too_large_and_too_small(self):
        from tnd.kernels import v4_moe_fi_sm12x as k
        want = k._probe_case(torch.device("cpu"))[-1]
        self.assertEqual("", k._probe_verdict(want.clone(), want))
        for bad in (want * 2, want * 0.5, want.flip(0)):
            self.assertIn("the probe launch returned", k._probe_verdict(bad, want))
        one = want.clone(); one[1, 5] += 1.0
        self.assertIn("1 of 256 outputs differ", k._probe_verdict(one, want))


class Sm12xOperandLayoutTest(unittest.TestCase):
    """`v4_moe_fi_sm12x`'s operand packing on the CPU, against a per-row transcription of
    FlashInfer's own test packers (`pack_mxfp8_moe_sfa` / `pack_mxfp4_moe_sfb`)."""

    def test_activation_rows_and_scales(self):
        from tnd.kernels import v4_moe_fi_sm12x as k
        g = torch.Generator().manual_seed(1)
        E, T, S, K = 5, 7, 3, 1024
        ids = torch.randint(0, E, (T, S), generator=g)
        ids[0, 0], ids[2, 1], ids[6, 2] = -1, E, E + 7               # dropped pairs
        sa = torch.randint(100, 140, (T, K // 128), generator=g, dtype=torch.int32).to(torch.uint8)
        q = torch.randn(T, K, generator=g).to(torch.float8_e4m3fn)
        p = k.plan(ids, E)
        a_q, a_scale = k.pack_act(q, sa, p.order // S, p)
        flat = ids.reshape(-1)
        live = [(int(e), i) for i, e in enumerate(flat.tolist()) if 0 <= e < E]
        rows = sorted(live, key=lambda r: (r[0], r[1]))                # stable by expert
        self.assertEqual([i for _, i in rows], p.order[: len(rows)].tolist())
        counts = [sum(1 for e, _ in rows if e == x) for x in range(E)]
        self.assertEqual([0] + list(torch.tensor(counts).cumsum(0).tolist()), p.indptr.tolist())
        self.assertFalse(bool(p.valid[[0, 7, 20]].any()))
        words = a_scale.view(torch.int32)                             # [K/512, m_pad]
        start = 0
        for e in range(E):
            col0 = (start + e * 3) // 4 * 4                            # compute_padded_offset
            for j in range(counts[e]):
                i = start + j
                t = int(p.order[i]) // S
                self.assertTrue(torch.equal(a_q[i].view(torch.uint8), q[t].view(torch.uint8)))
                self.assertTrue(torch.equal(words[:, col0 + j].contiguous().view(torch.uint8),
                                            sa[t].contiguous()), f"expert {e} row {j}")
            start += counts[e]

    def test_scale_rows_when_k_is_not_a_multiple_of_512(self):
        """K / 128 not a multiple of 4 (the 16-expert test model's narrow inter 640, and 256): the buffer has
        cdiv(K/128, 4) word rows, the padding bytes past the row are 127, and the Triton glue's
        store addresses (`_quant_block`: byte (b // 4) * 4 m_pad + col * 4 + b % 4 into
        `act_scale_buffer`) give the torch twin's bytes exactly."""
        from tnd.kernels import v4_moe_fi_sm12x as k
        g = torch.Generator().manual_seed(3)
        for K in (640, 256, 512, 4096):
            with self.subTest(K=K):
                E, T, S = 4, 3, 2
                nblk = K // 128
                rows = -(-nblk // 4)
                ids = torch.randint(0, E, (T, S), generator=g)
                ids[0, 1] = -1
                q = torch.randn(T, K, generator=g).to(torch.float8_e4m3fn)
                sa = torch.randint(100, 140, (T, nblk), generator=g, dtype=torch.int32).to(torch.uint8)
                p = k.plan(ids, E)
                _, twin = k.pack_act(q, sa, p.order // S, p)
                self.assertEqual((rows, 4 * p.m_pad), tuple(twin.shape))
                buf = k.act_scale_buffer(K, p.m_pad, torch.device("cpu"))
                self.assertEqual((rows, p.m_pad), tuple(buf.shape))
                bb = buf.view(torch.uint8).view(rows, p.m_pad, 4)
                if nblk % 4:
                    self.assertTrue(bool((bb[-1, :, nblk % 4:] == 127).all()), "padding is 2^0")
                    self.assertTrue(bool((bb[-1, :, :nblk % 4] == 0).all()))
                flat = buf.view(torch.uint8).reshape(-1)
                for i in range(T * S):                       # the Triton glue's stores, per sorted row
                    t = int(p.order[i]) // S
                    col = int(p.col[i])
                    for b in range(nblk):
                        flat[(b // 4) * (4 * p.m_pad) + col * 4 + (b % 4)] = sa[t, b]
                self.assertTrue(torch.equal(flat.view(rows, 4 * p.m_pad), twin))

    def test_weight_scales(self):
        from tnd.kernels import v4_moe_fi_sm12x as k
        g = torch.Generator().manual_seed(2)
        E, N, K = 3, 8, 512
        s = torch.randint(0, 256, (E, N, K // 32), generator=g, dtype=torch.int32).to(torch.uint8)
        b = k.pack_weight_scales(s).view(torch.int32)                 # [E, K/128, N]
        self.assertEqual((E, K // 128, N), tuple(b.shape))
        for e, n, kb in ((0, 0, 0), (1, 5, 3), (2, 7, 2)):
            self.assertEqual(s[e, n, 4 * kb: 4 * kb + 4].tolist(),
                             list(b[e, kb, n].reshape(1).view(torch.uint8).tolist()))


class OtherMajorTenGatesTest(_Fresh):
    """The two "major >= 10" tests left after step 1. `_deepep_fi_local` reads layouts
    only the sm_100 family's FlashInfer kernels take, so it asks for the family.
    `_query_launch`'s e2m1 convert (`cvt.rn.satfinite.e2m1x2.f32`) is PTX sm_100a and
    sm_120a both have, and it ran on an RTX PRO 6000 on 2026-11-23, so sm_120 keeps it."""

    def test_deepep_rows_go_to_the_fi_layout_only_on_the_sm100_family(self):
        from tnd.models.deepseek_v4_moe import V4MoE
        for name, cap in GPUS.items():
            with self.subTest(name), _on_gpu(cap):
                for layout in ("trtllm_layout", "w13_interleave64"):
                    moe = types.SimpleNamespace(experts_stacked=types.SimpleNamespace(**{layout: True}))
                    self.assertEqual(cap in SM100,
                                     V4MoE._deepep_fi_local(moe, torch.device("cuda", 0)))
                moe = types.SimpleNamespace(experts_stacked=types.SimpleNamespace())
                self.assertFalse(V4MoE._deepep_fi_local(moe, torch.device("cuda", 0)))

    def test_hardware_e2m1_convert_stays_on_sm120(self):
        from tnd.kernels import v4_index_prefill as vip
        for name, cap in GPUS.items():
            props = types.SimpleNamespace(major=cap[0], minor=cap[1], multi_processor_count=10)
            with self.subTest(name), mock.patch.object(
                    torch.cuda, "get_device_properties", mock.Mock(return_value=props)):
                vip._query_launch.cache_clear()
                self.assertEqual((20, cap[0] >= 10), vip._query_launch(0))
        vip._query_launch.cache_clear()


if __name__ == "__main__":
    unittest.main()
