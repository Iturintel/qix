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


def _fake_flashinfer():
    """Stand-in modules for every FlashInfer symbol the MoE gates import, so the
    capability test, not the import, decides."""
    fi = types.ModuleType("flashinfer")
    fi.mxfp8_quantize = object()
    moe = types.ModuleType("flashinfer.fused_moe")
    moe.cute_dsl_fused_moe_mxfp8_mxfp4 = object()
    moe.trtllm_fp4_block_scale_routed_moe = object()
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
        """With no switch, sm_120 serves the experts on the tile, as
        TND_V4_MOE_KERNEL=tiled did: a captured-width call and a prefill-width call
        (batch 1-5 keeps the pair-GEMV on every route). Hopper keeps mx4."""
        from tnd.kernels.v4_grouped_moe import grouped_mxfp4_gemm
        with mock.patch.object(v4_moe_mx4, "HAVE_SCALED_GROUPED_MM", True), _fake_flashinfer():
            with _on_gpu((12, 0)):
                for pairs in (192, 4096):
                    self.assertIs(grouped_mxfp4_gemm_tiled, se._moe_gemm(pairs, cuda=True))
                    with se.captured_route():
                        self.assertIs(grouped_mxfp4_gemm_tiled, se._moe_gemm(pairs, cuda=True))
                self.assertIs(grouped_mxfp4_gemm, se._moe_gemm(6, cuda=True))
                os.environ["TND_V4_MOE_KERNEL"] = "tiled"
                self.assertIs(grouped_mxfp4_gemm_tiled, se._moe_gemm(4096, cuda=True))
            os.environ.pop("TND_V4_MOE_KERNEL")
            self._clear()
            with _on_gpu((9, 0)):
                self.assertEqual("mx4", se._moe_gemm(4096, cuda=True))

    def test_the_switch_still_overrides(self):
        with _on_gpu((12, 0)), _fake_flashinfer():
            for name in ("gemv", "tiled", "mx4", "fi"):
                os.environ["TND_V4_MOE_KERNEL"] = name
                self.assertEqual(name, se.moe_kernel_name())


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
