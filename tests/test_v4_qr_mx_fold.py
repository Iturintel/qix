"""The decode q path's folded MXFP8 quantiser: host rules
row M3).

Each decode layer quantised ``qr`` for ``wq_b`` and, in a CSA layer, again for the
indexer's ``wq_b``: 64 `_act_quant_mx_kernel` launches a step at V4-Flash. With
``TND_V4_QR_MX=1`` (opt-in: measured neutral) the RMS norm writes the operand once
(`rms_weighted_mx`, bit-equal: tests/test_v4_rms_weighted_mx_gpu.py) and both GEMMs read it
when they run on the MXFP8 route or on DeepGEMM (sm_100), one scale per 128 values. CPU only: these are the
rules that decide who reads the operand.
"""
from __future__ import annotations

import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from tnd.models.deepseek_v4_attention import operand_kind, qr_mx_fold_on  # noqa: E402
from tnd.models.deepseek_v4_fp8_linear import Fp8BlockLinear  # noqa: E402


class QrMxFoldTest(unittest.TestCase):
    def test_off_by_default_and_on_with_one(self):
        # measured neutral on 1x B200 (plan §11.3), so it stays opt-in
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TND_V4_QR_MX", None)
            self.assertFalse(qr_mx_fold_on())
        with mock.patch.dict(os.environ, {"TND_V4_QR_MX": "1"}):
            self.assertTrue(qr_mx_fold_on())
        with mock.patch.dict(os.environ, {"TND_V4_QR_MX": "0"}):
            self.assertFalse(qr_mx_fold_on())

    def test_each_reader_names_the_layout_it_reads(self):
        from unittest import mock
        mx = Fp8BlockLinear(1024, 8192, gemm="mx", device="meta")
        dg = Fp8BlockLinear(1024, 32768, gemm="deepgemm", device="meta")
        mx32 = Fp8BlockLinear(1024, 8192, block=32, gemm="mx", device="meta")
        tri = Fp8BlockLinear(1024, 8192, gemm="triton", device="meta")
        self.assertEqual("mx", operand_kind(4, "cpu", mx))
        # DeepGEMM reads the packed UE8M0 layout on the sm_100 family only
        with mock.patch("torch.cuda.get_device_capability", return_value=(10, 0)), \
                mock.patch("torch.cuda.current_device", return_value=0):
            self.assertEqual("dg", operand_kind(4, "cuda:0", dg))
        with mock.patch("torch.cuda.get_device_capability", return_value=(9, 0)), \
                mock.patch("torch.cuda.current_device", return_value=0):
            self.assertIsNone(operand_kind(4, "cuda:0", dg))
        self.assertIsNone(operand_kind(4, "cpu", dg))
        # V4.1's per-32 scales, the Triton route, a bf16 layer and no module read none
        self.assertIsNone(operand_kind(4, "cpu", mx32))
        self.assertIsNone(operand_kind(4, "cpu", tri))
        self.assertIsNone(operand_kind(4, "cpu", nn.Linear(1024, 8192)))
        self.assertIsNone(operand_kind(4, "cpu", None))

    def test_a_cpu_forward_ignores_the_operand(self):
        # the CPU twin quantises x itself: an xq handed to it changes nothing
        lin = Fp8BlockLinear(256, 128, gemm="mx")
        lin.weight.copy_(torch.randint(0, 120, lin.weight.shape, dtype=torch.uint8))
        lin.scale.fill_(127)
        x = torch.randn(4, 256).to(torch.bfloat16)
        from tnd.kernels.v4_fp8_linear import FP8Operand
        self.assertTrue(torch.equal(lin(x), lin(x, xq=FP8Operand("not", "read", "either"))))


if __name__ == "__main__":
    unittest.main()
