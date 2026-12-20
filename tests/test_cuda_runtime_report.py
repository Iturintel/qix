"""The start-up line naming the CUDA runtime, cuBLASLt and driver: python/tnd/cuda_runtime_report.py.

No GPU: the maps text, the library versions, the driver file and the manifest are faked.
"""
from __future__ import annotations

import json
import logging
import os
import sys
import tempfile
import unittest
import unittest.mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

from tnd import cuda_runtime_report as cr  # noqa: E402

SP = "/venv/lib/python3.12/site-packages"
MAPS = (
    f"7f00-7f01 r-xp 00000000 08:01 1 {SP}/nvidia/cuda_runtime/lib/libcudart.so.12\n"
    f"7f01-7f02 r--p 00010000 08:01 1 {SP}/nvidia/cuda_runtime/lib/libcudart.so.12\n"
    f"7f02-7f03 r-xp 00000000 08:01 2 {SP}/nvidia/cublas/lib/libcublasLt.so.12\n"
    f"7f03-7f04 r-xp 00000000 08:01 3 {SP}/nvidia/cublas/lib/libcublas.so.12\n"
    f"7f04-7f05 r-xp 00000000 08:01 4 {SP}/tnd/libtnd_paged_cuda.so\n"
    "7f05-7f06 rw-p 00000000 00:00 0 \n"
)
DRIVER = ("NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  580.95.05  Release Build  "
          "(dvs-builder@U16-I3-B03-4-3)  Tue Aug 26 2025\nGCC version:  gcc version 12.3.0\n")


def fake_versions(cudart, cublaslt):
    return {"cudart": "12.8" if cudart else None, "driver": "13.0" if cudart else None,
            "cublaslt": "12.8.4" if cublaslt else None}


def no_realpath(p):
    return p


class ReportTest(unittest.TestCase):
    def setUp(self):
        # The fake paths do not exist; keep them as written.
        patcher = unittest.mock.patch.object(cr.os.path, "realpath", side_effect=no_realpath)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_the_line_names_every_version_and_path(self):
        r = cr.build(MAPS, torch_root=SP, versions=fake_versions, driver_text=DRIVER, cuda_build="12.9")
        self.assertEqual(
            r.log_line(),
            f"auto-config: cuda runtime = cudart 12.8 ({SP}/nvidia/cuda_runtime/lib/libcudart.so.12), "
            f"cuBLASLt 12.8.4 ({SP}/nvidia/cublas/lib/libcublasLt.so.12), driver 580.95.05 (CUDA 13.0), "
            "built with nvcc 12.9")
        self.assertEqual([], r.warnings)

    def test_a_second_cublaslt_outside_torch_warns(self):
        maps = MAPS + "7f06-7f07 r-xp 00000000 08:01 9 /usr/lib/x86_64-linux-gnu/libcublasLt.so.12.4.5\n"
        r = cr.build(maps, torch_root=SP, versions=fake_versions, lt_version=lambda p: "12.4.5",
                     driver_text=DRIVER, cuda_build="12.9")
        self.assertEqual(2, len(r.cublaslt_paths))
        # Each copy carries its own version, not the first copy's.
        self.assertIn(f"cuBLASLt 12.8.4 ({SP}/nvidia/cublas/lib/libcublasLt.so.12), "
                      "12.4.5 (/usr/lib/x86_64-linux-gnu/libcublasLt.so.12.4.5)", r.log_line())
        self.assertTrue(any("two libcublasLt copies" in w for w in r.warnings), r.warnings)
        self.assertTrue(any("not the one inside torch" in w for w in r.warnings), r.warnings)
        self.assertIn(" -- ", r.log_line())

    def test_missing_pieces_say_unknown_not_crash(self):
        maps = f"7f00-7f01 r-xp 00000000 08:01 1 {SP}/nvidia/cuda_runtime/lib/libcudart.so.12\n"
        r = cr.build(maps, versions=lambda a, b: {}, driver_text=None, cuda_build=None)
        self.assertEqual(
            r.log_line(),
            f"auto-config: cuda runtime = cudart unknown ({SP}/nvidia/cuda_runtime/lib/libcudart.so.12), "
            "cuBLASLt not loaded, driver unknown, built with nvcc unknown")

    def test_check_with_no_cuda_runtime_mapped_reports_nothing(self):
        with tempfile.NamedTemporaryFile("w", suffix="maps", delete=False) as f:
            f.write(f"7f04-7f05 r-xp 00000000 08:01 4 {SP}/tnd/_paged_core.so\n")
        self.addCleanup(os.unlink, f.name)
        self.assertIsNone(cr.check(maps_path=f.name))
        self.assertIsNone(cr.check(maps_path="/nonexistent/maps"))


class ParseTest(unittest.TestCase):
    def test_version_codes(self):
        self.assertEqual("12.8", cr.runtime_version(12080))
        self.assertEqual("13.0", cr.runtime_version(13000))
        self.assertEqual("12.8.4", cr.cublaslt_version(120804))
        self.assertEqual("12.9.1", cr.cublaslt_version(120901))

    def test_driver_release_from_open_and_closed_modules(self):
        self.assertEqual("580.95.05", cr.driver_release(DRIVER))
        closed = "NVRM version: NVIDIA UNIX x86_64 Kernel Module  570.172.08  Tue Jul  8 2025\n"
        self.assertEqual("570.172.08", cr.driver_release(closed))
        self.assertIsNone(cr.driver_release("garbage"))

    def test_cuda_build_from_the_wheel_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "abi.json"), "w") as f:
                json.dump({"torch_version": "2.8.0", "cuda": "12.8", "cuda_build": "12.9"}, f)
            self.assertEqual("12.9", cr._manifest_cuda_build(td))


class ReportOnceTest(unittest.TestCase):
    def test_report_logs_once_and_never_raises(self):
        cr._REPORTED["done"] = False
        log = logging.getLogger("test.cuda_runtime_report")
        with unittest.mock.patch.object(cr, "check", side_effect=RuntimeError("boom")), \
                self.assertLogs(log, level="WARNING") as cm:
            self.assertIsNone(cr.report(log))
        self.assertIn("the check failed: boom", cm.output[0])
        with unittest.mock.patch.object(cr, "check") as again:
            self.assertIsNone(cr.report(log))
        again.assert_not_called()


if __name__ == "__main__":
    unittest.main()
