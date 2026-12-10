"""torch's run-time compiler can target the GPU: python/tnd/nvrtc_toolchain.py.

torch 2.8 builds ``torch.exp2`` (and erfc, prod, torch.special ...) at run time
with NVRTC, for the GPU's exact arch. torch 2.8.0+cu128 pins NVRTC 12.8, which
rejects sm_103 (B300). These tests pin the decision with a fake library, with no
GPU: needed and usable, needed and missing, not needed. They also pin how the
library is found (mapped first, then torch's sys.path order).
"""
from __future__ import annotations

import os
import sys
import tempfile
import types
import unittest
import unittest.mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

from tnd import nvrtc_toolchain as nt  # noqa: E402


class FakeNvrtc:
    def __init__(self, version=(12, 8), archs=(80, 90, 100, 120), compiles=()):
        self._v, self._archs, self._compiles = version, list(archs), set(compiles)
        self.compiled = []

    def version(self):
        return self._v

    def supported_archs(self):
        return list(self._archs)

    def compile(self, arch):
        self.compiled.append(arch)
        if arch in self._compiles:
            return True, "compiled"
        return False, "NVRTC_ERROR_INVALID_OPTION: invalid value for --gpu-architecture (-arch)"


class DecisionTest(unittest.TestCase):
    def test_not_needed_when_the_arch_is_listed(self):
        lib = FakeNvrtc(version=(12, 9), archs=(90, 100, 103, 120))
        d = nt.decide((10, 3), lib, "/v/libnvrtc.so.12", nt.MAPS)
        self.assertFalse(d.needed)
        self.assertTrue(d.usable)
        self.assertEqual([], lib.compiled)          # a listed arch costs no compile
        self.assertEqual("auto-config: nvrtc = /v/libnvrtc.so.12 12.9 (sm_103: ok)", d.log_line())

    def test_needed_and_usable_when_the_probe_compiles(self):
        lib = FakeNvrtc(archs=(90, 100), compiles={"sm_103"})
        d = nt.decide((10, 3), lib, "/v/libnvrtc.so.12", nt.MAPS)
        self.assertTrue(d.needed)
        self.assertTrue(d.usable)
        self.assertEqual(["sm_103"], lib.compiled)
        self.assertTrue(d.log_line().endswith("(sm_103: ok)"))

    def test_needed_and_missing_names_the_error_and_the_fix(self):
        lib = FakeNvrtc(archs=(90, 100))
        d = nt.decide((10, 3), lib, "/v/libnvrtc.so.12", nt.MAPS)
        self.assertTrue(d.needed)
        self.assertFalse(d.usable)
        line = d.log_line()
        self.assertIn("12.8 (sm_103: missing)", line)
        self.assertIn("INVALID_OPTION", line)
        self.assertIn("Fix: install an NVRTC", line)

    def test_the_fix_names_a_command_this_install_has(self):
        """a pip install has no tnd-cuda-env, so its warning names qix-doctor --fix and pip."""
        deb = nt.fix_hint(12, which=lambda name: "/usr/bin/" + name, pip_dists=[])
        self.assertIn("tnd-cuda-env --ensure-nvrtc", deb)
        # B300 image, 2026-12-09: the DEB's /usr/bin/tnd-cuda-env and a pip venv on one machine.
        both = nt.fix_hint(12, which=lambda name: "/usr/bin/" + name, pip_dists=["iturai-qix"])
        self.assertIn("qix-doctor --fix", both)
        self.assertNotIn("tnd-cuda-env", both)
        pip = nt.fix_hint(12, which=lambda name: None, pip_dists=[])
        self.assertNotIn("tnd-cuda-env", pip)
        self.assertIn("qix-doctor --fix", pip)
        self.assertIn('pip install "nvidia-cuda-nvrtc-cu12>=12.9,<13" --no-deps', pip)
        self.assertIn("qix-doctor --fix", nt.fix_hint(None, which=lambda name: None, pip_dists=[]))
        self.assertNotIn("cu12", nt.fix_hint(13, which=lambda name: None).split("(")[0])
        with unittest.mock.patch.object(nt.shutil, "which", return_value="/usr/bin/tnd-cuda-env"), \
                unittest.mock.patch.object(nt, "_pip_distributions", return_value=["iturai-qix"]):
            d = nt.decide((10, 3), FakeNvrtc(archs=(90, 100)), "/v/libnvrtc.so.12", nt.MAPS)
        self.assertIn("qix-doctor --fix", d.log_line())

    def test_no_library_is_missing_not_a_crash(self):
        d = nt.decide((10, 3), None, None, nt.SONAME)
        self.assertFalse(d.usable)
        self.assertIn("none", d.log_line())

    def test_a_torch_without_cuda_decides_nothing(self):
        cpu_torch = types.SimpleNamespace(version=types.SimpleNamespace(cuda=None))
        with unittest.mock.patch.dict(sys.modules, {"torch": cpu_torch}):
            self.assertIsNone(nt.check((10, 3), use_cache=False))

    def test_check_with_no_gpu_decides_nothing(self):
        with unittest.mock.patch.object(nt, "_capability", return_value=None):
            self.assertIsNone(nt.check(use_cache=False))

    def test_check_uses_the_located_library(self):
        with tempfile.TemporaryDirectory() as td:
            maps = os.path.join(td, "maps")
            with open(maps, "w") as f:
                f.write("7f00-7f01 r-xp 00000000 08:01 1 /venv/nvidia/cuda_nvrtc/lib/"
                        "libnvrtc-builtins.so.12.8\n")
                f.write("7f02-7f03 r-xp 00000000 08:01 2 /venv/nvidia/cuda_nvrtc/lib/"
                        "libnvrtc.so.12\n")
            seen = []

            def factory(path):
                seen.append(path)
                return FakeNvrtc(archs=(100,))

            # A CUDA 12 torch, whatever torch this test process imported.
            cuda_torch = types.SimpleNamespace(version=types.SimpleNamespace(cuda="12.8"))
            with unittest.mock.patch.dict(sys.modules, {"torch": cuda_torch}):
                d = nt.check((10, 3), lib_factory=factory, maps_path=maps, use_cache=False)
        self.assertEqual(["/venv/nvidia/cuda_nvrtc/lib/libnvrtc.so.12"], seen)
        self.assertEqual(nt.MAPS, d.found_by)
        self.assertFalse(d.usable)


class LocateTest(unittest.TestCase):
    def _lib(self, root, *parts):
        d = os.path.join(root, *parts)
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, "libnvrtc.so.12")
        open(p, "w").close()
        return p

    def test_sys_path_order_when_nothing_is_mapped(self):
        with tempfile.TemporaryDirectory() as td:
            first = self._lib(os.path.join(td, "a"), "nvidia", "cuda_nvrtc", "lib")
            self._lib(os.path.join(td, "b"), "nvidia", "cuda_nvrtc", "lib")
            path, how = nt.locate(maps_path=os.path.join(td, "no-maps"),
                                  search_path=[os.path.join(td, "a"), os.path.join(td, "b")])
        self.assertEqual((first, nt.SYS_PATH), (path, how))

    def test_the_alt_build_and_builtins_are_not_the_library(self):
        with tempfile.TemporaryDirectory() as td:
            maps = os.path.join(td, "maps")
            with open(maps, "w") as f:
                f.write("1-2 r-xp 0 0:0 1 /x/libnvrtc.alt.so.12\n")
                f.write("1-2 r-xp 0 0:0 1 /x/libnvrtc-builtins.so.12.8\n")
            self.assertIsNone(nt.mapped_library(maps))


if __name__ == "__main__":
    unittest.main()
