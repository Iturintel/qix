"""`tests/gpu/tier2_kernels.json` says which GPU tests belong to which kernel (quant plan 2026-11-16).

The file is read by **another repository** — the GPU benchmark harness's kernel-validation step
— so nothing in this repo's CI would otherwise notice a bad kernel path or a test
that has been renamed. autobench fails soft: an entry it cannot use is silently replaced by its
name-matching fallback, which for `moe_gemm_sm90.cu` claims three other kernels' tests and misses
gpt-oss's. A typo here would therefore buy a GPU node and validate the wrong thing.

These cases reimplement autobench's acceptance rule as of 2026-11-16 and check the manifest against
it. CPU only, no torch, no GPU.
"""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "tests" / "gpu" / "tier2_kernels.json"

# node/kernel_validate.py: the path shape it accepts, and its per-kernel cap.
TEST_PATH_RE = re.compile(r"tests/[A-Za-z0-9_./-]+\.py")
MAX_TESTS_PER_KERNEL = 8
# node/kernel_validate.py:KERNEL_RE, narrowed to what cp/tier2_spec.py will route.
KERNEL_PATH_RE = re.compile(
    r"^(?:python/tnd/kernels/[A-Za-z0-9_][A-Za-z0-9_.-]*\.py"
    r"|csrc/(?:[A-Za-z0-9_][A-Za-z0-9_.-]*/)*[A-Za-z0-9_][A-Za-z0-9_.-]*\.(?:cu|cuh))\Z")


class Tier2ManifestTest(unittest.TestCase):
    def setUp(self):
        self.doc = json.loads(MANIFEST.read_text(encoding="utf-8"))
        # Keys starting with "_" are notes for a reader; autobench looks entries up by kernel path
        # and never iterates, so they are inert.
        self.entries = {k: v for k, v in self.doc.items() if not k.startswith("_")}

    def test_every_kernel_path_exists_and_has_the_shape_autobench_routes(self):
        self.assertTrue(self.entries, "an empty manifest is worse than none: it reads as deliberate")
        for kernel in self.entries:
            with self.subTest(kernel):
                self.assertRegex(kernel, KERNEL_PATH_RE)
                self.assertTrue((ROOT / kernel).is_file(), f"{kernel} is not in this commit")

    def test_every_listed_test_is_accepted_by_autobenchs_own_rule(self):
        for kernel, listed in self.entries.items():
            with self.subTest(kernel):
                self.assertIsInstance(listed, list)
                self.assertTrue(listed, f"{kernel} lists no test; drop the entry to keep the fallback")
                self.assertLessEqual(len(listed), MAX_TESTS_PER_KERNEL)
                for test in listed:
                    self.assertRegex(test, TEST_PATH_RE)
                    self.assertNotIn("..", test.split("/"))
                    self.assertTrue((ROOT / test).is_file(), f"{test} does not exist")

    def test_a_listed_test_needs_the_card_so_a_pass_means_a_launch(self):
        """A CPU-only file would add passes that do not prove the kernel ran.

        Every listed test must gate on the GPU. The marker is a module-level `pytestmark` skip, the
        idiom `tests/test_moe_gemm_sm90_gpu.py` and `tests/test_gpt_oss_moe_gpu.py` both use.
        """
        for kernel, listed in self.entries.items():
            for test in listed:
                with self.subTest(test):
                    src = (ROOT / test).read_text(encoding="utf-8")
                    self.assertIn("pytestmark", src,
                                  f"{test} has no module-level GPU gate, so it would pass on a CPU")
                    self.assertIn("get_device_capability", src)

    def test_the_sm90_expert_gemm_names_both_of_its_gpu_gates(self):
        """The case the manifest exists for: the kernel's own gate AND gpt-oss's block.

        Name-matching finds the first and misses the second, because `gpt_oss_moe_gpu` does not
        contain `moe_gemm`. If this entry is ever dropped, a tier-2 run silently validates less.
        """
        listed = self.entries["csrc/quant/moe/moe_gemm_sm90.cu"]
        self.assertIn("tests/test_moe_gemm_sm90_gpu.py", listed)
        self.assertIn("tests/test_gpt_oss_moe_gpu.py", listed)
        # The CPU suite is deliberately absent: it runs on every pull request instead.
        self.assertNotIn("tests/test_moe_gemm_sm90.py", listed)
        self.assertIn("tests/test_moe_gemm_sm90.py",
                      (ROOT / "tests" / "CORE_TESTS.txt").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
