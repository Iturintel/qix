"""Auto-config names the Hopper FP8 kernel the build actually exports (plan defect D5).

`_available_kernels()` inserts the op names it finds on `torch.ops.tnd_paged`. For
Hopper FP8 that name is `fp8_w8a8_linear_sm90`. `_auto_quantization` used to test for
`fp8_gemm_sm90`, which nothing inserts, so its Hopper branch could never run: every
Hopper build logged "no Hopper FP8 in this build" even with the op present.

CPU only. No torch: `_available_kernels` is patched, as the function under test only
reads its return value.
"""

import inspect
import unittest
from unittest import mock

import tnd.serve as serve

# A bandwidth above the quantization threshold, so the Hopper branch is reached.
H100_PROFILE = {"bandwidth_gbs": 3350.0, "cc": "9.0"}
# Below the threshold, so INT8 is chosen and Hopper is not mentioned.
A100_PROFILE = {"bandwidth_gbs": 1555.0, "cc": "8.0"}
WEIGHT_BYTES = 15 * 10**9


class HopperKernelNameTest(unittest.TestCase):
    def _run(self, profile, kernels):
        """Run `_auto_quantization` with a fixed kernel set; return (result, log text)."""
        with mock.patch.object(serve, "_available_kernels", return_value=set(kernels)):
            with self.assertLogs(serve.logger.name, level="INFO") as cap:
                result = serve._auto_quantization(profile, WEIGHT_BYTES)
        return result, "\n".join(cap.output)

    def test_the_hopper_branch_fires_when_the_op_is_present(self):
        result, text = self._run(H100_PROFILE, {"fp8_w8a8_linear_sm90"})
        self.assertIsNone(result)  # quantization stays off on a bandwidth-rich card
        self.assertIn("fp8_w8a8_linear_sm90 available on cc 9.0", text)
        self.assertNotIn("no Hopper FP8 in this build", text)

    def test_the_old_name_no_longer_counts(self):
        """The name nothing inserts must not satisfy the branch."""
        _, text = self._run(H100_PROFILE, {"fp8_gemm_sm90"})
        self.assertIn("no Hopper FP8 in this build", text)
        self.assertNotIn("available on cc", text)

    def test_absent_op_and_non_hopper(self):
        _, text = self._run(H100_PROFILE, set())
        self.assertIn("no Hopper FP8 in this build", text)
        # An A100 below the threshold takes the INT8 path and says nothing about Hopper.
        result, text = self._run(A100_PROFILE, {"int8_w8a8_linear"})
        self.assertEqual(result, "int8_w8a8")
        self.assertNotIn("Hopper", text)

    def test_the_tested_name_is_one_available_kernels_inserts(self):
        """The two sites must agree: the branch tests a name the probe can produce."""
        self.assertIn('"fp8_w8a8_linear_sm90"', inspect.getsource(serve._available_kernels))
        # The branch condition itself, not the prose around it.
        body = inspect.getsource(serve._auto_quantization)
        self.assertIn('"fp8_w8a8_linear_sm90" in have', body)
        self.assertNotIn('"fp8_gemm_sm90" in have', body)


if __name__ == "__main__":
    unittest.main()
