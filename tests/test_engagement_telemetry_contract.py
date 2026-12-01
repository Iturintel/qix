import re
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
BINDINGS = (REPO_ROOT / "csrc" / "torch_bindings.cpp").read_text(encoding="utf-8")
MARLIN = (REPO_ROOT / "csrc" / "quant" / "marlin_w4a16.cu").read_text(
    encoding="utf-8"
)
MARLIN_SHIM = (
    REPO_ROOT / "tests" / "gpu" / "_shim_marlin_w4a16.cpp"
).read_text(encoding="utf-8")
PAGED_CUDA = (REPO_ROOT / "csrc" / "_paged_cuda.cpp").read_text(encoding="utf-8")
TMA_CU = (REPO_ROOT / "csrc" / "attention" / "paged_attention_tma.cu").read_text(
    encoding="utf-8"
)
TMA_CUH = (REPO_ROOT / "csrc" / "attention" / "paged_attention_tma.cuh").read_text(
    encoding="utf-8"
)


def function_body(source: str, signature: str) -> str:
    start = source.index(signature)
    opening_brace = source.index("{", start)
    depth = 0
    for index in range(opening_brace, len(source)):
        if source[index] == "{":
            depth += 1
        elif source[index] == "}":
            depth -= 1
            if depth == 0:
                return source[opening_brace + 1 : index]
    raise AssertionError(f"unterminated function: {signature}")


class EngagementTelemetryContractTest(unittest.TestCase):
    def test_marlin_counter_is_append_only_slot_seven(self) -> None:
        body = function_body(BINDINGS, "torch::Tensor engagement_counts_torch()")
        self.assertIn("torch::empty({8}", body)

        assignments = re.findall(
            r"p\[(\d+)\]\s*=\s*static_cast<int64_t>\(\s*"
            r"(g_engage_[a-z0-9_]+)\.load\(",
            body,
        )
        self.assertEqual(
            [
                ("0", "g_engage_fused_greedy"),
                ("1", "g_engage_fused_sample"),
                ("2", "g_engage_cascade"),
                ("3", "g_engage_cascade_graph"),
                ("4", "g_engage_fp8_w8a8"),
                ("5", "g_engage_int8_w8a8"),
                ("6", "g_engage_w4a16"),
                ("7", "g_engage_marlin_w4a16"),
            ],
            assignments,
        )

    def test_reset_covers_all_eight_counters(self) -> None:
        body = function_body(BINDINGS, "void engagement_reset_torch()")
        reset_counters = re.findall(
            r"(g_engage_[a-z0-9_]+)\.store\(0,\s*std::memory_order_relaxed\);",
            body,
        )
        self.assertEqual(
            [
                "g_engage_fused_greedy",
                "g_engage_fused_sample",
                "g_engage_cascade",
                "g_engage_cascade_graph",
                "g_engage_fp8_w8a8",
                "g_engage_int8_w8a8",
                "g_engage_w4a16",
                "g_engage_marlin_w4a16",
            ],
            reset_counters,
        )

    def test_marlin_marker_increments_only_slot_seven_counter(self) -> None:
        body = function_body(
            BINDINGS, 'extern "C" void engage_mark_marlin_w4a16()'
        )
        self.assertEqual(
            'engage_mark(g_engage_marlin_w4a16, "marlin_w4a16_linear");',
            body.strip(),
        )

    def test_marlin_marks_only_immediately_before_fast_kernel_launch(self) -> None:
        body = function_body(MARLIN, "at::Tensor marlin_w4a16_linear_torch(")
        self.assertNotIn("engage_mark_w4a16()", body)
        # Two fast kernels each mark slot 7 exactly once, immediately before
        # their launch: the M=1 decode GEMV and the M>=2 mma kernel. The
        # bf16/pre-SM80 fallback returns before either mark, so a fallback
        # never counts as a Marlin fast launch.
        self.assertEqual(2, body.count("engage_mark_marlin_w4a16();"))
        self.assertRegex(
            body,
            r"engage_mark_marlin_w4a16\(\);\s*"
            r"marlin_w4a16_decode_m1_kernel<<<grid_d, 128, 0, stream>>>",
        )
        self.assertRegex(
            body,
            r"engage_mark_marlin_w4a16\(\);\s*"
            r"marlin_w4a16_kernel<<<grid, THREADS, 0, stream>>>",
        )

        fallback = body.index("return w4a16_linear_torch(")
        first_marker = body.index("engage_mark_marlin_w4a16();")
        self.assertLess(fallback, first_marker)

    def test_isolated_gpu_shim_defines_both_w4_markers(self) -> None:
        self.assertIn('extern "C" void engage_mark_w4a16() {}', MARLIN_SHIM)

    # ---- TMA engagement marker contract tests ----

    def test_tma_mark_live_defined_in_tma_cu(self) -> None:
        """tnd_tma_mark_live must be defined exactly once in paged_attention_tma.cu."""
        count = TMA_CU.count("void tnd_tma_mark_live()")
        self.assertEqual(count, 1, f"tnd_tma_mark_live defined {count} times, expected 1")

    def test_tma_mark_live_declared_in_cuh(self) -> None:
        """tnd_tma_mark_live must be declared in the shared header."""
        self.assertIn("void tnd_tma_mark_live();", TMA_CUH)

    def test_tma_mark_live_forward_declared_in_both_host_tus(self) -> None:
        """Both _paged_cuda.cpp and torch_bindings.cpp must forward-declare tnd_tma_mark_live
        since neither includes paged_attention_tma.cuh."""
        self.assertIn("void tnd_tma_mark_live();", PAGED_CUDA,
                      "_paged_cuda.cpp missing forward declaration for tnd_tma_mark_live")
        self.assertIn("void tnd_tma_mark_live();", BINDINGS,
                      "torch_bindings.cpp missing forward declaration for tnd_tma_mark_live")

    def test_tma_marker_fires_after_cuda_get_last_error(self) -> None:
        """cudaGetLastError must precede the tnd_tma_mark_live CALL (not declaration)
        in both dispatch macros. A marker that fires before the error check
        would log LIVE on a failed launch."""
        for source, name in [(PAGED_CUDA, "_paged_cuda.cpp"), (BINDINGS, "torch_bindings.cpp")]:
            # Find the mark_live CALL (inside a macro), not the forward declaration
            call_pattern = "tnd_tma_mark_live();"
            call_pos = source.find(call_pattern, source.find("#define V2") if "#define V2" in source else source.find("LAUNCH_V2"))
            self.assertGreater(call_pos, 0, f"{name}: tnd_tma_mark_live() call not found in dispatch macro")
            # Find the cudaGetLastError inside the same macro region
            macro_start = source.find("#define V2") if "#define V2" in source else source.find("LAUNCH_V2")
            error_pos = source.find("cudaGetLastError", macro_start)
            self.assertGreater(error_pos, 0, f"{name}: cudaGetLastError not found in dispatch macro")
            self.assertLess(error_pos, call_pos,
                            f"{name}: cudaGetLastError must precede tnd_tma_mark_live call")

    def test_tma_marker_guarded_by_use_tma_flag(self) -> None:
        """tnd_tma_mark_live must be called only when _tnd_use_tma is still true
        (i.e. after the error check, not unconditionally)."""
        for source, name in [(PAGED_CUDA, "_paged_cuda.cpp"), (BINDINGS, "torch_bindings.cpp")]:
            # Find the mark_live CALL (not the forward declaration)
            macro_start = source.find("#define V2") if "#define V2" in source else source.find("LAUNCH_V2")
            call_pos = source.find("tnd_tma_mark_live();", macro_start)
            self.assertGreater(call_pos, 0, f"{name}: tnd_tma_mark_live() call not found")
            # Search backwards for the nearest 'if' that references _tnd_use_tma
            before = source[:call_pos]
            # The guard is 'if (_tnd_use_tma) {' with optional tnd:: prefix
            import re as _re
            guards = list(_re.finditer(r'if\s*\(?\s*_tnd_use_tma\s*\)?\s*\{', before))
            self.assertTrue(guards, f"{name}: tnd_tma_mark_live must be inside 'if (_tnd_use_tma)' guard")

    def test_forced_tma_failure_does_not_fall_back_to_v2(self) -> None:
        """When TND_ENABLE_TMA=1 (forced) and the launch fails, the code must NOT
        fall back to v2 — it must fail-closed. The forced path uses TORCH_CHECK
        (torch_bindings.cpp) or std::runtime_error (_paged_cuda.cpp), not a
        silent v2 fallback."""
        # torch_bindings.cpp: TORCH_CHECK(false, ...)
        self.assertIn("TORCH_CHECK(false", BINDINGS,
                      "torch_bindings.cpp: forced TMA failure must use TORCH_CHECK(false, ...)")
        # _paged_cuda.cpp: std::runtime_error (not abort, not silent)
        self.assertIn("std::runtime_error", PAGED_CUDA,
                      "_paged_cuda.cpp: forced TMA failure must use std::runtime_error")
        self.assertNotIn("abort()", PAGED_CUDA,
                         "_paged_cuda.cpp: forced TMA failure must not use abort() (kills host process)")

    def test_normal_tma_failure_falls_back_to_v2(self) -> None:
        """When the latch is armed (normal mode) and the launch fails, the code
        must latch off and fall back to v2 — not fail-closed."""
        for source, name in [(PAGED_CUDA, "_paged_cuda.cpp"), (BINDINGS, "torch_bindings.cpp")]:
            self.assertIn("tnd_tma_latch_off", source,
                          f"{name}: normal TMA failure must call tnd_tma_latch_off")
            self.assertIn("paged_attention_v2_launcher", source,
                          f"{name}: must have v2 fallback path")
        self.assertIn(
            'extern "C" void engage_mark_marlin_w4a16() {}', MARLIN_SHIM
        )


if __name__ == "__main__":
    unittest.main()
