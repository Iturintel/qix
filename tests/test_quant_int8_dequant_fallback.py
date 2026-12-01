#!/usr/bin/env python3
"""Source contract for the INT8 W8A8 dequant fallback (W8A16, not full fidelity).

The PR #396 postmortem misdiagnosed a benchmark anomaly because the source
comment above ``int8_w8a8_linear_dequant_fallback`` claimed the fallback kept
"full numerical fidelity". That is FALSE: the fallback dequantizes the
*already-quantized* int8 (W8) weights back to fp16/bf16 and runs the stock
``at::linear``. Activations are full-precision, but the weights retain the
int8 quantization error — the original unquantized fp16 weights are never
restored, so the path is W8A16, not numerically exact versus the fp16 model.

These tests pin that contract so the mislabel cannot silently return:

1. the fallback dequantizes ``w_s8`` (the quantized weight) via
   ``launch_int8_dequant_rows_*`` — it does NOT reference any original
   full-precision weight tensor;
2. the comment/labeling around the fallback does not claim "full numerical
   fidelity", "numerically exact", or misleading "full precision";
3. the fallback is explicitly labeled W8A16.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = REPO_ROOT / "csrc" / "quant" / "int8_gemm_cutlass.cu"

# Unambiguous false claim: the fallback is W8A16, so it can never keep "full
# numerical fidelity" versus the fp16 model. This exact phrase drove the PR #396
# misdiagnosis. (Corrected comments legitimately say "NOT numerically exact" and
# "full-precision compute", so those are NOT forbidden here.)
FORBIDDEN_FIDELITY_CLAIMS = (
    "full numerical fidelity",
    "preserving full numerical fidelity",
)


def _source() -> str:
    return SRC_PATH.read_text(encoding="utf-8")


def _fallback_region(src: str) -> str:
    """Return the comment block + body of the dequant fallback function."""
    idx = src.find("int8_w8a8_linear_dequant_fallback")
    if idx == -1:
        raise AssertionError("int8_w8a8_linear_dequant_fallback not found in source")
    # Take a window that covers the preceding comment block and the body.
    start = max(0, idx - 700)
    # Body ends at the next top-level function after the fallback.
    body_match = re.search(
        r"int8_w8a8_linear_dequant_fallback\(.*?\n\}\n", src[idx:], re.DOTALL
    )
    end = idx + (body_match.end() if body_match else 1200)
    return src[start:end]


class Int8DequantFallbackContractTest(unittest.TestCase):
    def test_fallback_dequantizes_quantized_weight(self) -> None:
        """W8A16 behavior: the fallback dequantizes w_s8, not an fp16 weight."""
        src = _source()
        region = _fallback_region(src)
        self.assertIn(
            "w_s8",
            region,
            "fallback must take the quantized int8 weight (w_s8)",
        )
        self.assertIn(
            "launch_int8_dequant_rows_",
            region,
            "fallback must dequantize w_s8 via launch_int8_dequant_rows_*",
        )

    def test_fallback_has_no_full_precision_weight_input(self) -> None:
        """The signature carries only the quantized weight + scale, so it
        cannot restore original fp16 fidelity."""
        src = _source()
        sig_match = re.search(
            r"int8_w8a8_linear_dequant_fallback\((.*?)\)", src, re.DOTALL
        )
        self.assertIsNotNone(sig_match, "fallback signature not found")
        sig = sig_match.group(1)
        # Weight inputs are the quantized tensor and its scale only.
        self.assertIn("w_s8", sig)
        self.assertIn("w_scale", sig)
        # No original/unquantized weight tensor parameter.
        self.assertNotIn("w_fp16", sig)
        self.assertNotIn("w_f16", sig)
        self.assertNotIn("w_orig", sig)
        self.assertNotIn("at::Tensor w,", sig)

    def test_no_false_fidelity_claim_anywhere(self) -> None:
        """The exact mislabel that caused the PR #396 misdiagnosis must not
        reappear anywhere in the file (function comment, latch-check comment, or
        the latch stderr message)."""
        src = _source().lower()
        for phrase in FORBIDDEN_FIDELITY_CLAIMS:
            with self.subTest(phrase=phrase):
                self.assertNotIn(
                    phrase,
                    src,
                    f"false fidelity claim present in int8_gemm_cutlass.cu: {phrase!r}",
                )

    def test_fallback_is_labeled_w8a16(self) -> None:
        """The corrected labeling must name the path W8A16."""
        src = _source()
        region = _fallback_region(src)
        self.assertIn(
            "W8A16",
            region,
            "fallback comment must label the path W8A16 (weight-only dequant)",
        )


if __name__ == "__main__":
    unittest.main()
