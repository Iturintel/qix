"""The three-arm block-FP8 benchmark's experimental design, pinned.

WHY THIS FILE EXISTS
--------------------
TND's block-FP8 route cannot run alongside SGLang's DeepGEMM runner on sm_100:
DeepGEMM requantizes the fp32 block-scale grid to ue8m0 (packed int32) and TND's
kernel refuses it. Engaging TND therefore needs --fp8-gemm-backend triton, which
moves the kernel AND SGLang's backend choice at the same time.

A two-arm run would report that confound as a kernel result. The three-arm design
separates it, and these tests exist because the separation is easy to break by
"simplifying" the script later -- dropping arm B, or letting an arm record a number
without checking it engaged.

Source assertions only: no GPU, no sglang, runs on CPU CI.

Run:
    python3 -m unittest tests.test_bench_blockfp8_arms -v
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "tools" / "bench_blockfp8_arms.sh"


def _code(src: str) -> str:
    """Source minus comment lines.

    Twice now a test in this repo has matched an explanatory comment instead of the
    code it describes -- including the first draft of this file, whose PYTHONPATH
    test tripped on the comment saying why PYTHONPATH is not used.
    """
    return "\n".join(l for l in src.splitlines()
                      if not l.lstrip().startswith("#"))


class ArmDefinitionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src = SCRIPT.read_text(encoding="utf-8")
        # not line-anchored: arm selection wraps each call in `case ... esac`, so
        # `run_arm` no longer starts its line.
        cls.calls = re.findall(r"run_arm\s+(\S+)\s+(\S+)\s+(\S+)", _code(cls.src))

    def test_all_three_arms_are_run(self):
        self.assertEqual(len(self.calls), 3, self.calls)

    def test_the_two_stock_arms_differ_only_in_the_backend(self):
        """If both stock arms used the same backend, B vs A would be noise and the
        price of leaving DeepGEMM -- the number that decides the 2b hook -- would be
        unmeasurable."""
        stock = [(n, b) for n, a, b in self.calls if a == "0"]
        self.assertEqual(len(stock), 2, stock)
        self.assertNotEqual(stock[0][1], stock[1][1])
        self.assertIn("auto", [b for _, b in stock])
        self.assertIn("triton", [b for _, b in stock])

    def test_the_accel_arm_backend_is_a_variable_with_a_safe_default(self):
        """The accel arm's backend is HARDWARE-DEPENDENT, so it is a variable -- but its
        default must be the sm_100-safe one.

        On sm_100 `auto` resolves to deep_gemm, which requantizes the block scales to
        ue8m0 and makes engagement impossible; an accel arm left on `auto` there is not
        a slower arm, it is a silently stock one. On sm_90 the requant does not happen
        (`DEEPGEMM_SCALE_UE8M0` is gated on `is_sm100_supported()`), so `auto` is both
        legal and BETTER there -- C-vs-A with nothing disabled.

        Hence: parameterised, defaulting to triton.
        """
        accel = [(n, b) for n, a, b in self.calls if a == "1"]
        self.assertEqual(len(accel), 1, accel)
        self.assertIn("ACCEL_BACKEND", accel[0][1],
                      "the accel backend must be overridable per chip")
        src = _code(self.src)
        self.assertIn('ACCEL_BACKEND="${ACCEL_BACKEND:-triton}"', src,
                      "the default must be the sm_100-safe backend")

    def test_a_stock_arm_still_shares_the_default_accel_backend(self):
        """C vs B is only a one-kernel swap if some stock arm runs the same backend the
        accel arm defaults to."""
        stock_backends = [b for n, a, b in self.calls if a == "0"]
        self.assertIn("triton", stock_backends)

    def test_exactly_one_arm_is_accelerated(self):
        self.assertEqual(sum(1 for _, a, _ in self.calls if a == "1"), 1)


class EngagementGuardTest(unittest.TestCase):
    """A number from a mislabelled arm looks fine and means nothing."""

    @classmethod
    def setUpClass(cls):
        cls.src = SCRIPT.read_text(encoding="utf-8")

    def _code(self) -> str:
        return _code(self.src)

    def test_the_accel_arm_refuses_to_record_a_number_when_not_engaged(self):
        code = self._code()
        self.assertIn("NOT-ENGAGED", code)
        self.assertRegex(code, r'grep -q "\$marker" "\$log" \|\|')

    def test_a_stock_arm_refuses_to_record_a_number_when_the_marker_appears(self):
        """The stock arms never import sglang_tnd, so a TND marker there means the
        arms got swapped -- which would silently invert every delta."""
        code = self._code()
        self.assertIn("MISLABELLED", code)

    def test_the_check_happens_before_the_trials(self):
        code = self._code()
        self.assertLess(code.index("MISLABELLED"),
                        code.index("--output-file"),
                        "engagement must be checked before any number is kept")


class MeasurementHygieneTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src = SCRIPT.read_text(encoding="utf-8")

    def test_one_checkpoint_is_shared_by_every_arm(self):
        """Three quantizations would differ in rounding, and a per-arm checkpoint
        would put that difference inside the delta."""
        self.assertEqual(self.src.count("make_blockfp8_checkpoint.py"), 1)
        self.assertIn('"$CKPT"', self.src)

    def test_a_warmup_runs_and_is_not_recorded(self):
        """The warmup must exist and must not carry --output-file, or it enters the median.

        Located by its `warmup` marker rather than by its prompt count: it used to be the
        only call with `--num-prompts 32`, and sizing it up to match a real trial broke
        that identification.
        """
        code = _code(self.src)
        self.assertIn('say "  warmup', code, "no warmup call found")
        warm_block = code.split('say "  warmup', 1)[1].split("for t in", 1)[0]
        self.assertIn("sglang.benchmark.serving", warm_block)
        self.assertNotIn("--output-file", warm_block)

    def test_the_warmup_is_the_same_size_as_a_measured_trial(self):
        """A 32-prompt warmup against 200 measured left the first trial of every arm
        slower than the rest -- the server had not reached steady state."""
        code = _code(self.src)
        warm_block = code.split('say "  warmup', 1)[1].split("for t in", 1)[0]
        self.assertIn('--num-prompts "$NUM_PROMPTS"', warm_block)
        self.assertNotIn("--num-prompts 32", warm_block)

    def test_request_lengths_are_pinned(self):
        """sglang's sampler is
            np.random.randint(max(int(full_len * range_ratio), 1), full_len + 1, ...)
        so the DEFAULT range_ratio of 0.0 draws inputs from [1, IN_LEN] and outputs from
        [1, OUT_LEN]. On 2026-08-20 that gave a 3.4x spread inside ONE arm and made every
        delta unrankable. A kernel comparison needs a fixed workload.
        """
        code = _code(self.src)
        self.assertIn('RANGE_RATIO="${RANGE_RATIO:-1.0}"', code)
        # every serving invocation must pass it -- warmup and measured alike
        self.assertEqual(code.count("--random-range-ratio"), 2)
        self.assertEqual(code.count("sglang.benchmark.serving"), 2)

    def test_enough_trials_that_one_outlier_cannot_own_the_median(self):
        self.assertRegex(_code(self.src), r'TRIALS="\$\{TRIALS:-([5-9])\}"')

    def test_overlapping_trial_ranges_are_called_out(self):
        """This repo's methodology does not rank arms whose ranges overlap."""
        self.assertIn("RANGES OVERLAP", self.src)
        self.assertIn("not rankable", self.src)

    def test_more_than_one_trial_by_default(self):
        self.assertRegex(self.src, r'TRIALS="\$\{TRIALS:-([2-9])\}"')

    def test_the_venv_gets_the_tnd_pth_not_a_pythonpath(self):
        """PYTHONPATH is inserted BEFORE site-packages and would shadow the venv's
        torch with the system one. Verified on hardware on 2026-08-18."""
        code = _code(self.src)
        self.assertIn("tnd-dist-packages.pth", code)
        self.assertNotIn("PYTHONPATH", code)

    def test_it_runs_on_a_fresh_node_without_a_prebuilt_venv(self):
        """The first launch of this script died on a fresh B200 with "no venv at
        ~/.venvs/sglang -- run tools/engagement_smoke_blockfp8.sh first". It is
        normally pointed at a node that has nothing on it, so requiring a previous
        script to have run is a guaranteed failure, and it costs a node to discover.
        """
        code = _code(self.src)
        self.assertIn("python3 -m venv", code)
        self.assertIn("sglang[all]", code)
        self.assertIn("integrations/sglang-tnd", code)

    def test_the_venv_build_is_skipped_when_one_already_exists(self):
        """15 minutes of pip per run, on a metered GPU, for nothing."""
        code = _code(self.src)
        self.assertRegex(code, r'if \[ ! -x "\$VENV/bin/python" \]; then')

    def test_it_fails_closed_when_tnd_kernels_are_unreachable(self):
        """The 2026-08-18 failure: the import silently no-ops and the arm reports a
        stock number under an accelerated name."""
        self.assertRegex(
            self.src,
            r"import tnd\.kernels\.fp8_linear_triton'\s*\\?\s*\n?\s*\|\| die")



class GlmCapabilityTest(unittest.TestCase):
    """Serving an already-quantized checkpoint at TP>1 -- what GLM-5.1-FP8 needs.

    GLM-5.1-FP8 ships block-quantized, so there is nothing to build; it needs TP=8 to
    fit; and its expert widths are 6144 (moe_intermediate_size 2048 -> max(N,K)=6144),
    BELOW the wedge's 8192 floor, so nothing wraps unless the floor is lowered. 75 of
    its 78 layers are MoE, so the MoE marker is the one that proves engagement -- the
    dense linear route touches only 3 layers.
    """

    @classmethod
    def setUpClass(cls):
        cls.code = _code(SCRIPT.read_text(encoding="utf-8"))

    def test_an_existing_checkpoint_skips_the_fixture_build(self):
        self.assertIn('MODEL_PATH="${MODEL_PATH:-}"', self.code)
        self.assertIn('SERVE="$MODEL_PATH"', self.code)
        # both launches must serve $SERVE, not $CKPT
        self.assertEqual(self.code.count('--model-path "$SERVE"'), 2)
        self.assertNotIn('--model-path "$CKPT"', self.code)

    def test_tensor_parallel_is_passed_to_both_arms(self):
        """A stock arm at TP=1 against an accel arm at TP=8 would not be a comparison."""
        self.assertEqual(self.code.count('--tp-size "$TP"'), 2)

    def test_the_width_floor_override_is_opt_in(self):
        """Lowering it IS a relaxation, so it must be off unless asked for."""
        self.assertIn('BLOCKFP8_MIN_DIM="${BLOCKFP8_MIN_DIM:-}"', self.code)
        self.assertIn("TND_SGLANG_BLOCKFP8_MIN_DIM", self.code)

    def test_the_required_marker_is_configurable_with_a_dense_default(self):
        self.assertIn("REQUIRE_MARKER=", self.code)
        self.assertIn("blockfp8_w8a16_linear LIVE", self.code)
        self.assertIn('local marker="$REQUIRE_MARKER"', self.code)

    def test_arms_can_be_selected(self):
        """An 8-GPU smoke skips B to save ~30 min of a $31.60/hr machine."""
        self.assertIn('ARMS="${ARMS:-A B C}"', self.code)
        self.assertEqual(self.code.count('case "$ARMS" in'), 3)

    def test_the_default_is_still_all_three_arms(self):
        """Defaulting to a subset would silently drop the confound control."""
        self.assertRegex(self.code, r'ARMS="\$\{ARMS:-A B C\}"')


if __name__ == "__main__":
    unittest.main()
