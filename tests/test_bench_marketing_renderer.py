"""Tests for Phase 8 — marketing asset renderer.

Verifies that ``render_marketing_assets`` produces hero.png (2400×1350),
hero.svg, detail.png (1200×1200), and a metadata.json sidecar with the
comparability fingerprint and claim validation flag.

Follows the import style of ``test_comparison.py``.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PROVIDERS = REPO_ROOT / "scripts" / "providers"

sys.path.insert(0, str(PROVIDERS))

import marketing_renderer  # noqa: E402
from result_normalizer import BenchmarkResult  # noqa: E402
from comparison import ComparisonReport, ComparisonRow  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _mk_result(
    *,
    run_id="run-1",
    intent_id="intent-1",
    model="zai-org/GLM-5.2-FP8",
    model_revision="rev-abc",
    prompt_size=40000,
    load_type="chat",
    workload_version="chat-v1",
    engine="custom",
    engine_version="0.4.0",
    build_hash="build-001",
    provider="runpod",
    region="us-east",
    instance_type="b200.8x",
    gpu="b200",
    gpu_count=8,
    total_generated_tokens=100000,
    generated_tokens_per_second=100.0,
    average_gpu_power_watts=500.0,
    peak_gpu_power_watts=700.0,
    total_energy_joules=50000.0,
    joules_per_token=0.5,
    wh_per_1k_tokens=13.89,
    ttft_p50_ms=50.0,
    ttft_p95_ms=80.0,
    ttft_p99_ms=120.0,
    capacity_wait_seconds=60.0,
    provision_seconds=300.0,
    bootstrap_seconds=120.0,
    model_prepare_seconds=600.0,
    engine_start_seconds=180.0,
    benchmark_seconds=300.0,
    render_seconds=30.0,
    total_seconds=1590.0,
    comparison_fingerprint="abc123def456",
    status="COMPLETED",
) -> BenchmarkResult:
    """Construct a BenchmarkResult with sensible defaults for tests."""
    return BenchmarkResult(
        run_id=run_id,
        intent_id=intent_id,
        model=model,
        model_revision=model_revision,
        prompt_size=prompt_size,
        load_type=load_type,
        workload_version=workload_version,
        engine=engine,
        engine_version=engine_version,
        build_hash=build_hash,
        provider=provider,
        region=region,
        instance_type=instance_type,
        gpu=gpu,
        gpu_count=gpu_count,
        total_generated_tokens=total_generated_tokens,
        generated_tokens_per_second=generated_tokens_per_second,
        average_gpu_power_watts=average_gpu_power_watts,
        peak_gpu_power_watts=peak_gpu_power_watts,
        total_energy_joules=total_energy_joules,
        joules_per_token=joules_per_token,
        wh_per_1k_tokens=wh_per_1k_tokens,
        ttft_p50_ms=ttft_p50_ms,
        ttft_p95_ms=ttft_p95_ms,
        ttft_p99_ms=ttft_p99_ms,
        capacity_wait_seconds=capacity_wait_seconds,
        provision_seconds=provision_seconds,
        bootstrap_seconds=bootstrap_seconds,
        model_prepare_seconds=model_prepare_seconds,
        engine_start_seconds=engine_start_seconds,
        benchmark_seconds=benchmark_seconds,
        render_seconds=render_seconds,
        total_seconds=total_seconds,
        comparison_fingerprint=comparison_fingerprint,
        status=status,
    )


def _four_completed_results() -> list[BenchmarkResult]:
    """Return one COMPLETED BenchmarkResult per engine family."""
    return [
        _mk_result(engine="custom", generated_tokens_per_second=350.0,
                   wh_per_1k_tokens=10.0, joules_per_token=0.36),
        _mk_result(engine="vllm", generated_tokens_per_second=300.0,
                   wh_per_1k_tokens=12.0, joules_per_token=0.43),
        _mk_result(engine="sglang", generated_tokens_per_second=280.0,
                   wh_per_1k_tokens=13.0, joules_per_token=0.47),
        _mk_result(engine="trt", generated_tokens_per_second=320.0,
                   wh_per_1k_tokens=11.0, joules_per_token=0.39),
    ]


def _mk_comparison_report(
    *,
    comparable=True,
    gen_tok_s_delta=12.4,
    joules_delta=-18.7,
    fingerprint="fp1234abcd5678",
) -> ComparisonReport:
    """Build a minimal ComparisonReport for testing."""
    current = ComparisonRow(
        engine="custom", build_hash="build-001",
        gen_tok_s=350.0, ttft_p99_ms=120.0,
        joules_per_token=0.36, total_generated_tokens=100000,
        wh_per_1k_tokens=10.0,
    )
    previous = ComparisonRow(
        engine="custom", build_hash="build-000",
        gen_tok_s=311.6, ttft_p99_ms=130.0,
        joules_per_token=0.443, total_generated_tokens=95000,
        wh_per_1k_tokens=12.31,
    )
    baselines = {
        "vllm": ComparisonRow(engine="vllm", build_hash="build-001",
                              gen_tok_s=300.0, ttft_p99_ms=140.0,
                              joules_per_token=0.43, total_generated_tokens=100000,
                              wh_per_1k_tokens=12.0),
        "sglang": ComparisonRow(engine="sglang", build_hash="build-001",
                                gen_tok_s=280.0, ttft_p99_ms=150.0,
                                joules_per_token=0.47, total_generated_tokens=100000,
                                wh_per_1k_tokens=13.0),
        "trt": ComparisonRow(engine="trt", build_hash="build-001",
                             gen_tok_s=320.0, ttft_p99_ms=135.0,
                             joules_per_token=0.39, total_generated_tokens=100000,
                             wh_per_1k_tokens=11.0),
    }
    deltas = {
        "gen_tok_s": gen_tok_s_delta,
        "joules_per_token": joules_delta,
        "ttft_p99_ms": -7.7,
    }
    verdict = "IMPROVED" if comparable else "NON_COMPARABLE"
    return ComparisonReport(
        run_id="run-1",
        intent_id="intent-1",
        fingerprint=fingerprint,
        comparable=comparable,
        current_custom=current,
        previous_custom=previous if comparable else None,
        baselines=baselines,
        deltas=deltas,
        trend=[{"build_hash": "build-000", "gen_tok_s": 311.6},
               {"build_hash": "build-001", "gen_tok_s": 350.0}],
        verdict=verdict,
    )


def _has_matplotlib() -> bool:
    return marketing_renderer._HAS_MPL


def _has_pil() -> bool:
    try:
        from PIL import Image  # noqa: F401
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestShortModelName(unittest.TestCase):
    """Pure-function tests — always runnable."""

    def test_glm_short_name(self):
        self.assertEqual(
            marketing_renderer._short_model_name("zai-org/GLM-5.2-FP8"),
            "GLM-5.2",
        )

    def test_deepseek_short_name(self):
        self.assertEqual(
            marketing_renderer._short_model_name("deepseek-ai/DeepSeek-V4-Pro"),
            "DeepSeek-V4-Pro",
        )

    def test_no_org_prefix(self):
        self.assertEqual(
            marketing_renderer._short_model_name("GLM-5.2-FP8"),
            "GLM-5.2",
        )

    def test_bf16_suffix(self):
        self.assertEqual(
            marketing_renderer._short_model_name("org/Model-X-BF16"),
            "Model-X",
        )


class TestFormatK(unittest.TestCase):

    def test_thousands(self):
        self.assertEqual(marketing_renderer._format_k(40000), "40K")
        self.assertEqual(marketing_renderer._format_k(25000), "25K")

    def test_non_thousand(self):
        self.assertEqual(marketing_renderer._format_k(500), "500")


class TestRenderMarketingAssets(unittest.TestCase):
    """Tests requiring matplotlib — skipped when unavailable."""

    def setUp(self):
        if not _has_matplotlib():
            self.skipTest("matplotlib not available")
        self.tmpdir = tempfile.mkdtemp(prefix="marketing_test_")

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    # -- hero.png ---------------------------------------------------------

    def test_render_hero_png_dimensions(self):
        results = _four_completed_results()
        report = _mk_comparison_report()
        assets = marketing_renderer.render_marketing_assets(
            results, report, output_dir=self.tmpdir)
        self.assertTrue(os.path.exists(assets.hero_png_path))
        self.assertGreater(os.path.getsize(assets.hero_png_path), 0)
        if _has_pil():
            from PIL import Image
            img = Image.open(assets.hero_png_path)
            self.assertEqual(img.size, (2400, 1350))

    # -- hero.svg ---------------------------------------------------------

    def test_render_hero_svg_exists(self):
        results = _four_completed_results()
        report = _mk_comparison_report()
        assets = marketing_renderer.render_marketing_assets(
            results, report, output_dir=self.tmpdir)
        self.assertTrue(os.path.exists(assets.hero_svg_path))
        content = Path(assets.hero_svg_path).read_text()
        self.assertIn("<svg", content)

    # -- detail.png -------------------------------------------------------

    def test_render_detail_png_dimensions(self):
        results = _four_completed_results()
        report = _mk_comparison_report()
        assets = marketing_renderer.render_marketing_assets(
            results, report, output_dir=self.tmpdir)
        self.assertTrue(os.path.exists(assets.detail_png_path))
        self.assertGreater(os.path.getsize(assets.detail_png_path), 0)
        if _has_pil():
            from PIL import Image
            img = Image.open(assets.detail_png_path)
            self.assertEqual(img.size, (1200, 1200))

    # -- metadata sidecar -------------------------------------------------

    def test_metadata_sidecar_contains_fingerprint(self):
        results = _four_completed_results()
        report = _mk_comparison_report(fingerprint="fp_meta_test_01")
        assets = marketing_renderer.render_marketing_assets(
            results, report, output_dir=self.tmpdir)
        meta = json.loads(Path(assets.metadata_path).read_text())
        self.assertIn("comparison_fingerprint", meta)
        self.assertEqual(meta["comparison_fingerprint"], "fp_meta_test_01")

    def test_metadata_claim_validated_true(self):
        results = _four_completed_results()
        report = _mk_comparison_report(comparable=True)
        assets = marketing_renderer.render_marketing_assets(
            results, report, output_dir=self.tmpdir)
        meta = json.loads(Path(assets.metadata_path).read_text())
        self.assertTrue(meta["claim_validated"])

    def test_metadata_claim_validated_false_none_report(self):
        results = _four_completed_results()
        assets = marketing_renderer.render_marketing_assets(
            results, None, output_dir=self.tmpdir)
        meta = json.loads(Path(assets.metadata_path).read_text())
        self.assertFalse(meta["claim_validated"])

    def test_metadata_claim_validated_false_non_comparable(self):
        results = _four_completed_results()
        report = _mk_comparison_report(comparable=False)
        assets = marketing_renderer.render_marketing_assets(
            results, report, output_dir=self.tmpdir)
        meta = json.loads(Path(assets.metadata_path).read_text())
        self.assertFalse(meta["claim_validated"])

    # -- unsupported engine -----------------------------------------------

    def test_unsupported_engine_shown_as_na(self):
        results = [
            _mk_result(engine="custom", generated_tokens_per_second=350.0,
                       wh_per_1k_tokens=10.0),
            _mk_result(engine="vllm", generated_tokens_per_second=300.0,
                       wh_per_1k_tokens=12.0),
            _mk_result(engine="sglang", generated_tokens_per_second=280.0,
                       wh_per_1k_tokens=13.0),
            _mk_result(engine="trt", status="UNSUPPORTED"),
        ]
        assets = marketing_renderer.render_marketing_assets(
            results, None, output_dir=self.tmpdir)
        meta = json.loads(Path(assets.metadata_path).read_text())
        # The trt entry should be present with UNSUPPORTED status.
        self.assertIn("trt", meta["underlying_metrics"])
        self.assertEqual(meta["underlying_metrics"]["trt"]["status"], "UNSUPPORTED")
        # The PNG should still be produced.
        self.assertTrue(os.path.exists(assets.hero_png_path))

    # -- delta callout logic ----------------------------------------------

    def test_delta_callout_only_when_improved(self):
        results = _four_completed_results()

        # Positive gen_tok_s delta → callout should show.
        report_improved = _mk_comparison_report(
            comparable=True, gen_tok_s_delta=12.4, joules_delta=-18.7)
        self.assertTrue(
            marketing_renderer._should_show_gen_tps_callout(report_improved))

        # Negative gen_tok_s delta → no positive callout.
        report_regressed = _mk_comparison_report(
            comparable=True, gen_tok_s_delta=-10.0, joules_delta=5.0)
        self.assertFalse(
            marketing_renderer._should_show_gen_tps_callout(report_regressed))

        # Non-comparable → no callout.
        report_noncomp = _mk_comparison_report(comparable=False)
        self.assertFalse(
            marketing_renderer._should_show_gen_tps_callout(report_noncomp))

        # None → no callout.
        self.assertFalse(
            marketing_renderer._should_show_gen_tps_callout(None))

    def test_energy_callout_only_when_decreased(self):
        results = _four_completed_results()

        # Negative joules delta → improvement → callout shows.
        report_improved = _mk_comparison_report(
            comparable=True, joules_delta=-18.7)
        self.assertTrue(
            marketing_renderer._should_show_energy_callout(report_improved))

        # Positive joules delta → regression → no callout.
        report_worse = _mk_comparison_report(
            comparable=True, joules_delta=15.0)
        self.assertFalse(
            marketing_renderer._should_show_energy_callout(report_worse))


class TestMetadataWithoutMatplotlib(unittest.TestCase):
    """Metadata is always written even when matplotlib is absent.

    These tests do not require matplotlib; they verify the metadata path
    works regardless of rendering capability.
    """

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix="marketing_nompl_")

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_metadata_written_without_mpl(self):
        # Temporarily force _HAS_MPL to False to exercise the placeholder
        # path even when matplotlib IS installed.
        original = marketing_renderer._HAS_MPL
        marketing_renderer._HAS_MPL = False
        try:
            results = _four_completed_results()
            report = _mk_comparison_report(fingerprint="nompl_fp_test")
            assets = marketing_renderer.render_marketing_assets(
                results, report, output_dir=self.tmpdir)
            # Metadata must still exist and contain the fingerprint.
            self.assertTrue(os.path.exists(assets.metadata_path))
            meta = json.loads(Path(assets.metadata_path).read_text())
            self.assertEqual(meta["comparison_fingerprint"], "nompl_fp_test")
            self.assertTrue(meta["claim_validated"])
        finally:
            marketing_renderer._HAS_MPL = original


if __name__ == "__main__":
    unittest.main()