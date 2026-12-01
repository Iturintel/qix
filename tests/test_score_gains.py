"""Core tests for scripts/autoresearch/score_gains.py public functions."""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCORE_GAINS = REPO / "scripts" / "autoresearch" / "score_gains.py"


def _load_module():
    """Import scripts/autoresearch/score_gains.py without running main()."""
    spec = importlib.util.spec_from_file_location("score_gains", SCORE_GAINS)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["score_gains"] = mod
    spec.loader.exec_module(mod)
    return mod


sg = _load_module()


class TestParseThreshold(unittest.TestCase):
    def test_parse_threshold_with_percent(self):
        with self.assertRaises(sg.argparse.ArgumentTypeError):
            sg.parse_threshold("vllm=6.0%")

    def test_parse_threshold_without_percent(self):
        engine, pct = sg.parse_threshold("vllm=4.0")
        self.assertEqual(engine, "vllm")
        self.assertEqual(pct, 4.0)

    def test_parse_threshold_zero(self):
        with self.assertRaises(sg.argparse.ArgumentTypeError):
            sg.parse_threshold("vllm=0%")

    def test_parse_threshold_invalid_value(self):
        with self.assertRaises(sg.argparse.ArgumentTypeError):
            sg.parse_threshold("invalid")


class TestIsFailed(unittest.TestCase):
    def test_successful_record(self):
        self.assertFalse(sg.is_failed({"engine": "vllm", "gen_tok_s": 100.0}))

    def test_failed_record(self):
        self.assertTrue(sg.is_failed({"engine": "vllm", "failed": True}))

    def test_underscore_failed_record(self):
        self.assertTrue(sg.is_failed({"engine": "vllm", "_failed": True}))

    def test_zero_completed_record(self):
        self.assertFalse(sg.is_failed({"engine": "vllm", "completed": 0}))


class TestLoadRecords(unittest.TestCase):
    def test_load_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "versus_vllm.json").write_text(
                json.dumps({"engine": "vllm", "gen_tok_s": 100.0}), encoding="utf-8"
            )
            (tmp_path / "versus_accel.json").write_text(
                json.dumps({"engine": "vllm_accel", "gen_tok_s": 200.0}),
                encoding="utf-8",
            )
            (tmp_path / "other.json").write_text(
                json.dumps({"engine": "other", "gen_tok_s": 50.0}), encoding="utf-8"
            )

            records = sg.load_records(tmp_path)

        self.assertEqual(len(records), 2)
        by_engine = {r["engine"]: r for r in records}
        self.assertIn("vllm", by_engine)
        self.assertIn("vllm_accel", by_engine)
        self.assertEqual(by_engine["vllm"]["gen_tok_s"], 100.0)
        self.assertEqual(by_engine["vllm_accel"]["gen_tok_s"], 200.0)

    def test_load_records_skips_failed(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "versus_vllm.json").write_text(
                json.dumps({"engine": "vllm", "gen_tok_s": 100.0}), encoding="utf-8"
            )
            (tmp_path / "versus_accel.json").write_text(
                json.dumps({"engine": "vllm_accel", "failed": True}), encoding="utf-8"
            )

            records = sg.load_records(tmp_path)

        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["engine"], "vllm")


class TestAggregateByEngine(unittest.TestCase):
    def test_aggregate_averages(self):
        records = [
            {"engine": "vllm", "gen_tok_s": 100.0},
            {"engine": "vllm", "gen_tok_s": 200.0},
            {"engine": "vllm_accel", "gen_tok_s": 300.0},
        ]
        aggregated = sg.aggregate_by_engine(records)
        self.assertEqual(aggregated["vllm"], 150.0)
        self.assertEqual(aggregated["vllm_accel"], 300.0)

    def test_aggregate_single_record(self):
        records = [
            {"engine": "vllm", "gen_tok_s": 100.0},
        ]
        aggregated = sg.aggregate_by_engine(records)
        self.assertEqual(aggregated["vllm"], 100.0)


class TestFormatGain(unittest.TestCase):
    def test_positive(self):
        self.assertEqual(sg.format_gain(6.0), "+6.00")

    def test_negative(self):
        self.assertEqual(sg.format_gain(-4.0), "-4.00")

    def test_zero(self):
        self.assertEqual(sg.format_gain(0.0), "+0.00")

    def test_none(self):
        self.assertEqual(sg.format_gain(None), "n/a")


class TestFormatThreshold(unittest.TestCase):
    def test_typical(self):
        self.assertEqual(sg.format_threshold(6.0), "6.00")

    def test_none(self):
        self.assertEqual(sg.format_threshold(None), "n/a")


class TestFormatGen(unittest.TestCase):
    def test_typical(self):
        self.assertEqual(sg.format_gen(1234.5678), "1234.57")

    def test_none(self):
        self.assertEqual(sg.format_gen(None), "n/a")


class TestReferenceEngine(unittest.TestCase):
    """An accelerated arm is scored against its own stock sibling.

    Before this, every arm was divided by the single `--baseline` (default
    `vllm`), so `sglang_accel` was reported as "SGLang+TND vs vLLM" -- a number
    that mixes the wedge's effect with the two host engines' difference.
    """

    PRESENT = {"vllm", "vllm_accel", "sglang", "sglang_accel", "tnd_serve"}

    def test_sglang_accel_scores_against_sglang(self):
        self.assertEqual(
            sg.reference_engine("sglang_accel", self.PRESENT, "vllm"), "sglang")

    def test_vllm_accel_scores_against_vllm_unchanged(self):
        self.assertEqual(
            sg.reference_engine("vllm_accel", self.PRESENT, "vllm"), "vllm")

    def test_own_sibling_falls_back_to_baseline(self):
        # stock_sibling("tnd_serve") is "tnd_serve"; dividing by itself would
        # score a structural 0.0 for the one arm the matrix exists to evaluate.
        self.assertEqual(
            sg.reference_engine("tnd_serve", self.PRESENT, "vllm"), "vllm")

    def test_absent_sibling_falls_back_to_baseline(self):
        self.assertEqual(
            sg.reference_engine("sglang_accel", {"vllm", "sglang_accel"},
                                "vllm"),
            "vllm")


class TestAccelFamilies(unittest.TestCase):
    def test_sglang_accel_fp8_collapses(self):
        # On sm_90+ the resolver renames the arm to sglang_accel_fp8, so a
        # threshold keyed on sglang_accel would never fire without this.
        records = [
            {"engine": "sglang_accel_fp8", "gen_tok_s": 2100.0},
            {"engine": "sglang", "gen_tok_s": 2000.0},
        ]
        out = {r["engine"] for r in sg.collapse_accel_family(records)}
        self.assertIn("sglang_accel", out)
        self.assertNotIn("sglang_accel_fp8", out)

    def test_sglang_accel_is_gated(self):
        self.assertIn("sglang_accel", sg.DEFAULT_THRESHOLDS)


class TestScoringEndToEnd(unittest.TestCase):
    """main() must rule on the sglang arms rather than reporting SKIPPED."""

    def _run(self, tmp):
        import subprocess
        for engine, gen in (("vllm", 1000.0), ("sglang", 2000.0),
                            ("sglang_accel_fp8", 2400.0)):
            (Path(tmp) / f"versus_{engine}.json").write_text(json.dumps({
                "engine": engine, "gen_tok_s": gen, "gen_tok_s_usage": gen,
                "completion_tokens": 1000, "usage_completion_tokens": 1000,
                "usage_coverage": 1.0, "completed": 10, "errors": 0,
            }))
        return subprocess.run(
            [sys.executable, str(SCORE_GAINS), "--results-dir", tmp,
             "--json-out", str(Path(tmp) / "out.json")],
            capture_output=True, text=True)

    def test_sglang_accel_judged_against_sglang(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = self._run(tmp)
            summary = json.loads((Path(tmp) / "out.json").read_text())
            arm = summary["engines"]["sglang_accel"]
            self.assertEqual(arm["baseline_engine"], "sglang")
            # 2400 vs sglang's 2000 = +20%, NOT +140% against vllm's 1000.
            self.assertAlmostEqual(arm["gain_pct"], 20.0, places=6)
            self.assertEqual(arm["verdict"], "PASS")
            self.assertIn("METRIC gain_pct_sglang_accel=", proc.stdout)

    def test_reference_column_is_rendered(self):
        # A gain_pct is unreadable without the arm it was taken against, now
        # that not every row shares one reference.
        with tempfile.TemporaryDirectory() as tmp:
            proc = self._run(tmp)
            self.assertIn("vs", proc.stdout)
            row = [ln for ln in proc.stdout.splitlines()
                   if ln.startswith("sglang_accel ")]
            self.assertTrue(row, proc.stdout)
            self.assertIn("sglang", row[0])


class TestLongContextPairing(unittest.TestCase):
    """A 99.5%-prefill cell published alone measures the phase the wedge wins
    and suppresses the phase it does not (`bench_frontier.py` was written to
    refuse exactly that reading). `WORKLOAD_SHAPES["chat50k"]` states the rule
    in prose; these tests are the enforcement."""

    def _cell(self, inp, out, engine="sglang"):
        return {"engine": engine, "input_len_actual_mean": inp,
                "output_len": out}

    def test_classifier_reads_the_shapes(self):
        # chat50k 50000/256 = 195:1; decode-heavy 130/1024 = 0.13:1, 89% gen.
        ratio, gen = sg.cell_shape(self._cell(50000, 256))
        self.assertGreater(ratio, 32.0)
        self.assertLess(gen, 0.05)
        ratio, gen = sg.cell_shape(self._cell(130, 1024))
        self.assertLess(ratio, 1.0)
        self.assertGreater(gen, 0.5)

    def test_ordinary_sets_are_unaffected(self):
        # medium (1100/256) is neither long-context nor a decode companion;
        # a set of them must pair trivially, or every historical dispatch
        # would start failing.
        paired, reason = sg.long_context_pairing(
            [self._cell(1100, 256), self._cell(1100, 256, "vllm")])
        self.assertTrue(paired)
        self.assertEqual(reason, "")

    def test_chat50k_alone_is_unpaired(self):
        paired, reason = sg.long_context_pairing(
            [self._cell(50000, 256), self._cell(50000, 256, "vllm")])
        self.assertFalse(paired)
        self.assertIn("decode-dominant", reason)
        self.assertIn("dispatch a decode-heavy cell", reason)

    def test_chat50k_with_a_decode_companion_pairs(self):
        paired, reason = sg.long_context_pairing(
            [self._cell(50000, 256), self._cell(130, 1024)])
        self.assertTrue(paired)
        self.assertIn("paired with", reason)

    def test_truncated_prompts_are_read_as_what_ran(self):
        # A cell that REQUESTED 50K but ran 4K (context clamp) is not a
        # long-context cell, and must not demand a companion.
        rec = {"engine": "sglang", "input_len_min": 49000,
               "input_len_max": 51000, "input_len_actual_mean": 4000,
               "output_len": 256}
        paired, _ = sg.long_context_pairing([rec])
        self.assertTrue(paired)

    def test_end_to_end_unpaired_withholds_the_verdict(self):
        import subprocess
        with tempfile.TemporaryDirectory() as tmp:
            for engine, gen in (("vllm", 1000.0), ("sglang", 2000.0),
                                ("sglang_accel_fp8", 2400.0)):
                (Path(tmp) / f"versus_{engine}.json").write_text(json.dumps({
                    "engine": engine, "gen_tok_s": gen,
                    "gen_tok_s_usage": gen, "completion_tokens": 1000,
                    "usage_completion_tokens": 1000, "usage_coverage": 1.0,
                    "completed": 10, "errors": 0,
                    "input_len_actual_mean": 50000, "output_len": 256,
                }))
            proc = subprocess.run(
                [sys.executable, str(SCORE_GAINS), "--results-dir", tmp,
                 "--json-out", str(Path(tmp) / "out.json")],
                capture_output=True, text=True)
            self.assertIn("UNPAIRED", proc.stdout)
            self.assertIn("METRIC min_gain_pct=nan", proc.stdout)
            self.assertIn("METRIC long_context_paired=0", proc.stdout)
            summary = json.loads((Path(tmp) / "out.json").read_text())
            self.assertFalse(summary["long_context_paired"])
            # The arm that WOULD have passed (+20%) gets no verdict.
            self.assertEqual(summary["engines"]["sglang_accel"]["verdict"],
                             "UNPAIRED")
            self.assertNotEqual(proc.returncode, 0,
                                "an unrankable set must not exit green")

    def test_end_to_end_paired_set_is_judged_normally(self):
        import subprocess
        with tempfile.TemporaryDirectory() as tmp:
            cells = [("vllm", 1000.0, 50000, 256),
                     ("sglang", 2000.0, 50000, 256),
                     ("sglang_accel_fp8", 2400.0, 50000, 256),
                     ("sglang", 900.0, 130, 1024),
                     ("sglang_accel_fp8", 1100.0, 130, 1024)]
            for i, (engine, gen, inp, out) in enumerate(cells):
                (Path(tmp) / f"versus_{engine}_{i}.json").write_text(json.dumps({
                    "engine": engine, "gen_tok_s": gen,
                    "gen_tok_s_usage": gen, "completion_tokens": 1000,
                    "usage_completion_tokens": 1000, "usage_coverage": 1.0,
                    "completed": 10, "errors": 0,
                    "input_len_actual_mean": inp, "output_len": out,
                }))
            proc = subprocess.run(
                [sys.executable, str(SCORE_GAINS), "--results-dir", tmp,
                 "--json-out", str(Path(tmp) / "out.json")],
                capture_output=True, text=True)
            self.assertNotIn("UNPAIRED", proc.stdout)
            self.assertIn("METRIC long_context_paired=1", proc.stdout)
            summary = json.loads((Path(tmp) / "out.json").read_text())
            self.assertTrue(summary["long_context_paired"])
            self.assertNotEqual(
                summary["engines"]["sglang_accel"]["verdict"], "UNPAIRED")


if __name__ == "__main__":
    unittest.main()
