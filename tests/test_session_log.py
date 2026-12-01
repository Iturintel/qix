"""Tests for the JSONL session-log audit trail."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

# Add python directory to path
python_dir = os.path.join(os.path.dirname(__file__), '..', 'python')
sys.path.insert(0, python_dir)

from tnd import session_log  # noqa: E402
from tnd.config import CacheConfig, EngineConfig, SchedulerConfig  # noqa: E402
from tnd.sampler import SamplingParams  # noqa: E402


class _DirCtx:
    """Redirect session_log output to an isolated tempfile for the test."""

    def __enter__(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = Path(self._tmp.name) / "tnd_session.log"
        session_log.reset_for_test(self.path)
        return self

    def __exit__(self, *exc):
        session_log.reset_for_test(None)
        self._tmp.cleanup()
        # Reset env var leakage from any earlier test
        os.environ.pop("TND_SESSION_LOG", None)

    def lines(self):
        if not self.path.exists():
            return []
        with self.path.open("r", encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]


class TestSessionLog(unittest.TestCase):
    def test_disabled_is_noop(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["TND_SESSION_LOG"] = ""
            try:
                session_log.reset_for_test(None)
                session_log.log_engine_init(EngineConfig())
                # Nothing should have been written into tmp (or anywhere)
                self.assertEqual(list(Path(tmp).iterdir()), [])
            finally:
                os.environ.pop("TND_SESSION_LOG", None)
                session_log.reset_for_test(None)

    def test_engine_init_event_shape(self):
        with _DirCtx() as ctx:
            cfg = EngineConfig(
                cache=CacheConfig(num_gpu_blocks=128, block_size=16),
                scheduler=SchedulerConfig(max_num_seqs=8),
            )
            session_log.log_engine_init(cfg, free_blocks=128)
            lines = ctx.lines()
            self.assertEqual(len(lines), 1)
            rec = lines[0]
            self.assertEqual(rec["event"], "engine_init")
            self.assertEqual(rec["pid"], os.getpid())
            self.assertIn("ts", rec)
            self.assertIn("engine_config", rec)
            self.assertEqual(rec["engine_config"]["cache"]["num_gpu_blocks"], 128)
            self.assertEqual(rec["engine_config"]["scheduler"]["max_num_seqs"], 8)
            self.assertEqual(rec["free_blocks_at_init"], 128)
            self.assertIn("runtime", rec)
            self.assertIn("python", rec["runtime"])

    def test_runtime_block_is_one_shot(self):
        with _DirCtx() as ctx:
            session_log.log_engine_init(EngineConfig())
            session_log.log_engine_init(EngineConfig())
            lines = ctx.lines()
            self.assertEqual(len(lines), 2)
            self.assertIn("runtime", lines[0])
            self.assertNotIn("runtime", lines[1])

    def test_request_event_with_sampling_params(self):
        with _DirCtx() as ctx:
            params = SamplingParams(
                temperature=0.7,
                top_p=0.9,
                top_k=50,
                max_new_tokens=64,
                repetition_penalty=1.1,
                stop_token_ids=[2, 7],
            )
            session_log.log_request(
                request_id=42,
                num_prompt_tokens=128,
                max_new_tokens=64,
                task="generate",
                sampling_params=params,
                grammar=False,
            )
            recs = ctx.lines()
            self.assertEqual(len(recs), 1)
            rec = recs[0]
            self.assertEqual(rec["event"], "request")
            self.assertEqual(rec["request_id"], 42)
            self.assertEqual(rec["num_prompt_tokens"], 128)
            self.assertEqual(rec["task"], "generate")
            self.assertFalse(rec["grammar"])
            sp = rec["sampling_params"]
            self.assertAlmostEqual(sp["temperature"], 0.7)
            self.assertAlmostEqual(sp["top_p"], 0.9)
            self.assertEqual(sp["top_k"], 50)
            self.assertEqual(sp["repetition_penalty"], 1.1)
            self.assertEqual(sp["stop_token_ids"], [2, 7])

    def test_llm_init_event(self):
        with _DirCtx() as ctx:
            session_log.log_llm_init(
                model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                dtype="float16",
                device="cuda",
                extra={"num_gpu_blocks": 2048, "block_size": 16},
            )
            recs = ctx.lines()
            self.assertEqual(recs[0]["event"], "llm_init")
            self.assertEqual(recs[0]["model"], "TinyLlama/TinyLlama-1.1B-Chat-v1.0")
            self.assertEqual(recs[0]["dtype"], "float16")
            self.assertEqual(recs[0]["device"], "cuda")
            self.assertEqual(recs[0]["num_gpu_blocks"], 2048)

    def test_generate_summary_event(self):
        with _DirCtx() as ctx:
            session_log.log_generate_summary(
                num_prompts=16,
                duration_s=2.5,
                prompt_tokens=2048,
                output_tokens=512,
                sampling_params=SamplingParams(temperature=0.7, top_p=0.9, max_new_tokens=32),
            )
            rec = ctx.lines()[0]
            self.assertEqual(rec["event"], "generate_summary")
            self.assertEqual(rec["num_prompts"], 16)
            self.assertEqual(rec["prompt_tokens"], 2048)
            self.assertEqual(rec["output_tokens"], 512)
            self.assertAlmostEqual(rec["throughput_tok_per_s"], (2048 + 512) / 2.5, places=2)
            self.assertAlmostEqual(rec["gen_tok_per_s"], 512 / 2.5, places=2)
            self.assertEqual(rec["sampling_params"]["temperature"], 0.7)

    def test_never_raises_on_bad_path(self):
        """Logging must never crash the engine even if the path is unwritable."""
        bad = Path("/dev/null/tnd_session.log")  # ENOTDIR on POSIX
        session_log.reset_for_test(bad)
        try:
            session_log.log_engine_init(EngineConfig())  # must not raise
        finally:
            session_log.reset_for_test(None)


if __name__ == "__main__":
    unittest.main()
