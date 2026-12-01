"""Bug #2 regression: Sampler.sample() must not propagate inf/nan logits.

The crash in the field — `torch.multinomial` asserting at
`TensorCompare.cu:110: probability tensor contains either inf, nan or
element < 0` — fires when the model forward emits non-finite values in
the [B, V] logits tensor. This test simulates that by handing the
sampler crafted logits with NaN / +inf / -inf in some rows and verifying
that:

  * No assertion fires.
  * The returned tokens are valid in-vocab indices.
  * Greedy (T=0) is unaffected because argmax skips the sanitiser.
"""

from __future__ import annotations

import logging
import os
import sys
import unittest

import torch

python_dir = os.path.join(os.path.dirname(__file__), '..', 'python')
sys.path.insert(0, python_dir)

from tnd.sampler import Sampler, SamplingParams  # noqa: E402


class TestSamplerNaNGuard(unittest.TestCase):
    def _make_logits(self, bs: int = 4, vocab: int = 1024) -> torch.Tensor:
        return torch.randn(bs, vocab, dtype=torch.float32)

    def test_all_finite_sampling_is_unchanged(self):
        torch.manual_seed(0)
        logits = self._make_logits()
        params = SamplingParams(temperature=0.7, top_p=0.9, max_new_tokens=1)
        toks, _ = Sampler.sample(logits.clone(), params, output_token_ids=None)
        self.assertEqual(toks.shape, (logits.shape[0],))
        self.assertTrue(((toks >= 0) & (toks < logits.shape[1])).all())

    def test_nan_row_does_not_crash_sampling(self):
        torch.manual_seed(0)
        logits = self._make_logits()
        logits[1, :] = float("nan")  # whole row is NaN
        params = SamplingParams(temperature=0.7, top_p=0.9, max_new_tokens=1)
        toks, _ = Sampler.sample(logits, params, output_token_ids=None)
        self.assertEqual(toks.shape, (4,))
        self.assertTrue(((toks >= 0) & (toks < 1024)).all())

    def test_mixed_inf_nan_rows(self):
        torch.manual_seed(0)
        logits = self._make_logits()
        logits[0, 100] = float("inf")
        logits[2, 200] = float("-inf")
        logits[3, :] = float("nan")
        params = SamplingParams(temperature=0.7, top_p=0.9, top_k=50, max_new_tokens=1)
        toks, _ = Sampler.sample(logits, params, output_token_ids=None)
        self.assertEqual(toks.shape, (4,))
        self.assertTrue(((toks >= 0) & (toks < 1024)).all())

    def test_fp16_nan_row_does_not_crash(self):
        """fp16 logits with NaN must also survive sampling (the c6f3aa2
        fp32 cast happens before the sanitiser; both must compose)."""
        torch.manual_seed(0)
        logits = self._make_logits().half()
        logits[1, :] = float("nan")
        params = SamplingParams(temperature=0.7, top_p=0.9, max_new_tokens=1)
        toks, _ = Sampler.sample(logits, params, output_token_ids=None)
        self.assertEqual(toks.shape, (4,))
        self.assertTrue(((toks >= 0) & (toks < 1024)).all())

    def test_greedy_bypasses_sanitiser(self):
        """Greedy (T=0) is dtype-safe and skips the sanitiser by design.
        argmax over a row with a single +inf returns that index — verify
        we get the +inf column, not a random sanitised value."""
        torch.manual_seed(0)
        logits = self._make_logits()
        logits[0, 555] = float("inf")
        params = SamplingParams(temperature=0, top_p=1.0, max_new_tokens=1)
        toks, _ = Sampler.sample(logits, params, output_token_ids=None)
        self.assertEqual(int(toks[0].item()), 555)

    def test_warning_emitted_when_opted_in(self):
        """Default is off (no per-step host sync). The warning fires when
        the client opts in with TND_LOG_NONFINITE_LOGITS=1."""
        torch.manual_seed(0)
        logits = self._make_logits()
        logits[2, :] = float("nan")
        params = SamplingParams(temperature=0.7, top_p=0.9, max_new_tokens=1)
        os.environ["TND_LOG_NONFINITE_LOGITS"] = "1"
        try:
            with self.assertLogs("tnd.sampler", level="WARNING") as captured:
                Sampler.sample(logits, params, output_token_ids=None)
        finally:
            os.environ.pop("TND_LOG_NONFINITE_LOGITS", None)
        joined = " ".join(captured.output)
        self.assertIn("non-finite logits", joined)
        self.assertIn("sanitising", joined)

    def test_warning_silent_by_default(self):
        """Default is off so the hot path skips the .item() host sync.
        Sanitization still happens (covered by the other tests)."""
        torch.manual_seed(0)
        logits = self._make_logits()
        logits[2, :] = float("nan")
        params = SamplingParams(temperature=0.7, top_p=0.9, max_new_tokens=1)
        os.environ.pop("TND_LOG_NONFINITE_LOGITS", None)
        logger = logging.getLogger("tnd.sampler")
        with self.assertNoLogs(logger=logger, level="WARNING") if hasattr(self, "assertNoLogs") else _NullCtx():
            Sampler.sample(logits, params, output_token_ids=None)


class _NullCtx:
    """Backport: Python <3.10 lacks assertNoLogs. Skip the assertion there."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


if __name__ == "__main__":
    unittest.main()
