"""gpt-oss attention sink and sliding window: the torch reference for G3a.

CPU only, no GPU, no skips. `tests/CORE_TESTS.txt` forbids a skip.

The sink is a learned logit per head. It joins the softmax denominator and gets no value vector.
FlashInfer's decode kernel has no sink argument on Hopper, so TND applies the sink afterwards as an
exact correction of the output. The correction needs the log-sum-exp of the scores, which FlashInfer
writes to `params.lse` (`csrc/attention/flashinfer_decode.cu:95` sets it to null today).

Base of FlashInfer's lse. FlashInfer scales the logits by log2(e) before the softmax
(`decode.cuh:908`, `params.sm_scale *= math::log2e`). Its running state is `m + log2(d)`
(`state.cuh:45`, `get_lse`). So the lse it writes is base 2:

    lse2 = log2(sum_i exp(s_i)) = lse_nat * log2(e)

The correction, with the sink logit `z` in natural units:

    out_sink = out_nosink * 1 / (1 + exp(z - lse_nat))
             = out_nosink * 1 / (1 + 2 ** (z * log2(e) - lse2))

The test builds the expected output by softmax over the scores with the sink appended. The result
must equal the output of `sink_correction`, which takes the base-2 lse that FlashInfer writes.
"""

from __future__ import annotations

import math
import unittest

import torch

LOG2E = 1.4426950408889634


def sink_correction(out: torch.Tensor, lse2: torch.Tensor, sink: torch.Tensor) -> torch.Tensor:
    """Scale `out` by 1 / (1 + 2 ** (sink * log2e - lse2)).

    `out` has shape [..., head_dim]. `lse2` and `sink` have shape [...]. `lse2` is the base-2
    log-sum-exp of the scores, as FlashInfer writes it. `sink` is the sink logit in natural units.
    A sink of -inf gives a factor of exactly 1.0, so `out` comes back bit-identical.
    """
    factor = 1.0 / (1.0 + torch.exp2(sink * LOG2E - lse2))
    return out * factor.unsqueeze(-1)


def windowed_scores_and_values(q, k, v, scale, window_left):
    """One query over one head. `q` [D], `k` and `v` [L, D]. Returns (scores, values) after the window.

    `window_left` follows FlashInfer: -1 means no window, w means the query sees keys at positions
    `[q_pos - w, q_pos]`. The query sits at the last position `L - 1`.
    """
    length = k.shape[0]
    scores = (k @ q) * scale
    if window_left >= 0:
        first_visible = max(0, (length - 1) - window_left)
        scores = scores[first_visible:]
        v = v[first_visible:]
    return scores, v


class SinkCorrectionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.gen = torch.Generator().manual_seed(7)
        self.dtype = torch.float64

    def _rand(self, *shape):
        return torch.randn(*shape, generator=self.gen, dtype=self.dtype)

    def test_the_correction_equals_a_softmax_with_the_sink_appended(self):
        """The sink joins the denominator and adds no value. That is the reference."""
        d, length = 64, 300
        q, k, v = self._rand(d), self._rand(length, d), self._rand(length, d)
        scale = 1.0 / math.sqrt(d)
        sink = torch.tensor(0.7, dtype=self.dtype)

        s = (k @ q) * scale
        with_sink = torch.softmax(torch.cat([s, sink.reshape(1)]), dim=0)
        expected = with_sink[:length] @ v

        lse_nat = torch.logsumexp(s, dim=0)
        lse2 = lse_nat * LOG2E
        nosink = torch.softmax(s, dim=0) @ v
        got = sink_correction(nosink.unsqueeze(0), lse2.reshape(1), sink.reshape(1)).squeeze(0)

        self.assertTrue(torch.allclose(got, expected, rtol=1e-12, atol=1e-12),
                        f"max abs diff {(got - expected).abs().max().item()}")

    def test_the_base_two_lse_is_the_one_flashinfer_writes(self):
        """lse2 is log2 of the natural-exp sum: `m + log2(d)` over log2e-scaled logits."""
        s = self._rand(128)
        m_log2 = (s * LOG2E).max()
        d_sum = torch.exp2(s * LOG2E - m_log2).sum()
        flashinfer_lse2 = m_log2 + torch.log2(d_sum)
        self.assertTrue(torch.allclose(flashinfer_lse2, torch.logsumexp(s, 0) * LOG2E,
                                       rtol=1e-12, atol=1e-12))

    def test_a_natural_base_lse_would_fail_the_correction(self):
        """Feeding the natural lse where the base-2 lse belongs changes the answer. This guards the unit."""
        d, length = 64, 200
        q, k, v = self._rand(d), self._rand(length, d), self._rand(length, d)
        s = (k @ q) / math.sqrt(d)
        sink = torch.tensor(0.3, dtype=self.dtype)
        nosink = (torch.softmax(s, dim=0) @ v).unsqueeze(0)
        right = sink_correction(nosink, (torch.logsumexp(s, 0) * LOG2E).reshape(1), sink.reshape(1))
        wrong = sink_correction(nosink, torch.logsumexp(s, 0).reshape(1), sink.reshape(1))
        self.assertFalse(torch.allclose(right, wrong, rtol=1e-6, atol=1e-9))

    def test_a_null_sink_is_bit_identical(self):
        """A sink of -inf gives factor 1.0 exactly, so the output matches today's bit for bit."""
        d, length = 64, 257
        q, k, v = self._rand(d), self._rand(length, d), self._rand(length, d)
        s = (k @ q) / math.sqrt(d)
        out = (torch.softmax(s, dim=0) @ v).unsqueeze(0)
        lse2 = (torch.logsumexp(s, 0) * LOG2E).reshape(1)
        null = sink_correction(out, lse2, torch.tensor([float("-inf")], dtype=self.dtype))
        self.assertTrue(torch.equal(null, out))

    def test_a_query_past_the_window_edge_sees_only_the_window(self):
        """With window_left = 127 the last query sees 128 keys: its own and 127 before it."""
        d, length, window = 64, 1000, 127
        q, k, v = self._rand(d), self._rand(length, d), self._rand(length, d)
        scale = 1.0 / math.sqrt(d)

        s_w, v_w = windowed_scores_and_values(q, k, v, scale, window)
        self.assertEqual(s_w.shape[0], window + 1)

        s_full = (k @ q) * scale
        expected = torch.softmax(s_full[length - 1 - window:], dim=0) @ v[length - 1 - window:]
        got = torch.softmax(s_w, dim=0) @ v_w
        self.assertTrue(torch.allclose(got, expected, rtol=1e-12, atol=1e-12))

        full = torch.softmax(s_full, dim=0) @ v
        self.assertFalse(torch.allclose(got, full, rtol=1e-6, atol=1e-9))

    def test_a_window_longer_than_the_context_keeps_every_key(self):
        """A prompt shorter than the window must see all of it. Nothing may be dropped."""
        d, length = 64, 50
        q, k, v = self._rand(d), self._rand(length, d), self._rand(length, d)
        s_w, v_w = windowed_scores_and_values(q, k, v, 1.0, 127)
        self.assertEqual(s_w.shape[0], length)
        self.assertTrue(torch.equal(v_w, v))

    def test_a_one_token_context_with_a_sink_is_well_defined(self):
        """Prefill of one token: the sink and the single key both enter. The output stays finite."""
        d = 64
        q, k, v = self._rand(d), self._rand(1, d), self._rand(1, d)
        s = (k @ q) / math.sqrt(d)
        out = (torch.softmax(s, dim=0) @ v).unsqueeze(0)
        lse2 = (torch.logsumexp(s, 0) * LOG2E).reshape(1)
        got = sink_correction(out, lse2, torch.tensor([0.5], dtype=self.dtype))
        self.assertTrue(torch.isfinite(got).all())
        expected = torch.softmax(torch.cat([s, torch.tensor([0.5], dtype=self.dtype)]), 0)[:1] @ v
        self.assertTrue(torch.allclose(got.squeeze(0), expected, rtol=1e-12, atol=1e-12))


if __name__ == "__main__":
    unittest.main()
