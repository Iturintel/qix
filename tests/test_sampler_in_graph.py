"""v25.7 — capture the sampler chain inside the CUDA graph.

Two test surfaces:

  (1) CPU equivalence: the body of ``CUDAGraphRunner._forward_and_sample_with_temp``
      is shape- and semantics-equivalent to ``Sampler.sample`` for the
      sampling cohorts we capture (rep_penalty == 1.0). This test runs the
      same op chain on CPU with seeded RNG and confirms the sampled token
      indices match.

  (2) GPU smoke: consecutive replays of the captured graph produce
      different token sequences. This is the load-bearing assertion that
      ``torch.multinomial``'s Philox state actually advances across
      ``CUDAGraph.replay()`` calls — if it did not, every decode step
      would emit the same token and the captured graph would be silently
      broken. Skipped on CPU.

The CUDA-graph capture itself can only be exercised on a real GPU; we
mark that test ``@unittest.skipUnless(torch.cuda.is_available())`` and
the user runs it as part of the A100 verification pass.
"""

from __future__ import annotations

import os
import sys
import unittest

import torch

python_dir = os.path.join(os.path.dirname(__file__), "..", "python")
sys.path.insert(0, python_dir)

from tnd.sampler import Sampler, SamplingParams  # noqa: E402


def _captured_chain_cpu(
    logits: torch.Tensor,
    temperature: float,
    top_p: float,
    top_k: int,
) -> torch.Tensor:
    """CPU reimplementation of the op chain captured in
    ``CUDAGraphRunner._forward_and_sample_with_temp`` (sampling cohort
    body, after the model forward). Mirrors the exact op order so the
    equivalence test catches any drift from ``Sampler.sample``."""
    logits_fp32 = logits.float()
    logits_fp32 = torch.nan_to_num(
        logits_fp32, nan=0.0, posinf=1e4, neginf=-1e4,
    )
    if temperature != 1.0:
        logits_fp32 = logits_fp32 / temperature
    probs = torch.softmax(logits_fp32, dim=-1)
    if top_k > 0:
        effective_k = min(top_k, probs.shape[-1])
        topk_vals, _ = torch.topk(probs, effective_k)
        threshold = topk_vals[:, -1:].clone()
        probs = torch.where(
            probs < threshold, torch.zeros_like(probs), probs,
        )
    if top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cumsum = torch.cumsum(sorted_probs, dim=-1)
        keep_mask = (cumsum - sorted_probs) <= top_p
        sorted_probs = torch.where(
            keep_mask, sorted_probs, torch.zeros_like(sorted_probs),
        )
        probs = torch.zeros_like(probs).scatter_(1, sorted_idx, sorted_probs)
    probs = probs / probs.sum(dim=-1, keepdim=True)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)


class TestCapturedSamplerChain(unittest.TestCase):
    """CPU equivalence to ``Sampler.sample`` for the cohorts the graph
    capture handles (rep_penalty == 1.0)."""

    def _seed(self, n: int = 0) -> None:
        torch.manual_seed(n)

    def _logits(self, bs: int = 4, vocab: int = 1024) -> torch.Tensor:
        return torch.randn(bs, vocab, dtype=torch.float32)

    def test_temperature_only(self):
        for T in (0.7, 1.0, 1.3):
            self._seed(7)
            logits = self._logits()
            params = SamplingParams(
                temperature=T, top_p=1.0, top_k=-1, max_new_tokens=1,
            )

            self._seed(42)
            ref, _ = Sampler.sample(logits.clone(), params)

            self._seed(42)
            got = _captured_chain_cpu(logits.clone(), T, 1.0, -1)

            self.assertTrue(
                torch.equal(ref, got),
                f"mismatch at T={T}: ref={ref.tolist()} got={got.tolist()}",
            )

    def test_top_p_only(self):
        for top_p in (0.5, 0.9, 0.99):
            self._seed(13)
            logits = self._logits()
            params = SamplingParams(
                temperature=0.7, top_p=top_p, top_k=-1, max_new_tokens=1,
            )

            self._seed(11)
            ref, _ = Sampler.sample(logits.clone(), params)

            self._seed(11)
            got = _captured_chain_cpu(logits.clone(), 0.7, top_p, -1)

            self.assertTrue(
                torch.equal(ref, got),
                f"mismatch at top_p={top_p}: ref={ref.tolist()} got={got.tolist()}",
            )

    def test_top_k_only(self):
        for top_k in (5, 50, 200):
            self._seed(19)
            logits = self._logits()
            params = SamplingParams(
                temperature=0.7, top_p=1.0, top_k=top_k, max_new_tokens=1,
            )

            self._seed(23)
            ref, _ = Sampler.sample(logits.clone(), params)

            self._seed(23)
            got = _captured_chain_cpu(logits.clone(), 0.7, 1.0, top_k)

            self.assertTrue(
                torch.equal(ref, got),
                f"mismatch at top_k={top_k}: ref={ref.tolist()} got={got.tolist()}",
            )

    def test_top_p_and_top_k(self):
        self._seed(29)
        logits = self._logits()
        params = SamplingParams(
            temperature=0.7, top_p=0.9, top_k=40, max_new_tokens=1,
        )

        self._seed(31)
        ref, _ = Sampler.sample(logits.clone(), params)

        self._seed(31)
        got = _captured_chain_cpu(logits.clone(), 0.7, 0.9, 40)

        self.assertTrue(torch.equal(ref, got))

    def test_client_params(self):
        """The exact params from querintizer.log in tnd-out200 / tnd-out1000."""
        self._seed(37)
        logits = self._logits(bs=8, vocab=151665)
        params = SamplingParams(
            temperature=0.7, top_p=0.9, top_k=-1, max_new_tokens=1,
        )

        self._seed(41)
        ref, _ = Sampler.sample(logits.clone(), params)

        self._seed(41)
        got = _captured_chain_cpu(logits.clone(), 0.7, 0.9, -1)

        self.assertTrue(torch.equal(ref, got))


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestRNGStateAdvancesAcrossReplays(unittest.TestCase):
    """Paranoia test: ``torch.multinomial`` is captured inside the CUDA
    graph. If Philox state did not advance per replay, every captured
    decode step would sample the same token. Confirm two consecutive
    replays produce different samples on the same logits.

    This is a tiny standalone graph — it does NOT exercise the full
    CUDAGraphRunner. The point is to prove RNG-in-graph works as we
    expect on the PyTorch + CUDA combo the project runs against.
    """

    def test_consecutive_replays_differ(self):
        bs, vocab = 4, 1024
        device = "cuda"
        torch.cuda.manual_seed(0)

        static_logits = torch.randn(bs, vocab, device=device)
        static_probs = torch.empty_like(static_logits)
        static_out = torch.empty(bs, dtype=torch.int64, device=device)

        def body():
            torch.softmax(static_logits, dim=-1, out=static_probs)
            sampled = torch.multinomial(static_probs, num_samples=1).squeeze(-1)
            static_out.copy_(sampled)

        # Warmup on a side stream (CUDA graph capture requirement).
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                body()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            body()

        g.replay()
        first = static_out.detach().clone()
        g.replay()
        second = static_out.detach().clone()

        self.assertFalse(
            torch.equal(first, second),
            f"RNG state did not advance: replay1={first.tolist()} "
            f"replay2={second.tolist()} — multinomial-in-graph is broken; "
            f"the captured sampler graph would emit the same token every "
            f"step. Block the v25.7 dispatch until this is resolved.",
        )


if __name__ == "__main__":
    unittest.main()
