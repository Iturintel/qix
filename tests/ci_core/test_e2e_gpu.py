"""Tier B end-to-end GPU determinism test.

This test is skip-gated on a real (non-stub) CUDA device. On the standard
GPU-less CI runner it is skipped, not failed, so it never blocks the gate.

The `from tnd import LLM, SamplingParams` import is deliberately deferred
inside the test body. `tnd.LLM` is a lazy attribute in tnd/__init__.py
whose import chain pulls in `transformers` at module load. The CI runner
doesn't install transformers (it's a heavy dep, irrelevant on a CPU-only
gate), so importing LLM at module-top would crash pytest collection on
this file even when the test would just skip. Keeping the import inside
the gated function lets the skip work cleanly.
"""

import os
import sys

import pytest


def _gpu_available():
    """Detect a real, non-stub CUDA device.

    Returns False whenever any of the following is true:
      - TND_FORCE_CUDA=ON or TND_FALLBACK=1 (operator override)
      - torch is unavailable
      - torch.cuda.is_available() reports False
      - trivial device allocation fails (stub-only libcuda)
    """
    if os.environ.get("TND_FORCE_CUDA") == "ON" or os.environ.get("TND_FALLBACK") == "1":
        return False

    try:
        import torch
    except ImportError:
        return False

    if not torch.cuda.is_available():
        return False

    try:
        _ = torch.zeros(1, device="cuda")
        return True
    except RuntimeError as e:
        msg = str(e).lower()
        if "stub" in msg or "initialization error" in msg or "no cuda" in msg:
            return False
        raise


@pytest.mark.skipif(not _gpu_available(), reason="Requires a functional GPU device, not a stub")
def test_e2e_gpu_generation_determinism():
    """Generates text end-to-end on a real GPU and asserts byte-identical output across runs."""
    # Deferred imports: see module docstring for the transformers/lazy-chain
    # rationale. We only reach this line on real hardware.
    from tnd import LLM, SamplingParams

    model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    prompt = "The capital of France is"

    llm = LLM(model_name)
    sampling_params = SamplingParams(temperature=0.0, max_new_tokens=32, seed=42)

    outputs1 = llm.generate([prompt], sampling_params)
    text1 = outputs1[0].outputs[0].text

    outputs2 = llm.generate([prompt], sampling_params)
    text2 = outputs2[0].outputs[0].text

    assert len(text1) > 0, "Generated text is empty"
    assert text1 == text2, (
        f"Generation is non-deterministic.\nRun 1: {text1!r}\nRun 2: {text2!r}"
    )
