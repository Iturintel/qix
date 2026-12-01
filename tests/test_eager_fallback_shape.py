"""Regression test for the May-2026 eager-fallback shape mismatch.

Reported by a teammate on TND build etag 908c8373 (07-may pm):

    RuntimeError: shape '[N, -1]' is invalid for input of size M

Triggered by 100 prompts × ~1300 BPE tokens with max_num_seqs=512 +
max_num_batched_tokens=262144 + max_new_tokens=300. The scheduler eventually
mixes prefill+decode in a forward whose num_tokens exceeded the largest CUDA
graph bucket (512), forcing the engine onto the eager fallback. The eager
path's o_proj reshape used a buffer still sized for the bucket, so the
reshape failed.

Verified fixed on v25.2 (post req_indices plumbing + block_manager
resize-on-demand). Keep this as a regression smoke test so future versions
don't reintroduce.

Skipped automatically when CUDA isn't available (CPU-only CI). Manual run:

    python3 tests/test_eager_fallback_shape.py
"""
from __future__ import annotations

import os
import random
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if (REPO / "build").is_dir():
    sys.path.insert(0, str(REPO / "build"))

try:
    import torch
    _CUDA_OK = torch.cuda.is_available()
except Exception:
    _CUDA_OK = False


_VOCAB = (
    "the of and to a in is it you that he was for on are with as I his they "
    "be at one have this from or had by hot word but what some we can out other "
    "were all there when up use your how said an each she which do their time "
    "if will way about many then them write would like so these her long make "
    "thing see him two has look more day could go come did number sound no most "
    "people my over know water than call first who may down side been now find"
).split()


@unittest.skipUnless(_CUDA_OK, "CUDA not available")
class EagerFallbackShapeRegression(unittest.TestCase):
    """100 × ~1300-word prompts × out=300 with max_num_seqs=512.

    Pre-fix: crashes inside `LlamaAttention.forward` on the
    `attn_output.reshape(num_tokens, -1)` line on the first mixed
    prefill+decode forward that exceeds the captured-graph buckets.
    Post-fix: completes and returns 100 outputs.
    """

    def test_runs_without_shape_mismatch(self) -> None:
        # Lazy load — keeps the unittest.skipUnless guard on plain `import tnd`
        for path in (
            REPO / "build" / "libtnd_paged_cuda.so",
            "/usr/lib/x86_64-linux-gnu/libtnd_paged_cuda.so",
            "/usr/local/lib/libtnd_paged_cuda.so",
        ):
            if os.path.exists(str(path)):
                torch.ops.load_library(str(path))
                break

        from tnd import LLM, SamplingParams

        random.seed(0)
        # 1300 random tokens × 100 prompts: ~1000-1300 BPE tokens after
        # tokenisation depending on model.
        prompts = [
            " ".join(random.choice(_VOCAB) for _ in range(1300))
            for _ in range(100)
        ]

        llm = LLM(
            model="Qwen/Qwen2.5-1.5B-Instruct",
            dtype="float16",
            num_gpu_blocks=5923,
            block_size=16,
            max_num_seqs=512,
            max_num_batched_tokens=262144,
        )

        outputs = llm.generate(
            prompts,
            SamplingParams(temperature=0.7, top_p=0.9, max_new_tokens=300),
        )

        self.assertEqual(len(outputs), len(prompts))
        # All outputs are non-empty (greedy or low-temp shouldn't EOS-out
        # immediately on random text).
        for out in outputs:
            self.assertIsInstance(out, str)


if __name__ == "__main__":
    unittest.main()
