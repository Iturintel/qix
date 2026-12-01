"""Regression test for the concurrent-forward NaN crash.

The testing team reported (May-2026) that the TND parallel batch endpoint
crashed with::

    TensorCompare.cu:110: Assertion `probability tensor contains either
    `inf`, `nan` or element < 0` failed.

Identical signature on Llama-3.1-8B, Mistral-7B-v0.3, and Qwen2.5-7B.
Pattern: one clean 64-prompt batch at ~490 tok/s, then NaN crash on the
next batch. Suggests state leakage between batches.

Root cause: `kv_cache._flashinfer_runner` is a single shared instance.
Its `prepare()` writes to a shared workspace; concurrent `prepare()`
calls from multiple host threads overwrite each other's plan state, and
the per-layer `run_only()` reads back wrong-batch CSR → wrong-block
attention → NaN logits → multinomial asserts.

Fix (model_runner.py): `_forward_lock = threading.Lock()` wraps
`forward()` so concurrent threads serialize through the FI eager path.
This is a correctness backstop, not the recommended scaling architecture
— production servers should drive the engine from a single inference
thread that pulls requests from a queue.

Skipped automatically when CUDA isn't available.
"""
from __future__ import annotations

import sys
import threading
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


@unittest.skipUnless(_CUDA_OK, "CUDA not available")
class ConcurrentForwardNoNaN(unittest.TestCase):
    """Reproduces the team's failure mode at a small scale: 8 threads each
    running a 16-prompt generate() at temperature=0.7. Pre-fix this NaN'd
    within a few iterations; post-fix the threads serialize and complete."""

    def test_concurrent_forwards_dont_nan(self) -> None:
        from tnd import LLM, SamplingParams

        llm = LLM(
            model="Qwen/Qwen2.5-1.5B-Instruct",
            dtype="float16",
            num_gpu_blocks=4096, block_size=16, max_num_seqs=64,
            max_num_batched_tokens=16384, max_blocks_per_seq=128,
        )

        prompt = "Q: " + "Explain quantum computing. " * 30
        params = SamplingParams(
            temperature=0.7, top_p=0.9, max_new_tokens=64,
        )

        errors: list[Exception] = []
        completed = [0]
        completed_lock = threading.Lock()

        def worker(worker_id: int) -> None:
            try:
                for _ in range(3):
                    out = llm.generate([prompt] * 16, params)
                    self.assertEqual(len(out), 16)
                    for s in out:
                        self.assertIsInstance(s, str)
                with completed_lock:
                    completed[0] += 1
            except Exception as e:
                errors.append(e)

        # 8 parallel workers, each running 3 iterations of a 16-prompt batch.
        threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=300)

        self.assertEqual(len(errors), 0, f"concurrent generate() failed: {errors}")
        self.assertEqual(completed[0], 8)


if __name__ == "__main__":
    unittest.main()
