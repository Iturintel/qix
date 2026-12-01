"""GPU race test: a mixed step with verify rows, split over two streams, gives
what the unsplit step gives (S1 of
the MTP mixed-step two-stream work).

WRITTEN, NOT RUN on the PC that wrote it (no CUDA graphs, no FlashInfer there).
Run it on the B300.

THE RUN. The dummy V4 checkpoint (`scripts/make_dummy_v4.py`: hidden 512, head dim
512, the real storage formats) served through the `LLM` API with MTP on, real
CUDA graphs (decode, verify, prefill) and the real streams. 64 prompts into 8
request slots: prompts keep arriving while others generate, so most steps are
mixed steps with verify rows. Two engines run the same prompts, greedy, 48 tokens
each: ``TND_MTP_OVERLAP=0`` (every such step whole) and ``=1`` (split). The token
ids must be equal; the split engine must have taken the split on at least 50
steps with verify rows (about 250 steps are run).

TWO VARIANTS, to tell a FlashInfer MoE workspace race apart:

  * ``gemv``: ``TND_V4_MOE_KERNEL=gemv`` pins the experts (the MTP block's
    included) to TND's own kernel, so the only FlashInfer workspace the two halves
    could share is the sparse-decode one, which has a set per graph family now
    (`v4_fi_sparse_decode.capture_family`).
  * ``flashinfer``: the default expert route on a B300 (FlashInfer's fused MoE).
    The MTP block's FFN is not on the Mega MoE kernels, so it runs FlashInfer's
    fused MoE in the prefill graph and in the verify graph; whether that kernel
    keeps a workspace two streams could share was not read.

  A mismatch only in the ``flashinfer`` variant points at FlashInfer's MoE
  workspace. A mismatch in both points elsewhere (the cut, the join, a store the
  two halves share). A mismatch rate that varies run to run is a race; the
  printout says which prompts and at which token they part.

    python3 -m pytest tests/test_v4_mtp_split_gpu.py -v -s
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(_REPO, "python"))
sys.path.insert(0, os.path.join(_REPO, "scripts"))

import torch  # noqa: E402

N_PROMPTS, N_TOKENS, MIN_SPLITS = 64, 48, 50


def _ready() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        import triton  # noqa: F401
        import tnd._paged_core  # noqa: F401
    except ImportError:
        return False
    return True


def _prompts():
    return [("abcdefg"[i % 7] + " the quick brown fox " * (2 + i % 9))[:40 + 13 * (i % 7)]
            for i in range(N_PROMPTS)]


def _generate(model_dir: str, env: dict):
    """Token ids per prompt, and how many split steps carried verify rows."""
    from tnd import LLM, SamplingParams
    from tnd.model_runner import GenerationModelRunner
    import make_dummy_v4 as D
    k = D.KNOBS
    real = GenerationModelRunner._forward_overlap
    splits = []

    def counted(self, batch, *a, **kw):
        splits.append(int(batch.get("num_spec_rows", 0) or 0) > 0)
        return real(self, batch, *a, **kw)
    # The engine is built as a user builds it: `LLM(mtp_speculative=True)` turns the split
    # off unless TND_MTP_OVERLAP=1 (`tnd.config.set_mtp_env`), so the flag alone decides.
    with mock.patch.dict(os.environ, env), \
            mock.patch.object(GenerationModelRunner, "_forward_overlap", counted):
        llm = LLM(model_dir, dtype="bfloat16", device="cuda", block_size=k["block_size"],
                  max_num_seqs=k["max_num_seqs"], max_num_batched_tokens=k["max_prefill_tokens"],
                  max_prefill_tokens=k["max_prefill_tokens"],
                  max_blocks_per_seq=k["max_model_len"] // k["block_size"],
                  enable_prefix_caching=False, mtp_speculative=True)
        sp = SamplingParams(temperature=0.0, max_new_tokens=N_TOKENS, logprobs=1, ignore_eos=True)
        # The worker's raw output ids (TND_EXPOSE_OUTPUT_TOKENS=1, worker.py), not the
        # logprobs list: under MTP it holds 0-1 entries per request, and the two arms would
        # compare near-empty lists (found on a B300, 2026-11-12).
        os.environ["TND_EXPOSE_OUTPUT_TOKENS"] = "1"
        fut = llm._worker.submit(_prompts(), sp)
        fut.result()
        ids = [[int(t) for t in (x or [])] for x in fut._tnd_output_token_ids]
        # Free this engine before the next arm builds its own: the worker thread holds
        # it until `close`, and the KV pool is sized from the memory the driver sees
        # free (on a B300 the flow, with four engines alive, left three at the
        # 512-block floor; this test did not measure its own pools). `D.release_gpu`
        # also clears `v4_mhc_fused._F32`, a workaround for an engine defect
        # (`D.clear_engine_caches`): this file builds eight engines in one process.
        llm.close()
        del llm
        D.release_gpu()
    print(f"  token counts per prompt (min/max): {min(map(len, ids))}/{max(map(len, ids))}, "
          f"split steps with verify rows: {sum(splits)} of {len(splits)} splits")
    return ids, sum(splits)


@unittest.skipUnless(_ready(), "needs CUDA, Triton and the C++ core")
class SplitEqualsWholeGpuTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        import make_dummy_v4 as D
        cls._dir = tempfile.TemporaryDirectory()
        D.write(cls._dir.name)

    @classmethod
    def tearDownClass(cls):
        cls._dir.cleanup()

    def _variant(self, kernel_env: dict):
        base = {"TND_OVERLAP_MODE": "1", **kernel_env}
        whole, n0 = _generate(self._dir.name, {**base, "TND_MTP_OVERLAP": "0"})
        split, n1 = _generate(self._dir.name, {**base, "TND_MTP_OVERLAP": "1"})
        self.assertEqual(0, n0, "the flag off never splits a verify step")
        self.assertGreaterEqual(n1, MIN_SPLITS, f"only {n1} split steps with verify rows")
        bad = [(i, next((j for j, (a, b) in enumerate(zip(w, s)) if a != b), min(len(w), len(s))))
               for i, (w, s) in enumerate(zip(whole, split)) if w != s]
        print(f"{kernel_env or 'flashinfer'}: {n1} split verify steps, "
              f"{len(bad)} of {N_PROMPTS} prompts differ (prompt, first token): {bad[:10]}")
        self.assertEqual([], bad)

    def _noise(self, kernel_env: dict):
        # The noise floor: two runs with the flag off must give the same tokens.
        base = {"TND_OVERLAP_MODE": "1", "TND_MTP_OVERLAP": "0", **kernel_env}
        a, _ = _generate(self._dir.name, base)
        b, _ = _generate(self._dir.name, base)
        bad = [(i, next((j for j, (x, y) in enumerate(zip(u, v)) if x != y), min(len(u), len(v))))
               for i, (u, v) in enumerate(zip(a, b)) if u != v]
        print(f"NOISE {kernel_env or 'flashinfer'}: {len(bad)} of {N_PROMPTS} prompts differ "
              f"between two flag-off runs (prompt, first token): {bad[:10]}")
        self.assertEqual([], bad)

    def test_noise_gemv(self):
        self._noise({"TND_V4_MOE_KERNEL": "gemv"})

    def test_noise_flashinfer(self):
        self._noise({})

    def test_gemv_experts(self):
        self._variant({"TND_V4_MOE_KERNEL": "gemv"})

    def test_flashinfer_experts(self):
        self._variant({})


if __name__ == "__main__":
    unittest.main(verbosity=2)
