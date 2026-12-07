"""GPU race test: a mixed step with verify rows, split over two streams, gives
what the unsplit step gives (S1 of the MTP mixed-step two-stream work).

Since plan-2026-11-30 U8 an MTP mixed step takes the split by the MTP-off rule; no
flag turns it on or off. A whole arm is forced with ``TND_MIXED_ROUTE=whole`` (every
mixed step whole, `tnd.mixed_route.mixed_route_mode`), which keeps overlap mode on, so
both arms build the same workspaces and graphs.

WRITTEN, NOT RUN on the PC that wrote it (no CUDA graphs, no FlashInfer there).
Run it on a B300.

THE RUN. The dummy V4 checkpoint (`scripts/make_dummy_v4.py`: hidden 512, head dim
512, the real storage formats) served through the `LLM` API with MTP on, real
CUDA graphs (verify, prefill, chunk) and the real streams. 64 prompts into 8
request slots: prompts keep arriving while others generate, so most steps are
mixed steps with verify rows. Each engine runs the same prompts, greedy, 48 tokens
each. A split engine must have split at least 50 steps with verify rows (about 250
steps are run).

TWO CHECKS:

  * ``test_split_twice_*``: two engines on the serving default (ragged forward on,
    the static route rule) give the same token ids. This is the noise floor of the
    split itself: a mismatch here is a race between the two halves.
  * ``test_split_equals_whole_*``: ``TND_V4_RAGGED=0`` on both engines, one with
    ``TND_MIXED_ROUTE=whole``. Without the ragged forward the whole step runs the
    verify rows through the same per-kind verify forward the split's decode half runs,
    so the token ids must be equal. With the ragged forward on they need not be: it
    runs the verify rows with other kernels (about 1e-6 apart in fp32 on the CPU).

TWO KERNEL VARIANTS, to tell a FlashInfer MoE workspace race apart:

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

Each engine is closed in a ``finally``: an engine that fails keeps the GPU
otherwise, and the next engine fails at load.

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
GEMV = {"TND_V4_MOE_KERNEL": "gemv"}
PER_KIND = {"TND_V4_RAGGED": "0"}
WHOLE = {"TND_MIXED_ROUTE": "whole"}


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
        # A split counts when it carries a verify row. `num_spec_rows` also counts padded
        # rows, so read the verify mask.
        mask = self._spec_verify_mask(batch, int(batch.get("num_reqs", 0) or 0))
        splits.append(mask is not None and bool(mask[:int(batch["num_decodes"])].any()))
        return real(self, batch, *a, **kw)
    # The engine is built as a user builds it, `LLM(mtp_speculative=True)`. The patched
    # environment is restored on exit, `set_mtp_env`'s TND_V4_MTP included.
    with mock.patch.dict(os.environ, env), \
            mock.patch.object(GenerationModelRunner, "_forward_overlap", counted):
        # The worker's raw output ids (TND_EXPOSE_OUTPUT_TOKENS=1, worker.py), not the
        # logprobs list: under MTP it holds 0-1 entries per request, and the two arms would
        # compare near-empty lists (found on a B300, 2026-11-12).
        os.environ["TND_EXPOSE_OUTPUT_TOKENS"] = "1"
        llm = None
        try:
            llm = LLM(model_dir, dtype="bfloat16", device="cuda", block_size=k["block_size"],
                      max_num_seqs=k["max_num_seqs"],
                      max_num_batched_tokens=k["max_prefill_tokens"],
                      max_prefill_tokens=k["max_prefill_tokens"],
                      max_blocks_per_seq=k["max_model_len"] // k["block_size"],
                      enable_prefix_caching=False, mtp_speculative=True)
            sp = SamplingParams(temperature=0.0, max_new_tokens=N_TOKENS, logprobs=1,
                                ignore_eos=True)
            fut = llm._worker.submit(_prompts(), sp)
            fut.result()
            ids = [[int(t) for t in (x or [])] for x in fut._tnd_output_token_ids]
        finally:
            # Free this engine before the next one builds its own, also when it failed:
            # the worker thread holds it until `close`, and the KV pool is sized from the
            # memory the driver sees free. `D.release_gpu` also clears
            # `v4_mhc_fused._F32`, a workaround for an engine defect
            # (`D.clear_engine_caches`): this file builds eight engines in one process.
            if llm is not None:
                llm.close()
            del llm
            D.release_gpu()
    print(f"  token counts per prompt (min/max): {min(map(len, ids))}/{max(map(len, ids))}, "
          f"split steps with verify rows: {sum(splits)} of {len(splits)} splits")
    return ids, sum(splits)


def _parted(a, b):
    """``(prompt, first differing token)`` for every prompt whose ids differ."""
    return [(i, next((j for j, (x, y) in enumerate(zip(u, v)) if x != y), min(len(u), len(v))))
            for i, (u, v) in enumerate(zip(a, b)) if u != v]


@unittest.skipUnless(_ready(), "needs CUDA, Triton and the C++ core")
class SplitGpuTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        import make_dummy_v4 as D
        cls._dir = tempfile.TemporaryDirectory()
        D.write(cls._dir.name)

    @classmethod
    def tearDownClass(cls):
        cls._dir.cleanup()

    def _split_twice(self, kernel_env: dict):
        a, na = _generate(self._dir.name, dict(kernel_env))
        b, nb = _generate(self._dir.name, dict(kernel_env))
        for n in (na, nb):
            self.assertGreaterEqual(n, MIN_SPLITS, f"only {n} split steps with verify rows")
        bad = _parted(a, b)
        print(f"SPLIT TWICE {kernel_env or 'flashinfer'}: {len(bad)} of {N_PROMPTS} prompts "
              f"differ (prompt, first token): {bad[:10]}")
        self.assertEqual([], bad)

    def _split_equals_whole(self, kernel_env: dict):
        base = {**PER_KIND, **kernel_env}
        whole, n0 = _generate(self._dir.name, {**base, **WHOLE})
        split, n1 = _generate(self._dir.name, base)
        self.assertEqual(0, n0, "TND_MIXED_ROUTE=whole split a step")
        self.assertGreaterEqual(n1, MIN_SPLITS, f"only {n1} split steps with verify rows")
        bad = _parted(whole, split)
        print(f"{kernel_env or 'flashinfer'}: {n1} split verify steps, "
              f"{len(bad)} of {N_PROMPTS} prompts differ (prompt, first token): {bad[:10]}")
        self.assertEqual([], bad)

    def test_split_twice_gemv(self):
        self._split_twice(GEMV)

    def test_split_twice_flashinfer(self):
        self._split_twice({})

    def test_split_equals_whole_gemv(self):
        self._split_equals_whole(GEMV)

    def test_split_equals_whole_flashinfer(self):
        self._split_equals_whole({})


if __name__ == "__main__":
    unittest.main(verbosity=2)
