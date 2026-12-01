"""MTP speculation against the REAL prefix cache (H1 of the 2026-11-13 read),
through the `LLM` API on the dummy checkpoint (`scripts/make_dummy_v4.py`).

WRITTEN, NOT RUN where it was written: it needs CUDA, the compiled core and
`transformers`. Skips otherwise.

THE CASE. Request C (128 tokens, one full block) is served cold, so its block
enters the prefix cache. Then every request slot's reject flag is set, as a
request whose last draft was rejected leaves it. Request B is C's prompt plus one
token: the cache covers 128 of its 129 tokens, so its first row is ONE token at
position 128 on a reused slot (tests/test_mtp_scheduler_rows.py shows the batch).
B's greedy tokens must equal B's tokens on an engine where the flags are clear.
The test also checks that the case was reached: B is 129 tokens and exactly one
block of it came from the cache, so its first row was one token.
Without `V4ForCausalLM._clear_admitted_reject` B's first row would carry the
previous owner's shadow into its own block, and entry 32 (ratio 4) would be
wrong; B attends it from position 132 on.

NOT HERE: the H2 case (an accepted draft cut at EOS while the request keeps
running) needs the C++ serve loop's ``min_tokens`` floor, which the `LLM` API does
not have; tests/test_v4_mtp_reject_flag.py drives that case through
`serve._step_finisher` on the CPU.

    python3 -m pytest tests/test_v4_mtp_prefix_cache_spec_gpu.py -v -s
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

C_PROMPT = "0123456789" * 12 + "01234567"          # 128 single-byte tokens: one block
B_PROMPT = C_PROMPT + "9"                           # 129: the cache covers all but one


def _ready() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        import transformers  # noqa: F401
        import tnd._paged_core  # noqa: F401
    except ImportError:
        return False
    return True


def _raw_tokens(llm, prompt: str, sp) -> list:
    """The worker's raw output ids for one prompt. Not the logprobs list: under
    MTP it holds 0-1 entries per request (benchmarks/v4_dummy_flow.py, found on
    a B300 on 2026-11-12), so two arms would compare near-empty lists."""
    fut = llm._worker.submit([prompt], sp)
    fut.result()
    return [int(t) for t in (fut._tnd_output_token_ids[0] or [])]


def _b_tokens(model_dir: str, dirty: bool) -> tuple:
    """``(B's tokens, B's prompt length, cache blocks B hit)``."""
    from tnd import LLM, SamplingParams
    import make_dummy_v4 as D
    k = D.KNOBS
    with mock.patch.dict(os.environ, {"TND_V4_MOE_KERNEL": "gemv",
                                      "TND_EXPOSE_OUTPUT_TOKENS": "1"}):
        llm = LLM(model_dir, dtype="bfloat16", device="cuda", block_size=k["block_size"],
                  max_num_seqs=k["max_num_seqs"], max_num_batched_tokens=k["max_prefill_tokens"],
                  max_prefill_tokens=k["max_prefill_tokens"],
                  max_blocks_per_seq=k["max_model_len"] // k["block_size"],
                  enable_prefix_caching=True, mtp_speculative=True)
        # no logprobs: asking for them turns the graphed decode path off, and
        # the tokens are read from the worker's raw ids (`_raw_tokens`)
        sp = SamplingParams(temperature=0.0, max_new_tokens=32, ignore_eos=True)
        _raw_tokens(llm, C_PROMPT, sp)
        # the store is an inference tensor (made inside the runner's forward)
        with torch.inference_mode():
            llm.runner.model._spec_reject.fill_(1 if dirty else 0)
        before = llm.engine.prefix_cache_stats()["hits"]
        toks = _raw_tokens(llm, B_PROMPT, sp)
        hits = llm.engine.prefix_cache_stats()["hits"] - before
        n_prompt = len(llm.tokenizer.encode(B_PROMPT))
        llm.close()             # stops the worker; the second arm needs the GPU
        del llm
        D.release_gpu()         # gc, the engine-defect `_F32` clear, the allocator cache
    return toks, n_prompt, hits


@unittest.skipUnless(_ready(), "needs CUDA, the compiled core and transformers")
class PrefixCacheSlotReuseGpuTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        import make_dummy_v4 as D
        cls._dir = tempfile.TemporaryDirectory()
        D.write(cls._dir.name)

    @classmethod
    def tearDownClass(cls):
        cls._dir.cleanup()

    def test_a_dirty_slot_gives_b_the_clean_slot_s_tokens(self):
        import make_dummy_v4 as D
        clean, _, _ = _b_tokens(self._dir.name, dirty=False)
        dirty, n_prompt, hits = _b_tokens(self._dir.name, dirty=True)
        print(f"B clean {clean[:12]}... dirty {dirty[:12]}... prompt {n_prompt} hits {hits}")
        # the case was reached: one cached block, one token left for B's first row
        self.assertEqual(D.KNOBS["block_size"] + 1, n_prompt, "B is one block plus one token")
        self.assertEqual(1, hits, "B's first block came from the prefix cache")
        # Not 32: `ignore_eos` is not honoured under MTP on the LLM worker (open,
        # docs/speculative/suggestions.md), so B may stop early. Entry 32 is
        # attended from position 132 on, the 4th generated token.
        self.assertGreater(len(clean), 4)
        self.assertEqual(clean, dirty)


if __name__ == "__main__":
    unittest.main(verbosity=2)
