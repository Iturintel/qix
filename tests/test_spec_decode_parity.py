"""Spec-decode S5 GATE — greedy spec-decode is token-IDENTICAL to plain greedy.

This is the acceptance test for increment S5 (end-to-end propose -> verify ->
accept). Under greedy decoding, two-model speculative decoding is exactly
LOSSLESS: every emitted token is the target model's greedy argmax at its
position (accepted drafts only when ``d[j] == t[j]``; the recovered token on a
mismatch is ``t[accepted]`` = the target argmax; the bonus is ``t[K]``). So the
output token ids generated WITH spec-decode must equal, token for token, the
output token ids generated WITHOUT spec-decode for the same prompts.

The test builds two ``LLM`` instances over the SAME target model
(TinyLlama-1.1B), one with a Qwen2.5-0.5B draft model and one without, runs
greedy generation (``temperature=0``) on a fixed set of prompts, and asserts the
raw output token id streams are identical. It also reports the mean accepted
length (must be > 0 — drafts are actually being accepted, proving the path is
live and not silently degrading to plain decode every step).

Raw output token ids are captured via the ``TND_EXPOSE_OUTPUT_TOKENS=1`` worker
hook (the public API returns decoded text, which loses the exact token stream).

GPU-gated. Run on sapir-dev:
  TND_EXPOSE_OUTPUT_TOKENS=1 PYTHONPATH=~/Inference/build_t28 \
    python -m pytest tests/test_spec_decode_parity.py -v -s
"""

import os
import sys
import unittest

# Resolve `tnd` (with the compiled `_paged_core` .so) from the active build dir,
# exactly like test_spec_ragged.py. The build dir holds a COMPLETE `tnd/`
# package (POST_BUILD copies every .py next to the .so), so we must NOT also
# prepend the source `python/` tree (that would shadow the .so-bearing copy).
_here = os.path.dirname(__file__)
_build_dir = None
for _cand in (os.environ.get("TND_BUILD_DIR"), "build_t28", "build"):
    if not _cand:
        continue
    _p = _cand if os.path.isabs(_cand) else os.path.join(_here, "..", _cand)
    if os.path.isdir(_p) and os.path.isdir(os.path.join(_p, "tnd")):
        _build_dir = _p
        break
if _build_dir is not None:
    sys.path.insert(0, _build_dir)
else:
    sys.path.insert(0, os.path.join(_here, "..", "python"))


def _have_cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


# Two-model speculative decoding REQUIRES a shared tokenizer/vocabulary: the
# acceptance rule compares the draft token id d[j] to the target argmax t[j], so
# both models must speak the same token space, and a draft token must be a valid
# input id for the target embedding. TinyLlama (Llama-2 tokenizer, vocab 32000)
# and Qwen2.5 (Qwen tokenizer, vocab 151665) are INCOMPATIBLE — a Qwen draft id
# is out-of-range for TinyLlama's embedding (device-side assert) and meaningless
# under the greedy d==t rule. The canonical vLLM same-family setup is a small
# draft + larger target sharing one tokenizer: Qwen2.5-0.5B draft for a
# Qwen2.5-1.5B target. Override via env to test other compatible pairs.
TARGET_MODEL = os.environ.get("TND_PARITY_TARGET", "Qwen/Qwen2.5-1.5B-Instruct")
DRAFT_MODEL = os.environ.get("TND_PARITY_DRAFT", "Qwen/Qwen2.5-0.5B-Instruct")
K = int(os.environ.get("TND_PARITY_K", "4"))

PROMPTS = [
    "The capital of France is",
    "Once upon a time, there was a",
    "import numpy as np\n# compute the mean of an array\n",
    "Q: What is 2 + 2?\nA:",
]
MAX_NEW = int(os.environ.get("TND_PARITY_MAX_NEW", "48"))


@unittest.skipUnless(_have_cuda(), "spec-decode parity needs a CUDA GPU")
class TestSpecDecodeParity(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        os.environ["TND_EXPOSE_OUTPUT_TOKENS"] = "1"

    def _gen_each(self, llm, prompts):
        """Greedy-generate each prompt as its OWN submission; return token ids.

        One prompt per submission so the comparison is per-request (the
        greedy-lossless contract is per request). Uses the
        TND_EXPOSE_OUTPUT_TOKENS hook which stashes the raw output token ids on
        the submission Future.
        """
        from tnd import SamplingParams
        params = SamplingParams(temperature=0, max_new_tokens=MAX_NEW)
        out = []
        for p in prompts:
            fut = llm.submit([p], params)
            fut.result()
            ids = getattr(fut, "_tnd_output_token_ids", None)
            self.assertIsNotNone(ids, "TND_EXPOSE_OUTPUT_TOKENS hook missing")
            out.append(ids[0])
        return out

    def _first_divergence(self, base_ids, spec_ids):
        for pi in range(len(base_ids)):
            b, s = base_ids[pi], spec_ids[pi]
            n = min(len(b), len(s))
            for pos in range(n):
                if b[pos] != s[pos]:
                    return (pi, pos, s[pos], b[pos])
            if len(b) != len(s):
                return (pi, n, f"len(spec)={len(s)}", f"len(base)={len(b)}")
        return None

    # ------------------------------------------------------------------
    # THE GATE: greedy spec-decode is token-IDENTICAL to plain greedy, per
    # request. CUDA graphs are disabled on BOTH runs — spec-decode forces the
    # verify forward EAGER (S4), while plain decode would otherwise use the
    # captured graph, and graph-decode vs eager attention are NOT numerically
    # identical in fp16 (an independent, pre-existing difference: a plain graph
    # run and a plain eager run already diverge). Eager-vs-eager isolates the
    # spec greedy-lossless contract exactly.
    def test_greedy_spec_decode_is_token_identical(self):
        from tnd import LLM

        base = LLM(TARGET_MODEL, dtype="float16", num_gpu_blocks=2048,
                   block_size=16, max_num_seqs=8, enable_cuda_graph=False)
        try:
            base_ids = self._gen_each(base, PROMPTS)
        finally:
            base.close()

        spec = LLM(TARGET_MODEL, dtype="float16", num_gpu_blocks=2048,
                   block_size=16, max_num_seqs=8, enable_cuda_graph=False,
                   draft_model=DRAFT_MODEL, num_speculative_tokens=K)
        try:
            spec_ids = self._gen_each(spec, PROMPTS)
            worker = spec._worker
            steps = worker._spec_verify_steps
            accepted = worker._spec_accepted_tokens
            emitted = worker._spec_emitted_tokens
        finally:
            spec.close()

        mean_accept = (accepted / steps) if steps else 0.0
        mean_emitted = (emitted / steps) if steps else 0.0
        print(
            f"\n[spec-parity] verify_steps={steps} accepted_drafts={accepted} "
            f"emitted={emitted} mean_accepted_len={mean_accept:.3f} "
            f"mean_emitted_per_step={mean_emitted:.3f}"
        )

        div = self._first_divergence(base_ids, spec_ids)
        self.assertIsNone(
            div,
            msg=(
                "spec-decode greedy output diverged from plain greedy. "
                f"first divergence (prompt_idx, pos, spec_id, base_id) = {div}\n"
                f"  prompt: {PROMPTS[div[0]]!r}\n"
                f"  base ids : {base_ids[div[0]]}\n"
                f"  spec ids : {spec_ids[div[0]]}"
            ) if div is not None else "",
        )

        # Drafts were actually accepted (path is live, not degrading to plain
        # decode every step). mean_accepted_len > 0 is the speedup sanity check.
        self.assertGreater(steps, 0, "no verify steps ran — spec path inert")
        self.assertGreater(
            accepted, 0,
            "mean accepted length is 0 — no drafts accepted (output is still "
            "correct via target fallback but spec gives zero speedup)",
        )

    # ------------------------------------------------------------------
    # CONCURRENT multi-request spec-decode (FIXED). Previously the 2nd+ request
    # verifying in the same batched step diverged from plain greedy. Root cause
    # was a one-line index bug in the C++ batch assembler: write_block_table_row
    # was passed the dense schedule position (sched_idx) instead of the internal
    # request slot (sched.req_indices[sched_idx]) that req_entries_ is keyed by —
    # so a row was filled from another live request's blocks whenever a reorder
    # (verify rows are is_prefill) or slot recycling (a finished request) made the
    # two indices differ. Fixed in batch_assembler.cpp; this test now asserts the
    # concurrent batch is token-identical to per-request greedy.
    def test_concurrent_batched_spec_decode(self):
        from tnd import LLM

        base = LLM(TARGET_MODEL, dtype="float16", num_gpu_blocks=2048,
                   block_size=16, max_num_seqs=8, enable_cuda_graph=False)
        try:
            base_ids = self._gen_each(base, PROMPTS)
        finally:
            base.close()

        from tnd import SamplingParams
        spec = LLM(TARGET_MODEL, dtype="float16", num_gpu_blocks=2048,
                   block_size=16, max_num_seqs=8, enable_cuda_graph=False,
                   draft_model=DRAFT_MODEL, num_speculative_tokens=K)
        try:
            # ALL prompts in ONE submission -> concurrent batched verify.
            fut = spec.submit(PROMPTS,
                              SamplingParams(temperature=0, max_new_tokens=MAX_NEW))
            fut.result()
            spec_ids = getattr(fut, "_tnd_output_token_ids")
        finally:
            spec.close()

        div = self._first_divergence(base_ids, spec_ids)
        self.assertIsNone(div, msg=f"concurrent divergence: {div}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
