"""Spec-decode S3 round-trip: ragged ModelOutput through the engine pybind.

Exercises the S3 data path end-to-end at the Python boundary:
  - add_request(num_spec_tokens=K) reserves K+1 tokens per verify decode step
    (the +num_spec_tokens term added in S2's scheduler_core::schedule()).
  - feeding a FABRICATED ragged model_output (accepted_counts + CSR
    new_token_offsets + flat tokens) through the bound step() appends a
    VARIABLE number of real tokens per request and advances num_computed by
    accepted_counts[i] (= accepted+1), NOT the K+1 the request was scheduled
    for. This is the S2 ragged update_from_output, reached through the new
    S3 pybind args.

num_computed is observed indirectly via the next schedule's seq_lens, which the
batch assembler sets to num_computed + num_scheduled_tokens
(batch_assembler.cpp:78). No direct RequestState reader is exposed to Python.

Run on sapir-dev:
  PYTHONPATH=~/Inference/build_t28 python -m pytest tests/test_spec_ragged.py -v
"""

import os
import sys
import unittest

import numpy as np

# Resolve `tnd` (with the compiled `_paged_core` .so) from the active build dir.
# The build dir holds a COMPLETE `tnd/` package (POST_BUILD copies every .py
# alongside the .so), so we must NOT also prepend the source `python/` tree —
# that would shadow the build package with a .so-less copy and skip the suite.
# Order matters: the build dir must win, so it is inserted last (index 0).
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
    # Fall back to the source tree (CI host-only run with an in-tree build).
    sys.path.insert(0, os.path.join(_here, "..", "python"))

K = 4               # num_spec_tokens
PROMPT_LEN = 16     # multiple of block_size so prefill lands on a block boundary


class TestSpecRaggedRoundtrip(unittest.TestCase):
    """Drive EngineCore directly through the new ragged step() pybind args."""

    @classmethod
    def setUpClass(cls):
        try:
            from tnd._paged_core import EngineCore
            cls.EngineCore = EngineCore
        except ImportError:
            raise unittest.SkipTest("_paged_core module not built")

    def make_engine(self):
        return self.EngineCore(
            num_blocks=256, block_size=16, max_num_seqs=32,
            max_num_tokens=1024, max_blocks_per_seq=64, enable_caching=True,
        )

    def _drive_to_verify_step(self, engine):
        """add_request(num_spec=K) → prefill → fold prefill bonus (legacy
        single-token). Returns the verify-step batch (schedules K+1)."""
        prompt = np.full(PROMPT_LEN, 7, dtype=np.int32)
        engine.add_request(1, prompt, 64, "generate", None, K)

        prefill = engine.step_initial()
        self.assertEqual(prefill["num_reqs"], 1)
        self.assertEqual(prefill["num_tokens"], PROMPT_LEN)

        # Fold the prefill bonus token via the LEGACY single-token path
        # (accepted_counts absent). num_computed: 0 → PROMPT_LEN, output: 0 → 1.
        out_ids = np.array([1], dtype=np.uint64)
        out_tok = np.array([100], dtype=np.int32)
        out_fin = np.array([False], dtype=bool)
        verify = engine.step(out_ids, out_tok, out_fin)
        return verify

    def test_verify_step_schedules_k_plus_one(self):
        engine = self.make_engine()
        verify = self._drive_to_verify_step(engine)
        # num_new = prompt(16) + output(1) + spec(4) - computed(16) = 5 = K+1.
        self.assertEqual(verify["num_reqs"], 1)
        self.assertEqual(verify["num_tokens"], K + 1)
        # seq_lens = num_computed(16) + num_scheduled(5) = 21.
        self.assertEqual(int(verify["seq_lens"][0]), PROMPT_LEN + (K + 1))

    def test_ragged_accept_advances_by_accepted_plus_one(self):
        """3 accepted of K=4 → emit accepted+1 = 4 real tokens; num_computed
        advances by exactly 4 (NOT K+1=5)."""
        engine = self.make_engine()
        verify = self._drive_to_verify_step(engine)
        self.assertEqual(verify["num_tokens"], K + 1)
        seq_len_before = int(verify["seq_lens"][0])   # 16 + 5 = 21
        computed_before = seq_len_before - (K + 1)    # 16

        accepted = 3
        cnt = accepted + 1                            # 4 emitted real tokens
        emitted = [1000, 1001, 1002, 1003]
        out_ids = np.array([1], dtype=np.uint64)
        out_tok = np.array(emitted, dtype=np.int32)   # FLAT CSR token array
        out_fin = np.array([False], dtype=bool)
        req_idx = np.asarray(verify["req_indices"][:1]).astype(np.int32)
        accepted_counts = np.array([cnt], dtype=np.int32)
        offsets = np.array([0, cnt], dtype=np.int32)  # CSR, length num_reqs+1

        nxt = engine.step(out_ids, out_tok, out_fin, req_idx,
                          accepted_counts, offsets)

        # The next verify step schedules K+1 again and its seq_lens exposes the
        # post-advance num_computed: computed_after = computed_before + cnt.
        self.assertEqual(nxt["num_reqs"], 1)
        self.assertEqual(nxt["num_tokens"], K + 1)
        computed_after = int(nxt["seq_lens"][0]) - (K + 1)
        self.assertEqual(
            computed_after, computed_before + cnt,
            "num_computed must advance by accepted+1 (=4), NOT K+1 (=5)",
        )
        self.assertEqual(computed_after, computed_before + 4)

    def test_nullptr_path_is_legacy_single_token(self):
        """Regression: a spec-capable request (num_spec_tokens=K) fed a LEGACY
        single-token output (no accepted_counts) advances by exactly 1."""
        engine = self.make_engine()
        verify = self._drive_to_verify_step(engine)
        computed_before = int(verify["seq_lens"][0]) - (K + 1)  # 16

        # Legacy single-token fold (accepted_counts / offsets omitted).
        out_ids = np.array([1], dtype=np.uint64)
        out_tok = np.array([42], dtype=np.int32)
        out_fin = np.array([False], dtype=bool)
        nxt = engine.step(out_ids, out_tok, out_fin)
        computed_after = int(nxt["seq_lens"][0]) - (K + 1)
        self.assertEqual(computed_after, computed_before + 1)


class TestSpecRaggedStaggeredPrefill(unittest.TestCase):
    """A PREFILL row scheduled in the SAME step as a verify row (staggered
    arrival: more prompts than batch slots) must advance its num_computed by
    the prompt chunk, not stay at 0.

    Regression for the DeepSeek-V4 MTP bug (2026-09-15): the ragged
    update_from_output suppressed the pre-output num_computed advance for the
    WHOLE step whenever accepted_counts was present, on the assumption that a
    spec step is decode-only. V4's MTP head allows a new prompt to prefill
    beside verify rows; that prefill row's num_computed never left 0, so it
    re-prefilled every step and produced garbage (GSM8K 9/16 with n>batch,
    16/16 all-fit). The fix advances prefill-class rows here even on the spec
    path and skips their second advance in the per-output loop.
    """

    @classmethod
    def setUpClass(cls):
        try:
            from tnd._paged_core import EngineCore
            cls.EngineCore = EngineCore
        except ImportError:
            raise unittest.SkipTest("_paged_core module not built")

    def test_prefill_beside_verify_advances_num_computed(self):
        eng = self.EngineCore(
            num_blocks=256, block_size=16, max_num_seqs=32,
            max_num_tokens=1024, max_blocks_per_seq=64, enable_caching=True,
        )
        Kspec = 1                                  # MTP drafts one token
        # A: prefill, then it is a generating (verify) request.
        eng.add_request(1, np.full(PROMPT_LEN, 7, dtype=np.int32), 64,
                        "generate", None, Kspec)
        eng.step_initial()
        eng.step(np.array([1], dtype=np.uint64), np.array([100], dtype=np.int32),
                 np.array([False], dtype=bool))     # fold A's prefill (legacy)
        # B arrives now: its prefill will share the next step with A's verify.
        eng.add_request(2, np.full(PROMPT_LEN, 9, dtype=np.int32), 64,
                        "generate", None, Kspec)
        batch = eng.step(np.array([1], dtype=np.uint64), np.array([101], dtype=np.int32),
                         np.array([False], dtype=bool))
        # The mixed step: A verifies (K+1 tokens), B prefills (PROMPT_LEN).
        rids = list(np.asarray(batch["req_ids"][:batch["num_reqs"]]))
        self.assertIn(2, rids, "B was not admitted in the same step as A's verify")
        self.assertEqual(batch["num_reqs"], 2)

        # Fold BOTH rows through the RAGGED path (accepted_counts present).
        # A: reject -> 1 token; B (prefill): its single sampled token.
        order = {int(r): k for k, r in enumerate(rids)}
        cnts = np.zeros(2, dtype=np.int32)
        cnts[order[1]] = 1
        cnts[order[2]] = 1
        offsets = np.zeros(3, dtype=np.int32)
        np.cumsum(cnts, out=offsets[1:])
        toks = np.zeros(int(offsets[-1]), dtype=np.int32)
        toks[offsets[order[1]]] = 200
        toks[offsets[order[2]]] = 201
        req_idx = np.asarray(batch["req_indices"][:2]).astype(np.int32)
        nxt = eng.step(np.asarray(batch["req_ids"][:2]).astype(np.uint64),
                       toks, np.array([False, False], dtype=bool),
                       req_idx, cnts, offsets)

        # Next schedule: find B's row and read its num_computed via seq_lens.
        nrids = list(np.asarray(nxt["req_ids"][:nxt["num_reqs"]]))
        bi = nrids.index(2)
        nsched = int(nxt["query_start_loc"][bi + 1] - nxt["query_start_loc"][bi]) \
            if "query_start_loc" in nxt else (K_from(nxt, bi))
        computed_b = int(nxt["seq_lens"][bi]) - nsched
        self.assertEqual(
            computed_b, PROMPT_LEN,
            f"B's num_computed must be its prompt length {PROMPT_LEN} after "
            f"prefilling beside a verify row, got {computed_b} "
            f"(0 => it is re-prefilling every step)")


def K_from(batch, i):
    # num_scheduled for row i, from seq_lens is not available; use the batch's
    # per-row token count if query_start_loc is absent (older bindings).
    qsl = batch.get("query_start_loc")
    if qsl is not None:
        return int(qsl[i + 1] - qsl[i])
    return 1


class TestSpecRaggedWrapper(unittest.TestCase):
    """Same round-trip through PagedAttentionEngine.step(model_output dict),
    exercising the engine.py spec-field forwarding."""

    @classmethod
    def setUpClass(cls):
        try:
            from tnd import PagedAttentionEngine  # noqa: F401
            from tnd._paged_core import EngineCore  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("tnd / _paged_core not available")

    def make_engine(self):
        from tnd.config import CacheConfig, EngineConfig, SchedulerConfig
        cfg = EngineConfig(
            cache=CacheConfig(num_gpu_blocks=256, block_size=16,
                              enable_prefix_caching=True),
            scheduler=SchedulerConfig(max_num_seqs=32,
                                      max_num_batched_tokens=1024),
        )
        from tnd import PagedAttentionEngine
        return PagedAttentionEngine(cfg)

    def test_wrapper_ragged_roundtrip(self):
        engine = self.make_engine()
        engine.add_request(1, [7] * PROMPT_LEN, max_new_tokens=64,
                           num_spec_tokens=K)

        engine.step()  # prefill (step_initial)
        # Fold prefill bonus (legacy dict path).
        verify = engine.step({
            "req_ids": np.array([1], dtype=np.uint64),
            "tokens": np.array([100], dtype=np.int32),
            "finished": np.array([False], dtype=bool),
        })
        self.assertEqual(verify["num_tokens"], K + 1)
        computed_before = int(verify["seq_lens"][0]) - (K + 1)

        cnt = 4  # 3 accepted + 1 recovered
        nxt = engine.step({
            "req_ids": np.array([1], dtype=np.uint64),
            "req_indices": np.asarray(verify["req_indices"][:1]).astype(np.int32),
            "tokens": np.array([1000, 1001, 1002, 1003], dtype=np.int32),
            "finished": np.array([False], dtype=bool),
            "accepted_counts": np.array([cnt], dtype=np.int32),
            "new_token_offsets": np.array([0, cnt], dtype=np.int32),
        })
        computed_after = int(nxt["seq_lens"][0]) - (K + 1)
        self.assertEqual(computed_after, computed_before + cnt)
        self.assertEqual(computed_after, computed_before + 4)


if __name__ == "__main__":
    unittest.main()
