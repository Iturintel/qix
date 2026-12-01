"""Semantic-sanity tests for TND embeddings.

Per-token parity vs HuggingFace (test_bert_model.py) proves we run BGE-base
*correctly*. This file proves we *use* it correctly downstream — that the
vectors actually cluster by meaning and retrieve sensibly.

Gated on TND_RUN_BERT_PARITY=1 (same env var as the parity test, since both
need CUDA + the model downloaded).

Runs under both stdlib ``unittest`` and ``pytest``:

    TND_RUN_BERT_PARITY=1 python -m unittest tests.test_embedding_semantic_sanity -v
    TND_RUN_BERT_PARITY=1 pytest tests/test_embedding_semantic_sanity.py -v
"""
from __future__ import annotations

import os
import unittest

import numpy as np

_SKIP_REASON = (
    "Semantic-sanity tests gated on TND_RUN_BERT_PARITY=1 (CUDA + model download)."
)

_MODEL = "BAAI/bge-base-en-v1.5"


@unittest.skipUnless(
    os.environ.get("TND_RUN_BERT_PARITY") == "1", _SKIP_REASON,
)
class TestSemanticSanity(unittest.TestCase):
    """Single Embedder reused across all tests via ``setUpClass`` (matches
    the original pytest ``@fixture(scope='module')`` lifetime)."""

    llm = None

    @classmethod
    def setUpClass(cls):
        from tnd import Embedder
        cls.llm = Embedder(
            _MODEL, dtype="float16", device="cuda",
            max_num_seqs=64, max_num_batched_tokens=64 * 256,
        )

    @classmethod
    def tearDownClass(cls):
        cls.llm = None

    # ------------------------------------------------------------------
    # 1. Pairwise similarity ordering
    # ------------------------------------------------------------------

    def test_similar_text_has_higher_cosine_than_unrelated(self):
        """Classic sanity: same-topic > different-topic in cosine similarity."""
        prompts = [
            "The cat sat on the mat.",                              # 0
            "A kitten is sleeping on the rug.",                     # 1
            "My pet feline loves chasing the laser pointer.",       # 2
            "Quantum entanglement requires careful measurement.",   # 3
            "I love eating pizza on Friday nights.",                # 4
        ]
        vecs = self.llm.embed(prompts)
        self.assertEqual(vecs.shape, (5, 768))
        sim_01 = float(vecs[0] @ vecs[1])  # cat / kitten
        sim_02 = float(vecs[0] @ vecs[2])  # cat / feline
        sim_03 = float(vecs[0] @ vecs[3])  # cat / quantum
        sim_04 = float(vecs[0] @ vecs[4])  # cat / pizza
        print(f"\n  cat/kitten  = {sim_01:.4f}")
        print(f"  cat/feline  = {sim_02:.4f}")
        print(f"  cat/quantum = {sim_03:.4f}")
        print(f"  cat/pizza   = {sim_04:.4f}")
        self.assertGreater(sim_01, sim_03,
            f"cat/kitten ({sim_01:.3f}) should be > cat/quantum ({sim_03:.3f})")
        self.assertGreater(sim_01, sim_04,
            f"cat/kitten ({sim_01:.3f}) should be > cat/pizza  ({sim_04:.3f})")
        self.assertGreater(sim_02, sim_03,
            f"cat/feline ({sim_02:.3f}) should be > cat/quantum ({sim_03:.3f})")
        self.assertGreater(sim_02, sim_04,
            f"cat/feline ({sim_02:.3f}) should be > cat/pizza  ({sim_04:.3f})")
        self.assertTrue(
            sim_03 < 0.95 and sim_04 < 0.95,
            f"cross-topic cosines unexpectedly high — embeddings may be "
            f"degenerate: cat/quantum={sim_03:.3f} cat/pizza={sim_04:.3f}",
        )
        self.assertGreater(
            sim_01, 0.40,
            f"strongest same-topic cosine too low — embedder may be miswired "
            f"or producing near-noise: cat/kitten={sim_01:.3f}",
        )

    # ------------------------------------------------------------------
    # 2. Top-1 retrieval
    # ------------------------------------------------------------------

    def test_top1_retrieval(self):
        """Given a small corpus and a query, top-1 retrieved doc is the right one."""
        corpus = [
            "Python is a high-level interpreted programming language.",
            "Cats are small carnivorous mammals popular as pets.",
            "The Eiffel Tower is located in Paris, France.",
            "Photosynthesis converts sunlight into chemical energy in plants.",
            "Quantum computers use qubits instead of classical bits.",
            "Beethoven composed nine symphonies during his lifetime.",
            "The Pacific Ocean is the largest ocean on Earth.",
            "Bayesian inference updates beliefs based on new evidence.",
            "Yoga improves flexibility, strength, and mental wellbeing.",
            "The Roman Empire fell in 476 AD after centuries of decline.",
        ]
        queries_to_target_idx = {
            "What snake-named programming language is interpreted?": 0,
            "Which animal makes a good house pet?": 1,
            "Where can I find the Eiffel Tower?": 2,
            "How do plants produce energy from light?": 3,
            "What unit of information does a quantum computer use?": 4,
            "Famous classical composer who wrote symphonies?": 5,
            "What is the biggest ocean?": 6,
            "How do you update probability with new data?": 7,
            "What exercise practice helps with flexibility?": 8,
            "When did the Roman Empire collapse?": 9,
        }

        corpus_vecs = self.llm.embed(corpus)
        failures = []
        for query, expected_idx in queries_to_target_idx.items():
            q_vec = self.llm.embed([query])[0]
            sims = corpus_vecs @ q_vec
            top1 = int(np.argmax(sims))
            if top1 != expected_idx:
                failures.append((query, expected_idx, top1,
                                 sims[expected_idx], sims[top1]))

        self.assertLessEqual(
            len(failures), 1,
            f"top-1 retrieval failed for {len(failures)} of "
            f"{len(queries_to_target_idx)} queries:\n"
            + "\n".join(
                f"  query={q!r}: expected idx={expected} (sim={sim_exp:.3f}), "
                f"got idx={got} (sim={sim_got:.3f})"
                for q, expected, got, sim_exp, sim_got in failures
            ),
        )

    # ------------------------------------------------------------------
    # 3. Fast-path vs engine-path agreement
    # ------------------------------------------------------------------

    def test_fast_path_matches_engine_path(self):
        """Fast path and engine path produce near-identical embeddings."""
        prompts = [
            "vector databases enable similarity search",
            "BERT is a bidirectional transformer encoder",
            "embeddings map text into a vector space",
            "cosine similarity measures angle between embeddings",
        ]

        fast_vecs = self.llm.embed(prompts)

        original = self.llm._embed_bert_fast
        self.llm._embed_bert_fast = lambda prompts: None  # type: ignore
        try:
            engine_vecs = self.llm.embed(prompts)
        finally:
            self.llm._embed_bert_fast = original

        self.assertEqual(fast_vecs.shape, (4, 768))
        self.assertEqual(engine_vecs.shape, (4, 768))
        for i in range(len(prompts)):
            cos = float(fast_vecs[i] @ engine_vecs[i])
            self.assertGreaterEqual(
                cos, 0.999,
                f"fast vs engine cosine for prompt {i!r}: {cos:.6f} "
                f"(expected ≥ 0.999) — the two paths disagree, suggesting "
                f"one of them is wrong.",
            )

    # ------------------------------------------------------------------
    # 4. Symmetry + non-degenerate spread
    # ------------------------------------------------------------------

    def test_embeddings_are_non_degenerate(self):
        """Embedding space isn't collapsed (all vectors close to one point)."""
        prompts = [
            "The cat sat on the mat.",
            "Quantum entanglement requires careful measurement.",
            "I love eating pizza on Friday nights.",
            "The Eiffel Tower is located in Paris.",
            "Bayesian inference updates probabilities.",
            "Python is a high-level programming language.",
            "Beethoven composed nine symphonies.",
            "Photosynthesis converts sunlight into chemical energy.",
        ]
        vecs = self.llm.embed(prompts)
        sims = vecs @ vecs.T
        n = len(prompts)
        off_diag = sims[np.triu_indices(n, k=1)]
        mean_off_diag = float(off_diag.mean())
        max_off_diag = float(off_diag.max())
        self.assertLess(
            mean_off_diag, 0.75,
            f"Mean pairwise cosine across diverse topics is "
            f"{mean_off_diag:.3f} — too high; embedding space may be degenerate.",
        )
        self.assertLess(
            max_off_diag, 0.90,
            f"Max pairwise cosine across diverse topics is "
            f"{max_off_diag:.3f} — too high; two unrelated sentences shouldn't "
            f"be near-identical.",
        )


if __name__ == "__main__":
    unittest.main()
