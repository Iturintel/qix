"""MTEB quality gate for TND BERT embeddings.

This is the Frame B "MTEB harness as CI gate" stretch goal from the plan
(``docs/plans/2026-05-14_embeddings_frame_b.md`` line 326). The semantic
sanity tests (``test_embedding_semantic_sanity.py``) prove the embedding
direction is correct on a few hand-picked sentences; this file proves
the magnitude matches published BGE-base reference numbers on canonical
MTEB tasks.

Catches the failure mode where a future kernel optimization preserves
relative ordering (sanity passes) but silently degrades quality (e.g.,
new int8 path drops Spearman by 2 points without anyone noticing).

Gated on TND_RUN_MTEB_QUALITY=1 — slow (network download + ~1k corpus
embeddings) and needs the BGE-base model + a CUDA GPU.

Reference numbers (BGE-base-en-v1.5 from MTEB leaderboard, also reproduced
on an L4, 2026-05-14):
    STSBenchmark Spearman: 0.8579 (published) — we measured 0.8642 on L4
    NFCorpus nDCG@10:      0.3737 (published) — we measured 0.3704 on L4

Threshold: each metric must land within DRIFT_TOLERANCE of published.

Runs under both stdlib ``unittest`` and ``pytest``:

    TND_RUN_MTEB_QUALITY=1 python -m unittest tests.test_embedding_mteb_quality -v
    TND_RUN_MTEB_QUALITY=1 pytest tests/test_embedding_mteb_quality.py -v
"""
from __future__ import annotations

import os
import unittest
from typing import Iterable

import numpy as np

_SKIP_REASON = (
    "MTEB quality gate gated on TND_RUN_MTEB_QUALITY=1 (slow: ~1k corpus "
    "embeddings + dataset download; needs CUDA + BGE-base model)."
)

_STS_PUBLISHED = 0.8579
_NFCORPUS_PUBLISHED = 0.3737
_DRIFT_TOLERANCE = 0.010

_MODEL = "BAAI/bge-base-en-v1.5"


def _batched_embed(llm, texts: Iterable[str], chunk: int = 32) -> np.ndarray:
    """Embed in fixed-size chunks so the fast-path buckets keep firing."""
    texts = list(texts)
    out = []
    for i in range(0, len(texts), chunk):
        out.append(llm.embed(texts[i:i + chunk]))
    return np.concatenate(out, axis=0).astype(np.float32)


@unittest.skipUnless(
    os.environ.get("TND_RUN_MTEB_QUALITY") == "1", _SKIP_REASON,
)
class TestMTEBQuality(unittest.TestCase):
    """Single Embedder reused across both tests via ``setUpClass``
    (matches the pytest ``@fixture(scope='module')`` lifetime — model
    loaded once, freed when the class teardown runs)."""

    llm = None  # populated in setUpClass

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

    def test_stsbenchmark_spearman_matches_published(self):
        """Cosine similarity on STSB pairs must Spearman-correlate with gold
        scores within 1 point of the BGE-base published number."""
        from datasets import load_dataset
        from scipy.stats import spearmanr

        ds = load_dataset("mteb/stsbenchmark-sts", split="test")
        s1 = list(ds["sentence1"])
        s2 = list(ds["sentence2"])
        gold = np.asarray(ds["score"], dtype=np.float32)

        e1 = _batched_embed(self.llm, s1)
        e2 = _batched_embed(self.llm, s2)
        cos = (e1 * e2).sum(axis=-1)
        res = spearmanr(cos, gold)
        measured = float(res.statistic if hasattr(res, "statistic")
                         else res.correlation)

        drift = measured - _STS_PUBLISHED
        print(
            f"\n  STSBenchmark spearman: {measured:.4f} "
            f"(published {_STS_PUBLISHED:.4f}, drift {drift:+.4f})"
        )
        self.assertGreaterEqual(
            measured, _STS_PUBLISHED - _DRIFT_TOLERANCE,
            f"STSBenchmark Spearman regressed: measured {measured:.4f} vs "
            f"published {_STS_PUBLISHED:.4f} — drift {drift:+.4f} below the "
            f"{_DRIFT_TOLERANCE:.3f} tolerance. A kernel change degraded quality.",
        )

    def test_nfcorpus_ndcg10_matches_published(self):
        """nDCG@10 on the BEIR NFCorpus test split must be within 1 point of
        the BGE-base published number. Slowest test in this file — embeds
        ~3.5K corpus docs."""
        from datasets import load_dataset

        corpus_ds = load_dataset("BeIR/nfcorpus", "corpus", split="corpus")
        queries_ds = load_dataset("BeIR/nfcorpus", "queries", split="queries")
        qrels_ds = load_dataset("BeIR/nfcorpus-qrels", split="test")

        corpus = {r["_id"]: (r.get("title", "") + " " + r.get("text", "")).strip()
                  for r in corpus_ds}
        queries = {r["_id"]: r["text"] for r in queries_ds}
        qrels: dict[str, dict[str, int]] = {}
        for row in qrels_ds:
            qrels.setdefault(str(row["query-id"]), {})[str(row["corpus-id"])] = \
                int(row["score"])

        corpus_ids = list(corpus.keys())
        corpus_vecs = _batched_embed(self.llm, [corpus[c] for c in corpus_ids])

        query_ids = [q for q in queries if q in qrels and qrels[q]]
        query_vecs = _batched_embed(self.llm, [queries[q] for q in query_ids])

        sims = query_vecs @ corpus_vecs.T
        ndcg10s = []
        for qi, qid in enumerate(query_ids):
            rel = qrels[qid]
            if not any(v > 0 for v in rel.values()):
                continue
            order = np.argsort(-sims[qi])
            ranked_ids = [corpus_ids[r] for r in order[:10]]
            dcg = sum(
                (2 ** rel.get(did, 0) - 1) / np.log2(i + 2)
                for i, did in enumerate(ranked_ids)
            )
            ideal = sorted(rel.values(), reverse=True)[:10]
            idcg = sum((2 ** r - 1) / np.log2(i + 2) for i, r in enumerate(ideal))
            ndcg10s.append(dcg / idcg if idcg > 0 else 0.0)

        measured = float(np.mean(ndcg10s))
        drift = measured - _NFCORPUS_PUBLISHED
        print(
            f"\n  NFCorpus nDCG@10: {measured:.4f} "
            f"(published {_NFCORPUS_PUBLISHED:.4f}, drift {drift:+.4f}, "
            f"n_queries={len(ndcg10s)})"
        )
        self.assertGreaterEqual(
            measured, _NFCORPUS_PUBLISHED - _DRIFT_TOLERANCE,
            f"NFCorpus nDCG@10 regressed: measured {measured:.4f} vs "
            f"published {_NFCORPUS_PUBLISHED:.4f} — drift {drift:+.4f} below "
            f"the {_DRIFT_TOLERANCE:.3f} tolerance. A kernel change degraded "
            f"retrieval quality.",
        )


if __name__ == "__main__":
    unittest.main()
