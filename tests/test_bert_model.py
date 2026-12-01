"""HF parity test for ``TndBertModel`` (Frame A Phase 1).

Verifies that TND's BERT encoder produces hidden states that match
HuggingFace's reference implementation within fp16 numerical tolerance,
on the same input across a batch of 16 sentences.

Skipped by default — needs a GPU + internet to download weights. Run
with either runner; both work because this file uses stdlib unittest
(pytest natively runs unittest.TestCase classes):

    TND_RUN_BERT_PARITY=1 python -m unittest tests.test_bert_model -v
    TND_RUN_BERT_PARITY=1 pytest tests/test_bert_model.py -v

The stdlib-unittest form matters because the BERT parity gate is the
canonical correctness check for every kernel change in the v27+ CUTLASS
push, and on hosts where pytest isn't installed the gate must still
be runnable (EMBEDDING_OVERVIEW §11.2).
"""
from __future__ import annotations

import os
import unittest

import numpy as np
import torch

_PINNED_MODEL = "BAAI/bge-base-en-v1.5"
# Fill the SHA on first successful run so future model updates can't move
# the ground truth silently.
_PINNED_REVISION: str | None = None

_SKIP_REASON = (
    "BERT parity test is gated on TND_RUN_BERT_PARITY=1 because it needs "
    "GPU + network to download ~440 MB of weights."
)


_SAMPLE_SENTENCES = [
    "Vector databases enable efficient similarity search at scale.",
    "Cosine similarity measures the angle between two embeddings.",
    "BERT is a bidirectional encoder pretrained on masked language modeling.",
    "Embeddings map text into a fixed-dimensional vector space.",
    "Retrieval-augmented generation grounds LLM outputs in external documents.",
    "Multilingual embeddings map text across languages.",
    "FAISS supports both exact and approximate nearest neighbor search.",
    "Sentence transformers fine-tune BERT for semantic similarity.",
    "Knowledge distillation compresses large models into smaller efficient ones.",
    "MTEB is the de facto benchmark for evaluating embedding models.",
    "Layer normalization is preferred for transformer architectures.",
    "GELU activation is used by BERT and its derivatives.",
    "Hard negative mining accelerates contrastive convergence.",
    "Cross-encoders score query-document pairs jointly.",
    "Information retrieval combines retrieval and ranking steps.",
    "Bidirectional attention sees both past and future tokens.",
]


def _hf_reference(model_id: str, sentences: list[str], device: str):
    """Compute reference last_hidden_state via HuggingFace AutoModel."""
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id, revision=_PINNED_REVISION)
    enc = tok(sentences, padding=True, truncation=True, max_length=128,
              return_tensors="pt").to(device)
    model = AutoModel.from_pretrained(model_id, revision=_PINNED_REVISION) \
        .to(device=device, dtype=torch.float16).eval()
    with torch.inference_mode():
        out = model(**enc)
    return out.last_hidden_state, enc, model.config


def _pack_csr(enc, device: str):
    """Convert HF padded-batch input to TND's flat CSR format."""
    input_ids = enc["input_ids"]      # [bs, seq_len]
    mask = enc["attention_mask"]      # [bs, seq_len]
    bs, _ = input_ids.shape
    seq_lens = mask.sum(dim=1).to(torch.int32)  # [bs]
    starts = torch.zeros(bs + 1, dtype=torch.int32, device=device)
    starts[1:] = torch.cumsum(seq_lens, dim=0)
    total = int(starts[-1].item())

    flat_tokens = torch.zeros(total, dtype=torch.long, device=device)
    flat_positions = torch.zeros(total, dtype=torch.long, device=device)
    flat_token_types = torch.zeros(total, dtype=torch.long, device=device)
    for i in range(bs):
        n = int(seq_lens[i].item())
        s = int(starts[i].item())
        flat_tokens[s:s + n] = input_ids[i, :n]
        flat_positions[s:s + n] = torch.arange(n, device=device)
    return flat_tokens, flat_positions, flat_token_types, starts, seq_lens, bs


@unittest.skipUnless(
    os.environ.get("TND_RUN_BERT_PARITY") == "1", _SKIP_REASON,
)
class TestBertParity(unittest.TestCase):

    def test_bert_hidden_state_matches_hf(self):
        """TndBertModel last_hidden_state matches HF AutoModel within fp16 tolerance."""
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cpu":
            self.skipTest(
                "CPU run requires fp32 — gated separately. "
                "Set CUDA_VISIBLE_DEVICES.",
            )

        hf_hidden, enc, _config = _hf_reference(
            _PINNED_MODEL, _SAMPLE_SENTENCES, device,
        )

        from tnd.model_loader import load_model
        tnd_model, _tnd_config = load_model(
            _PINNED_MODEL, dtype="float16", device=device,
        )
        self.assertEqual(tnd_model.__class__.__name__, "TndBertModel")

        flat_tokens, flat_positions, flat_token_types, starts, seq_lens, bs = (
            _pack_csr(enc, device)
        )

        _, tnd_hidden = tnd_model(
            token_ids=flat_tokens,
            positions=flat_positions,
            kv_cache=None,
            slot_mapping=None,
            block_table=None,
            seq_lens=seq_lens,
            query_start_loc=starts,
            num_decodes=0,
            num_prefills=bs,
            token_type_ids=flat_token_types,
        )
        for i in range(bs):
            s = int(starts[i].item())
            n = int(seq_lens[i].item())
            tnd_row = tnd_hidden[s:s + n].float()
            hf_row = hf_hidden[i, :n].float()
            cos = torch.nn.functional.cosine_similarity(tnd_row, hf_row, dim=-1)
            min_cos = float(cos.min())
            self.assertGreaterEqual(
                min_cos, 0.99,
                f"Request {i} token-min cosine = {min_cos:.6f} < 0.99 — "
                f"BERT forward diverges from HF reference.",
            )

    def test_embedder_returns_normalized_vectors(self):
        """End-to-end ``Embedder('BAAI/bge-base-en-v1.5').embed(...)``
        produces L2-normalized vectors."""
        if not torch.cuda.is_available():
            self.skipTest("Embedder needs CUDA for the C++ engine bindings.")

        from tnd import Embedder
        emb = Embedder(
            _PINNED_MODEL,
            dtype="float16",
            max_num_seqs=16,
            max_num_batched_tokens=4096,
        )
        vecs = emb.embed(_SAMPLE_SENTENCES[:8])
        self.assertEqual(vecs.shape, (8, 768),
                         f"expected (8, 768), got {vecs.shape}")
        norms = np.linalg.norm(vecs, axis=-1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-3, rtol=0)


if __name__ == "__main__":
    unittest.main()
