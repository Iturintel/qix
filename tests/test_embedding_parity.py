"""HF reference parity test for the embedding pipeline.

Gated on ``TND_RUN_HF_PARITY=1`` because it requires:

* a CUDA GPU,
* internet access (HuggingFace model download),
* the ``transformers`` package.

Pins ``Alibaba-NLP/gte-Qwen2-1.5B-instruct`` — a decoder-only embedder
that uses last-token pooling + L2 normalize (matches the default we ship
in ``tnd.embedding.registry``).

Acceptance threshold per design § 7.4: cosine similarity between TND's
vector and the HF reference (``model(...).last_hidden_state[:, -1]``
followed by ``F.normalize``) must be **≥ 0.9999** for every prompt.
0.9999 leaves room for fp16 accumulation drift while still catching any
correctness regression.

When the test first runs successfully, **pin the model revision SHA** by
filling ``_PINNED_REVISION`` below.

Runs under both stdlib ``unittest`` and ``pytest``:

    TND_RUN_HF_PARITY=1 python -m unittest tests.test_embedding_parity -v
    TND_RUN_HF_PARITY=1 pytest tests/test_embedding_parity.py -v
"""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np


_PARITY_ENV = "TND_RUN_HF_PARITY"
_SKIP_REASON = (
    f"set {_PARITY_ENV}=1 to run the HF parity test (needs GPU + internet)"
)

_PINNED_MODEL = "Alibaba-NLP/gte-Qwen2-1.5B-instruct"
_PINNED_REVISION: str | None = None

_PROMPTS = [
    "What is the speed of light in a vacuum?",
    "Summarise the main causes of the French Revolution.",
    "Implement a binary search in Python.",
    "Define quantum entanglement in one sentence.",
    "Best practices for designing a RESTful API.",
    "Explain how paged attention reduces KV-cache fragmentation in LLM serving.",
    "List five vegan sources of complete protein.",
    "Translate 'The quick brown fox jumps over the lazy dog.' into French.",
]

_COSINE_THRESHOLD = 0.9999


sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', 'python')))


def _hf_reference_vectors() -> np.ndarray:
    """Compute reference embeddings by running the HF model directly."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        _PINNED_MODEL, revision=_PINNED_REVISION, trust_remote_code=True,
    )
    model = AutoModel.from_pretrained(
        _PINNED_MODEL, revision=_PINNED_REVISION, trust_remote_code=True,
        torch_dtype=torch.float16,
    ).to("cuda").eval()

    vecs: list[np.ndarray] = []
    with torch.inference_mode():
        for prompt in _PROMPTS:
            enc = tokenizer(prompt, return_tensors="pt").to("cuda")
            out = model(**enc, output_hidden_states=False, return_dict=True)
            last = out.last_hidden_state[:, -1, :]              # [1, H]
            vec = F.normalize(last.to(torch.float32), p=2, dim=-1)
            vecs.append(vec.squeeze(0).cpu().numpy())

    del model
    torch.cuda.empty_cache()
    return np.stack(vecs, axis=0)


def _tnd_vectors() -> np.ndarray:
    """Compute embeddings via the TND Embedder.embed() path."""
    from tnd import Embedder

    emb = Embedder(
        _PINNED_MODEL, dtype="float16", device="cuda",
        num_gpu_blocks=4096, block_size=16,
        max_num_seqs=32, max_num_batched_tokens=32 * 256,
        trust_remote_code=True,
    )
    if emb.runner.pooler is None:
        raise AssertionError(
            f"TND has no default pooling config for {_PINNED_MODEL}; "
            f"check tnd.embedding.registry."
        )
    return emb.embed(_PROMPTS)


def _cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise cosine similarity between unit vectors."""
    a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)
    b = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-12)
    return (a * b).sum(axis=1)


@unittest.skipUnless(os.environ.get(_PARITY_ENV) == "1", _SKIP_REASON)
class TestHFParity(unittest.TestCase):

    def test_hf_parity_cosine_threshold(self):
        """Per design § 7.4: cosine sim ≥ 0.9999 for every prompt."""
        try:
            import torch
            if not torch.cuda.is_available():
                self.skipTest("HF parity test requires CUDA")
            import transformers  # noqa: F401
        except ImportError as exc:
            self.skipTest(f"HF parity test missing dependency: {exc}")

        hf = _hf_reference_vectors().astype(np.float32)
        tnd = _tnd_vectors().astype(np.float32)

        self.assertEqual(hf.shape, tnd.shape,
                         f"shape mismatch: hf={hf.shape} tnd={tnd.shape}")

        cos = _cosine(hf, tnd)
        bad = [(i, float(c)) for i, c in enumerate(cos)
               if c < _COSINE_THRESHOLD]
        self.assertFalse(bad, (
            f"HF parity failed: {len(bad)} prompt(s) below cosine "
            f"{_COSINE_THRESHOLD}: {bad}\nfull cos vector: {cos.tolist()}"
        ))

    def test_tnd_vectors_are_normalised(self):
        """TND's default pooling for the pinned model is normalize=True, so
        every returned vector should have unit L2 norm to fp16-precision."""
        try:
            import torch
            if not torch.cuda.is_available():
                self.skipTest("TND normalisation check requires CUDA")
        except ImportError as exc:
            self.skipTest(f"missing torch: {exc}")

        tnd = _tnd_vectors().astype(np.float32)
        norms = np.linalg.norm(tnd, axis=1)
        np.testing.assert_allclose(norms, np.ones_like(norms), atol=2e-3,
                                   err_msg=f"non-unit norms: {norms}")


if __name__ == "__main__":
    unittest.main()
