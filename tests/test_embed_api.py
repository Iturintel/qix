"""Tests for the OpenAI-compatible embeddings HTTP server.

Uses FastAPI's TestClient + a stub LLM so the suite runs without a GPU
or model download. The stub returns deterministic unit vectors so the
shape/normalize/encoding logic can be verified in isolation.

Runs under both stdlib ``unittest`` and ``pytest``:

    python -m unittest tests.test_embed_api -v
    pytest tests/test_embed_api.py -v
"""
from __future__ import annotations

import base64
import os
import sys
import unittest

import numpy as np


_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
    sys.path.insert(0, os.path.join(_ROOT, "examples"))


try:
    from fastapi.testclient import TestClient
    _FASTAPI_AVAILABLE = True
except ImportError:
    _FASTAPI_AVAILABLE = False


class _StubTokenizer:
    """Whitespace tokenizer — sufficient for shape/usage counting tests."""

    def encode(self, text: str) -> list[int]:
        if not isinstance(text, str):
            text = str(text)
        return [hash(tok) % 30000 for tok in text.split() if tok]

    def decode(self, ids) -> str:
        if isinstance(ids, list) and ids and isinstance(ids[0], list):
            return " ".join("tok" for _ in ids[0])
        return " ".join("tok" for _ in ids)


class _StubLLM:
    """Returns deterministic unit vectors so we can check shapes/encoding."""

    def __init__(self, dim: int = 768) -> None:
        self.tokenizer = _StubTokenizer()
        self.dim = dim
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> np.ndarray:
        self.calls.append(list(texts))
        rng = np.random.default_rng(seed=abs(hash(tuple(texts))) % (2**32))
        v = rng.standard_normal((len(texts), self.dim)).astype(np.float32)
        v /= np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9
        return v


@unittest.skipUnless(_FASTAPI_AVAILABLE, "fastapi not installed")
class TestEmbedAPI(unittest.TestCase):
    """The fixture from pytest is replaced by ``setUp`` — fresh TestClient
    per test, same lifecycle pattern as the original."""

    def setUp(self):
        from examples.serve_embeddings import build_app
        self.llm = _StubLLM(dim=768)
        app = build_app("BAAI/bge-base-en-v1.5",
                        llm=self.llm, tokenizer=self.llm.tokenizer)
        self._client_cm = TestClient(app)
        self.client = self._client_cm.__enter__()

    def tearDown(self):
        self._client_cm.__exit__(None, None, None)

    # ------------------------------------------------------------------
    # /health and /v1/models
    # ------------------------------------------------------------------

    def test_health(self):
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["model"], "BAAI/bge-base-en-v1.5")

    def test_list_models(self):
        r = self.client.get("/v1/models")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["object"], "list")
        self.assertEqual(len(body["data"]), 1)
        self.assertEqual(body["data"][0]["id"], "BAAI/bge-base-en-v1.5")
        self.assertEqual(body["data"][0]["object"], "model")

    # ------------------------------------------------------------------
    # POST /v1/embeddings — basic shape
    # ------------------------------------------------------------------

    def test_single_string_input(self):
        r = self.client.post("/v1/embeddings", json={
            "model": "BAAI/bge-base-en-v1.5",
            "input": "hello world",
        })
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["object"], "list")
        self.assertEqual(body["model"], "BAAI/bge-base-en-v1.5")
        self.assertEqual(len(body["data"]), 1)
        item = body["data"][0]
        self.assertEqual(item["object"], "embedding")
        self.assertEqual(item["index"], 0)
        self.assertIsInstance(item["embedding"], list)
        self.assertEqual(len(item["embedding"]), 768)
        arr = np.array(item["embedding"], dtype=np.float32)
        self.assertLess(abs(np.linalg.norm(arr) - 1.0), 1e-3)
        self.assertEqual(body["usage"]["prompt_tokens"], 2)
        self.assertEqual(body["usage"]["total_tokens"], 2)

    def test_list_of_strings(self):
        r = self.client.post("/v1/embeddings", json={
            "model": "BAAI/bge-base-en-v1.5",
            "input": ["first sentence here", "second one",
                      "third has four tokens here"],
        })
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(len(body["data"]), 3)
        for i, item in enumerate(body["data"]):
            self.assertEqual(item["index"], i)
            self.assertEqual(len(item["embedding"]), 768)
        self.assertEqual(body["usage"]["prompt_tokens"], 10)

    def test_empty_input_rejected(self):
        r = self.client.post("/v1/embeddings", json={
            "model": "BAAI/bge-base-en-v1.5",
            "input": [],
        })
        self.assertEqual(r.status_code, 400)

    def test_unknown_model_is_accepted_with_warning(self):
        r = self.client.post("/v1/embeddings", json={
            "model": "text-embedding-ada-002",
            "input": "hello",
        })
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["model"], "BAAI/bge-base-en-v1.5")

    # ------------------------------------------------------------------
    # encoding_format
    # ------------------------------------------------------------------

    def test_base64_encoding(self):
        r = self.client.post("/v1/embeddings", json={
            "model": "BAAI/bge-base-en-v1.5",
            "input": "hello",
            "encoding_format": "base64",
        })
        self.assertEqual(r.status_code, 200)
        item = r.json()["data"][0]
        self.assertIsInstance(item["embedding"], str)
        raw = base64.b64decode(item["embedding"])
        floats = np.frombuffer(raw, dtype=np.float32)
        self.assertEqual(floats.shape, (768,))
        self.assertLess(abs(np.linalg.norm(floats) - 1.0), 1e-3)

    def test_invalid_encoding_format_rejected(self):
        r = self.client.post("/v1/embeddings", json={
            "model": "BAAI/bge-base-en-v1.5",
            "input": "hello",
            "encoding_format": "bogus",
        })
        self.assertEqual(r.status_code, 422)

    # ------------------------------------------------------------------
    # dimensions truncation (OpenAI v3)
    # ------------------------------------------------------------------

    def test_dimensions_truncation_renormalizes(self):
        r = self.client.post("/v1/embeddings", json={
            "model": "BAAI/bge-base-en-v1.5",
            "input": "hello world",
            "dimensions": 256,
        })
        self.assertEqual(r.status_code, 200)
        arr = np.array(r.json()["data"][0]["embedding"], dtype=np.float32)
        self.assertEqual(arr.shape, (256,))
        self.assertLess(abs(np.linalg.norm(arr) - 1.0), 1e-3)

    def test_dimensions_larger_than_native_no_op(self):
        r = self.client.post("/v1/embeddings", json={
            "model": "BAAI/bge-base-en-v1.5",
            "input": "hello",
            "dimensions": 1024,
        })
        self.assertEqual(r.status_code, 200)
        arr = np.array(r.json()["data"][0]["embedding"], dtype=np.float32)
        self.assertEqual(arr.shape, (768,))

    # ------------------------------------------------------------------
    # OpenAI Python SDK compatibility smoke test
    # ------------------------------------------------------------------

    def test_openai_sdk_can_parse_response(self):
        """Verify the response shape parses through openai-python's models."""
        try:
            from openai.types import CreateEmbeddingResponse
        except ImportError:
            self.skipTest("openai-python not installed")

        r = self.client.post("/v1/embeddings", json={
            "model": "BAAI/bge-base-en-v1.5",
            "input": ["one", "two"],
        })
        self.assertEqual(r.status_code, 200)
        parsed = CreateEmbeddingResponse.model_validate(r.json())
        self.assertEqual(len(parsed.data), 2)
        self.assertGreater(parsed.usage.prompt_tokens, 0)


if __name__ == "__main__":
    unittest.main()
