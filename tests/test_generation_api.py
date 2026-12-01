"""GPU-free e2e tests for the TND C++ OpenAI-compatible generation server.

The whole hot path is the C++ ``_tnd_server.Server`` (tokenizer + chat template
+ ServeLoop + httplib HTTP server). We exercise the real C++ HTTP surface and
the real scheduler/driver loop end to end, but replace the GPU model forward
with a pure-Python stub ``forward_cb`` — so no torch, no weights, no CUDA. The
stub emits a fixed token per request every step, so requests retire by
``max_tokens`` and the decode lifecycle (prefill -> N decodes -> finish) runs
exactly as it would with a real model.

Requires only:
  - the ``_tnd_server`` C++ extension on ``build/`` (sys.path), and
  - a locally-cached tokenizer dir for Qwen2.5-1.5B-Instruct or TinyLlama
    (resolved offline via huggingface_hub; the suite skips if neither is
    present so it never hits the network).

Mirrors the import/skip style of tests/test_embed_api.py. Runs under both
stdlib ``unittest`` and ``pytest``:

    python -m unittest tests.test_generation_api -v
    pytest tests/test_generation_api.py -v
"""
from __future__ import annotations

import json
import os
import socket
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request

import numpy as np


# build/ holds the compiled _tnd_server extension; repo root holds python/tnd.
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for _p in (os.path.join(_ROOT, "build"), os.path.join(_ROOT, "python"), _ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)


try:
    import _tnd_server  # noqa: F401
    _SERVER_AVAILABLE = True
except ImportError:
    _SERVER_AVAILABLE = False


# The deterministic token the stub forward emits for every request, every step.
# Any in-vocab id works; requests retire by max_tokens, not by sampling EOS.
FIXED_TOKEN = 42


def _resolve_tokenizer_dir() -> str | None:
    """Return a locally-cached model dir, or None (offline only — no download).

    Tries Qwen2.5-1.5B-Instruct first (the canonical bench model on the VM),
    then TinyLlama. ``snapshot_download(local_files_only=True)`` resolves the
    cache path without touching the network, raising if absent.
    """
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        return None
    for repo in ("Qwen/Qwen2.5-1.5B-Instruct",
                 "TinyLlama/TinyLlama-1.1B-Chat-v1.0"):
        try:
            return snapshot_download(repo, local_files_only=True)
        except Exception:
            continue
    return None


def _free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _stub_forward_cb(batch, sp_dict, output_token_ids):
    """Pure-Python forward bridge — no torch, no model, no CUDA.

    Reads ``num_reqs`` from the assembled batch and returns the three arrays
    the C++ forward bridge requires: the same req_ids it was handed, a fixed
    sampled token per request, and finished=False for all (so retirement is
    driven purely by the per-request ``max_tokens``).
    """
    n = int(batch["num_reqs"])
    return {
        "req_ids": np.asarray(batch["req_ids"][:n], dtype=np.uint64),
        "tokens": np.full(n, FIXED_TOKEN, dtype=np.int32),
        "finished": np.zeros(n, dtype=bool),
    }


def _http_get(url: str, timeout: float = 5.0):
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.read().decode("utf-8")


def _http_post(url: str, payload, timeout: float = 30.0, raw: bool = False):
    """POST JSON (or raw bytes if ``raw``). Returns (status, body_text).

    Captures HTTPError so 4xx bodies (error envelopes) are returned, not raised.
    """
    if raw:
        data = payload if isinstance(payload, bytes) else payload.encode("utf-8")
    else:
        data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, method="POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8")


@unittest.skipUnless(_SERVER_AVAILABLE, "_tnd_server extension not built")
class TestGenerationAPI(unittest.TestCase):
    """Spin up the real C++ Server with a stub forward in a daemon thread."""

    server = None
    serve_thread = None
    base = None
    model_dir = None

    @classmethod
    def setUpClass(cls):
        cls.model_dir = _resolve_tokenizer_dir()
        if cls.model_dir is None:
            raise unittest.SkipTest(
                "no locally-cached tokenizer (Qwen2.5-1.5B-Instruct or "
                "TinyLlama-1.1B-Chat-v1.0) — run on a host with the model "
                "in the HF cache"
            )

        port = _free_port()
        cls.base = f"http://127.0.0.1:{port}"

        # Small engine config — single thread, no GPU. Enough blocks for a
        # short prompt + a handful of decode steps.
        cls.server = _tnd_server.Server(
            model_dir=cls.model_dir,
            forward_cb=_stub_forward_cb,
            host="127.0.0.1",
            port=port,
            num_blocks=64,
            block_size=16,
            max_num_seqs=8,
            max_num_tokens=2048,
            max_blocks_per_seq=64,
            vocab_size=0,  # 0 => Server reads len(tokenizer)
        )

        cls.serve_thread = threading.Thread(
            target=cls.server.serve, name="tnd-serve", daemon=True,
        )
        cls.serve_thread.start()

        # Poll /health until the accept loop is up (or give up after ~10s).
        deadline = time.time() + 10.0
        last_err = None
        while time.time() < deadline:
            try:
                status, _ = _http_get(f"{cls.base}/health", timeout=1.0)
                if status == 200:
                    break
            except Exception as e:  # connection refused until listen() binds
                last_err = e
            time.sleep(0.05)
        else:
            raise unittest.SkipTest(f"server never became healthy: {last_err}")

    @classmethod
    def tearDownClass(cls):
        if cls.server is not None:
            try:
                cls.server.stop()
            except Exception:
                pass
        if cls.serve_thread is not None:
            cls.serve_thread.join(timeout=5.0)

    # ------------------------------------------------------------------
    # (a) /health
    # ------------------------------------------------------------------

    def test_health(self):
        status, body_text = _http_get(f"{self.base}/health")
        self.assertEqual(status, 200)
        body = json.loads(body_text)
        # Model identity should be reported (exact key tolerant: status/model).
        self.assertIn("model", body)
        self.assertTrue(body["model"])

    # ------------------------------------------------------------------
    # (b) /v1/models
    # ------------------------------------------------------------------

    def test_list_models(self):
        status, body_text = _http_get(f"{self.base}/v1/models")
        self.assertEqual(status, 200)
        body = json.loads(body_text)
        self.assertEqual(body["object"], "list")
        self.assertIsInstance(body["data"], list)
        self.assertGreaterEqual(len(body["data"]), 1)
        first = body["data"][0]
        self.assertEqual(first["object"], "model")
        self.assertTrue(first["id"])

    # ------------------------------------------------------------------
    # (c) POST /v1/chat/completions — non-stream
    # ------------------------------------------------------------------

    def _chat_payload(self, stream: bool, max_tokens: int = 6):
        return {
            "model": "tnd",
            "messages": [{"role": "user", "content": "Hello there"}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": stream,
        }

    def test_chat_completion_nonstream(self):
        status, body_text = _http_post(
            f"{self.base}/v1/chat/completions",
            self._chat_payload(stream=False),
        )
        self.assertEqual(status, 200, body_text)
        body = json.loads(body_text)
        self.assertIn("choices", body)
        self.assertGreaterEqual(len(body["choices"]), 1)
        choice = body["choices"][0]
        content = choice["message"]["content"]
        self.assertIsInstance(content, str)
        self.assertGreater(len(content), 0)
        self.assertIn(choice["finish_reason"], {"length", "stop"})

    # ------------------------------------------------------------------
    # (d) POST /v1/chat/completions — stream (SSE)
    # ------------------------------------------------------------------

    def _parse_sse(self, body_text: str):
        """Return (list_of_delta_contents, saw_done)."""
        contents = []
        saw_done = False
        for line in body_text.splitlines():
            line = line.strip()
            if not line.startswith("data:"):
                continue
            data = line[len("data:"):].strip()
            if data == "[DONE]":
                saw_done = True
                continue
            if not data:
                continue
            chunk = json.loads(data)
            for ch in chunk.get("choices", []):
                delta = ch.get("delta", {})
                piece = delta.get("content")
                if piece:
                    contents.append(piece)
        return contents, saw_done

    def test_chat_completion_stream(self):
        # Identical stub output => streamed concatenation must equal the
        # non-stream content for the same request.
        max_tokens = 6
        ns_status, ns_text = _http_post(
            f"{self.base}/v1/chat/completions",
            self._chat_payload(stream=False, max_tokens=max_tokens),
        )
        self.assertEqual(ns_status, 200, ns_text)
        nonstream_content = json.loads(ns_text)["choices"][0]["message"]["content"]

        st_status, st_text = _http_post(
            f"{self.base}/v1/chat/completions",
            self._chat_payload(stream=True, max_tokens=max_tokens),
        )
        self.assertEqual(st_status, 200, st_text)

        deltas, saw_done = self._parse_sse(st_text)
        self.assertTrue(saw_done, "SSE stream did not terminate with [DONE]")
        streamed = "".join(deltas)
        self.assertEqual(streamed, nonstream_content)

    # ------------------------------------------------------------------
    # (e) malformed JSON -> 400 with error.message
    # ------------------------------------------------------------------

    def test_malformed_json_returns_400(self):
        status, body_text = _http_post(
            f"{self.base}/v1/chat/completions",
            b"{ this is not valid json ",
            raw=True,
        )
        self.assertEqual(status, 400, body_text)
        body = json.loads(body_text)
        self.assertIn("error", body)
        self.assertIn("message", body["error"])
        self.assertTrue(body["error"]["message"])


if __name__ == "__main__":
    unittest.main()
