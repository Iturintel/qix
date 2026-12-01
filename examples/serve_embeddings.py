"""OpenAI-compatible embeddings HTTP server backed by TND.

Exposes ``POST /v1/embeddings`` with the OpenAI request/response shape so
clients (LangChain, LlamaIndex, ``openai-python``, raw curl) can drop in
TND as their embedding backend without code changes.

Usage:
    python3 examples/serve_embeddings.py --model BAAI/bge-base-en-v1.5
    # then:
    curl -X POST http://localhost:8000/v1/embeddings \
         -H 'Content-Type: application/json' \
         -d '{"model":"BAAI/bge-base-en-v1.5","input":["hello world"]}'

Or via the OpenAI Python SDK:
    from openai import OpenAI
    client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")
    resp = client.embeddings.create(
        model="BAAI/bge-base-en-v1.5",
        input=["hello world", "another sentence"],
    )
    print(resp.data[0].embedding[:5])
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import logging
import os
import sys
import time
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Iterable, Optional, Union

import numpy as np

# Import lazily so `--help` doesn't pull torch/etc.
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, os.path.join(_ROOT, "python"))
    sys.path.insert(0, os.path.join(_ROOT, "build"))

logger = logging.getLogger("tnd.embeddings")


# ---------------------------------------------------------------------------
# OpenAI request/response models
# ---------------------------------------------------------------------------

try:
    from pydantic import BaseModel, Field
except ImportError:
    raise SystemExit("Install dependencies: pip install fastapi uvicorn pydantic")


class EmbeddingRequest(BaseModel):
    """OpenAI-compatible /v1/embeddings request body.

    Schema: https://platform.openai.com/docs/api-reference/embeddings/create
    """
    model: str
    input: Union[str, list[str], list[int], list[list[int]]]
    encoding_format: str = Field(default="float", pattern="^(float|base64)$")
    dimensions: Optional[int] = None
    user: Optional[str] = None


class EmbeddingItem(BaseModel):
    object: str = "embedding"
    embedding: Union[list[float], str]  # str when encoding_format='base64'
    index: int


class EmbeddingUsage(BaseModel):
    prompt_tokens: int
    total_tokens: int


class EmbeddingResponse(BaseModel):
    object: str = "list"
    data: list[EmbeddingItem]
    model: str
    usage: EmbeddingUsage


class ModelInfo(BaseModel):
    id: str
    object: str = "model"
    created: int
    owned_by: str = "tnd"


class ModelList(BaseModel):
    object: str = "list"
    data: list[ModelInfo]


# ---------------------------------------------------------------------------
# App state — populated at startup
# ---------------------------------------------------------------------------

class _State:
    """Server-wide singleton state."""
    model_id: Optional[str] = None
    llm: Any = None
    tokenizer: Any = None
    created_at: int = int(time.time())
    inflight_lock: Optional[asyncio.Lock] = None  # serialize concurrent /v1/embeddings


state = _State()


def _coerce_input(inp: Union[str, list[str], list[int], list[list[int]]]) -> list[str]:
    """Accept OpenAI's polymorphic 'input' shape and return list[str].

    Token-ID inputs (list[int] / list[list[int]]) are decoded back to strings
    via the loaded tokenizer — OpenAI accepts them for tokenizer-aware
    batching, but TND's pipeline always re-tokenizes internally.
    """
    if isinstance(inp, str):
        return [inp]
    if not inp:
        return []
    first = inp[0]
    if isinstance(first, str):
        return inp  # type: ignore[return-value]
    if isinstance(first, int):
        return [state.tokenizer.decode(inp)]
    if isinstance(first, list):
        return [state.tokenizer.decode(seq) for seq in inp]
    raise ValueError(f"Unsupported `input` type: {type(first).__name__}")


def _encode_embedding(vec: np.ndarray, encoding_format: str) -> Union[list[float], str]:
    if encoding_format == "base64":
        # OpenAI uses fp32 little-endian for base64 encoding.
        buf = vec.astype(np.float32).tobytes()
        return base64.b64encode(buf).decode("ascii")
    return vec.astype(np.float32).tolist()


def _count_tokens(texts: Iterable[str]) -> int:
    total = 0
    for t in texts:
        total += len(state.tokenizer.encode(t))
    return total


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

try:
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import JSONResponse
except ImportError:
    raise SystemExit("Install dependencies: pip install fastapi uvicorn pydantic")


def build_app(model_id: str, *, llm: Any = None, tokenizer: Any = None) -> FastAPI:
    """Build the FastAPI app.

    ``llm`` and ``tokenizer`` are optional injection points for tests — when
    omitted the model is loaded lazily on startup from ``model_id``.
    """
    state.model_id = model_id
    if llm is not None:
        state.llm = llm
    if tokenizer is not None:
        state.tokenizer = tokenizer

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        # Startup
        state.inflight_lock = asyncio.Lock()
        if state.llm is None:
            logger.info(f"Loading {model_id}...")
            from tnd import Embedder
            # Embedder is the canonical post-split API for embedding workloads
            # (one engine, embedding-only forward path, no decode-graph state,
            # no sampler weights). The BERT CUDA-graph runner is captured
            # lazily per bucket on first request. Avoids the 2x model load
            # cost that the LLM.embed() compat shim incurs.
            state.llm = Embedder(
                model_id, dtype="float16", device="cuda",
                max_num_seqs=64, max_num_batched_tokens=8192,
            )
            state.tokenizer = state.llm.tokenizer
            logger.info(f"Ready on model={model_id}")
        else:
            logger.info("Embedder already attached (test injection); skipping load")
        yield
        # Shutdown (no cleanup needed; CUDA tensors free on process exit)

    app = FastAPI(
        title="TND Embeddings",
        description="OpenAI-compatible embeddings API backed by TensorNativeDriver",
        version="1.0.0",
        lifespan=lifespan,
    )

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok" if state.llm is not None else "loading",
                "model": state.model_id}

    @app.get("/v1/models")
    async def list_models() -> ModelList:
        return ModelList(data=[
            ModelInfo(id=state.model_id or "", created=state.created_at),
        ])

    @app.post("/v1/embeddings", response_model=EmbeddingResponse)
    async def create_embeddings(req: EmbeddingRequest) -> EmbeddingResponse:
        if state.llm is None:
            raise HTTPException(status_code=503, detail="model still loading")
        if req.model != state.model_id:
            # Be permissive but warn — many clients hardcode openai model
            # names and don't know about ours. Log it, serve the request.
            logger.warning(
                f"client requested model={req.model!r} but server is "
                f"serving {state.model_id!r}; serving anyway",
            )

        try:
            texts = _coerce_input(req.input)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        if not texts:
            raise HTTPException(status_code=400, detail="`input` is empty")

        prompt_tokens = _count_tokens(texts)

        # TND's engine is currently single-driver; serialize concurrent
        # requests at the API boundary to avoid racing on shared state.
        # (Embedder.embed reuses the captured CUDA-graph buckets; the
        # underlying C++ engine isn't reentrant across Python threads.)
        assert state.inflight_lock is not None
        async with state.inflight_lock:
            vectors = await asyncio.to_thread(state.llm.embed, texts)

        # Optional 'dimensions' truncation (OpenAI v3 feature). We L2-renormalize
        # after slice since BGE/E5 produce unit vectors.
        if req.dimensions is not None and req.dimensions < vectors.shape[-1]:
            vectors = vectors[:, : req.dimensions]
            norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
            vectors = vectors / np.clip(norms, 1e-9, None)

        data = [
            EmbeddingItem(
                embedding=_encode_embedding(vec, req.encoding_format),
                index=i,
            )
            for i, vec in enumerate(vectors)
        ]
        return EmbeddingResponse(
            data=data, model=state.model_id or req.model,
            usage=EmbeddingUsage(
                prompt_tokens=prompt_tokens,
                total_tokens=prompt_tokens,  # no completion tokens for embeddings
            ),
        )

    @app.exception_handler(Exception)
    async def _unexpected(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error in embeddings request")
        return JSONResponse(
            status_code=500,
            content={"error": {"message": str(exc), "type": "internal_error"}},
        )

    return app


# ---------------------------------------------------------------------------
# CLI entry
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="TND embeddings server (OpenAI-compatible)")
    parser.add_argument("--model", required=True,
                        help="HuggingFace model id, e.g. BAAI/bge-base-en-v1.5")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--log-level", default="info")
    args = parser.parse_args()

    logging.basicConfig(
        level=args.log_level.upper(),
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    try:
        import uvicorn
    except ImportError:
        raise SystemExit("Install: pip install uvicorn")

    app = build_app(args.model)
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)


if __name__ == "__main__":
    main()
