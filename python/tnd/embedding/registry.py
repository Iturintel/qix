"""Map HF model id → default ``PoolingConfig``.

Failing closed when the model is unknown: pass ``EngineConfig.pooling``
explicitly. Silent fallback to ``last_token`` is too dangerous —
wrong-strategy vectors look reasonable but break retrieval downstream.
"""

from __future__ import annotations

from typing import Optional

from tnd.config import PoolingConfig


POOLING_REGISTRY: dict[str, PoolingConfig] = {
    # Decoder-only embedders — last-token pooling, L2 normalize.
    "intfloat/e5-mistral-7b-instruct":
        PoolingConfig(strategy="last_token", normalize=True),
    "Alibaba-NLP/gte-Qwen2-1.5B-instruct":
        PoolingConfig(strategy="last_token", normalize=True),
    # Qwen3-Embedding: last-token pooling, L2-normalised. Read from the 0.6B card, and from
    # `1_Pooling/config.json` (`pooling_mode_lasttoken`) and `modules.json` (a Normalize module)
    # of all three sizes, on 2026-11-14. These checkpoints name `Qwen3ForCausalLM`, so they
    # load through the Qwen3 path above.
    # The pooled token is the LAST one, and the tokenizer's post-processor appends
    # `<|endoftext|>` (id 151643) to every sequence. The embed path must tokenize with special
    # tokens (`Tokenizer.encode` does by default); without them the last token is a word token.
    # A query needs the caller's prefix `Instruct: {task}\nQuery:{query}`; a document needs none.
    # NOT RUN: no parity check against the reference vectors exists yet.
    "Qwen/Qwen3-Embedding-0.6B":
        PoolingConfig(strategy="last_token", normalize=True),
    "Qwen/Qwen3-Embedding-4B":
        PoolingConfig(strategy="last_token", normalize=True),
    "Qwen/Qwen3-Embedding-8B":
        PoolingConfig(strategy="last_token", normalize=True),
    # Decoder-only model commonly used as an embedder via last-token pooling
    # — registered so the e2e bench `--with-model TinyLlama/...` works without
    # a manual `pooling=` override.
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0":
        PoolingConfig(strategy="last_token", normalize=True),
    # BERT-family encoders — now functional via tnd.models.bert.TndBertModel
    # (Frame A Phase 1, 2026-05-14). BGE / E5 / all-MiniLM all use CLS
    # pooling per sentence-transformers convention.
    "BAAI/bge-base-en-v1.5":
        PoolingConfig(strategy="cls", normalize=True),
    "BAAI/bge-large-en-v1.5":
        PoolingConfig(strategy="cls", normalize=True),
    "BAAI/bge-small-en-v1.5":
        PoolingConfig(strategy="cls", normalize=True),
    "sentence-transformers/all-MiniLM-L6-v2":
        PoolingConfig(strategy="mean", normalize=True),
    "sentence-transformers/all-MiniLM-L12-v2":
        PoolingConfig(strategy="mean", normalize=True),
    "sentence-transformers/all-mpnet-base-v2":
        PoolingConfig(strategy="mean", normalize=True),
    "intfloat/e5-base-v2":
        PoolingConfig(strategy="mean", normalize=True),
    "intfloat/e5-large-v2":
        PoolingConfig(strategy="mean", normalize=True),
    "thenlper/gte-base":
        PoolingConfig(strategy="cls", normalize=True),
    "thenlper/gte-large":
        PoolingConfig(strategy="cls", normalize=True),
    "Snowflake/snowflake-arctic-embed-l":
        PoolingConfig(strategy="cls", normalize=True),
    "Snowflake/snowflake-arctic-embed-m":
        PoolingConfig(strategy="cls", normalize=True),
}


def resolve_pooling_config(
    model_id: str, override: Optional[PoolingConfig],
) -> PoolingConfig:
    """Return the PoolingConfig to use for ``model_id``.

    ``override`` (``EngineConfig.pooling``) wins over the registry. When
    ``model_id`` is empty or unknown and no override is given, raise — the
    caller must pick a pooling strategy deliberately.
    """
    if override is not None:
        return override
    cfg = POOLING_REGISTRY.get(model_id)
    if cfg is None:
        raise ValueError(
            f"No default pooling config for model {model_id!r}. "
            f"Pass EngineConfig.pooling explicitly."
        )
    return cfg
