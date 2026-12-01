"""High-level embedding API: ``Embedder``.

Sister class to ``LLM``. ``LLM`` is generation-only (text in, text out);
``Embedder`` is embedding-only (text in, ``[N, embed_dim]`` numpy array
out). They share the same building blocks — ``BaseModelRunner``,
``PagedAttentionEngine``, ``Tokenizer``, the pooling registry, the BERT
CUDA-graph fast path — but each owns its own engine/runner instance.

Why split: the previous unified ``LLM`` carried a 3-way
``if has_embed / all_embed / else`` branch inside ``model_runner._forward_impl``
plus a pooler-attachment / sampler-zeroing dance. With the split, both
runners have straight-line forward paths and the public API is unambiguous:
``LLM.generate()`` returns text, ``Embedder.embed()`` returns vectors. The
mixed-batch use case (one engine serving both tasks) is no longer the
default; if you need it, build a ``MixedEngine`` coordinator that holds
both runners and dispatches batches by ``task``.

Usage:

    from tnd import Embedder
    emb = Embedder("BAAI/bge-base-en-v1.5")
    vectors = emb.embed(["hello world", "another sentence"])  # [2, 768] L2-normalized
"""
from __future__ import annotations

import logging
import os

import numpy as np
import torch

from transformers import AutoConfig

from tnd import session_log
from tnd.config import (
    CacheConfig,
    EngineConfig,
    SchedulerConfig,
    _default_max_blocks_per_seq,
    _validate_request_size,
)
from tnd.embedding.pooler import Pooler
from tnd.embedding.registry import PoolingConfig, resolve_pooling_config
from tnd.embedding.runner import EmbeddingModelRunner
from tnd.engine import PagedAttentionEngine
from tnd.tokenizer import Tokenizer

logger = logging.getLogger(__name__)


def _drain_embed_requests(engine, total, forward_fn) -> dict[int, np.ndarray]:
    """Drive ``engine.step`` until ``total`` embed vectors are collected.

    ``engine.step(prev_output)`` consumes the prior step's results to
    retire/advance requests, then emits the next batch. The embedding
    runner returns ``finished=True`` for every request in its dict, so the
    scheduler retires all of them on the *following* step.

    That "following step" is why we must not simply stop once ``total``
    vectors are in hand: the batch that produced the last vector has been
    forwarded but its ``model_output`` has not yet been fed back, so its
    requests are still live in the C++ scheduler. Returning here would leak
    them. Across repeated ``embed()`` calls on a persistent engine the leak
    accumulates until it reaches ``max_num_seqs`` and starves new requests
    (observed as missing vectors for the Nth batch). ``pending`` tracks
    whether ``model_output`` holds an unconsumed result that still needs one
    more ``step()`` to retire.

    Args:
        engine: a ``PagedAttentionEngine`` already loaded with ``total``
            ``task='embed'`` requests.
        total: number of embed requests expected back.
        forward_fn: ``batch -> model_output`` (the model runner's forward).
            Must return a dict with ``embed_req_ids`` / ``embed_vectors``
            and the ``req_ids`` / ``finished`` keys the scheduler needs to
            retire the batch on the next step.

    Returns:
        ``{request_id: vector}`` for every request that came back.
    """
    out: dict[int, np.ndarray] = {}
    model_output = None
    pending = False
    while len(out) < total:
        batch = engine.step(model_output)
        pending = False
        if batch["num_reqs"] == 0:
            break
        model_output = forward_fn(batch)
        pending = True
        ids = model_output.get("embed_req_ids")
        vecs = model_output.get("embed_vectors")
        if ids is not None and vecs is not None and len(ids) > 0:
            for rid, v in zip(ids.tolist(), vecs):
                out[int(rid)] = v

    # Retire the final batch's requests so they don't leak into the next
    # caller. (No-op when we broke out on an empty batch, whose input
    # ``model_output`` was already consumed by the step above.)
    if pending:
        engine.step(model_output)

    return out


class Embedder:
    """High-level embedding API.

    Combines:
      - TND C++ core (scheduling + batch assembly)
      - ``EmbeddingModelRunner`` (forward + pooling, no sampler / no CUDA
        graph decode path)
      - HuggingFace tokenizer
      - BERT CUDA-graph fast path (Frame B Phase 4) for bucket-eligible
        shapes — bypasses the C++ engine for ~4-5× lower bs=1 latency
    """

    # Above the largest captured bucket in ``BertCUDAGraphRunner``. Calls
    # beyond this fall back to the engine path. The runner itself fails
    # over to eager ``forward_padded`` for any unbucketed shape, so this
    # is a safety net rather than the primary gate.
    _BERT_FAST_PATH_MAX_BATCH = 256

    def __init__(
        self,
        model: str,
        dtype: str = "auto",
        device: str = "cuda",
        num_gpu_blocks: int = 4096,
        block_size: int = 16,
        max_num_seqs: int = 256,
        max_num_batched_tokens: int = 8192,
        max_blocks_per_seq: int | None = None,
        enable_prefix_caching: bool = True,
        kv_cache_dtype: str = "auto",
        trust_remote_code: bool = False,
        pooling: PoolingConfig | None = None,
        use_vmm_allocator: bool = False,
    ):
        # A configured plugin MODEL_SOURCE opens the model before the first read.
        from tnd._plugins import model_root as _plugin_model_root
        model, _ = _plugin_model_root(model)
        logger.info("Initializing TND Embedder with model: %s", model)

        session_log.log_llm_init(
            model=model, dtype=dtype, device=device,
            extra={
                "kind": "Embedder",
                "num_gpu_blocks": num_gpu_blocks,
                "block_size": block_size,
                "max_num_seqs": max_num_seqs,
                "kv_cache_dtype": kv_cache_dtype,
                "use_vmm_allocator": use_vmm_allocator,
            },
        )

        self.tokenizer = Tokenizer(model, trust_remote_code=trust_remote_code)

        # Auto-derive max_blocks_per_seq from model.max_position_embeddings
        # so encoder ctx caps (e.g. BGE-base 512) translate to the right
        # block table size without the caller having to math it out.
        hf_config = AutoConfig.from_pretrained(
            model, trust_remote_code=trust_remote_code,
        )
        if max_blocks_per_seq is None:
            max_blocks_per_seq = _default_max_blocks_per_seq(
                hf_config, block_size,
            )
            logger.info(
                "max_blocks_per_seq auto-derived: %d blocks "
                "(model.max_position_embeddings=%s, block_size=%d, "
                "per-seq token cap=%d)",
                max_blocks_per_seq,
                getattr(hf_config, "max_position_embeddings", "unknown"),
                block_size,
                max_blocks_per_seq * block_size,
            )
        self._max_blocks_per_seq = max_blocks_per_seq
        self._block_size = block_size

        engine_config = EngineConfig(
            cache=CacheConfig(
                num_gpu_blocks=num_gpu_blocks,
                block_size=block_size,
                enable_prefix_caching=enable_prefix_caching,
                kv_cache_dtype=kv_cache_dtype,
            ),
            scheduler=SchedulerConfig(
                max_num_seqs=max_num_seqs,
                max_num_batched_tokens=max_num_batched_tokens,
                enable_lpm_scheduling=False,
            ),
            max_blocks_per_seq=max_blocks_per_seq,
            vocab_size=self.tokenizer.vocab_size,
        )
        self.engine = PagedAttentionEngine(engine_config)

        from tnd.vmm_allocator import maybe_vmm_alloc_context
        with maybe_vmm_alloc_context(use_vmm_allocator):
            self.runner = EmbeddingModelRunner(
                model_name_or_path=model,
                dtype=dtype,
                device=device,
                num_gpu_blocks=num_gpu_blocks,
                block_size=block_size,
                trust_remote_code=trust_remote_code,
                max_batch_size=max_num_seqs,
                max_blocks_per_seq=max_blocks_per_seq,
                kv_cache_dtype=kv_cache_dtype,
                max_num_batched_tokens=max_num_batched_tokens,
            )

        # Pooler is REQUIRED for an Embedder. Resolve from the registry
        # (or accept user override). If neither produces one, fail loud —
        # an Embedder without a pooler is useless.
        pool_cfg = resolve_pooling_config(model, pooling)
        self._attach_pooler(pool_cfg)
        logger.info(
            "Pooler attached (strategy=%s, embed_dim=%d, normalize=%s)",
            pool_cfg.strategy, self.runner.pooler.embed_dim, pool_cfg.normalize,
        )

        self._next_request_id = 0
        # Lazy: built on first ``embed()`` call when model is BERT-family.
        self._bert_graph_runner = None

    # ------------------------------------------------------------------
    # Pooler attachment (lifted from the old ``LLM._attach_pooler``)
    # ------------------------------------------------------------------

    def _attach_pooler(self, pool_cfg: PoolingConfig) -> None:
        hidden_size = self.runner.config.hidden_size
        projection: torch.nn.Linear | None = None
        if pool_cfg.projection_path is not None:
            if pool_cfg.embed_dim is None:
                raise ValueError(
                    "PoolingConfig.embed_dim is required when projection_path is set."
                )
            state = torch.load(pool_cfg.projection_path, map_location="cpu")
            weight = state["weight"]
            projection = torch.nn.Linear(
                hidden_size, pool_cfg.embed_dim, bias=False,
            )
            projection.weight.data.copy_(weight)
            model_dtype = next(self.runner.model.parameters()).dtype
            projection = projection.to(device=self.runner.device, dtype=model_dtype)
        out_dtype = torch.float16 if pool_cfg.dtype == "fp16" else torch.float32
        pooler = Pooler(
            strategy=pool_cfg.strategy,
            hidden_size=hidden_size,
            normalize=pool_cfg.normalize,
            projection=projection,
            embed_dim=pool_cfg.embed_dim,
            out_dtype=out_dtype,
        )
        pooler = pooler.to(self.runner.device).eval()
        self.runner.pooler = pooler

    # ------------------------------------------------------------------
    # BERT fast path (Frame B Phase 4 + Task A in-graph pool)
    # ------------------------------------------------------------------

    def _get_bert_graph_runner(self):
        existing = getattr(self, "_bert_graph_runner", None)
        if existing is not None:
            return existing if existing is not False else None
        if self.runner.model.__class__.__name__ != "TndBertModel":
            self._bert_graph_runner = False
            return None
        try:
            from tnd.embedding.bert_cuda_graph import BertCUDAGraphRunner
            pooler = self.runner.pooler
            in_graph_pool = (
                pooler is not None
                and pooler.strategy in BertCUDAGraphRunner._IN_GRAPH_POOL_STRATEGIES
                and pooler.projection is None
                and os.environ.get("TND_DISABLE_INGRAPH_POOL") != "1"
            )
            self._bert_graph_runner = BertCUDAGraphRunner(
                model=self.runner.model,
                hidden_size=self.runner.config.hidden_size,
                device=self.runner.device,
                dtype=next(self.runner.model.parameters()).dtype,
                pool_strategy=pooler.strategy if in_graph_pool else None,
                normalize=pooler.normalize if in_graph_pool else True,
                out_dtype=pooler.out_dtype if in_graph_pool else None,
            )
            logger.info(
                "BertCUDAGraphRunner attached (in_graph_pool=%s)",
                self._bert_graph_runner.pool_strategy,
            )
        except Exception as e:
            logger.warning(f"Could not attach BertCUDAGraphRunner: {e}")
            self._bert_graph_runner = False
            return None
        return self._bert_graph_runner

    def _embed_bert_fast(self, prompts: list[str]) -> np.ndarray | None:
        """Frame B Phase 4 fast path. Returns ``None`` when not applicable."""
        if os.environ.get("TND_DISABLE_BERT_FAST") == "1":
            return None
        if len(prompts) > self._BERT_FAST_PATH_MAX_BATCH:
            return None
        runner = self._get_bert_graph_runner()
        if runner is None:
            return None

        encoded = self.tokenizer.hf_tokenizer(
            prompts, padding=True, truncation=True,
            max_length=getattr(self.tokenizer.hf_tokenizer, "model_max_length", 512),
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].to(self.runner.device)
        attention_mask = encoded["attention_mask"].to(self.runner.device)
        token_type_ids = encoded.get("token_type_ids")
        if token_type_ids is not None:
            token_type_ids = token_type_ids.to(self.runner.device)

        bs, seq = input_ids.shape
        if not runner.can_handle(bs, seq):
            return None

        with torch.inference_mode():
            out = runner.run(input_ids, attention_mask, token_type_ids)
            if runner.pool_strategy is None:
                out = self._pool_padded(out, attention_mask)
        return out.cpu().numpy()

    def _pool_padded(self, hidden, attention_mask):
        """Pool a padded ``[bs, seq, hidden]`` tensor + L2-normalize.

        Mirrors ``tnd.embedding.Pooler`` for the padded-input case (used
        when the fast-path runner emits raw hidden states because in-graph
        pool was disabled or unsupported for the strategy).
        """
        pooler = self.runner.pooler
        strategy = pooler.strategy
        if strategy == "cls":
            pooled = hidden[:, 0, :]
        elif strategy == "last_token":
            idx = attention_mask.sum(dim=1) - 1
            pooled = hidden[torch.arange(hidden.size(0), device=hidden.device), idx, :]
        elif strategy == "mean":
            mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        elif strategy == "weighted_mean":
            seq_len = hidden.size(1)
            w = torch.arange(
                1, seq_len + 1, device=hidden.device, dtype=hidden.dtype,
            ).unsqueeze(0)
            mask = attention_mask.to(hidden.dtype)
            w = w * mask
            w = w / w.sum(dim=1, keepdim=True).clamp(min=1e-9)
            pooled = (hidden * w.unsqueeze(-1)).sum(dim=1)
        else:
            raise ValueError(f"Unknown pooling strategy: {strategy!r}")
        if pooler.projection is not None:
            pooled = pooler.projection(pooled)
        if pooler.normalize:
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=-1)
        return pooled.to(pooler.out_dtype)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def embed(self, prompts: str | list[str]) -> np.ndarray:
        """Compute embeddings for one or more prompts.

        Returns a numpy array of shape ``[N, embed_dim]``, dtype matching
        the pooler's ``out_dtype`` (fp16 by default for BGE-family).
        """
        if isinstance(prompts, str):
            prompts = [prompts]

        # Frame B Phase 4 fast path (BERT models, bucket-eligible).
        fast = self._embed_bert_fast(prompts)
        if fast is not None:
            return fast

        # Engine path — for decoder-as-embedder models (Qwen, Mistral) or
        # BERT shapes that fall outside the captured-bucket set.
        base_id = self._next_request_id
        self._next_request_id += len(prompts)
        for i, prompt in enumerate(prompts):
            tokens = self.tokenizer.encode(prompt)
            _validate_request_size(
                num_prompt_tokens=len(tokens),
                max_new_tokens=0,
                max_blocks_per_seq=self._max_blocks_per_seq,
                block_size=self._block_size,
            )
            self.engine.add_request(
                base_id + i, tokens, max_new_tokens=0, task="embed",
            )

        total = len(prompts)
        out = _drain_embed_requests(self.engine, total, self.runner.forward)

        try:
            return np.stack([out[base_id + i] for i in range(total)], axis=0)
        except KeyError as exc:
            missing = [base_id + i for i in range(total) if base_id + i not in out]
            raise RuntimeError(
                f"Embedder.embed() did not receive vectors for "
                f"{len(missing)} request(s): {missing}"
            ) from exc

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Release C++ engine + model. Safe to call multiple times."""
        if getattr(self, "engine", None) is not None:
            try:
                self.engine.close()
            except Exception:
                pass
            self.engine = None

    def __enter__(self) -> "Embedder":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
