"""Embedding model runner: forward pass + pooling for the embedding API.

Sister to ``GenerationModelRunner``: same model, KV cache, FlashInfer
setup (via the shared ``BaseModelRunner``), but the forward path runs
``skip_lm_head=True`` and the pooler instead of the sampler. No CUDA
graph (embedding requests always carry prefill — captured graphs are
decode-only by design), no grammar, no sampling.

Embedding-batch contract from the C++ engine:
  - Every request in the batch has ``task='embed'``
  - Batch carries ``embed_token_starts``, ``embed_token_ends``,
    ``embed_req_ids``, ``embed_req_indices`` and ``num_embed_reqs == num_reqs``
  - Requests retire after one prefill step (no autoregressive loop, no
    KV write — ``slot_mapping=-1`` sentinel)
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from tnd.model_runner_base import BaseModelRunner

logger = logging.getLogger(__name__)


class EmbeddingModelRunner(BaseModelRunner):
    """Runs model forward + pooler for embedding batches."""

    #: Embedding batches are prefill-only (see the module docstring), so the v1 decode
    #: shared-memory start check does not apply (ARCH-1).
    _serves_decode = False

    def __init__(
        self,
        model_name_or_path: str,
        dtype: str = "auto",
        device: str = "cuda",
        num_gpu_blocks: int = 4096,
        block_size: int = 16,
        trust_remote_code: bool = False,
        max_batch_size: int = 128,
        max_blocks_per_seq: int = 128,
        kv_cache_dtype: str = "auto",
        max_num_batched_tokens: int = 0,
    ):
        super().__init__(
            model_name_or_path=model_name_or_path,
            dtype=dtype, device=device,
            num_gpu_blocks=num_gpu_blocks, block_size=block_size,
            trust_remote_code=trust_remote_code,
            max_batch_size=max_batch_size,
            max_blocks_per_seq=max_blocks_per_seq,
            kv_cache_dtype=kv_cache_dtype,
            max_num_batched_tokens=max_num_batched_tokens,
        )

        # Pooling head: assigned by ``Embedder`` after resolving the model's
        # pooling strategy from ``tnd.embedding.registry``.
        self.pooler: Optional[nn.Module] = None

    @torch.inference_mode()
    def forward(self, batch: dict) -> dict:
        """Run forward + pool on an embedding batch.

        Args:
            batch: Dict from PagedAttentionEngine.step() — same contract
                as the generation runner, plus the embed-specific keys
                ``embed_token_starts``, ``embed_token_ends``,
                ``embed_req_ids``, ``embed_req_indices``.

        Returns:
            Dict with:
              - req_ids:        [num_reqs] np.ndarray (uint64)
              - req_indices:    [num_reqs] np.ndarray (int32)
              - tokens:         [num_reqs] zeros (placeholder; embed
                                requests don't emit tokens — C++ scheduler
                                retires them via ``TaskType==EMBED``)
              - finished:       [num_reqs] True
              - embed_req_ids:  [num_embed] np.ndarray (uint64)
              - embed_vectors:  [num_embed, embed_dim] np.ndarray (fp16)
        """
        with self._forward_lock:
            return self._forward_impl(batch)

    def _forward_impl(self, batch: dict) -> dict:
        num_reqs = batch["num_reqs"]
        num_tokens = batch["num_tokens"]
        num_decodes = batch["num_decodes"]
        num_prefills = batch["num_prefills"]

        if num_reqs == 0:
            return {
                "req_ids": np.array([], dtype=np.uint64),
                "req_indices": np.array([], dtype=np.int32),
                "tokens": np.array([], dtype=np.int32),
                "finished": np.array([], dtype=bool),
                "embed_req_ids": np.array([], dtype=np.uint64),
                "embed_vectors": np.zeros((0, 0), dtype=np.float16),
            }

        num_embed = int(batch.get("num_embed_reqs", 0))
        if num_embed != num_reqs:
            raise RuntimeError(
                "EmbeddingModelRunner expected an all-embed batch but "
                f"got {num_embed} embed of {num_reqs} requests. Generation "
                "requests must go through GenerationModelRunner."
            )
        if self.pooler is None:
            raise RuntimeError(
                "EmbeddingModelRunner has no pooler attached. The Embedder "
                "wrapper assigns one from tnd.embedding.registry after "
                "model load — make sure the model is registered or pass an "
                "explicit PoolingConfig to Embedder(...)."
            )

        max_seq_len = int(batch.get("max_seq_len", 0))

        token_ids = torch.from_numpy(
            np.asarray(batch["token_ids"][:num_tokens])
        ).to(device=self.device, dtype=torch.long, non_blocking=True)
        positions = torch.from_numpy(
            np.asarray(batch["positions"][:num_tokens])
        ).to(device=self.device, dtype=torch.long, non_blocking=True)
        slot_mapping = torch.from_numpy(
            np.asarray(batch["slot_mapping"][:num_tokens])
        ).to(device=self.device, dtype=torch.long, non_blocking=True)
        block_table = torch.from_numpy(
            np.asarray(batch["block_table"][:num_reqs])
        ).to(device=self.device, dtype=torch.long, non_blocking=True)
        seq_lens = torch.from_numpy(
            np.asarray(batch["seq_lens"][:num_reqs])
        ).to(device=self.device, dtype=torch.long, non_blocking=True)
        query_start_loc = torch.from_numpy(
            np.asarray(batch["query_start_loc"][:num_reqs + 1])
        ).to(device=self.device, dtype=torch.long, non_blocking=True)

        try:
            _, hidden_states = self.model(
                token_ids=token_ids,
                positions=positions,
                kv_cache=self.kv_cache,
                slot_mapping=slot_mapping,
                block_table=block_table,
                seq_lens=seq_lens,
                query_start_loc=query_start_loc,
                num_decodes=num_decodes,
                num_prefills=num_prefills,
                max_seq_len=max_seq_len,
                skip_lm_head=True,
            )
        finally:
            # Embed batches are always prefill-only, so the FlashInfer plan
            # state isn't used here — but flip the flag anyway so any
            # subsequent caller doesn't read a stale plan from a generation
            # runner sharing the kv_cache (defensive; shouldn't happen).
            if self.kv_cache._flashinfer_runner is not None:
                self.kv_cache._flashinfer_runner._plan_valid = False

        starts = torch.from_numpy(
            np.asarray(batch["embed_token_starts"][:num_embed])
        ).to(device=self.device, dtype=torch.long, non_blocking=True)
        ends = torch.from_numpy(
            np.asarray(batch["embed_token_ends"][:num_embed])
        ).to(device=self.device, dtype=torch.long, non_blocking=True)
        vectors = self.pooler(hidden_states, starts, ends)  # [num_embed, embed_dim]

        req_ids = np.asarray(batch["req_ids"][:num_reqs]).copy().astype(np.uint64)
        req_indices = np.asarray(batch["req_indices"][:num_reqs]).copy().astype(np.int32)
        embed_req_ids = np.asarray(
            batch["embed_req_ids"][:num_embed]
        ).copy().astype(np.uint64)

        return {
            "req_ids": req_ids,
            "req_indices": req_indices,
            # Placeholders so the generation-style downstream consumer that
            # peeks at "tokens"/"finished" doesn't crash. The scheduler is
            # the source of truth for embed-request retirement.
            "tokens": np.zeros(num_reqs, dtype=np.int32),
            "finished": np.ones(num_reqs, dtype=bool),
            "embed_req_ids": embed_req_ids,
            "embed_vectors": vectors.cpu().numpy(),
        }
