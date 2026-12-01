"""Encoder-mode CUDA-graph capture for BERT-family embedders (Frame B Phase 4).

The existing ``CUDAGraphRunner`` (``python/tnd/cuda_graph.py``) captures
*decode* forward passes — one new token per request, fixed batch size,
KV-cache reads. BERT encoders are different: one-shot prefill, no KV
cache, variable sequence length.

This runner captures ``TndBertModel.forward_padded`` at fixed (bs, seq)
buckets. Inputs are written into static GPU buffers; the captured graph
runs the full 12-layer encoder forward in one launch.

Expected win: at bs=1 short-seq, the BGE-base forward is dominated by
CPU kernel-launch overhead (~360 launches × ~10 μs each ≈ 3-4 ms out of
a ~7 ms total). Replaying a captured graph eliminates that overhead.

Frame B Task A (2026-05-19): optionally captures the pooler + L2
normalize step INSIDE the graph. When ``pool_strategy`` is set at
construction, the graph emits ``[bs, hidden]`` final embeddings (not
raw ``[bs, seq, hidden]`` hidden states), eliminating ~5 kernel launches
and one D2D clone of the full hidden-state tensor per call.
"""
from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


# Bucket set chosen from the kernel-target doc (12 cells), expanded with
# some smaller-seq variants common in production search queries.
_DEFAULT_BUCKETS: tuple[tuple[int, int], ...] = (
    (1, 32), (1, 64), (1, 128), (1, 256), (1, 512),
    (4, 64), (4, 128), (4, 256),
    (8, 64), (8, 128), (8, 256), (8, 512),
    (16, 128), (16, 256),
    (32, 64), (32, 128), (32, 256), (32, 512),
    (64, 128), (64, 256),
    (128, 128), (128, 256), (128, 512),
)


def _select_bucket(
    bs: int, seq: int, buckets: tuple[tuple[int, int], ...],
) -> Optional[tuple[int, int]]:
    """Smallest (bb, ss) with bb >= bs AND ss >= seq.

    Returns ``None`` if no bucket can accommodate the request — caller
    should fall back to the eager varlen path.
    """
    candidates = [(bb, ss) for (bb, ss) in buckets if bb >= bs and ss >= seq]
    if not candidates:
        return None
    # Pick smallest (bs*seq) area to minimize wasted compute on pad tokens.
    return min(candidates, key=lambda x: x[0] * x[1])


class BertCUDAGraphRunner:
    """Captures one ``torch.cuda.CUDAGraph`` per (bs, seq) bucket.

    Usage:
        runner = BertCUDAGraphRunner(bert_model, hidden=768, device="cuda")
        runner.capture_all()  # capture all default buckets up front
        out = runner.run(input_ids, attention_mask, token_type_ids)
        # out: [bs, seq, hidden]; pad positions undefined (mask-aware pooler).
    """

    # Pool strategies eligible for in-graph capture. ``None`` means
    # the graph emits raw hidden states and the caller pools externally.
    _IN_GRAPH_POOL_STRATEGIES = ("cls", "mean", "last_token", "weighted_mean")

    def __init__(
        self,
        model: "torch.nn.Module",
        hidden_size: int,
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
        buckets: tuple[tuple[int, int], ...] = _DEFAULT_BUCKETS,
        pool_strategy: Optional[str] = None,
        normalize: bool = True,
        projection: Optional[torch.nn.Linear] = None,
        out_dtype: Optional[torch.dtype] = None,
    ) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required for BertCUDAGraphRunner")
        if not hasattr(model, "forward_padded"):
            raise TypeError(
                "model must expose forward_padded(input_ids, attention_mask, "
                "token_type_ids) — currently only TndBertModel does."
            )
        if pool_strategy is not None and pool_strategy not in self._IN_GRAPH_POOL_STRATEGIES:
            raise ValueError(
                f"pool_strategy must be one of {self._IN_GRAPH_POOL_STRATEGIES} or None, "
                f"got {pool_strategy!r}"
            )
        self.model = model
        self.hidden_size = hidden_size
        self.device = device
        self.dtype = dtype
        self.buckets = tuple(sorted(set(buckets)))
        self.pool_strategy = pool_strategy
        self.normalize = normalize
        self.projection = projection

        # CLS-pool last-layer slice optimization (2026-05-25): when the
        # pooler is CLS, the LAST encoder layer can slice to position 0
        # after its attention SDPA — skipping ~99% of its FFN+LN work.
        # The encoder reads this flag in forward_padded.
        if pool_strategy == "cls" and hasattr(model, "encoder"):
            model.encoder._cls_pool_last_layer_active = True
        self.embed_dim = (
            projection.out_features if projection is not None else hidden_size
        )
        self.out_dtype = out_dtype if out_dtype is not None else dtype

        # Largest bucket sizes — static buffers are sized to fit any bucket.
        max_bs = max(bb for (bb, _) in self.buckets)
        max_seq = max(ss for (_, ss) in self.buckets)
        self.max_bs = max_bs
        self.max_seq = max_seq

        # Static input buffers (always-allocated; reused across replays).
        self._input_ids = torch.zeros(max_bs, max_seq, dtype=torch.long, device=device)
        self._attention_mask = torch.zeros(max_bs, max_seq, dtype=torch.long, device=device)
        self._token_type_ids = torch.zeros(max_bs, max_seq, dtype=torch.long, device=device)
        # Static output buffer for the raw-hidden-states path.
        self._hidden_states = torch.zeros(
            max_bs, max_seq, hidden_size, dtype=dtype, device=device,
        )
        # Static output buffer for the in-graph-pooled path. Sized to the
        # final embed_dim so projection output fits when present.
        if pool_strategy is not None:
            self._pooled_output = torch.zeros(
                max_bs, self.embed_dim, dtype=self.out_dtype, device=device,
            )
        else:
            self._pooled_output = None

        # One graph per (bs, seq) bucket. Lazily captured on first request.
        self._pool = torch.cuda.graph_pool_handle()
        self._graphs: dict[tuple[int, int], torch.cuda.CUDAGraph] = {}

    # -------------------------------------------------------------------
    # Internals
    # -------------------------------------------------------------------

    def _pool_inside_graph(
        self,
        hidden: torch.Tensor,        # [bs, seq, hidden]
        mask: torch.Tensor,          # [bs, seq] long (1=real, 0=pad)
    ) -> torch.Tensor:               # [bs, embed_dim] in out_dtype
        """Compute pool + (optional projection) + L2 normalize inside the
        captured region. Mirrors ``LLM._pool_padded`` semantics so the
        in-graph and out-of-graph paths produce identical embeddings.
        """
        s = self.pool_strategy
        if s == "cls":
            pooled = hidden[:, 0, :]
        elif s == "mean":
            m = mask.unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9)
        elif s == "last_token":
            idx = mask.sum(dim=1) - 1
            pooled = hidden[torch.arange(hidden.size(0), device=hidden.device), idx, :]
        elif s == "weighted_mean":
            seq_len = hidden.size(1)
            w = torch.arange(
                1, seq_len + 1, device=hidden.device, dtype=hidden.dtype,
            ).unsqueeze(0)
            m = mask.to(hidden.dtype)
            w = w * m
            w = w / w.sum(dim=1, keepdim=True).clamp(min=1e-9)
            pooled = (hidden * w.unsqueeze(-1)).sum(dim=1)
        else:  # pragma: no cover — guarded in __init__
            raise ValueError(f"Unknown pool strategy: {s!r}")
        if self.projection is not None:
            pooled = self.projection(pooled)
        if self.normalize:
            pooled = F.normalize(pooled, p=2, dim=-1)
        return pooled.to(self.out_dtype)

    def _capture(self, bucket: tuple[int, int]) -> None:
        """Warmup + capture one bucket's graph."""
        bs, seq = bucket
        logger.info(
            "BertCUDAGraphRunner capturing bucket=(%d, %d) in_graph_pool=%s",
            bs, seq, self.pool_strategy,
        )

        # Seed with valid dummy data.
        with torch.no_grad():
            self._input_ids[:bs, :seq].fill_(1)
            self._attention_mask[:bs, :seq].fill_(1)
            self._token_type_ids[:bs, :seq].fill_(0)

        # Warmup on a side stream (required by torch.cuda.graph semantics).
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                out = self.model.forward_padded(
                    self._input_ids[:bs, :seq],
                    self._attention_mask[:bs, :seq],
                    self._token_type_ids[:bs, :seq],
                )
                if self.pool_strategy is not None:
                    pooled = self._pool_inside_graph(
                        out, self._attention_mask[:bs, :seq],
                    )
                    self._pooled_output[:bs].copy_(pooled)
                else:
                    self._hidden_states[:bs, :seq].copy_(out)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._pool):
            out = self.model.forward_padded(
                self._input_ids[:bs, :seq],
                self._attention_mask[:bs, :seq],
                self._token_type_ids[:bs, :seq],
            )
            if self.pool_strategy is not None:
                pooled = self._pool_inside_graph(
                    out, self._attention_mask[:bs, :seq],
                )
                self._pooled_output[:bs].copy_(pooled)
            else:
                self._hidden_states[:bs, :seq].copy_(out)
        self._graphs[bucket] = graph

    # -------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------

    def capture_all(self) -> None:
        """Pre-capture every bucket up front (reverse order — largest first
        — so smaller graphs reuse the shared memory pool)."""
        for bucket in reversed(self.buckets):
            if bucket not in self._graphs:
                self._capture(bucket)

    def can_handle(self, bs: int, seq: int) -> bool:
        """True if some bucket can accommodate this (bs, seq)."""
        return _select_bucket(bs, seq, self.buckets) is not None

    def run(
        self,
        input_ids: torch.Tensor,         # [bs, seq] long
        attention_mask: torch.Tensor,    # [bs, seq] long
        token_type_ids: Optional[torch.Tensor] = None,  # [bs, seq] long or None
    ) -> torch.Tensor:
        """Pick a bucket, copy inputs in, replay, return the captured output.

        When ``pool_strategy`` is set, returns ``[bs, embed_dim]`` in
        ``out_dtype`` (final embeddings, already pooled and L2-normalized).
        Otherwise returns ``[bs, seq, hidden]`` raw hidden states.

        Out-of-range inputs fall back to a normal model.forward_padded call
        (no graph capture). Caller can check `can_handle()` first if it
        wants to know.
        """
        bs, seq = input_ids.shape
        bucket = _select_bucket(bs, seq, self.buckets)
        if bucket is None:
            # Out of bucket — just run eagerly. Pool externally if needed.
            out = self.model.forward_padded(
                input_ids, attention_mask, token_type_ids,
            )
            if self.pool_strategy is not None:
                return self._pool_inside_graph(out, attention_mask)
            return out
        bb, ss = bucket
        if bucket not in self._graphs:
            self._capture(bucket)

        # Copy inputs into the static buffer's prefix.
        # Pad-fill the rest so the graph runs deterministically.
        with torch.no_grad():
            self._input_ids[:bs, :seq].copy_(input_ids)
            self._input_ids[bs:bb, :].fill_(0)         # pad-batch rows
            self._input_ids[:bs, seq:ss].fill_(0)       # pad-seq columns
            self._attention_mask[:bs, :seq].copy_(attention_mask)
            self._attention_mask[bs:bb, :].fill_(0)
            self._attention_mask[:bs, seq:ss].fill_(0)
            if token_type_ids is None:
                self._token_type_ids[:bb, :ss].fill_(0)
            else:
                self._token_type_ids[:bs, :seq].copy_(token_type_ids)
                self._token_type_ids[bs:bb, :].fill_(0)
                self._token_type_ids[:bs, seq:ss].fill_(0)

        self._graphs[bucket].replay()

        if self.pool_strategy is not None:
            return self._pooled_output[:bs].clone()
        # Return only the real region; the graph wrote into [:bb, :ss].
        return self._hidden_states[:bs, :seq].clone()
