"""Pluggable pooling head for embedding requests.

Receives the full ``hidden_states`` ``[num_tokens, hidden_size]`` from a
model forward pass plus the ``embed_token_starts`` / ``embed_token_ends``
index arrays produced by the C++ ``BatchAssembler``, and returns one
``[num_embed_reqs, embed_dim]`` tensor.

Decoder-only models running under causal attention SHOULD use
``last_token`` pooling. ``mean`` and ``weighted_mean`` are kept for parity
with public embedders that fine-tune for those strategies; they are
mathematically defensible only when the embedder was trained with that
pooling op.
"""

from __future__ import annotations

from typing import Literal, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


PoolingStrategy = Literal["last_token", "mean", "cls", "weighted_mean"]


class Pooler(nn.Module):
    """Pool per-request token spans into one fixed-size vector each.

    Args:
        strategy: which token positions to reduce over.
        hidden_size: model hidden size (= input dim).
        normalize: L2-normalize the output vectors.
        projection: optional ``nn.Linear`` applied after pooling. When set,
            ``embed_dim`` is taken from ``projection.out_features``.
        embed_dim: output dim. Defaults to ``hidden_size`` when no projection.
        out_dtype: dtype of the returned tensor (default fp16 to halve the
            wire/disk size of the eventual D2H copy).
    """

    def __init__(
        self,
        strategy: PoolingStrategy,
        hidden_size: int,
        normalize: bool = True,
        projection: Optional[nn.Linear] = None,
        embed_dim: Optional[int] = None,
        out_dtype: torch.dtype = torch.float16,
    ) -> None:
        super().__init__()
        if strategy not in ("last_token", "mean", "cls", "weighted_mean"):
            raise ValueError(f"unknown pooling strategy: {strategy!r}")
        self.strategy = strategy
        self.normalize = normalize
        self.projection = projection
        self.out_dtype = out_dtype
        if projection is None:
            if embed_dim is not None and embed_dim != hidden_size:
                raise ValueError(
                    f"embed_dim={embed_dim} != hidden_size={hidden_size} "
                    f"requires a projection layer."
                )
            self.embed_dim = hidden_size
        else:
            self.embed_dim = projection.out_features

    @torch.inference_mode()
    def forward(
        self,
        hidden_states: torch.Tensor,   # [num_tokens, H]
        embed_starts: torch.Tensor,    # [k], int64
        embed_ends: torch.Tensor,      # [k], int64
    ) -> torch.Tensor:                  # [k, embed_dim], dtype=out_dtype
        if embed_starts.numel() == 0:
            return torch.empty(
                (0, self.embed_dim), dtype=self.out_dtype, device=hidden_states.device,
            )
        if self.strategy == "last_token":
            idx = embed_ends - 1
            pooled = hidden_states.index_select(0, idx)
        elif self.strategy == "cls":
            pooled = hidden_states.index_select(0, embed_starts)
        elif self.strategy == "mean":
            pooled = _segment_mean(hidden_states, embed_starts, embed_ends)
        elif self.strategy == "weighted_mean":
            pooled = _segment_weighted_mean(hidden_states, embed_starts, embed_ends)
        else:  # unreachable — validated in __init__
            raise ValueError(self.strategy)

        if self.projection is not None:
            pooled = self.projection(pooled)
        if self.normalize:
            pooled = F.normalize(pooled, p=2, dim=-1)
        return pooled.to(self.out_dtype)


def _segment_mean(
    hs: torch.Tensor, starts: torch.Tensor, ends: torch.Tensor,
) -> torch.Tensor:
    parts = []
    for s, e in zip(starts.tolist(), ends.tolist()):
        parts.append(hs[s:e].mean(dim=0))
    return torch.stack(parts, dim=0)


def _segment_weighted_mean(
    hs: torch.Tensor, starts: torch.Tensor, ends: torch.Tensor,
) -> torch.Tensor:
    # Linear-decay positional weights as used by E5 / GTE long-context
    # variants:  w_t = (t + 1) / sum_{t'=0..L-1}(t' + 1)  where t is the
    # in-sequence position (0 = first token).
    parts = []
    for s, e in zip(starts.tolist(), ends.tolist()):
        length = int(e) - int(s)
        w = torch.arange(1, length + 1, device=hs.device, dtype=hs.dtype)
        w = w / w.sum()
        parts.append((hs[s:e] * w.unsqueeze(-1)).sum(dim=0))
    return torch.stack(parts, dim=0)
