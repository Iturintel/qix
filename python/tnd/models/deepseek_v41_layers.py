"""DeepSeek-V4.1 layers as torch modules, named exactly as the checkpoint names them.

The checkpoint names the reference model's parameters, so a module here uses
the same parameter names and loads by identity
(``deepseek_v41_loader.classify_v41_key``). Each module is checked against the
reference class on a CPU (``tests/test_deepseek_v41_reference_oracle.py``).

The modules keep no sequence state. State that lives across steps (a partial
compressor group, the caches) belongs to the caller, which in the engine is the
paged arena. So one module serves a paged batch, a prefill chunk and a decode
step.

Part of the V4.1-Flash model port, Phases 3-5.
"""

from __future__ import annotations

import os
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["EngramTable", "V41Compressor", "V41Engram", "V41Indexer", "V41RMSNorm",
           "prefill_visibility", "rope", "select_candidate_blocks"]

FP8_BLOCK = 32

# Bytes the indexer's per-head score temporaries may take before `V41Indexer.scores`
# splits its queries into slices. A ratio-1 layer scores every token of the context
# before the candidate mask, so at a 2,048-token chunk and 60k tokens of context one
# `[B, S, 32, T]` bf16 temporary is 7.9 GB per layer, three times over (the product,
# its ReLU, the weighted product). The KV sizer's activation headroom is 1 GiB.
_INDEX_SCORE_ENV = "TND_V41_INDEX_SCORE_MB"
_INDEX_SCORE_DEFAULT_MB = 512


def _index_score_budget_bytes() -> int:
    """``TND_V41_INDEX_SCORE_MB`` in bytes (default 512 MiB); 0 never splits."""
    raw = os.environ.get(_INDEX_SCORE_ENV, "").strip()
    if not raw:
        return _INDEX_SCORE_DEFAULT_MB * 2 ** 20
    if not raw.isdigit():
        raise ValueError(f"{_INDEX_SCORE_ENV}={raw!r} is not a size in MiB")
    return int(raw) * 2 ** 20


class EngramTable(nn.Module):
    """One Engram table, whole or one row shard of it.

    ``weight`` is FP8 E4M3 ``[rows, head_dim]``, ``scale`` E8M0 ``[rows, head_dim / 32]``:
    the checkpoint's own layout, kept as stored. A lookup dequantises only the rows
    it reads.

    ``offload=True`` keeps ``weight`` and ``scale`` in host memory (``TND_V41_ENGRAM_OFFLOAD``):
    moving the module (``.to``, ``to_empty``) leaves them on the host, and a lookup
    gathers only the rows it reads there and copies those bytes to the device the ids
    came from. The dequantisation is exact, so the output equals a device-resident
    table's. vLLM does the same for V4.1 (``--engram-config '{"cpu_offload":true}'``,
    pinned host memory read through UVA); this path gathers on the host instead, so
    the table is not pinned.

    ``shard = (rank, world)`` keeps rows ``[rank * part, (rank + 1) * part)`` with
    ``part = ceil(num_embeddings / world)``, as the reference's
    ``ParallelEngramEmbedding`` does. A lookup of a row another shard holds
    returns zeros. Summing the ``world`` shards' results (an all-reduce) gives the
    whole table's result exactly, because exactly one shard holds each row.
    """

    def __init__(self, num_embeddings: int, head_dim: int, shard: tuple[int, int] = (0, 1),
                 device=None, offload: bool = False):
        super().__init__()
        self.offload = bool(offload)
        # Where lookups return their rows. A device-resident table answers on its own
        # device; an offloaded one on the device the module was last moved to.
        self.compute_device = torch.device("cpu")
        rank, world = shard
        if world < 1 or not 0 <= rank < world:
            raise ValueError(f"shard must be (rank, world) with 0 <= rank < world, got {shard}")
        if head_dim % FP8_BLOCK:
            raise ValueError(f"head_dim {head_dim} is not a multiple of the FP8 block {FP8_BLOCK}")
        self.num_embeddings = num_embeddings
        self.head_dim = head_dim
        self.part = -(-num_embeddings // world)
        self.lo = rank * self.part
        self.hi = self.lo + self.part
        self.weight = nn.Parameter(
            torch.zeros(self.part, head_dim, dtype=torch.float8_e4m3fn, device=device),
            requires_grad=False)
        self.scale = nn.Parameter(
            torch.ones(self.part, head_dim // FP8_BLOCK, device=device).to(torch.float8_e8m0fnu),
            requires_grad=False)

    @property
    def lookup_device(self) -> torch.device:
        """The device a lookup's rows land on."""
        return self.compute_device if self.offload else self.weight.device

    def _apply(self, fn, recurse=True):
        """``.to`` / ``to_empty`` / ``.cuda``: an offloaded table's ``weight`` and ``scale``
        stay in host memory (a meta tensor is materialised there); everything else
        moves as usual, and the move's target becomes the lookup device."""
        if not self.offload:
            return super()._apply(fn, recurse)
        probe = fn(torch.empty(0))
        if probe.device.type not in ("cpu", "meta"):
            self.compute_device = probe.device
        saved = {k: self._parameters.pop(k) for k in ("weight", "scale")}
        try:
            super()._apply(fn, recurse)
        finally:
            for k, p in saved.items():
                if p.is_meta:
                    p = nn.Parameter(torch.empty_like(p, device="cpu"), requires_grad=False)
                self._parameters[k] = p
        return self

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """``ids`` ``[...]`` int64 row ids -> ``[..., head_dim]`` bf16, on ``ids``' device."""
        dev = ids.device
        if self.offload:
            ids = ids.to(self.weight.device)
        outside = (ids < self.lo) | (ids >= self.hi)
        local = (ids - self.lo).masked_fill(outside, 0)
        packed = self.read_rows(local)
        if self.offload:
            packed, outside = packed.to(dev, non_blocking=True), outside.to(dev)
        vals = self.dequant_rows(packed)
        return vals.masked_fill(outside.unsqueeze(-1), 0)

    def read_rows(self, local: torch.Tensor) -> torch.Tensor:
        """Rows at local indices ``local`` ``[n]`` as stored: ``[n, head_dim + head_dim/32]``
        uint8, the FP8 payload then the E8M0 scales. 264 bytes a row on V4.1-Flash,
        which is what an owner sends a requesting rank. An offloaded table gathers on
        the host and returns the bytes on ``local``'s device."""
        if self.offload and local.device != self.weight.device:
            return self.read_rows(local.to(self.weight.device)).to(local.device, non_blocking=True)
        return torch.cat([F.embedding(local, self.weight).view(torch.uint8),
                          F.embedding(local, self.scale).view(torch.uint8)], dim=-1)

    def dequant_rows(self, packed: torch.Tensor) -> torch.Tensor:
        """``read_rows`` bytes -> ``[..., head_dim]`` bf16."""
        hd = self.head_dim
        vals = packed[..., :hd].contiguous().view(torch.float8_e4m3fn).float()
        sc = packed[..., hd:].contiguous().view(torch.float8_e8m0fnu).float()
        return (vals.unflatten(-1, (-1, FP8_BLOCK)) * sc.unsqueeze(-1)).flatten(-2).to(torch.bfloat16)


class V41Engram(nn.Module):
    """An Engram layer: table rows in, a gated update of the hc-copy stream out.

    Reference ``Engram.forward``:
    - ``wkv`` turns the token's ``n_hash_cols`` rows into one key per hc copy plus
      one shared value;
    - the gate per (token, copy) is ``sigmoid(signed_sqrt(dot))``, where ``dot`` is the
      stream and the key, each RMS-normalised over ``dim``, multiplied through
      ``q_weight * k_weight`` and summed;
    - the stream gets ``gate * value`` added.

    A token with ``token_mask`` False passes through unchanged.
    """

    def __init__(self, dim: int, hc_mult: int, num_embeddings: int, n_hash_cols: int,
                 head_dim: int, eps: float, shard: tuple[int, int] = (0, 1),
                 dtype: torch.dtype = torch.bfloat16, device=None, offload: bool = False):
        super().__init__()
        self.dim, self.hc_mult, self.eps = dim, hc_mult, eps
        self.n_hash_cols = n_hash_cols
        self.embed = EngramTable(num_embeddings, head_dim, shard, device=device, offload=offload)
        self.wkv = nn.Linear(n_hash_cols * head_dim, dim * (hc_mult + 1), bias=False,
                             dtype=dtype, device=device)
        self.q_weight = nn.Parameter(torch.ones(hc_mult, dim, device=device))
        self.k_weight = nn.Parameter(torch.ones(hc_mult, dim, device=device))

    def forward(self, x: torch.Tensor, hash_ids: torch.Tensor,
                token_mask: torch.Tensor | None = None,
                reduce: Callable[[torch.Tensor], torch.Tensor] | None = None,
                lookup: Callable[[torch.Tensor], torch.Tensor] | None = None) -> torch.Tensor:
        """``x`` ``[..., hc, dim]``; ``hash_ids`` ``[..., n_hash_cols]`` (this layer's
        columns of ``NgramHasher.hash_ids``); ``token_mask`` ``[...]`` bool or None.

        A row-sharded table needs exactly one of:

        - ``reduce``: when every shard sees the same tokens (a replicated batch, as
          in the reference): each shard looks up what it owns and the all-reduce
          sums the shards.
        - ``lookup``: when each rank has its own tokens (data-parallel attention,
          DEP): ``lookup(hash_ids)`` returns the rows from their owners
          (``deepseek_v41_engram_ep.EngramExchange``).

        A whole table takes neither.
        """
        if hash_ids.shape[-1] != self.n_hash_cols:
            raise ValueError(f"expected {self.n_hash_cols} hash columns, got {hash_ids.shape[-1]}")
        sharded = self.embed.part < self.embed.num_embeddings
        if (reduce is not None) and (lookup is not None):
            raise ValueError("pass `reduce` or `lookup`, not both")
        if sharded != ((reduce is not None) or (lookup is not None)):
            raise ValueError("a sharded table needs `reduce` (replicated tokens) or `lookup` "
                             "(per-rank tokens); a whole table takes neither")
        if lookup is not None:
            vals = lookup(hash_ids)
        else:
            vals = self.embed(hash_ids)
            if reduce is not None:
                vals = reduce(vals)
        kv = self.wkv(vals.flatten(-2).to(self.wkv.weight.dtype))
        weight = self.q_weight.float() * self.k_weight.float()
        from tnd.kernels.v41_engram_triton import engram_fused, engram_gate
        if engram_fused(x) and x.dtype == torch.bfloat16 and kv.dtype == torch.bfloat16:
            # one launch for the chain below (V4.1 fused kernels, row 4)
            return engram_gate(x, kv, weight, self.eps, token_mask)
        key, value = kv.split([self.hc_mult * self.dim, self.dim], dim=-1)
        key = key.float().unflatten(-1, (self.hc_mult, self.dim))
        h = x.float()
        rstd = (torch.rsqrt(h.square().mean(-1) + self.eps)
                * torch.rsqrt(key.square().mean(-1) + self.eps))
        dot = (h * weight * key).sum(-1) * rstd * self.dim ** -0.5
        gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
        if token_mask is not None:
            gate = gate.masked_fill(~token_mask.unsqueeze(-1), 0)
        return (h + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(x.dtype)


class V41RMSNorm(nn.Module):
    """``weight * x / rms(x)`` in fp32, back in ``x``'s dtype (reference ``RMSNorm``)."""

    def __init__(self, dim: int, eps: float, device=None):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, device=device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.float()
        h = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + self.eps)
        return (self.weight * h).to(x.dtype)


class V41Compressor(nn.Module):
    """A KV source's compressor: ``ratio`` consecutive tokens -> one cache entry.

    ``ratio == 1``: the entry is ``norm(wkv(x))``, one per token, in ``x``'s dtype.
    ``ratio > 1``: ``wkv`` and ``wgate`` run in fp32. The entry is the sum of the
    group's ``kv`` rows weighted by ``softmax(score)`` over the group, then ``norm``
    (reference ``Compressor``).

    The entry is returned before RoPE: the indexer reads the unrotated form, and
    the attention layer rotates it. The module holds no partial group. The caller
    keeps ``project``'s rows until a group is complete, then calls ``pool``.
    Parameter names (``wkv``, ``wgate``, ``norm``) are the checkpoint's.
    """

    def __init__(self, dim: int, head_dim: int, ratio: int, eps: float, device=None):
        super().__init__()
        if ratio < 1:
            raise ValueError(f"a compressor needs ratio >= 1, got {ratio}")
        self.ratio = ratio
        wdt = torch.float32 if ratio > 1 else torch.bfloat16
        self.norm = V41RMSNorm(head_dim, eps, device=device)
        self.wkv = nn.Linear(dim, head_dim, bias=False, dtype=wdt, device=device)
        if ratio > 1:
            self.wgate = nn.Linear(dim, head_dim, bias=False, dtype=wdt, device=device)

    def project(self, x: torch.Tensor):
        """``x`` ``[..., dim]`` -> ``(kv, score)``, ``[..., head_dim]`` each.
        ``score`` is None at ratio 1."""
        if self.ratio == 1:
            return self.wkv(x.to(self.wkv.weight.dtype)).to(x.dtype), None
        xf = x.float()
        return self.wkv(xf), self.wgate(xf)

    def pool(self, kv: torch.Tensor, score: torch.Tensor | None,
             out_dtype: torch.dtype) -> torch.Tensor:
        """Whole groups to entries.

        ratio 1: ``kv`` ``[..., n, head_dim]`` -> ``[..., n, head_dim]``.
        ratio r: ``kv`` and ``score`` ``[..., n * r, head_dim]`` -> ``[..., n, head_dim]``.
        """
        if self.ratio == 1:
            return self._norm(kv.to(out_dtype))
        if kv.shape[-2] % self.ratio:
            raise ValueError(f"{kv.shape[-2]} rows are not whole groups of {self.ratio}")
        kv = kv.unflatten(-2, (-1, self.ratio))
        score = score.unflatten(-2, (-1, self.ratio))
        pooled = (kv * score.softmax(dim=-2)).sum(dim=-2)
        return self._norm(pooled.to(out_dtype))

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        """`norm` as one launch on CUDA (`rms_weighted`, row 5), else the module."""
        from tnd.models.deepseek_v41_model import compress_fused
        if x.dtype == torch.bfloat16 and compress_fused(x, x):
            from tnd.kernels.v4_decode_fused import rms_weighted
            return rms_weighted(x, self.norm.weight, self.norm.eps)
        return self.norm(x)


def select_candidate_blocks(logits: torch.Tensor, compress_lens, topk_blocks: int,
                            block_size: int) -> torch.Tensor:
    """The first level of DeepSeek-V4.1's two-level selection (layer 20).

    ``logits`` ``[..., n]`` index scores, ``-inf`` where a query cannot reach the
    position. Each block of ``block_size`` positions scores its best position. The
    block holding the query's newest position is always kept: it is only partly
    filled and holds the most recent tokens. The ``topk_blocks`` best blocks
    survive, minus any whose score is ``-inf``. Returns a bool mask shaped like
    ``logits``: True where a position lies in a kept block.

    ``compress_lens`` is the number of positions each query can see: an int at
    decode, a tensor broadcasting against ``logits``' leading dims at prefill.
    Transcribed from the reference ``select_candidate_blocks``.
    """
    width = logits.size(-1)
    scores = F.pad(logits, (0, -width % block_size), value=float("-inf"))
    scores = scores.unflatten(-1, (-1, block_size)).amax(dim=-1)
    n_blocks = scores.size(-1)
    last = (compress_lens - 1) // block_size
    scores = scores.masked_fill(torch.arange(n_blocks, device=logits.device) == last,
                                float("inf"))
    top = scores.topk(min(topk_blocks, n_blocks), dim=-1)
    keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(
        -1, top.indices, top.values > float("-inf"))
    return keep.repeat_interleave(block_size, dim=-1)[..., :width]


def rope(x: torch.Tensor, freqs: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    """Rotate ``x``'s last dim as interleaved pairs (reference ``apply_rotary_emb``).

    ``x`` is ``[B, S, d]`` or ``[B, S, H, d]``. ``freqs`` is complex, one row per
    position: ``[S, d/2]`` shared across the batch, or ``[B, S, d/2]`` when each
    batch row sits at its own positions (a paged decode batch). The heads share
    it. ``inverse`` conjugates the rotation. Returns a new tensor in ``x``'s dtype.
    """
    xc = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
    f = freqs.conj() if inverse else freqs
    lead = f.size(0) if f.dim() == 3 else 1
    f = (f.reshape(lead, xc.size(1), 1, xc.size(-1)) if xc.dim() == 4
         else f.reshape(lead, xc.size(1), xc.size(-1)))
    return torch.view_as_real(xc * f).flatten(-2).to(x.dtype)


def _rope_tail(x: torch.Tensor, rd: int, freqs: torch.Tensor) -> torch.Tensor:
    return torch.cat([x[..., :-rd], rope(x[..., -rd:], freqs)], dim=-1)


def prefill_visibility(seqlen: int, ratio: int, device=None):
    """How many compressed entries each of a prefill's queries can see, and the
    ``[seqlen, seqlen // ratio]`` mask of entries it cannot (an entry becomes
    visible once the query has passed its last token)."""
    lens = (torch.arange(1, seqlen + 1, device=device) // ratio).unsqueeze(-1)
    hidden = torch.arange(seqlen // ratio, device=device) >= lens
    return lens, hidden


class V41Indexer(nn.Module):
    """An index source's indexer, without its key cache.

    Parameter names are the checkpoint's: ``wq_b``, ``weights_proj``, and for the
    layer that owns the keys (a KV source) ``wk`` and ``k_norm``.

    - ``keys``: compressed latents (before RoPE) -> index keys. RoPE on the last
      ``rope_head_dim`` dims, then the FP4 round trip with E8M0 scales per 32.
    - ``scores``: queries against the keys -> ``[B, S, T]``. Per head: ``q . k``,
      ReLU, times the head's learned weight; then the sum over heads. The dtype flow
      is the reference's: bf16 einsum, bf16 products.
    - ``select``: top-k entries per query, in position order. An entry the query
      cannot reach is -1; the rest are shifted by ``offset``, where the
      compressed entries start in the attention's concatenated KV.

    Masking a prefill's future entries, and the candidate blocks, is the caller's.
    It knows the layer's role (``deepseek_v41.LayerRole``).
    """

    def __init__(self, dim: int, q_lora_rank: int, head_dim: int, n_heads: int,
                 index_head_dim: int, rope_head_dim: int, owns_keys: bool, eps: float,
                 device=None, dense_fp8: bool = False):
        super().__init__()
        self.n_heads, self.index_head_dim, self.rd = n_heads, index_head_dim, rope_head_dim
        if dense_fp8:
            from tnd.models.deepseek_v4_fp8_linear import Fp8BlockLinear
            self.wq_b = Fp8BlockLinear(q_lora_rank, n_heads * index_head_dim, block=FP8_BLOCK,
                                       device=device)
        else:
            self.wq_b = nn.Linear(q_lora_rank, n_heads * index_head_dim, bias=False,
                                  dtype=torch.bfloat16, device=device)
        self.weights_proj = nn.Linear(dim, n_heads, bias=False, dtype=torch.bfloat16,
                                      device=device)
        self.owns_keys = owns_keys
        if owns_keys:
            self.wk = nn.Linear(head_dim, index_head_dim, bias=False, dtype=torch.bfloat16,
                                device=device)
            self.k_norm = V41RMSNorm(index_head_dim, eps, device=device)

    def keys(self, latent: torch.Tensor, freqs: torch.Tensor, positions=None, table=None,
             dst=None, out=None):
        """``latent`` ``[B, T, head_dim]`` -> ``[B, T, index_head_dim]``; ``freqs`` the
        RoPE row of each entry's first token. ``positions`` ``[T]`` + ``table``: the
        norm and the RoPE tail + FP4 round trip as two launches (`rms_weighted`,
        `index_query_rows`; `compress_fused`); with ``dst`` + ``out`` the kernel writes
        the key arena itself and returns None."""
        if not self.owns_keys:
            raise RuntimeError("this indexer reads another layer's keys; it has no wk")
        k = self.wk(latent.to(self.wk.weight.dtype))
        from tnd.models.deepseek_v41_model import compress_fused
        if compress_fused(k, positions):
            from tnd.kernels.v4_decode_fused import rms_weighted
            from tnd.kernels.v4_index_prefill import index_query_rows
            lead = k.shape[:-1]
            k = rms_weighted(k, self.k_norm.weight, self.k_norm.eps)
            r = index_query_rows(k.reshape(-1, self.index_head_dim), table, positions, 1,
                                 self.index_head_dim, self.rd, 32, hadamard=False, dst=dst, out=out)
            return None if r is None else r.view(*lead, self.index_head_dim)
        from tnd.models.deepseek_v4_quant import fp4_act_quant
        k = self.k_norm(k)
        return fp4_act_quant(_rope_tail(k, self.rd, freqs), 32)

    def scores(self, x: torch.Tensor, qr: torch.Tensor, freqs_q: torch.Tensor,
               index_k: torch.Tensor) -> torch.Tensor:
        """``x`` ``[B, S, dim]`` (the attention input), ``qr`` ``[B, S, q_lora_rank]``,
        ``freqs_q`` ``[S, rd/2]``, ``index_k`` ``[B, T, index_head_dim]`` -> ``[B, S, T]``.

        Each query's scores depend only on that query, so when the ``[B, S, H, T]``
        temporaries would pass ``TND_V41_INDEX_SCORE_MB`` the queries run in slices
        of ``S`` and the slices are concatenated. The math per query is unchanged."""
        q, w = self.queries(x, qr, freqs_q)
        return self.score(q, w, index_k)

    def queries(self, x: torch.Tensor, qr: torch.Tensor, freqs_q: torch.Tensor,
                positions=None, table=None):
        """The index queries ``q [B, S, H, index_head_dim]`` and head weights ``w [B, S, H]``.

        Split from ``score`` so a caller that slices its rows (``V41PagedRunner._index_scores``)
        runs these two GEMMs once over every row: a GEMM over fewer rows can round differently.
        ``positions`` + ``table``: the RoPE tail and the fp4 round trip as one launch
        (V4's `index_query_rows` without its Hadamard rotation, `rope_fused`)."""
        from tnd.models.deepseek_v4_quant import fp4_act_quant
        from tnd.models.deepseek_v41_model import rope_fused
        wdt = self.wq_b.weight.dtype
        q = self.wq_b(qr.to(torch.bfloat16 if wdt == torch.uint8 else wdt))
        if rope_fused(q, positions):
            from tnd.kernels.v4_index_prefill import index_query_rows
            B, S = q.shape[:2]
            q = index_query_rows(q.reshape(B * S, -1), table, positions.reshape(-1), self.n_heads,
                                 self.index_head_dim, self.rd, 32, hadamard=False)
            q = q.view(B, S, self.n_heads, self.index_head_dim)
        else:
            q = q.unflatten(-1, (self.n_heads, self.index_head_dim))
            q = fp4_act_quant(_rope_tail(q, self.rd, freqs_q), 32)
        w = self.weights_proj(x.to(self.weights_proj.weight.dtype)) * (
            self.index_head_dim ** -0.5 * self.n_heads ** -0.5)
        return q, w

    def score(self, q: torch.Tensor, w: torch.Tensor, index_k: torch.Tensor) -> torch.Tensor:
        """``q``, ``w`` from ``queries`` against ``index_k [B, T, index_head_dim]`` -> ``[B, S, T]``,
        in query slices under ``TND_V41_INDEX_SCORE_MB``."""
        B, S, H, _ = q.shape
        per_query = 3 * B * H * index_k.shape[1] * q.element_size()
        budget = _index_score_budget_bytes()
        step = S if budget <= 0 or per_query * S <= budget else max(1, budget // per_query)
        if step >= S:
            return self._score_slice(q, w, index_k)
        return torch.cat([self._score_slice(q[:, i:i + step], w[:, i:i + step], index_k)
                          for i in range(0, S, step)], dim=1)

    @staticmethod
    def _score_slice(q: torch.Tensor, w: torch.Tensor, index_k: torch.Tensor) -> torch.Tensor:
        s = torch.einsum("bshd,btd->bsht", q, index_k)
        return (s.relu() * w.unsqueeze(-1)).sum(dim=2)

    @staticmethod
    def score_fused(q: torch.Tensor, w: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
        """`score` for ONE row's queries ``q [1, S, H, D]``, ``w [1, S, H]`` against its
        entries ``keys [T, D]`` as V4's one-launch kernel (`index_score_fused`, the
        epilogue inside, no ``[S, H, T]`` temporary) with V4.1's bf16 rounding points:
        ``[1, S, T]`` bf16. Plan-2026-10-26-v41-fused-kernels row 3."""
        from tnd.kernels.v4_index_score import index_score_fused
        B, S, H, D = q.shape
        if B != 1:
            raise ValueError(f"score_fused takes one row's queries, got {B}")
        out = index_score_fused(q.view(S, H, D), keys, w.view(S, H), round_bf16=True)
        return out.view(1, S, -1)

    @staticmethod
    def score_gathered(q: torch.Tensor, w: torch.Tensor, arena_flat: torch.Tensor,
                       flat_ids: torch.Tensor, valid: torch.Tensor | None = None,
                       as_key: bool = True) -> torch.Tensor:
        """`score` for one query per row, ``q [B, 1, H, D]``, ``w [B, 1, H]``, against each
        row's entries read by flat id from ``arena_flat [N, D]`` inside the kernel
        (`index_score_gathered`; ``flat_ids [B, T]`` int64, -1 = none, scored -inf):
        ``[B, 1, T]`` bf16 with V4.1's rounding points. No ``[B, T, D]`` copy.
        ``valid [B, T]`` bool (D2c): the selection's KEY form instead, ``[B, T]`` int64
        keys of the masked bf16 scores (`tnd.dsa_index.low_index_key`), for
        `topk_flat_from_keys`; with ``as_key=False`` the masked bf16 scores themselves
        (``-0.0`` folded), for `topk_flat_wide`."""
        from tnd.kernels.v4_index_score import index_score_gathered
        B, S, H, D = q.shape
        if S != 1:
            raise ValueError(f"score_gathered takes one query per row, got {S}")
        out = index_score_gathered(q.view(B, H, D), arena_flat, flat_ids, w.view(B, H),
                                   round_bf16=True, valid=valid, as_key=as_key)
        return out if valid is not None else out.view(B, 1, -1)

    @staticmethod
    def select_gathered(q: torch.Tensor, w: torch.Tensor, arena_flat: torch.Tensor,
                        flat_ids: torch.Tensor, valid: torch.Tensor, k: int,
                        block_table: torch.Tensor, ratio: int, block_size: int) -> torch.Tensor:
        """`score_gathered` and the top ``k`` of each row in two launches (D2c, the KEY
        route): the kernel writes the int64 key of each bf16 score (``-inf`` where
        ``valid`` is False or the id is -1), `topk_flat_from_keys` takes the top ``k``
        and maps them to int32 flat ids into the attention arena (``block_table``,
        ``block_size // ratio`` entries per block), in entry order, -1 = none. Equal
        scores go to the lower entry. Rows wider than `TOPK_FLAT_MAX_KC` take the
        masked bf16 score and `topk_flat_wide` instead, with the same result, when
        FlashInfer's top-k is there (perf/v41-select-fused 6d4e484b)."""
        from tnd.kernels.v4_index_score import (TOPK_FLAT_MAX_KC, index_score_gathered,
                                                topk_flat_from_keys, topk_flat_wide,
                                                wide_topk_available)
        B, S, H, D = q.shape
        if S != 1:
            raise ValueError(f"select_gathered takes one query per row, got {S}")
        if flat_ids.shape[1] > TOPK_FLAT_MAX_KC and wide_topk_available():
            score = index_score_gathered(q.view(B, H, D), arena_flat, flat_ids, w.view(B, H),
                                         valid=valid, round_bf16=True, as_key=False)
            return topk_flat_wide(score, k, block_table, ratio, block_size, block_size // ratio)
        key = index_score_gathered(q.view(B, H, D), arena_flat, flat_ids, w.view(B, H),
                                   valid=valid, round_bf16=True)
        return topk_flat_from_keys(key, k, block_table, ratio, block_size, block_size // ratio)

    @staticmethod
    def score_twin(q: torch.Tensor, w: torch.Tensor, index_k: torch.Tensor) -> torch.Tensor:
        """The fused kernels' arithmetic in torch, rounding point by rounding point:
        the dot rounded to bf16, relu, the product with the head weight rounded to
        bf16, the head sum in fp32, rounded to bf16. The same ops `_score_slice`
        runs (a bf16 einsum rounds its output; a bf16 product rounds; a bf16 sum
        accumulates in fp32 and rounds once), written out so the kernel can be read
        against it."""
        s = torch.einsum("bshd,btd->bsht", q.float(), index_k.float()).to(torch.bfloat16)
        p = (s.relu().float() * w.float().unsqueeze(-1)).to(torch.bfloat16)
        return p.float().sum(dim=2).to(torch.bfloat16)

    @staticmethod
    def select(index_score: torch.Tensor, compress_lens, index_topk: int,
               n_entries: int, offset: int) -> torch.Tensor:
        """Top-``min(index_topk, n_entries)`` per query, sorted by position; an
        unreachable pick is -1, the rest are shifted by ``offset``. int32."""
        k = min(index_topk, n_entries)
        idxs = index_score.topk(k, dim=-1, sorted=False).indices.sort(dim=-1).values
        return torch.where(idxs < compress_lens, idxs + offset, -1).int()

