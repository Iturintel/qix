"""DeepSeek-V4.1 as a TND model: eager, batch-major caches, driven by layer roles.

This is TND's own V4.1 forward, built from the modules in ``deepseek_v41_layers``
plus V4's MoE. It reproduces the reference ``Transformer.forward``, with one
structural difference. The reference hands compressed KV, index keys and selections
down the stack through single global slots (``SharedAttentionRuntime``). Here each
layer reads from the layer its ``LayerRole`` names (``kv_from``, ``index_keys_from``,
``topk_from``). That is the form the paged engine needs: a reader layer addresses its
source's arena.

The caches are per batch row, indexed by position, as the reference's are. The paged
version replaces them with block arenas; the per-layer arithmetic stays the same.
Text only, no drafting (DSpark), batch size and positions as in the reference API:
``forward(input_ids [B, S], start_pos)``, with ``start_pos == 0`` for a prefill and
``S == 1`` after it.

Parameter names are the checkpoint's, so ``deepseek_v41_loader.coverage`` runs
against this module tree.

Part of the V4.1-Flash model port, Phases 2-6.
"""

from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from tnd.models.deepseek_v41 import LayerRole, V41Config, layer_roles
from tnd.models.deepseek_v41_engram import EngramLayout, NgramHasher
from tnd.models.deepseek_v41_layers import (
    FP8_BLOCK,
    V41Compressor,
    V41Engram,
    V41Indexer,
    V41RMSNorm,
    prefill_visibility,
    rope,
    select_candidate_blocks,
)

__all__ = ["V41Attention", "V41Block", "V41Model", "window_slots"]


def _dense_linear(fp8: bool, bf: dict, device):
    """The constructor of one dense projection: ``Fp8BlockLinear(block=32)`` holding
    the checkpoint's bytes (the reference's ``act_quant(x, 32)`` + FP8 GEMM), or a
    bf16 ``nn.Linear`` whose weight is dequantised at load."""
    if fp8:
        from tnd.models.deepseek_v4_fp8_linear import Fp8BlockLinear
        return lambda i, o: Fp8BlockLinear(i, o, block=FP8_BLOCK, device=device)
    return lambda i, o: nn.Linear(i, o, **bf)


def flat_attention_tables(kv: torch.Tensor, idxs: torch.Tensor):
    """``kv [B, N, D]``, ``idxs [B, S, K]`` -> one table ``[B * N, D]`` and the ids into it
    ``[B * S, K]`` int32 (-1 stays -1)."""
    B, N, D = kv.shape
    off = (torch.arange(B, device=idxs.device) * N).view(B, 1, 1)
    flat = torch.where(idxs >= 0, idxs.long() + off, torch.full_like(idxs, -1, dtype=torch.long))
    return kv.reshape(B * N, D), flat.reshape(-1, idxs.shape[-1]).int()


def _attend_cuda(q, kv, idxs, sink, scale):
    """``V41Attention.attend`` on V4-Flash's CUDA kernels, or None when neither takes
    the call (no Triton, a head dim that is not a power of two)."""
    from tnd.kernels import v4_flashmla_prefill as fm
    from tnd.kernels.v4_sparse_attn_split import HAVE_TRITON, sparse_attn_2src
    B, S, H, D = q.shape
    q2 = q.reshape(B * S, H, D)
    tab, ids = flat_attention_tables(kv, idxs)
    if fm.enabled(q2):
        o = fm.attend_tables(q2, tab, ids, None, None, sink, scale)
    elif HAVE_TRITON and not D & (D - 1):
        o = sparse_attn_2src(q2, tab.to(q.dtype), ids, None, None, sink, scale)
    else:
        return None
    return o.view(B, S, H, D)


def _rope_tail(x: torch.Tensor, rd: int, freqs: torch.Tensor, inverse: bool = False):
    return torch.cat([x[..., :-rd], rope(x[..., -rd:], freqs, inverse)], dim=-1)


_ROPE_FUSED_ENV = "TND_V41_ROPE_FUSED"
_INDEX_FUSED_ENV = "TND_V41_INDEX_FUSED"
_COMPRESS_FUSED_ENV = "TND_V41_COMPRESS_FUSED"


def compress_fused(x: torch.Tensor, positions) -> bool:
    """Whether the compressor's entries and the index keys run V4's fused kernels
    (V4.1 fused kernels, row 5: `rms_weighted` for the norms,
    `index_query_rows` for the RoPE tail + FP4 round trip, scattered into the
    arena): on CUDA with Triton, when the caller passed device ``positions`` and
    the rotary table, unless ``TND_V41_COMPRESS_FUSED=0``."""
    if positions is None or not x.is_cuda or os.environ.get(_COMPRESS_FUSED_ENV, "1") == "0":
        return False
    from tnd.kernels.v4_decode_fused import HAVE_TRITON
    return HAVE_TRITON


def index_fused(x: torch.Tensor) -> bool:
    """Whether the index scores run V4's fused kernels (V4.1 fused
    kernels, row 3: `V41Indexer.score_fused` / `score_gathered`): on CUDA with
    Triton unless ``TND_V41_INDEX_FUSED=0``. `V41Indexer.score` is the reference."""
    if not x.is_cuda or os.environ.get(_INDEX_FUSED_ENV, "1") == "0":
        return False
    from tnd.kernels.v4_index_score import _HAS_TRITON
    return _HAS_TRITON


def select_fusable(cfg) -> bool:
    """Whether the fused decode selection (D2c's KEY route) returns the chain's ids under
    candidate masks. The chain keeps a masked (-inf) pick inside a row's entries; the
    kernel writes it as -1. They agree while the kept candidate blocks always hold more
    finite entries than ``index_topk``: every kept block but the row's newest is full.
    True for V4.1-Flash-1017 (2,048 x 8 >= 512 + 8); small test configs may fall below
    (perf/v41-select-fused df43d3e7)."""
    return cfg.candidate_topk_blocks * cfg.candidate_block_size >= (
        cfg.index_topk + cfg.candidate_block_size)


def rope_fused(x: torch.Tensor, positions) -> bool:
    """Whether the projection chains run V4's fused kernels (V4.1
    fused kernels, row 2: `rms_weighted`, `heads_rope`, `norm_rope_write_v41`,
    `index_query_rows`): on CUDA with Triton, when the caller passed device
    ``positions`` and the rotary table, unless ``TND_V41_ROPE_FUSED=0``. The torch
    chain (`_rope_tail` and friends) is the reference everywhere else."""
    if positions is None or not x.is_cuda or os.environ.get(_ROPE_FUSED_ENV, "1") == "0":
        return False
    from tnd.kernels.v4_decode_fused import HAVE_TRITON
    return HAVE_TRITON


def window_slots(window: int, bsz: int, seqlen: int, start_pos: int,
                 device=None) -> torch.Tensor:
    """Which window entries each query attends, ``[bsz, seqlen, min(seqlen, window)]``
    at a prefill and ``[bsz, 1, window]`` at a decode step; -1 is empty.

    Prefill (``start_pos == 0``): query ``i`` attends chunk rows
    ``max(0, i - window + 1) .. i``. Decode: the ring of ``window`` slots, oldest
    first, with slots past ``start_pos`` empty while the ring fills (reference
    ``get_window_topk_idxs``).
    """
    if start_pos == 0:
        end = torch.arange(seqlen, device=device).unsqueeze(1)
        idxs = (end - window + 1).clamp(0) + torch.arange(min(seqlen, window), device=device)
        idxs = torch.where(idxs > end, -1, idxs)
    else:
        oldest = start_pos % window + 1
        idxs = torch.cat([torch.arange(oldest, window, device=device),
                          torch.arange(oldest, device=device)])
        idxs = torch.where(idxs > start_pos, -1, idxs)
    return idxs.int().unsqueeze(0).expand(bsz, -1, -1).contiguous()


class V41Attention(nn.Module):
    """One layer's attention: query and window projections, the grouped low-rank
    output, the attention sink, and (by role) a compressor and an indexer.

    The caches live in ``V41Model``; this module only computes.
    """

    def __init__(self, cfg: V41Config, role: LayerRole, device=None, dense_fp8: bool = False):
        super().__init__()
        d, H, D = cfg.dim, cfg.n_heads, cfg.head_dim
        self.n_heads, self.head_dim, self.rd = H, D, cfg.rope_head_dim
        self.n_groups, self.o_lora_rank = cfg.o_groups, cfg.o_lora_rank
        self.softmax_scale = D ** -0.5
        bf = dict(bias=False, dtype=torch.bfloat16, device=device)
        self.attn_sink = nn.Parameter(torch.zeros(H, device=device))
        lin = _dense_linear(dense_fp8, bf, device)
        self.wq_a = lin(d, cfg.q_lora_rank)
        self.q_norm = V41RMSNorm(cfg.q_lora_rank, cfg.norm_eps, device=device)
        self.wq_b = lin(cfg.q_lora_rank, H * D)
        self.wkv = lin(d, D)
        self.kv_norm = V41RMSNorm(D, cfg.norm_eps, device=device)
        self.wo_a = nn.Linear(H * D // cfg.o_groups, cfg.o_groups * cfg.o_lora_rank, **bf)
        self.wo_b = lin(cfg.o_groups * cfg.o_lora_rank, d)
        self.compressor = (V41Compressor(d, D, role.ratio, cfg.norm_eps, device=device)
                           if role.kv_source else None)
        self.indexer = (V41Indexer(d, cfg.q_lora_rank, D, cfg.index_n_heads, cfg.index_head_dim,
                                   cfg.rope_head_dim, role.index_keys_from == role.layer,
                                   cfg.norm_eps, device=device, dense_fp8=dense_fp8)
                        if role.index_source else None)

    def queries(self, x: torch.Tensor, freqs: torch.Tensor, positions=None, table=None):
        """``x`` ``[B, S, dim]`` -> ``(q [B, S, H, D], qr [B, S, q_lora_rank])``.
        ``freqs`` is each token's RoPE row ``[B, S, rd/2]`` (the torch chain);
        ``positions`` ``[B, S]`` on the device with the whole ``table`` ``[P, rd/2]``
        selects the fused kernels (`rope_fused`): one launch for the norm, one for
        the rotation, no copy of ``q``."""
        if rope_fused(x, positions):
            from tnd.kernels.v4_decode_fused import heads_rope, rms_weighted
            B, S = x.shape[:2]
            qr = rms_weighted(self.wq_a(x), self.q_norm.weight, self.q_norm.eps)
            q = heads_rope(self.wq_b(qr).reshape(B * S, self.n_heads, self.head_dim), table,
                           positions.reshape(-1), self.rd)
            return q.view(B, S, self.n_heads, self.head_dim), qr
        qr = self.q_norm(self.wq_a(x))
        q = self.wq_b(qr).unflatten(-1, (self.n_heads, self.head_dim))
        return _rope_tail(q, self.rd, freqs), qr

    def window_kv(self, x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
        """This layer's window K/V for ``x``: norm, RoPE tail, FP8 round trip with a
        power-of-two scale per 32 (the whole vector, RoPE tail included)."""
        from tnd.kernels.v4_fp8_linear import fp8_round_trip
        kv = _rope_tail(self.kv_norm(self.wkv(x)), self.rd, freqs)
        return fp8_round_trip(kv, 32)

    def window_kv_write(self, x: torch.Tensor, freqs: torch.Tensor, window, layer: int,
                        slots: torch.Tensor, positions=None, table=None) -> torch.Tensor:
        """`window_kv` and its write into ``window`` (`V41WindowStore.write` at
        ``slots [B*S]``, -1 = trash) as one call: the fused kernel
        (`norm_rope_write_v41`) when `rope_fused`, else the two torch steps.
        Returns the kv ``[B, S, D]`` the attention table holds."""
        B, S = x.shape[:2]
        if rope_fused(x, positions):
            from tnd.kernels.v4_decode_fused import norm_rope_write_v41
            kv = norm_rope_write_v41(self.wkv(x).reshape(B * S, self.head_dim), self.kv_norm.weight,
                                     self.kv_norm.eps, table, positions.reshape(-1), window, layer,
                                     slots, self.rd)
            return kv.view(B, S, self.head_dim)
        kv = self.window_kv(x, freqs)
        window.write(layer, slots, kv.reshape(B * S, -1))
        return kv

    def cache_entries(self, latent: torch.Tensor, freqs: torch.Tensor, positions=None,
                      table=None, dst=None, out=None):
        """A source's compressed latents as they enter its cache: RoPE tail, then FP4
        with an E4M3 scale per 16. ``positions`` ``[T]`` + ``table``: one launch
        (`index_query_rows`, `compress_fused`); with ``dst`` ``[T]`` flat arena rows
        and ``out`` the arena's ``[N, D]`` view the kernel writes the arena itself and
        returns None."""
        if compress_fused(latent, positions):
            from tnd.kernels.v4_index_prefill import index_query_rows
            lead = latent.shape[:-1]
            r = index_query_rows(latent.reshape(-1, self.head_dim), table, positions, 1,
                                 self.head_dim, self.rd, 16, hadamard=False, e4m3_scale=True,
                                 dst=dst, out=out)
            return None if r is None else r.view(*lead, self.head_dim)
        from tnd.models.deepseek_v4_quant import fp4_act_quant_e4m3
        return fp4_act_quant_e4m3(_rope_tail(latent, self.rd, freqs), 16)

    def attend_and_project(self, q: torch.Tensor, kv: torch.Tensor, idxs: torch.Tensor,
                           freqs: torch.Tensor) -> torch.Tensor:
        """Sparse attention over ``kv`` at ``idxs``, the query rotation removed from
        the output, then the grouped low-rank output projection."""
        return self.project(self.attend(q, kv, idxs), freqs)

    def attend(self, q: torch.Tensor, kv: torch.Tensor, idxs: torch.Tensor,
               check: bool = True) -> torch.Tensor:
        """The reference sparse attention of ``q [B, S, H, D]`` over ``kv [B, N, D]`` at
        ``idxs [B, S, K]`` (-1 = nothing), attention sink included. ``check=False``
        skips the host-side bounds check of ``idxs`` (a caller that built them).

        On CUDA the call runs V4-Flash's kernels on one flat table (row ``b`` of
        ``kv`` moves by ``b * N``): FlashMLA's SM100 sparse prefill where
        ``v4_flashmla_prefill.enabled`` (sm_100 family, 64 heads of 512,
        ``TND_V4_FLASHMLA_PREFILL``), else the Triton ``sparse_attn_2src``. The fp32
        reference is the CPU path."""
        if q.is_cuda:
            o = _attend_cuda(q, kv, idxs, self.attn_sink, self.softmax_scale)
            if o is not None:
                return o
        from tnd.kernels.v4_sparse_attn import sparse_attn
        return sparse_attn(q, kv, self.attn_sink, idxs.to(torch.int64), self.softmax_scale,
                           check=check)

    def project(self, o: torch.Tensor, freqs: torch.Tensor, positions=None, table=None) -> torch.Tensor:
        """The attention output ``o [B, S, H, D]`` -> ``[B, S, dim]``: the query rotation
        removed, then the grouped low-rank output projection. Split from
        ``attend_and_project`` so the paged decode road can attend with another kernel.
        ``positions`` + ``table``: the de-rotation as one launch (`rope_fused`)."""
        B, S = o.shape[:2]
        if rope_fused(o, positions):
            from tnd.kernels.v4_decode_fused import heads_rope
            o = heads_rope(o.reshape(B * S, self.n_heads, self.head_dim), table,
                           positions.reshape(-1), self.rd, inverse=True).view(o.shape)
        else:
            o = _rope_tail(o, self.rd, freqs, inverse=True)
        o = o.view(B, S, self.n_groups, -1)
        wo_a = self.wo_a.weight.view(self.n_groups, self.o_lora_rank, -1)
        o = torch.einsum("bsgd,grd->bsgr", o, wo_a)
        return self.wo_b(o.flatten(2))


class V41Block(nn.Module):
    """One layer: attention and FFN, each between ``hc_pre`` and ``hc_post``.

    V4.1's ordering (reference ``Block.forward``): each sublayer computes mixes from
    the stream it receives. It uses that set's ``post`` and ``comb`` itself, but hands
    its ``pre`` to the NEXT sublayer. So attention collapses the stream with the
    previous layer's FFN ``pre``, and the FFN with this attention's ``pre``.
    """

    def __init__(self, cfg: V41Config, role: LayerRole, n_engram_rows: int = 0,
                 device=None, stacked_experts: bool = False,
                 engram_shard: tuple[int, int] = (0, 1), engram_offload: bool = False,
                 dense_fp8: bool = False):
        super().__init__()
        from tnd.models.deepseek_v4_moe import V4MoE
        self.role = role
        self.hc, self.iters = cfg.hc_mult, cfg.hc_sinkhorn_iters
        self.norm_eps, self.hc_eps = cfg.norm_eps, cfg.hc_eps
        self.attn = V41Attention(cfg, role, device=device, dense_fp8=dense_fp8)
        n_exp = cfg.n_routed_experts if not role.is_draft else (
            cfg.dspark_n_routed_experts or cfg.n_routed_experts)
        n_act = cfg.n_activated_experts if not role.is_draft else (
            cfg.dspark_n_activated_experts or cfg.n_activated_experts)
        self.ffn = V4MoE(role.layer, cfg.dim, cfg.moe_inter_dim, n_exp, n_act, cfg.vocab_size,
                         num_hash_layers=0, n_shared_experts=cfg.n_shared_experts,
                         score_func=cfg.score_func, route_scale=cfg.route_scale,
                         swiglu_limit=cfg.swiglu_limit, dtype=torch.bfloat16,
                         packed_experts=stacked_experts, stacked_experts=stacked_experts,
                         dense_fp8=False)
        self.engram = None
        if role.engram:
            n_cols = (cfg.engram_max_ngram_size - 1) * cfg.engram_n_heads
            self.engram = V41Engram(cfg.dim, cfg.hc_mult, n_engram_rows, n_cols,
                                    cfg.engram_head_dim, cfg.norm_eps, shard=engram_shard,
                                    device=device, offload=engram_offload)
        self.attn_norm = V41RMSNorm(cfg.dim, cfg.norm_eps, device=device)
        self.ffn_norm = V41RMSNorm(cfg.dim, cfg.norm_eps, device=device)
        mix = (2 + cfg.hc_mult) * cfg.hc_mult
        f32 = dict(dtype=torch.float32, device=device)
        self.hc_attn_fn = nn.Parameter(torch.zeros(mix, cfg.hc_mult * cfg.dim, **f32))
        self.hc_ffn_fn = nn.Parameter(torch.zeros(mix, cfg.hc_mult * cfg.dim, **f32))
        self.hc_attn_base = nn.Parameter(torch.zeros(mix, **f32))
        self.hc_ffn_base = nn.Parameter(torch.zeros(mix, **f32))
        self.hc_attn_scale = nn.Parameter(torch.zeros(3, **f32))
        self.hc_ffn_scale = nn.Parameter(torch.zeros(3, **f32))

    def hc_mixes(self, x, fn, scale, base):
        """``(pre, post, comb)`` for the stream ``x`` ``[B, S, hc, d]``.

        The split + Sinkhorn is V4's one-launch Triton kernel on CUDA
        (``v4_sinkhorn.hc_split_sinkhorn_fused``, as V4's ``mhc.hc_pre`` uses), and
        the torch reference ``mhc.hc_split_sinkhorn`` elsewhere. The torch form is a
        20-iteration loop of small launches: ~6,000 per decode step over 80 calls,
        54 ms of a 236 ms V4.1 decode step on 4x B200 (2026-10-21 profile)."""
        from tnd.kernels.v4_sinkhorn import hc_split_sinkhorn_fused
        xf = x.flatten(2).float()
        rsqrt = torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.norm_eps)
        mixes = F.linear(xf, fn) * rsqrt
        return hc_split_sinkhorn_fused(mixes, scale, base, self.hc, self.iters, self.hc_eps)

    @staticmethod
    def hc_pre(x: torch.Tensor, pre: torch.Tensor) -> torch.Tensor:
        return torch.sum(pre.unsqueeze(-1) * x.float(), dim=2).to(x.dtype)

    @staticmethod
    def hc_post(x, residual, post, comb):
        y = post.unsqueeze(-1) * x.unsqueeze(-2) + torch.sum(
            comb.unsqueeze(-1) * residual.unsqueeze(-2), dim=2)
        return y.type_as(x)


class V41Model(nn.Module):
    """The V4.1 backbone and head. See the module docstring."""

    def __init__(self, cfg: V41Config, hasher: NgramHasher | None, max_batch_size: int,
                 max_seq_len: int, device=None, stacked_experts: bool = False,
                 engram_shard: tuple[int, int] = (0, 1), eager_caches: bool = True,
                 engram_offload: bool = False, dense_fp8: bool = False):
        """``stacked_experts``: routed experts as packed FP4 stacks
        (``V4StackedExperts``), this EP rank's share only (``TND_EP_WORLD_SIZE`` /
        ``TND_EP_RANK``). ``engram_shard``: ``(rank, world)`` row shard of each
        Engram table; a shard needs ``engram_reduce`` (the all-reduce over the
        shards) set before the first forward. ``eager_caches=False`` skips the
        per-row caches of this eager forward; the paged runner
        (``deepseek_v41_paged.V41PagedRunner``) keeps all history in its own
        arenas and never reads them. ``engram_offload``: Engram tables in host memory
        (``EngramTable(offload=True)``). ``dense_fp8``: the attention and indexer
        projections keep the checkpoint's FP8 bytes and 32x32 scales
        (``Fp8BlockLinear(block=32)``) and compute the reference's FP8 GEMM, instead
        of bf16 weights dequantised at load."""
        super().__init__()
        self.cfg = cfg
        self.roles = [r for r in layer_roles(cfg) if not r.is_draft]
        self.max_batch_size, self.max_seq_len = max_batch_size, max_seq_len
        layout = EngramLayout.from_config(cfg)
        if cfg.engram_layer_ids and hasher is None:
            raise ValueError("this config has Engram layers; pass an NgramHasher")
        self.hasher = hasher
        rows = {lid: n for lid, n in zip(cfg.engram_layer_ids, cfg.engram_num_embeddings)}
        self.embed = nn.Embedding(cfg.vocab_size, cfg.dim, dtype=torch.bfloat16, device=device)
        self.layers = nn.ModuleList(
            V41Block(cfg, r, rows.get(r.layer, 0), device=device,
                     stacked_experts=stacked_experts, engram_shard=engram_shard,
                     engram_offload=engram_offload, dense_fp8=dense_fp8)
            for r in self.roles)
        # A row-sharded Engram table needs one of these (V41Engram.forward):
        # engram_reduce for a replicated batch, engram_lookup ({layer: callable},
        # deepseek_v41_engram_ep.EngramExchange) when each EP rank has its own tokens.
        self.engram_reduce = None
        self.engram_lookup: dict | None = None
        self.norm = V41RMSNorm(cfg.dim, cfg.norm_eps, device=device)
        self.head = nn.Module()
        self.head.weight = nn.Parameter(torch.zeros(cfg.vocab_size, cfg.dim, device=device))
        self._engram_index = {lid: i for i, lid in enumerate(layout.layer_ids)} if layout else {}
        # Two RoPE tables: compressed layers use YaRN with compress_rope_theta, window-only
        # layers plain rope_theta (reference Attention.__init__).
        self.register_buffer("freqs_compressed", None, persistent=False)
        self.register_buffer("freqs_plain", None, persistent=False)
        self.rebuild_derived_buffers(device)
        if eager_caches:
            self.reset_caches(device)

    def rebuild_derived_buffers(self, device=None):
        """Recompute the RoPE tables from the config. They are derived, not
        loaded: after ``to_empty`` (a model built on the meta device) they hold
        uninitialised memory, so a loader calls this before serving."""
        from tnd.models.deepseek_v4_attention import precompute_freqs_cis
        cfg, L = self.cfg, self.max_seq_len
        dev = device if device is not None else self.embed.weight.device
        self.freqs_compressed = precompute_freqs_cis(
            cfg.rope_head_dim, L, cfg.original_seq_len, cfg.compress_rope_theta,
            cfg.rope_factor, cfg.beta_fast, cfg.beta_slow).to(dev)
        self.freqs_plain = precompute_freqs_cis(cfg.rope_head_dim, L, 0, cfg.rope_theta).to(dev)

    # ---- caches ---------------------------------------------------------------
    def reset_caches(self, device=None):
        cfg, B, L = self.cfg, self.max_batch_size, self.max_seq_len
        dev = device or self.embed.weight.device
        self.window = [torch.zeros(B, cfg.window_size, cfg.head_dim, dtype=torch.bfloat16,
                                   device=dev) for _ in self.roles]
        self.comp, self.keys, self.partial = {}, {}, {}
        for r in self.roles:
            if r.kv_source:
                self.comp[r.layer] = torch.zeros(B, L // r.ratio, cfg.head_dim,
                                                 dtype=torch.bfloat16, device=dev)
                self.partial[r.layer] = None
            if r.index_source and r.index_keys_from == r.layer:
                self.keys[r.layer] = torch.zeros(B, L // r.ratio, cfg.index_head_dim,
                                                 dtype=torch.bfloat16, device=dev)
        self.tokens = torch.zeros(B, L, dtype=torch.int64, device=dev)

    def _freqs(self, role: LayerRole) -> torch.Tensor:
        return self.freqs_compressed if role.ratio else self.freqs_plain

    # ---- one attention layer --------------------------------------------------
    def _attention(self, blk: V41Block, x: torch.Tensor, start: int, picked: dict):
        r, a, cfg = blk.role, blk.attn, self.cfg
        B, S = x.shape[:2]
        freqs = self._freqs(r)
        f_tok = freqs[start:start + S]
        q, qr = a.queries(x, f_tok)
        win = cfg.window_size
        wkv = a.window_kv(x, f_tok)
        cache = self.window[r.layer]
        if start == 0:
            if S <= win:
                cache[:B, :S] = wkv
            else:
                cut = S % win
                cache[:B, cut:win], cache[:B, :cut] = wkv[:, -win:].split([win - cut, cut], dim=1)
            kv = wkv
        else:
            cache[:B, start % win] = wkv.squeeze(1)
            kv = cache[:B]
        idxs = window_slots(win, B, S, start, x.device)
        if r.ratio:
            ratio, n_ent = r.ratio, (start + S) // r.ratio
            latent = None
            if r.kv_source:
                latent = self._compress(blk, x, start)
            if r.index_source:
                sel = self._select(blk, x, qr, latent, start, f_tok, kv.size(1), n_ent)
                picked[r.layer] = sel
            else:
                sel = picked[r.topk_from]
            if latent is not None:
                f_ent = (freqs[: S - S % ratio: ratio] if start == 0
                         else freqs[start + 1 - ratio].unsqueeze(0))
                self.comp[r.layer][:B, start // ratio: start // ratio + latent.size(1)] = \
                    a.cache_entries(latent, f_ent)
            kv = torch.cat([kv, self.comp[r.kv_from][:B, :n_ent]], dim=1)
            idxs = torch.cat([idxs, sel], dim=-1)
        return a.attend_and_project(q, kv, idxs, f_tok)

    def _compress(self, blk: V41Block, x: torch.Tensor, start: int):
        """The source's new latents (before RoPE), or None while a group fills."""
        c, ratio = blk.attn.compressor, blk.role.ratio
        B, S = x.shape[:2]
        kv, score = c.project(x)
        if ratio == 1:
            return c.pool(kv, None, x.dtype)
        if start == 0:
            rem = S % ratio
            whole = S - rem
            self.partial[blk.role.layer] = (kv[:, whole:], score[:, whole:]) if rem else None
            return c.pool(kv[:, :whole], score[:, :whole], x.dtype) if whole else None
        pk, ps = self.partial[blk.role.layer] or (kv[:, :0], score[:, :0])
        pk, ps = torch.cat([pk, kv], 1), torch.cat([ps, score], 1)
        if (start + 1) % ratio:
            self.partial[blk.role.layer] = (pk, ps)
            return None
        self.partial[blk.role.layer] = None
        return c.pool(pk, ps, x.dtype)

    def _select(self, blk, x, qr, latent, start, f_tok, offset, n_ent):
        r, ix, cfg = blk.role, blk.attn.indexer, self.cfg
        B, S = x.shape[:2]
        if n_ent == 0:
            return torch.empty(B, S, 0, dtype=torch.int32, device=x.device)
        freqs = self._freqs(r)
        if r.index_keys_from == r.layer and latent is not None:
            f_ent = (freqs[: S - S % r.ratio: r.ratio] if start == 0
                     else freqs[start + 1 - r.ratio].unsqueeze(0))
            k = ix.keys(latent, f_ent)
            self.keys[r.layer][:B, start // r.ratio: start // r.ratio + k.size(1)] = k
        index_k = self.keys[r.index_keys_from][:B, :n_ent]
        s = ix.scores(x, qr, f_tok, index_k)
        if start == 0:
            lens, hidden = prefill_visibility(S, r.ratio, x.device)
            s = s.masked_fill(hidden, float("-inf"))
        else:
            lens = n_ent
        if r.candidate_source:
            self._candidates = select_candidate_blocks(s, lens, cfg.candidate_topk_blocks,
                                                       cfg.candidate_block_size)
        elif r.uses_candidates:
            s = s.masked_fill(~self._candidates, float("-inf"))
        return V41Indexer.select(s, lens, cfg.index_topk, n_ent, offset)

    # ---- the model ------------------------------------------------------------
    @torch.inference_mode()
    def forward(self, input_ids: torch.Tensor, start_pos: int = 0) -> torch.Tensor:
        """``input_ids`` ``[B, S]`` -> the last position's logits ``[B, vocab]`` fp32."""
        B, S = input_ids.shape
        if start_pos and S != 1:
            raise ValueError("after the prefill, one token per step (as the reference)")
        if start_pos == 0:
            self._candidates = None
        self.tokens[:B, start_pos:start_pos + S] = input_ids
        hashes = None
        if self.hasher is not None:
            K = self.hasher.lookback
            lo = max(0, start_pos - K)
            comp = self.hasher.compress(self.tokens[:B, lo:start_pos + S])
            if start_pos < K:
                comp = torch.cat([comp.new_zeros(B, K - start_pos), comp], dim=1)
            hashes = self.hasher.hash_ids(comp, start_pos)
        h = self.embed(input_ids).unsqueeze(2).repeat(1, 1, self.cfg.hc_mult, 1)
        pre = h.new_zeros(B, S, self.cfg.hc_mult, dtype=torch.float32)
        pre[..., 0] = 1.0
        picked: dict = {}
        for blk in self.layers:
            if blk.engram is not None:
                h = blk.engram(h, hashes[:, :, self._engram_index[blk.role.layer], :],
                               reduce=self.engram_reduce,
                               lookup=(self.engram_lookup or {}).get(blk.role.layer))
            residual = h
            a_pre, a_post, a_comb = blk.hc_mixes(h, blk.hc_attn_fn, blk.hc_attn_scale,
                                                  blk.hc_attn_base)
            x = blk.attn_norm(blk.hc_pre(h, pre))
            x = self._attention(blk, x, start_pos, picked)
            h = blk.hc_post(x, residual, a_post, a_comb)
            residual = h
            f_pre, f_post, f_comb = blk.hc_mixes(h, blk.hc_ffn_fn, blk.hc_ffn_scale,
                                                  blk.hc_ffn_base)
            x = blk.ffn(blk.ffn_norm(blk.hc_pre(h, a_pre)))
            h = blk.hc_post(x, residual, f_post, f_comb)
            pre = f_pre
        h = V41Block.hc_pre(h, pre)
        last = self.norm(h)[:, -1]
        return F.linear(last.float(), self.head.weight)
