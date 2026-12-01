"""2f: the per-layer Compressor and Indexer modules, named to match the checkpoint.

These are the modules that own the compression weights. Their attribute paths are
chosen to mirror the checkpoint's own names, verified against
``model.safetensors.index.json`` for ``deepseek-ai/DeepSeek-V4-Flash``:

    layers.N.attn.compressor.wkv.weight        41x  (21 CSA + 20 HCA)
    layers.N.attn.compressor.wgate.weight      41x
    layers.N.attn.compressor.ape               41x
    layers.N.attn.compressor.norm.weight       41x
    layers.N.attn.indexer.wq_b.weight          21x  (CSA only)
    layers.N.attn.indexer.weights_proj.weight  21x
    layers.N.attn.indexer.compressor.*         21x

Two counts there are load-bearing. **41** compressor sets means every compressing
layer has one, CSA and HCA alike. **21** indexer sets means only the CSA layers
do -- the checkpoint itself settles the question, so a stack that builds 41
indexers would find 20 of them unfilled.

THE INDEXER HAS ITS OWN COMPRESSOR, at ``index_head_dim`` (128) rather than
``head_dim`` (512), and with Hadamard rotation. It is not the attention
compressor and it does not share weights with it -- the checkpoint carries both,
separately, for the same layer.

RoPE ON A COMPRESSED ENTRY IS STRIDED. Entry ``i`` stands for token positions
``[i*ratio, (i+1)*ratio)``, and the reference rotates it by the frequency of the
FIRST of those, ``freqs_cis[:cutoff:ratio]``. Using ``freqs_cis[:n_entries]``
instead -- the obvious reading -- gives entry ``i`` the rotation of position
``i``, which is wrong by a factor of ``ratio`` and grows with depth.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from tnd.kernels.v4_compress import coff_for_ratio, compress_prefill
from tnd.kernels.v4_rotate import rotate_activation
from tnd.models.deepseek_v4_quant import fp4_act_quant
from tnd.models.deepseek_v4_attention import apply_rotary_emb

FP4_BLOCK = 32

__all__ = ["FP4_BLOCK", "V4Compressor", "V4Indexer", "ring_by_block_id"]


def _fused_prefill_comp_ok(x: torch.Tensor, comp, module=None) -> bool:
    """The fused compressor prefill (`kernels/v4_compress_prefill`) runs when the
    fused prefill is on (`TND_V4_FUSED_PREFILL`), `TND_V4_FUSED_PREFILL_COMP` is
    not 0 (the bisect switch), the tensors are on CUDA with Triton present, the
    arena has a trash block (the batched-write contract), the arena's ring is
    addressed by block id (`ring_by_block_id`), and the kernel stores the arena's
    lane with the compressor ``module``'s rounding (`_fused_store_ok`)."""
    import os
    from tnd.kernels.v4_decode_fused import prefill_fused_on
    from tnd.kernels.v4_compress_prefill import HAVE_TRITON as _HT, _fused_store_ok
    return (_HT and x.is_cuda and prefill_fused_on()
            and os.environ.get("TND_V4_FUSED_PREFILL_COMP", "1") == "1"
            and getattr(comp, "trash_block", None) is not None
            and ring_by_block_id(comp)
            and _fused_store_ok(comp, module))


def ring_by_block_id(comp) -> bool:
    """The fused compressor writers (`kernels/v4_compress_prefill`: `compressor_prefill`,
    `compressor_feed`) can address ``comp``'s softmax ring: it is per block or per
    request (`V4PagedCompressor.ring_of`). A ring on the window planes (W6,
    ``plane_of``) needs their plane table, step S3 of
    , so such an arena takes the torch
    writers. `tnd.models.deepseek_v4_paged_window.state_planes_engaged` keeps W6 off
    wherever those kernels can run; this is the second guard, so a fused writer
    never reads the state from the wrong place."""
    return getattr(comp, "plane_of", None) is None


def _fused_prefill_index_ok(x: torch.Tensor) -> bool:
    """The fused indexer selection (`kernels/v4_index_prefill`): fused prefill on,
    `TND_V4_FUSED_PREFILL_INDEX` not 0, CUDA + Triton, bf16 queries."""
    import os
    from tnd.kernels.v4_decode_fused import prefill_fused_on
    from tnd.kernels.v4_index_prefill import HAVE_TRITON as _HT
    return (_HT and x.is_cuda and x.dtype == torch.bfloat16 and prefill_fused_on()
            and os.environ.get("TND_V4_FUSED_PREFILL_INDEX", "1") == "1")


class _Norm(nn.Module):
    """RMSNorm whose parameter is ``.weight``, matching ``compressor.norm.weight``."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.float()
        h = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + self.eps)
        return (h * self.weight).to(x.dtype)


class V4Compressor(nn.Module):
    """Learned gated pooling of ``ratio`` tokens into one cache entry."""

    def __init__(self, dim: int, head_dim: int, rope_head_dim: int, ratio: int,
                 rotate: bool = False, eps: float = 1e-6,
                 dtype: torch.dtype = torch.float32, kv_fp8: bool = False):
        super().__init__()
        # `kv_fp8`: round every finished entry's non-rope dims through fp8
        # (block 64) as the reference does (`act_quant(kv[..., :-rd], 64,
        # inplace=True)` in Compressor.forward). Not for a rotating (indexer)
        # compressor, whose entries are fp4-rounded instead.
        self.kv_fp8 = bool(kv_fp8) and not rotate
        if ratio <= 0:
            raise ValueError("V4Compressor requires ratio > 0; ratio-0 layers "
                             "have no compressor at all")
        self.ratio = ratio
        self.head_dim = head_dim
        self.rope_head_dim = rope_head_dim
        self.rotate = rotate
        coff = coff_for_ratio(ratio)
        self.wkv = nn.Linear(dim, coff * head_dim, bias=False, dtype=dtype)
        self.wgate = nn.Linear(dim, coff * head_dim, bias=False, dtype=dtype)
        self.ape = nn.Parameter(torch.zeros(ratio, coff * head_dim, dtype=torch.float32))
        self.norm = _Norm(head_dim, eps)

    def prefill_into_arena(self, x: torch.Tensor, freqs_cis: torch.Tensor, comp,
                           layer_row: int, block_table: torch.Tensor, lengths,
                           kv: torch.Tensor | None = None, score: torch.Tensor | None = None):
        """The fused form of `prefill_parts` + `write_entries_prefill_batched` +
        `seed_prefill_batched` for a PAGED prefill: one Triton launch per arena
        (`kernels/v4_compress_prefill.py`) after the two projections. Returns the
        dense pooled entries ``[b, s // ratio, head_dim]`` (or None), exactly what
        `prefill_parts`[0] returns, with the arena left as the torch path leaves it."""
        from tnd.kernels.v4_compress_prefill import compressor_prefill
        # `kv` / `score`: the wkv / wgate projections when the caller already has
        # them as slices of the layer's joint input GEMM (`V4Attention._in_proj`).
        # bf16 goes straight to the kernel (it accumulates in fp32); the two casts
        # per arena were 124 launches per step
        kv = self.wkv(x) if kv is None else kv
        score = self.wgate(x) if score is None else score
        return compressor_prefill(comp, layer_row, block_table, kv, score, self.ape,
                                  self.norm.weight, self.norm.eps, freqs_cis,
                                  self.rope_head_dim, self.rotate, lengths, FP4_BLOCK,
                                  fp8_round=bool(getattr(self, "kv_fp8", False)))

    def prefill_parts(self, x: torch.Tensor, freqs_cis: torch.Tensor):
        """``forward``, plus the raw projections a paged prefill has to keep.

        `forward` throws away `kv` and `score`, which is right for a
        self-contained prefill and wrong for a PAGED one: the accumulators for
        the still-open windows have to be seeded from exactly those tensors, or
        the first decode step after the prefill pools a window with a piece
        missing.
        """
        kv = self.wkv(x).float()
        score = self.wgate(x).float()
        return self._pool(x, freqs_cis, kv, score), kv, score

    def forward(self, x: torch.Tensor, freqs_cis: torch.Tensor):
        """``[b, s, dim]`` -> ``[b, n_entries, head_dim]`` (or None).

        Returns None when the sequence is shorter than one window: there is no
        entry to make yet, which is a normal outcome and not an error.
        """
        # fp32 throughout: the reference's own comment is "compression need fp32",
        # and a softmax over 8 slots in bf16 moves the pooled entry.
        kv = self.wkv(x).float()
        score = self.wgate(x).float()
        return self._pool(x, freqs_cis, kv, score)

    def _pool(self, x, freqs_cis, kv, score):
        pooled, _tail_kv, _tail_score, cutoff = compress_prefill(
            kv, score, self.ape, self.ratio, self.head_dim)
        if pooled is None:
            return None
        pooled = self.norm(pooled.to(x.dtype))
        rd = self.rope_head_dim
        # STRIDED: entry i covers tokens [i*ratio, ...), so it takes the frequency
        # of the first of them.
        f = freqs_cis[:cutoff:self.ratio]
        pooled = torch.cat(
            [pooled[..., :-rd], apply_rotary_emb(pooled[..., -rd:], f)], dim=-1)
        if self.rotate:
            # Spread energy, then quantise: the reference does
            # `rotate_activation(kv); fp4_act_quant(kv, 32, True)` in that order.
            # Rotating AFTER quantising would spread the quantisation error
            # instead of conditioning the input for it.
            pooled = fp4_act_quant(rotate_activation(pooled), FP4_BLOCK)
        elif self.kv_fp8:
            pooled = self._round_entry(pooled)
        return pooled

    def _round_entry(self, e: torch.Tensor) -> torch.Tensor:
        from tnd.kernels.v4_fp8_linear import fp8_round_trip
        rd = self.rope_head_dim
        return torch.cat([fp8_round_trip(e[..., :-rd], 64), e[..., -rd:]], dim=-1)

    def finish_entry(self, ent: torch.Tensor, freqs_entry: torch.Tensor,
                     dtype: torch.dtype) -> torch.Tensor:
        """A closed entry -> what the arena stores: norm, RoPE at the entry's
        first token, then the same rounding `_pool` applies (fp4 for a rotating
        compressor, fp8 block 64 when `kv_fp8`). ``ent`` ``[n, width]`` fp32,
        ``freqs_entry`` ``[n, 1, rd/2]``; returns ``[n, 1, width]``. ONE place
        for prefill, decode and the mid-sequence chunk, so they cannot drift."""
        rd = self.rope_head_dim
        e = self.norm(ent.to(dtype)).unsqueeze(1)
        e = torch.cat([e[..., :-rd], apply_rotary_emb(e[..., -rd:], freqs_entry)], dim=-1)
        if self.rotate:
            return fp4_act_quant(rotate_activation(e), FP4_BLOCK)
        if self.kv_fp8:
            return self._round_entry(e)
        return e


class V4Indexer(nn.Module):
    """Lightning indexer: scores compressed blocks and selects the top-k.

    Only CSA (ratio-4) layers have one -- the checkpoint carries 21 sets for
    Flash's 21 CSA layers and none for its 20 HCA layers.
    """

    def __init__(self, dim: int, q_lora_rank: int, index_n_heads: int,
                 index_head_dim: int, rope_head_dim: int, index_topk: int,
                 ratio: int, eps: float = 1e-6,
                 dtype: torch.dtype = torch.float32,
                 dense_fp8: bool | None = None,
                 n_heads_global: int | None = None):
        super().__init__()
        from tnd.models.deepseek_v4_fp8_linear import dense_fp8_enabled, make_linear
        self.n_heads = index_n_heads
        # Tensor parallelism (P4 of): this
        # rank holds ``index_n_heads`` of the model's ``n_heads_global`` heads
        # (`tnd.config.V4TpShard.index_heads_local`). The score is a sum over
        # heads, so this rank's is a partial sum; `tp_reduce` completes it
        # before the top-k, once `V4LayerStack.attach_tp_group` binds the
        # collective. The reference's ``n_heads ** -0.5`` factor is the GLOBAL
        # count on every rank.
        self.n_heads_global = int(n_heads_global or index_n_heads)
        self._tp_group = None
        self._tp_all_reduce = None
        # T4 of with a `SeqPar` bound
        # here, a PREFILL selection stops all-reducing the `[T, K]` fp32 score
        # and instead reduce-scatters it, takes the top-k on this rank's `T/N`
        # rows only, and all-gathers the `[T/N, k]` int32 ids back. Same
        # answer, a quarter of the top-k at N=4, and less wire: an all-reduce
        # of X bytes moves ~2X(N-1)/N, a reduce-scatter ~X(N-1)/N, and the ids
        # gathered back are int32 ids rather than fp32 scores.
        self._sp_rows = None
        self.head_dim = index_head_dim
        self.rope_head_dim = rope_head_dim
        self.index_topk = index_topk
        self.ratio = ratio
        self.softmax_scale = index_head_dim ** -0.5
        # fp8 in the checkpoint (block 128x128), like the attention's wq_b;
        # weights_proj is bf16 there and stays dense here.
        self.wq_b = make_linear(q_lora_rank, index_n_heads * index_head_dim, dtype,
                                dense_fp8_enabled(dense_fp8, (q_lora_rank, index_n_heads * index_head_dim)))
        self.weights_proj = nn.Linear(dim, index_n_heads, bias=False, dtype=dtype)
        # Its OWN compressor, at index_head_dim and WITH rotation. Not the
        # attention compressor; the checkpoint stores both for the same layer.
        self.compressor = V4Compressor(dim, index_head_dim, rope_head_dim, ratio,
                                       rotate=True, eps=eps, dtype=dtype)

    def finish_entry(self, ent: torch.Tensor, freqs_entry: torch.Tensor,
                     dtype: torch.dtype) -> torch.Tensor:
        """A closed indexer entry -> what the arena stores: norm, RoPE at the
        entry's FIRST token, Hadamard rotation, fp4 round trip. Mirrors
        `V4Compressor._pool` for one entry per row. ``ent`` is ``[B, width]``
        fp32, ``freqs_entry`` ``[B, 1, rd/2]``; returns ``[B, 1, width]``."""
        rd = self.rope_head_dim
        e = self.compressor.norm(ent.to(dtype)).unsqueeze(1)
        e = torch.cat([e[..., :-rd], apply_rotary_emb(e[..., -rd:], freqs_entry)], dim=-1)
        return fp4_act_quant(rotate_activation(e), FP4_BLOCK)

    def decode_query(self, qr: torch.Tensor, f_tok: torch.Tensor | None = None,
                     freqs_cis: torch.Tensor | None = None,
                     positions: torch.Tensor | None = None, mx4: bool = False, qr_mx=None,
                     hw_raw: torch.Tensor | None = None, hw_event=None):
        """The scoring query for one token per sequence: ``[B, 1, H, d]``,
        rotated, Hadamard-spread and fp4-rounded exactly as in prefill.

        With ``freqs_cis`` (the full table) and ``positions`` ``[B]`` (one per
        row, on the device) the fused route takes it where the fused prefill
        index does (`_fused_prefill_index_ok`): ONE launch after ``wq_b``
        (`index_query_rows`) for the ~73 of the torch chain below, which stays
        the reference and the CPU path (``f_tok`` defaults to
        ``freqs_cis[positions]``).

        ``mx4`` (the fused route only): the same values as DeepGEMM's MXFP4 query,
        ``(codes [B, 1, H, d/2] uint8, scales [B, 1, H] int32)``, from the same
        launch (`tnd.kernels.v4_index_dg`).

        ``qr_mx``: the FP8 operand of ``qr`` (`v4_fp8_linear.FP8Operand`) its RMS norm already wrote
        (`tnd.kernels.v4_decode_fused.rms_weighted_mx`); ``wq_b`` reads it instead of
        quantising ``qr`` again (the caller checks `Fp8BlockLinear.operand_kind`).

        ``hw_raw`` ``[B, 1, H]`` bf16, ``weights_proj(x)`` unscaled (not with ``mx4``): returns
        ``(query, head weights)``, the head weights ``[B, 1, H]`` fp32 equal to
        ``head_weights(x).float``. On the CUDA query (`index_query_cuda`
        decode-fusions row 2) the scale and the cast ride in the query's launch, two launches
        fewer per CSA layer; elsewhere they are computed here as before. ``hw_event``: the event
        that says ``hw_raw`` exists (it may come from another stream); waited after ``wq_b``."""
        rd = self.rope_head_dim
        if hw_raw is not None and mx4:
            raise ValueError("decode_query: hw_raw goes with the bf16 query, not mx4")
        if positions is not None and freqs_cis is not None and _fused_prefill_index_ok(qr):
            from tnd.kernels.v4_index_prefill import index_query_cuda, index_query_rows
            B = qr.shape[0]
            wq = self.wq_b(qr, xq=qr_mx) if qr_mx is not None else self.wq_b(qr)
            if hw_raw is not None:
                if hw_event is not None:
                    torch.cuda.current_stream().wait_event(hw_event)
                r = index_query_cuda(wq.reshape(B, -1), freqs_cis, positions, self.n_heads,
                                     self.head_dim, rd, FP4_BLOCK, hw_raw=hw_raw.reshape(B, -1),
                                     hw_scale=self.head_scale)
                if r is not None:
                    return r[0].unsqueeze(1), r[1].view(B, 1, -1)
                q = index_query_rows(wq.reshape(B, -1), freqs_cis, positions,
                                     self.n_heads, self.head_dim, rd, FP4_BLOCK).unsqueeze(1)
                return q, (hw_raw * self.head_scale).float()
            if mx4:
                codes, sc = index_query_rows(wq.reshape(B, -1), freqs_cis, positions,
                                             self.n_heads, self.head_dim, rd, FP4_BLOCK, mx4=True)
                return codes.unsqueeze(1), sc.unsqueeze(1)
            return index_query_rows(wq.reshape(B, -1), freqs_cis, positions,
                                    self.n_heads, self.head_dim, rd, FP4_BLOCK).unsqueeze(1)
        if mx4:
            raise ValueError("decode_query(mx4=True) runs on the fused query route only")
        if f_tok is None:
            f_tok = freqs_cis[positions].unsqueeze(1)
        q = self.wq_b(qr).unflatten(-1, (self.n_heads, self.head_dim))
        q = torch.cat([q[..., :-rd], apply_rotary_emb(q[..., -rd:], f_tok)], dim=-1)
        q = fp4_act_quant(rotate_activation(q), FP4_BLOCK)
        if hw_raw is not None:
            if hw_event is not None:
                torch.cuda.current_stream().wait_event(hw_event)
            return q, (hw_raw * self.head_scale).float()
        return q

    def head_weights(self, x: torch.Tensor) -> torch.Tensor:
        """``weights_proj(x)`` with the reference's two-factor scaling.

        ``softmax_scale * n_heads ** -0.5`` -- both factors, applied here rather
        than inside the score, exactly as the reference does.
        """
        return self.weights_proj(x) * self.head_scale

    @property
    def head_scale(self) -> float:
        """``softmax_scale * n_heads ** -0.5``, the factor `head_weights` applies (also to
        the joint projection's ``i_wproj`` columns, `V4Attention._head_weights`)."""
        return self.softmax_scale * self.n_heads_global ** -0.5

    def tp_reduce(self, score: torch.Tensor) -> torch.Tensor:
        """This rank's partial score -> the full score: one all-reduce over the
        TP group. Identity with no group attached (world 1)."""
        if self._tp_all_reduce is None:
            return score
        return self._tp_all_reduce(self._tp_group, score.contiguous())

    @property
    def head_sharded(self) -> bool:
        """Whether this rank holds a share of the heads (the P4 layout,
        ``TND_V4_TP_INDEX_HEADS=1``) rather than all of them."""
        return self.n_heads < self.n_heads_global

    @property
    def row_select(self):
        """The `SeqPar` a HEAD-SHARDED prefill selection splits its rows over
        after the reduce-scatter of its partial score (T4), or None. Only
        under sequence parallelism with the head layout; the decode routes
        and the torch reference never use it."""
        return self._sp_rows if (self._sp_rows is not None and self.head_sharded) else None

    @property
    def row_local(self):
        """The `SeqPar` a WHOLE-HEAD indexer splits its rows over (P1 of
        ), or None. Every rank
        holds all the heads, scores only its rows, and the ids are
        all-gathered: no score crosses the group, on the prefill route and
        on the chunk route (`select_shared_keys`)."""
        return self._sp_rows if (self._sp_rows is not None and not self.head_sharded) else None

    @property
    def reduce(self):
        """The ``reduce=`` every selection route takes between its score and
        its top-k: `tp_reduce` under TP with the HEAD layout, None (no call)
        otherwise. With all the heads on this rank there is nothing to sum.

        With `row_select` bound the prefill route takes the reduce-scatter
        instead and passes ``reduce=None``; this stays for the decode routes
        and the torch reference."""
        return self.tp_reduce if self._tp_all_reduce is not None else None

    def select_shared_keys(self, q: torch.Tensor, keys: torch.Tensor,
                           head_weights: torch.Tensor, valid: torch.Tensor,
                           flat: torch.Tensor | None = None, rows_only: bool = False,
                           n_vis: torch.Tensor | None = None):
        """The chunk road's selection for rows that score ONE key set
        (`tnd.dsa_index.select_blocks_shared_keys`): under the rows layout
        each rank scores its `RowSpan` of the rows and the ids are gathered
        (`select_rows_shared_keys`); under the head layout the whole batch is
        scored and the partial score all-reduced (``reduce=``).

        ``rows_only`` (F1 of): the caller passes
        exactly the rows this rank attends (data-parallel attention) and wants
        their ids back with no collective: the whole-head score of those rows,
        gathered nowhere. The head layout cannot take it (its score is a
        partial over the ranks' heads) and keeps the all-reduce.

        ``n_vis`` (``[B]``, each row's count of visible leading entries) lets
        the one-GPU call skip the mask; both TP layouts ignore it. ``valid`` may be
        None when ``n_vis`` is given: a route that reads a mask builds it
        (`tnd.dsa_index.tile_valid`)."""
        rows = self.row_local
        if valid is None and (rows_only or (rows is not None and rows.world > 1)):
            from tnd.dsa_index import tile_valid
            valid = tile_valid(None, n_vis, slice(None), keys.shape[0], q.device)
        if rows_only and rows is not None:
            from tnd.dsa_index import select_blocks_shared_keys
            return select_blocks_shared_keys(q, keys, head_weights, valid, self.index_topk,
                                             flat=flat, reduce=None, tp=True)
        if rows is not None and rows.world > 1:
            from tnd.kernels.v4_index_prefill import select_rows_shared_keys
            return select_rows_shared_keys(rows, q, keys, head_weights, valid,
                                           self.index_topk, flat=flat)
        from tnd.dsa_index import select_blocks_shared_keys
        return select_blocks_shared_keys(q, keys, head_weights, valid, self.index_topk,
                                         flat=flat, reduce=self.reduce, n_vis=n_vis)

    def _forward_rows_local(self, x: torch.Tensor, qr: torch.Tensor, freqs_cis: torch.Tensor,
                            idx_kv: torch.Tensor, offset: int, lengths, paged, rows):
        """The prefill selection with this rank's ROWS and every head (P1):
        ``x`` / ``qr`` ``[b, s, ...]`` are sliced to the rank's `RowSpan` of
        the ``b * s`` flat rows BEFORE ``wq_b`` and ``weights_proj``, so the
        query transform, the score and the top-k each cost ``1/N``; one
        all-gather of ``[per, k]`` int32 ids per CSA layer completes it."""
        from tnd.kernels.v4_index_prefill import (RowSpan, index_select_prefill,
                                                  index_select_rows_torch)
        b, s = x.shape[0], x.shape[1]
        span = RowSpan(b * s, rows.world, rows.rank)
        rd = self.rope_head_dim
        qr_l = qr.reshape(b * s, -1)[span.lo:span.hi]
        x_l = x.reshape(b * s, -1)[span.lo:span.hi]
        hw = self.head_weights(x_l).float()                                   # [n, H]
        lens_arg = paged.get("lens_i32") if paged is not None else None
        lens = lens_arg if lens_arg is not None else lengths
        if _fused_prefill_index_ok(x):
            from tnd.kernels.v4_index_prefill import index_query_rows
            q4 = None
            if span.n > 0:
                # the global row's position inside its sequence, on the device:
                # a captured prefill graph replays it at the shape's rows
                pos = torch.arange(span.lo, span.hi, device=x.device) % s
                q4 = index_query_rows(self.wq_b(qr_l), freqs_cis, pos, self.n_heads,
                                      self.head_dim, rd, FP4_BLOCK)       # [n, H, HD]
            else:
                q4 = torch.empty((0, self.n_heads, self.head_dim), dtype=torch.bfloat16,
                                 device=x.device)
            return index_select_prefill(q4, idx_kv, hw, self.index_topk, self.ratio, offset,
                                        lens, rows=rows, span=span, s=s)
        if span.n > 0:
            pos = torch.arange(span.lo, span.hi, device=x.device) % s
            f_tok = freqs_cis[pos].unsqueeze(1)                                   # [n, 1, rd/2]
            # [n, 1, H, HD]: `apply_rotary_emb` pairs a [b, s, ...] query with
            # [b, s, rd/2] frequencies, one row per sequence here
            q = self.wq_b(qr_l).unflatten(-1, (self.n_heads, self.head_dim)).unsqueeze(1)
            q = torch.cat([q[..., :-rd], apply_rotary_emb(q[..., -rd:], f_tok)], dim=-1)
            q = fp4_act_quant(rotate_activation(q), FP4_BLOCK).squeeze(1)       # [n, H, HD]
        else:
            q = torch.empty((0, self.n_heads, self.head_dim), dtype=x.dtype, device=x.device)
        return index_select_rows_torch(q.float(), idx_kv.float(), hw, self.index_topk,
                                       self.ratio, offset, lengths, span, rows, s)

    def forward(self, x: torch.Tensor, qr: torch.Tensor, freqs_cis: torch.Tensor,
                offset: int = 0, start_pos: int = 0,
                lengths: torch.Tensor | None = None, paged: dict | None = None):
        """Returns ``(topk_idxs, indexer_kv)`` or ``(None, None)``.

        ``qr`` is the attention's low-rank query (post ``q_norm``), reused here --
        the indexer does not re-project from ``x``.

        ``lengths``: ``[b]`` per-sequence actual lengths for a batched prefill.

        ``paged`` -- ``{"comp": V4PagedCompressor, "comp_row": int,
        "block_row": Tensor}`` -- makes a paged prefill leave the INDEXER's own
        arena where a token-by-token run would: the finished entries written,
        the open window's accumulators seeded (per sequence, sliced to its
        ``lengths[b]``, when the prefill is a ragged batch). Without it the
        decode step that follows has no indexer history to score against and
        cannot select past `index_topk` entries.
        """
        from tnd.dsa_index import build_dsa_index
        from tnd.models.deepseek_v4_regions import region as _rg

        # freqs_cis is the FULL table. Its two consumers need DIFFERENT slices:
        # the compressor strides it ([:cutoff:ratio], one frequency per entry)
        # while q takes the contiguous token range. A pre-sliced table cannot
        # serve both, which is why the full one is passed down.
        seqlen = x.shape[1]
        # Census regions, SIBLINGS of the attention's own (never nested inside
        # them -- `V4Attention.forward` closes `prefill attn: compressor
        # prefill` before calling here). Three names, because
        # charged 42.2 ms of a 168 ms prefill step to one region that mixes
        # work TP already splits (the score, head-parallel since P4) with work
        # it replicates (this compressor, and the top-k below).
        _ir = _rg("indexer: compressor"); _ir.__enter__()
        if paged is not None and paged["comp"] is not None and _fused_prefill_comp_ok(x, paged["comp"], self.compressor):
            # ONE launch pools, finishes and stores the entries and seeds the open
            # window (`prefill_into_arena`); the torch chain below is its reference.
            idx_kv = self.compressor.prefill_into_arena(
                x, freqs_cis, paged["comp"], paged["comp_row"],
                paged.get("bt_i32") if paged.get("bt_i32") is not None else paged["block_row"],
                paged.get("lens_i32") if paged.get("lens_i32") is not None else lengths,
                kv=paged.get("kv_proj"), score=paged.get("score_proj"))
        elif paged is not None:
            idx_kv, _ckv, _csc = self.compressor.prefill_parts(x, freqs_cis)
            comp, row, brow = paged["comp"], paged["comp_row"], paged["block_row"]
            if comp is not None:
                if lengths is None:
                    if idx_kv is not None:
                        comp.write_entries_prefill(row, brow,
                                                   idx_kv[0].to(comp.entries.dtype))
                    comp.seed_prefill(row, brow, _ckv[0], _csc[0],
                                      self.compressor.ape, seqlen)
                else:
                    # RAGGED BATCH: the same per-sequence discipline as the
                    # attention compressor -- only the `lengths[b] // ratio`
                    # complete entries of row b are stored, and the open
                    # window is seeded from that sequence's own tokens. Pooling
                    # is block-local, so those entries equal a serial prefill's.
                    bt = brow if brow.dim() == 2 else brow.unsqueeze(0)
                    if comp.trash_block is not None:
                        Lt = torch.as_tensor(lengths, device=x.device).long()
                        if idx_kv is not None:
                            comp.write_entries_prefill_batched(row, bt, idx_kv, Lt // self.ratio)
                        comp.seed_prefill_batched(row, bt, _ckv, _csc, self.compressor.ape, Lt)
                    else:
                        for bi in range(x.shape[0]):
                            lb = int(lengths[bi])
                            if idx_kv is not None and lb:
                                comp.write_entries_prefill(
                                    row, bt[bi],
                                    idx_kv[bi, :lb // self.ratio].to(comp.entries.dtype))
                            comp.seed_prefill(row, bt[bi], _ckv[bi, :lb], _csc[bi, :lb],
                                              self.compressor.ape, lb)
        else:
            idx_kv = self.compressor(x, freqs_cis)
        _ir.__exit__(None, None, None)
        if idx_kv is None:
            return None, None
        rd = self.rope_head_dim
        rows_local = self.row_local
        if start_pos == 0 and rows_local is not None and rows_local.world > 1:
            # P1 of plan-2026-10-26: every head on this rank, only its rows.
            return self._forward_rows_local(x, qr, freqs_cis, idx_kv, offset, lengths,
                                            paged, rows_local), idx_kv
        if start_pos == 0 and _fused_prefill_index_ok(x):
            # Two launches for the query transform and the masked scores, then
            # topk (`kernels/v4_index_prefill.py`); the torch chain below is the reference.
            from tnd.kernels.v4_index_prefill import index_query_prefill, index_select_prefill
            from tnd.kernels.v4_index_score_tc import tc_supported
            rows = self.row_select
            # one GPU on sm_100+: the queries leave the query kernel as MXFP4 (a quarter
            # of the bytes) and score on the FP4 tensor cores; same values as bf16
            mx4 = (rows is None and self.reduce is None and self.head_dim == 128
                   and self.n_heads == 64 and tc_supported(x.device.index or 0))
            with _rg("indexer: query"):
                q4 = index_query_prefill(self.wq_b(qr), freqs_cis, 0, self.n_heads, self.head_dim, rd,
                                         FP4_BLOCK, mx4=mx4)
            lens_arg = paged.get("lens_i32") if paged is not None else None
            idxs = index_select_prefill(q4, idx_kv, self.head_weights(x).float(), self.index_topk,
                                        self.ratio, offset, lens_arg if lens_arg is not None else lengths,
                                        reduce=None if rows is not None else self.reduce,
                                        rows=rows)
            return idxs, idx_kv
        f_tok = freqs_cis[start_pos:start_pos + seqlen]
        q = self.wq_b(qr).unflatten(-1, (self.n_heads, self.head_dim))
        q = torch.cat([q[..., :-rd],
                       apply_rotary_emb(q[..., -rd:], f_tok)], dim=-1)
        q = fp4_act_quant(rotate_activation(q), FP4_BLOCK)
        idxs = build_dsa_index(q.float(), idx_kv.float(), self.head_weights(x).float(),
                               self.index_topk, self.ratio, offset=offset,
                               prefill=(start_pos == 0), lengths=lengths, reduce=self.reduce)
        return idxs, idx_kv
