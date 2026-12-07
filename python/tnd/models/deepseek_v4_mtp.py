"""The V4 multi-token-prediction (MTP) block -- one extra decoder block that
drafts the token AFTER the next one.

WHAT IT IS (reference `MTPBlock`, `docs/models/reference/deepseek-v4-flash/model.py`):
a full `Block` -- mHC wiring, attention, the 256-expert FFN -- with three
differences from the 43 main blocks:

  * its input is not the embedding of the current token but a MIX of the main
    model's final stream and the embedding of the NEXT token::

        x = h_proj(hnorm(stream)) + e_proj(enorm(embed(next_ids)))

    `stream` is ``[.., hc, d]`` (the residual stream after the last main block,
    BEFORE the head reduces it), `hnorm` normalises each of the ``hc`` copies,
    `e_proj(e)` is broadcast over them;
  * its attention is window-only (``compress_ratios[43] == 0``): no compressor,
    no indexer, the plain RoPE table;
  * it has its own head reduction (``hc_head_*``) and final norm, then the
    SHARED `lm_head`.

At position p it sees the main model's stream at p and the token that was
emitted for p+1, and predicts the token at p+2. That is a DRAFT: the main
model verifies it next step (`V4ForCausalLM._decode_pairs`), so an MTP error
costs a rejected draft, never a wrong token.

The block subclasses `V4Block`, so the checkpoint's ``mtp.0.<name>`` tensors
land on ``mtp.<name>`` with the same renames as a main block
(`deepseek_v4_loader._MTP_SUFFIX`).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from tnd.kernels.mhc import hc_post, hc_pre, hc_reduce_head
from tnd.models.deepseek_v4_block import V4Block

__all__ = ["V4MTPBlock"]


def _kept(keep, *rows):
    """``rows`` narrowed to the kept rows (``keep`` a device index on dim 0), or
    as they are when ``keep`` is None. A gather: fixed shape, no host read."""
    if keep is None:
        return rows
    return tuple(r.index_select(0, keep) for r in rows)


class V4MTPBlock(V4Block):

    def __init__(self, layer_id: int, dim: int, attn: nn.Module, ffn: nn.Module,
                 hc_mult: int = 4, hc_sinkhorn_iters: int = 20,
                 norm_eps: float = 1e-6, hc_eps: float = 1e-6,
                 dtype: torch.dtype = torch.float32,
                 dense_fp8: bool | None = None):
        super().__init__(layer_id, dim, attn, ffn, hc_mult=hc_mult,
                         hc_sinkhorn_iters=hc_sinkhorn_iters, norm_eps=norm_eps,
                         hc_eps=hc_eps, dtype=dtype)
        from tnd.models.deepseek_v4_fp8_linear import dense_fp8_enabled, make_linear
        dense_fp8 = dense_fp8_enabled(dense_fp8, (dim,))
        # fp8-block in the checkpoint (`e_proj.scale` / `h_proj.scale`), like
        # every dense projection; `make_linear` picks the same storage the
        # attention projections use.
        self.e_proj = make_linear(dim, dim, dtype, dense_fp8)
        self.h_proj = make_linear(dim, dim, dtype, dense_fp8)
        self.enorm_weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))
        self.hnorm_weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))
        self.norm_weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))
        # The block's OWN head reduction (no Sinkhorn: `hc_fn` is [hc, hc*d]).
        self.hc_head_fn = nn.Parameter(torch.zeros(hc_mult, hc_mult * dim, dtype=torch.float32))
        self.hc_head_base = nn.Parameter(torch.zeros(hc_mult, dtype=torch.float32))
        self.hc_head_scale = nn.Parameter(torch.ones(1, dtype=torch.float32))

    # ---- the three pieces the reference's forward is made of ----------------

    def enter(self, stream: torch.Tensor, next_ids: torch.Tensor,
              embed: nn.Embedding) -> torch.Tensor:
        """``h_proj(hnorm(stream)) + e_proj(enorm(embed(next_ids)))``.

        ``stream`` ``[..., hc, d]``; ``next_ids`` has the stream's leading shape.
        """
        e = self._rmsnorm(embed(next_ids), self.enorm_weight)          # [..., d]
        x = self._rmsnorm(stream, self.hnorm_weight)                   # [..., hc, d]
        return self.e_proj(e).unsqueeze(-2) + self.h_proj(x)

    def head(self, stream: torch.Tensor, lm_head: nn.Linear) -> torch.Tensor:
        """The block's own `hc_head` + `norm`, then the shared `lm_head`."""
        h = hc_reduce_head(stream, self.hc_head_fn, self.hc_head_scale,
                           self.hc_head_base, self.norm_eps, self.hc_eps)
        h = h.float()
        h = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + self.norm_eps)
        h = (h * self.norm_weight).to(lm_head.weight.dtype)
        return lm_head(h)

    def _fused_hc(self, stream: torch.Tensor) -> bool:
        """The fused mHC step applies: on, CUDA, bf16, ``hc_mult == 4``."""
        from tnd.kernels.v4_decode_fused import part_on
        return (part_on("hc") and stream.is_cuda and stream.dtype == torch.bfloat16
                and self.hc_mult == 4)

    def block(self, stream: torch.Tensor, attn_fn, ids: torch.Tensor,
              keep: torch.Tensor | None = None) -> torch.Tensor:
        """`Block.forward` on an already-entered stream. ``attn_fn(x)`` runs the
        attention on the normalised ``[..., d]`` input; ``ids`` feed the FFN's
        routing (the MTP layer is past the hash layers, so they are unused
        there, but the contract is the same as a main block's).

        ``keep`` (M1b): a device index ``[B]`` into the rows. ``attn_fn`` then
        returns the kept rows only, and everything after the attention (the
        residual mix, the FFN) runs on them. The rows before it, the mHC
        pre-mix and the norm, run on every row: they feed the window write.

        Mega MoE (``self.ffn._mega`` set): on the fused mHC branch the FFN half is
        `MegaLayer.step`, as in the main layers' fused loops; on the other branch
        ``self.ffn`` runs `MegaLayer.staged` (`V4MoE.forward`)."""
        if self._fused_hc(stream):
            from tnd.kernels.v4_mhc_fused import hc_step
            stream, x, post, comb = hc_step(
                None, stream, None, None, self.hc_attn_fn, self.hc_attn_scale,
                self.hc_attn_base, self.hc_mult, self.hc_sinkhorn_iters, self.norm_eps,
                self.hc_eps, self.attn_norm_weight)
            x = attn_fn(x)
            stream, post, comb, ids = _kept(keep, stream, post, comb, ids)
            mega = getattr(self.ffn, "_mega", None)
            if mega is not None:
                # TND_V4_FFN=mega: the FFN half as the main layers' fused loops run it
                # (`MegaLayer.step`: mHC step, quantisation, gate, routed + shared experts
                # in the mega kernels). ``path="decode"`` is what `staged` took: the
                # caller's `prompt_side` mark picks P, no mark D (`buffer_for`).
                from tnd.models.deepseek_v4_regions import region
                with region("mtp: mega ffn"):
                    stream, x, post, comb = mega.step(x, stream, post, comb, ids,
                                                      path="decode")
            else:
                stream, xn, post, comb = hc_step(
                    x, stream, post, comb, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base,
                    self.hc_mult, self.hc_sinkhorn_iters, self.norm_eps, self.hc_eps,
                    self.ffn_norm_weight)
                x = self.ffn(xn, input_ids=ids)
            return hc_step(x, stream, post, comb, None, None, None, self.hc_mult, 0,
                           self.norm_eps, self.hc_eps, None)[0]
        residual = stream
        x, post, comb = hc_pre(stream, self.hc_attn_fn, self.hc_attn_scale,
                               self.hc_attn_base, self.hc_mult,
                               self.hc_sinkhorn_iters, self.norm_eps, self.hc_eps)
        x = self._rmsnorm(x, self.attn_norm_weight)
        x = attn_fn(x)
        residual, post, comb, ids = _kept(keep, residual, post, comb, ids)
        stream = hc_post(x, residual, post, comb)
        residual = stream
        x, post, comb = hc_pre(stream, self.hc_ffn_fn, self.hc_ffn_scale,
                               self.hc_ffn_base, self.hc_mult,
                               self.hc_sinkhorn_iters, self.norm_eps, self.hc_eps)
        x = self._rmsnorm(x, self.ffn_norm_weight)
        x = self.ffn(x, input_ids=ids)
        return hc_post(x, residual, post, comb)

    # ---- the two shapes the runner calls it in --------------------------------

    def decode_rows(self, stream: torch.Tensor, next_ids: torch.Tensor, *,
                    embed: nn.Embedding, lm_head: nn.Linear, freqs_cis: torch.Tensor,
                    window, block_table: torch.Tensor, positions: torch.Tensor,
                    slots: torch.Tensor, win_plan=None,
                    chunk_start: int | None = None,
                    keep: torch.Tensor | None = None) -> torch.Tensor:
        """T decode rows: ``stream`` ``[T, 1, hc, d]`` (the main stack's output at
        the rows' positions), ``next_ids`` ``[T]`` (the token emitted for the
        position after each row). Writes the block's window KV at ``slots`` and
        returns the draft logits ``[T, vocab]`` for position + 2.

        Two rows of ONE sequence may share a call (the verify step's row pair):
        the window write precedes the attention and there is no compressor, so
        the second row sees the first row's KV exactly as a serial run would.

        ``keep`` (M1b, the verify step): a device index ``[B]`` of the rows whose
        draft is used. The window KV is still written for all T rows; the
        attention, the FFN and the head run on the kept rows only, and the
        result is ``[B, vocab]`` in ``keep`` order. Fixed shape, no host read.
        """
        T = stream.shape[0]
        x = self.enter(stream, next_ids.view(T, 1), embed)

        def attn_fn(xn):
            return self.attn.decode_step_paged(
                xn.reshape(T, 1, -1), freqs_cis, window, block_table, positions, slots,
                win_plan=win_plan, chunk_start=chunk_start, keep=keep)
        out = self.block(x, attn_fn, next_ids.view(T, 1), keep=keep)  # [T or B, 1, hc, d]
        return self.head(out, lm_head).reshape(out.shape[0], -1)

    def prefill_rows(self, stream: torch.Tensor, next_ids: torch.Tensor, *,
                     embed: nn.Embedding, freqs_cis: torch.Tensor, paged: dict) -> torch.Tensor:
        """The block over a (padded) prompt: ``stream`` ``[B, S, hc, d]``,
        ``next_ids`` ``[B, S]`` (the prompt shifted left by one, the sampled
        first token in the last real column). Returns the block's output stream
        ``[B, S, hc, d]``; the caller reduces it where it needs a draft."""
        x = self.enter(stream, next_ids, embed)

        def attn_fn(xn):
            return self.attn.forward(xn, freqs_cis, start_pos=0, paged=paged)
        return self.block(x, attn_fn, next_ids)
