"""DeepSeek-V4 lightning indexer — torch fast path (reference mirror).

Transcribes ``Indexer.forward`` (``inference/model.py:402-433``) as a
functional op.  The indexer scores compressed KV positions to select
top-k blocks for sparse attention (CSA).  It has its own Compressor
(with Hadamard rotation, ``head_dim=128``) built from the GREEN W0
primitive ``compressor_forward``.

Call order (model.py:411-432, in the reference's exact sequence):

  1. ``wq_b`` on ``qr``                      (:411-412)
  2. rope on the last 64 of the 128 index dims (:413)
  3. Hadamard rotate                          (:414)
  4. fp4 act-quant sim block-32               (:416)
  5. its own compressor via the GREEN W0
     primitive at ``rotate=True, head_dim=128`` (:417)
  6. ``weights_proj × (softmax_scale · n_heads^-0.5)`` (:418)
  7. einsum + relu_ + head-sum                (:420-421)
  8. prefill causal mask                      (:425-426)
  9. ``topk(min(index_topk, end_pos//ratio))`` (:427)
 10. offset add + ``-1`` masking              (:428-432)

Config-driven (config.json):
  Flash — index_topk=512, q_lora_rank=1024, dim=4096
  Pro   — index_topk=1024, q_lora_rank=1536, dim=7168
  Both  — index_n_heads=64, index_head_dim=128, rope_head_dim=64

CPU-only, fp32.  No CUDA import anywhere.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from tnd.kernels.v4_compress import (
    compressor_forward,
    _apply_rotary_emb,
    _hadamard_transform,
    _fp4_act_quant_sim,
    _FP4_BLOCK,
)

__all__ = ["indexer_forward"]


# ---------------------------------------------------------------------------
# indexer_forward — model.py:402-433
# ---------------------------------------------------------------------------

def indexer_forward(
    x: torch.Tensor,
    qr: torch.Tensor,
    start_pos: int,
    offset: int,
    *,
    # --- indexer weights ---
    wq_b_w: torch.Tensor,
    weights_proj_w: torch.Tensor,
    # --- indexer's own compressor weights (NOT the attention compressor's) ---
    comp_wkv_w: torch.Tensor,
    comp_wgate_w: torch.Tensor,
    comp_ape: torch.Tensor,
    comp_norm_weight: torch.Tensor,
    # --- caller-owned state (modified in-place) ---
    comp_kv_state: torch.Tensor,
    comp_score_state: torch.Tensor,
    indexer_kv_cache: torch.Tensor,
    freqs_cis: torch.Tensor,
    # --- config ---
    dim: int = 4096,
    compress_ratio: int = 4,
    n_heads: int = 64,
    head_dim: int = 128,
    rope_head_dim: int = 64,
    q_lora_rank: int = 1024,
    index_topk: int = 512,
    norm_eps: float = 1e-6,
    lengths: torch.Tensor | None = None,
) -> torch.Tensor:
    """Functional transcription of ``Indexer.forward`` (model.py:402-433).

    Parameters
    ----------
    x : ``[b, s, dim]`` — hidden states (input to the compressor and weights_proj).
    qr : ``[b, s, q_lora_rank]`` — low-rank Q projection (after ``q_norm``).
    start_pos : position offset for this batch.
    offset : KV-position offset added to selected top-k indices
             (``kv.size(1)`` for prefill, ``window_size`` for decode).
    wq_b_w : ``[n_heads * head_dim, q_lora_rank]`` — indexer Q projection weight.
    weights_proj_w : ``[n_heads, dim]`` — indexer scoring projection weight.
    comp_* : the indexer's OWN compressor weights (``rotate=True, head_dim=128``).
    comp_kv_state / comp_score_state : caller-owned compressor decode state.
    indexer_kv_cache : ``[b, max_seq // ratio, head_dim]`` — compressed KV for scoring.
    freqs_cis : ``[max_seq, rope_head_dim // 2]`` complex — rotary embeddings
                (shared with the attention's ``freqs_cis``).
    lengths : ``[b]`` per-sequence actual lengths for a batched prefill. Padding
              queries get ``-1``; blocks past ``lengths[b]//ratio`` are masked.
              ``None`` preserves the single-sequence behaviour exactly.

    Returns
    -------
    topk_idxs : ``[b, s, k]`` integer — selected compressed KV positions,
                with ``-1`` sentinels for masked (future) positions in prefill.
    """
    bsz, seqlen, _ = x.size()
    ratio = compress_ratio
    rd = rope_head_dim
    end_pos = start_pos + seqlen

    # Step 1: wq_b on qr (model.py:411-412)
    q = F.linear(qr, wq_b_w)                           # [b, s, n_heads * head_dim]
    q = q.unflatten(-1, (n_heads, head_dim))           # [b, s, n_heads, head_dim]

    # Step 2: rope on last rd dims (model.py:413)
    fc_slice = freqs_cis[start_pos:start_pos + seqlen]
    _apply_rotary_emb(q[..., -rd:], fc_slice)           # in-place via view

    # Step 3: Hadamard rotate (model.py:414 — rotate_activation)
    q = _hadamard_transform(q, scale=q.size(-1) ** -0.5)

    # Step 4: fp4 act-quant sim block-32 (model.py:416)
    q = _fp4_act_quant_sim(q.contiguous(), _FP4_BLOCK)

    # Step 5: own compressor via GREEN W0 primitive (model.py:417)
    #   rotate=True, head_dim=128 — do NOT re-transcribe, call compressor_forward.
    compressor_forward(
        x, start_pos,
        wkv_w=comp_wkv_w,
        wgate_w=comp_wgate_w,
        ape=comp_ape,
        norm_weight=comp_norm_weight,
        kv_state=comp_kv_state,
        score_state=comp_score_state,
        kv_cache_out=indexer_kv_cache,
        freqs_cis=freqs_cis,
        compress_ratio=ratio,
        head_dim=head_dim,
        rope_head_dim=rd,
        rotate=True,
        norm_eps=norm_eps,
    )

    # Step 6: weights_proj × (softmax_scale · n_heads^-0.5) (model.py:418)
    softmax_scale = head_dim ** -0.5                   # model.py:395, :456
    weights = F.linear(x, weights_proj_w) * (softmax_scale * n_heads ** -0.5)

    # Step 7: einsum + relu_ + head-sum (model.py:420-421)
    n_kv = end_pos // ratio
    index_score = torch.einsum(
        "bshd,btd->bsht",
        q,
        indexer_kv_cache[:bsz, :n_kv],
    )                                                   # [b, s, n_heads, n_kv]
    index_score = (index_score.relu_() * weights.unsqueeze(-1)).sum(dim=2)
    # index_score: [b, s, n_kv]

    # Step 8: prefill causal mask (model.py:425-426)
    if start_pos == 0:
        if lengths is not None:
            # Batched prefill: mask per-sequence. Blocks past lengths[b]//ratio
            # and queries past lengths[b] are padding.
            from tnd.dsa_index import causal_block_mask
            mask = causal_block_mask(seqlen, n_kv, ratio,
                                     device=index_score.device,
                                     q_offset=0, lengths=lengths)
            index_score = index_score + torch.where(
                mask, float("-inf"),
                torch.zeros((), dtype=index_score.dtype,
                            device=index_score.device))
        else:
            mask = (
                torch.arange(n_kv).repeat(seqlen, 1)
                >= torch.arange(1, seqlen + 1).unsqueeze(1) // ratio
            )
            index_score = index_score + torch.where(
                mask, float("-inf"), torch.zeros((), dtype=index_score.dtype,
                                                 device=index_score.device)
            )

    # Step 9: topk (model.py:427)
    k = min(index_topk, n_kv)
    topk_idxs = index_score.topk(k, dim=-1)[1]          # [b, s, k]

    # Step 10: offset add + -1 masking (model.py:428-432)
    if start_pos == 0:
        if lengths is not None:
            q_pos = torch.arange(1, seqlen + 1, device=index_score.device)
            visible_per_q = q_pos // ratio                          # [s]
            max_blocks = lengths.to(index_score.device) // ratio    # [b]
            visible = torch.minimum(
                visible_per_q.unsqueeze(0),
                max_blocks.unsqueeze(1))                            # [b, s]
            # Padding queries (absolute 0-idx position >= lengths[b]) have all
            # -inf scores; topk ties must still resolve to -1. Compare against
            # lengths itself, not the rounded-down block boundary.
            pad = (q_pos - 1).unsqueeze(0) >= lengths.to(index_score.device).unsqueeze(1)
            visible = torch.where(pad, visible.new_zeros(()), visible)
            topk_idxs = torch.where(
                topk_idxs >= visible.unsqueeze(-1),
                torch.full_like(topk_idxs, -1), topk_idxs + offset)
        else:
            mask = topk_idxs >= torch.arange(1, seqlen + 1).unsqueeze(1) // ratio
            topk_idxs = torch.where(mask, torch.full_like(topk_idxs, -1),
                                    topk_idxs + offset)
    else:
        topk_idxs = topk_idxs + offset

    return topk_idxs
