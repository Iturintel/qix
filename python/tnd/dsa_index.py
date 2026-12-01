"""2e: DeepSeek-V4 lightning indexer -- which compressed blocks CSA attends.

WHAT IT DOES. For every query token the indexer produces ONE score per
compressed KV block, then keeps the top ``index_topk`` of them (512 on V4-Flash,
1024 on V4-Pro). CSA then attends only those blocks. A wrong index set is wrong
attention with no error anywhere -- the model simply reads the wrong context, so
this is a correctness component, not a heuristic.

THE SCORING, which is not a plain dot product:

    q       = wq_b(qr)                     -> [b, s, n_heads, head_dim]
    q       = rope(q); q = hadamard(q); q = fp4_quant(q)
    weights = weights_proj(x) * (head_dim**-0.5 * n_heads**-0.5)
    score   = einsum("bshd,btd->bsht", q, indexer_kv)   # per head
    score   = (relu(score) * weights[..., None]).sum(dim=2)   # collapse heads

Three things there are easy to get wrong and each changes the selected set:

  * **ReLU before the head sum.** Negative per-head affinities are clamped to
    zero, not allowed to cancel positive ones. Summing first and clamping after
    is a different function.
  * **The head weights are learned and per-head**, from ``weights_proj``, and are
    applied AFTER the ReLU. They are not a uniform mean over heads.
  * **The indexer has its OWN compressed cache**, at ``index_head_dim`` (128),
    built by its own ``Compressor`` with Hadamard rotation -- it is NOT the
    attention KV cache. Scoring against the attention cache would be a
    dimension mismatch at best and silently wrong at worst.

CAUSALITY IS PER BLOCK, NOT PER TOKEN. Query ``s`` may see compressed block
``t`` only when ``t < (s + 1) // ratio``: a block exists only once all ``ratio``
of its tokens have been seen. Early tokens (``s < ratio - 1``) have no visible
block at all, and their selected ids are the sentinel ``-1``, which the caller
must treat as "attend nothing here" rather than as block 0.

WHAT THIS MODULE DOES NOT DO, stated because it bounds the gate. The reference
applies ``rotate_activation`` (Hadamard) and ``fp4_act_quant`` to ``q`` and
carries the indexer cache through the same QAT simulation. Those change the
SCORES numerically and so can change the top-k set at the margin. This module
reproduces the reference exactly **given the same q and indexer cache**; matching
end to end additionally needs the rotation and fp4 quantisation, which are TND's
nvfp4 kernels and are not wired here.

Ported from DeepSeek's ``inference/model.py:Indexer.forward``. Replaces a 40-line
stub that did ``q @ w.T`` with no compressor, no ReLU, no head weighting, no
causal mask and no sentinel -- i.e. none of the above.
"""
from __future__ import annotations

import logging
import math
import os

import torch

logger = logging.getLogger(__name__)

#: Megabytes the indexer's per-head score tensor may occupy in one call before
#: :func:`index_scores` walks the block axis in tiles instead of materialising
#: it whole. Unset, 0 or ``inf`` = no ceiling, which is what every run before
#: 2026-10-15 did. Nothing accumulates ACROSS blocks -- the collapse sums over
#: heads and block t reads only ``indexer_kv[:, t]`` -- so tiling computes the
#: same function. It is not bit-for-bit: the contraction over ``head_dim`` is a
#: matmul whose internal reduction order depends on the operand shape, so a
#: tiled score differs from an untiled one in the last bits (measured 1.2e-06
#: on fp32 random inputs). What must hold downstream is that `select_blocks`
#: picks the same blocks; `tests/test_v4_dsa_indexer.py::ScoreTilingTest`
#: pins that.
ENV_SCORE_MAX_MB = "TND_V4_INDEX_SCORE_MAX_MB"
_LOGGED_SCORE: set = set()


def _index_kernel_on() -> bool:
    """``TND_V4_INDEX_KERNEL`` routes chunk-path scoring through the fused
    Triton kernel (`tnd.kernels.v4_index_score`). DEFAULT ON since 2026-10-13:
    its top-k sets equal the reference's on the B300 parity run, and it is part
    of the measured best configuration. ``TND_V4_INDEX_KERNEL=0`` turns it off."""
    import os
    return os.environ.get("TND_V4_INDEX_KERNEL", "1") == "1"


def wide_topk_on() -> bool:
    """``TND_V4_WIDE_TOPK`` (default on): V4 decode lanes wider than `TOPK_FLAT_MAX_KC`
    (16,384 entries, 65,536 tokens at ratio 4) take FlashInfer's radix top-k
    (`topk_flat_wide`) instead of torch ``topk`` + sort, where `wide_topk_available`
    says FlashInfer's top_k runs here (callers check it); ``0`` keeps torch.

    On since 2026-11-10 (auto-config optimality review, D10). Measured on
    1x B200 at 200k-token sessions, route on in both arms: out tok/s 73.7 -> 85.0,
    110.0 -> 131.6, 178.8 -> 193.8 at 1 / 2 / 4 sessions, ITL p50 10.84 -> 8.46 ms at
    one session (about 2.4 ms per decode step); on 1x B300, 199.4 -> 214.9, 256.8 ->
    271.4, 304.9 -> 315.1 at 4 / 8 / 16 sessions (ladder v124). Below 65,536 tokens of
    context no lane is that wide, so the contract and short multi-turn cells never
    reach it. Read per call, so a test can set the env. The V4.1 route reads
    `wide_topk_available` only and does not use this switch."""
    import os
    return os.environ.get("TND_V4_WIDE_TOPK", "1") != "0"


def wide_score_tc_on() -> bool:
    """``TND_V4_WIDE_SCORE_TC`` (default ON since 2026-11-22; ``0`` off): decode lanes wider
    than `TOPK_FLAT_MAX_KC` score on tcgen05 (`index_score_decode_tc(as_key=False)`) instead
    of the Triton gather kernel, where the narrower lanes already do. 1x B200, decode census,
    4 rows x 204,800 tokens, this and PDL together: wall 9.874 -> 9.492 ms (2026-11-22,
    V4 decode-step gap rows G1 and P). Measured on the census and the served `j4` cell only; the full matrix
    is not run. Read per call."""
    return os.environ.get("TND_V4_WIDE_SCORE_TC", "1") != "0"


def decode_score_route(Kc: int, *, wide_ok: bool, has_n_vis: bool, tc_ok: bool,
                       wide_tc: bool | None = None) -> tuple[str, str]:
    """``(score, top-k)`` of the selecting decode step's flat-id route
    (`select_blocks_decode_gathered` with ``flat_of``, no TP reduce).

    top-k: ``"wide"`` = `topk_flat_wide` (FlashInfer's radix top-k over the masked fp32
    score) for lanes wider than `TOPK_FLAT_MAX_KC` when ``wide_ok`` (`wide_topk_on` and
    `wide_topk_available`); else ``"key"`` = `topk_flat_from_keys` over the int64 key.
    score: ``"tc"`` = `index_score_decode_tc` (tcgen05; needs ``n_vis`` and ``tc_ok``,
    `decode_tc_ok`); else ``"gather"`` = the Triton `index_score_gathered`. A wide lane
    takes ``"tc"`` only with ``wide_tc`` (`wide_score_tc_on`; None reads it)."""
    from tnd.kernels.v4_index_score import TOPK_FLAT_MAX_KC
    wide = Kc > TOPK_FLAT_MAX_KC and wide_ok
    tc = has_n_vis and tc_ok
    if wide:
        tc = tc and (wide_score_tc_on() if wide_tc is None else bool(wide_tc))
    return ("tc" if tc else "gather"), ("wide" if wide else "key")


def _select_fused_on() -> bool:
    """``TND_V4_SELECT_FUSED=1`` builds the shared-key selection's top-k key in
    the score kernel and writes its ``-1`` sentinels and arena rows in one kernel
    after ``topk`` (`_select_shared_keys_fused`; the
    2026-10-14 V4 chunk copy census, rows 2 and 5).
    The selected entries, their order and every ``-1`` are the torch glue's, bit
    for bit. OFF by default: the two kernels have not been compiled yet; they
    stay off until tests/test_v4_index_select_glue.py passes on a B300 and the
    chunk is measured faster."""
    import os
    return os.environ.get("TND_V4_SELECT_FUSED", "0") == "1"


def select_key_decode_on() -> bool:
    """The DECODE step's key-emitting selection (DEC-1 R2: the gathered score
    kernel writes the top-k key, `topk_flat_from_keys` writes the split kernel's
    int32 flat ids). ON unless ``TND_V4_SELECT_FUSED=0``: the flag is #872's
    switch for the chunk road (`_select_fused_on`, off unless ``=1``), and ``=0``
    also sends the decode step back to entry numbers and the torch glue.

    Since 2026-10-17 the ids come in entry order, not score order: the same
    ids, but the split kernel sums them in another order, so bf16 rounding
    moves. Measured on V4-Flash, 1x B300, score order -> entry order:
      * GSM8K-1319 with 32 solved train problems in front (~5.6k tokens, so
        every decode step selects 512 of ~1,400 entries): 1,274 (96.59 %) ->
        1,272 (96.44 %). 690 of 1,319 completions change; 4 answers go right
        -> wrong and 2 wrong -> right. A score-order rerun changes 0 of 1,319.
      * GSM8K-1319 without shots: 1,276 -> 1,276, every completion identical.
        Its prompts stay under 2,048 tokens, where the indexer never selects,
        so this run, like the 96.59 % of 2026-10-13, does not test the top-k.
      * Greedy, 8 SWE-bench contract prompts: 0/8 identical to score order
        (a score-order rerun: 8/8), first difference at token 37-258."""
    import os
    return os.environ.get("TND_V4_SELECT_FUSED", "") != "0"


__all__ = ["index_scores", "causal_block_mask", "select_blocks", "select_blocks_decode",
           "build_dsa_index", "window_slot_idxs", "window_slot_idxs_batched",
           "compress_slot_idxs"]


def causal_block_mask(seqlen: int, num_blocks: int, ratio: int,
                      device=None, q_offset: int = 0,
                      lengths: torch.Tensor | None = None) -> torch.Tensor:
    """``[seqlen, num_blocks]`` (or ``[b, seqlen, num_blocks]`` with ``lengths``),
    True where the block must be MASKED OUT.

    Block ``t`` is visible to query ``s`` only when ``t < (s + 1) // ratio``,
    because a compressed block is not formed until all ``ratio`` of its tokens
    have arrived. Note the integer division: for ``ratio=4``, queries 0..2 see no
    block at all.

    ``q_offset`` is the absolute position of the first query, for callers that
    score a SLICE of the queries. Visibility depends on where a query sits in
    the sequence, not on where it sits in the slice, so a chunked caller that
    leaves this at 0 silently lets early queries attend blocks from the future.

    ``lengths``: ``[b]`` per-sequence actual lengths for a batched prefill.
    When provided, a query past ``lengths[b]`` is masked out of EVERY block
    (it is padding), and a block past ``lengths[b] // ratio`` is masked for
    every query in that sequence (it does not exist). The returned mask is
    ``[b, seqlen, num_blocks]``; without ``lengths`` it is
    ``[seqlen, num_blocks]`` as before.
    """
    t = torch.arange(num_blocks, device=device).unsqueeze(0)          # [1, nb]
    s_arange = torch.arange(1, seqlen + 1, device=device)             # [s]
    visible = ((s_arange + q_offset) // ratio).unsqueeze(1)           # [s, 1]
    causal = t >= visible                                             # [s, nb]
    if lengths is None:
        return causal
    b = lengths.shape[0]
    # Queries past lengths[b] are padding: mask every block.
    # Absolute position, NOT slice-relative: chunked callers pass q_offset,
    # and a chunk at offset i must classify padding against lengths[b] using
    # its true sequence position (otherwise every chunk after the first
    # misclassifies short-sequence padding as valid).
    q_pos = (torch.arange(seqlen, device=device) + q_offset)          # [s]
    q_valid = q_pos.unsqueeze(0) < lengths.to(device).unsqueeze(1)    # [b, s]
    # Blocks past lengths[b]//ratio do not exist for sequence b.
    max_blocks = (lengths.to(device) // ratio).clamp(min=0)           # [b]
    blk_valid = t.squeeze(0).unsqueeze(0) < max_blocks.unsqueeze(1)   # [b, nb]
    # Combine: [b, s, nb]
    return causal.unsqueeze(0) | (~q_valid.unsqueeze(2)) | (~blk_valid.unsqueeze(1))


def score_max_bytes() -> int:
    """The per-head score ceiling in bytes, or 0 for "no ceiling".

    Read per call so an operator can raise it between requests and a test can
    set it without reloading the module. ``inf`` is an unlimited ceiling, so it
    means "no ceiling" too (as does a value whose byte count overflows float64).
    A value that is not a non-negative number (NaN, negative, text) is ignored
    with a warning: a typo must not quietly change how the indexer runs."""
    raw = (os.environ.get(ENV_SCORE_MAX_MB) or "").strip()
    if not raw:
        return 0
    try:
        mb = float(raw)
    except ValueError:
        mb = -1.0
    if mb < 0 or mb != mb:
        if raw not in _LOGGED_SCORE:
            _LOGGED_SCORE.add(raw)
            logger.warning("%s=%r is not a non-negative number of megabytes "
                           "(a number >= 0, or inf for no ceiling); "
                           "ignoring it (the score tensor is not tiled)",
                           ENV_SCORE_MAX_MB, raw)
        return 0
    nbytes = mb * (1 << 20)
    # 0 is "no ceiling", and so is an unlimited one: `int(inf)` raises
    # OverflowError, and a finite value large enough to overflow the
    # byte count to inf is just as unlimited.
    if mb == 0 or not math.isfinite(nbytes):
        return 0
    # A ceiling the operator asked for is a ceiling, however small: rounding
    # a positive value down to 0 would read as "no ceiling" and do the
    # opposite of what was asked.
    return max(1, int(nbytes))


def score_tile_blocks(q: torch.Tensor, indexer_kv: torch.Tensor) -> int:
    """How many compressed blocks one :func:`index_scores` tile may cover.

    Returns the block count itself when there is no ceiling or the whole
    tensor already fits, so the untiled path stays exactly what it was. Reads
    only shapes, so the decision is the same under CUDA-graph capture as it
    was at capture time."""
    n_blocks = int(indexer_kv.shape[1])
    budget = score_max_bytes()
    if not budget or n_blocks <= 0:
        return n_blocks
    per_block = int(q.shape[0]) * int(q.shape[1]) * int(q.shape[2]) * q.element_size()
    if per_block <= 0:
        return n_blocks
    fits = budget // per_block
    if fits >= n_blocks:
        return n_blocks
    return max(1, int(fits))


def index_scores(q: torch.Tensor, indexer_kv: torch.Tensor,
                 head_weights: torch.Tensor) -> torch.Tensor:
    """One score per (query, compressed block).

    Args:
        q: ``[b, s, n_heads, head_dim]`` -- post-RoPE (and, in the reference,
            post-Hadamard and post-fp4) indexer queries.
        indexer_kv: ``[b, num_blocks, head_dim]`` -- the INDEXER's own compressed
            cache, not the attention cache.
        head_weights: ``[b, s, n_heads]`` -- ``weights_proj(x)`` already scaled
            by ``head_dim**-0.5 * n_heads**-0.5``.

    Returns:
        ``[b, s, num_blocks]``
    """
    if q.dim() != 4:
        raise ValueError(f"q must be [b, s, n_heads, head_dim], got {tuple(q.shape)}")
    if indexer_kv.dim() != 3:
        raise ValueError(
            f"indexer_kv must be [b, num_blocks, head_dim], got "
            f"{tuple(indexer_kv.shape)} -- this is the indexer's own compressed "
            f"cache at index_head_dim, not the attention KV cache")
    if q.shape[-1] != indexer_kv.shape[-1]:
        raise ValueError(
            f"head_dim mismatch: q has {q.shape[-1]}, indexer_kv has "
            f"{indexer_kv.shape[-1]}")
    if head_weights.shape != q.shape[:3]:
        raise ValueError(
            f"head_weights must be [b, s, n_heads] = {tuple(q.shape[:3])}, got "
            f"{tuple(head_weights.shape)}")
    # ReLU BEFORE collapsing heads: clamping after the sum is a different
    # function, because negatives would have cancelled positives.
    w = head_weights.unsqueeze(-1)
    tile = score_tile_blocks(q, indexer_kv)
    n_blocks = indexer_kv.shape[1]
    if tile >= n_blocks:
        per_head = torch.einsum("bshd,btd->bsht", q, indexer_kv)
        return (per_head.relu() * w).sum(dim=2)
    # The whole `[b, s, n_heads, n_blocks]` tensor is the prefill step's
    # largest allocation at long context (7.9 GB per layer at 60k,
    # measured for V4 long-prompt parity with vLLM). Walk the block axis instead: the sum collapses HEADS, and block
    # t's score reads only `indexer_kv[:, t]`, so each tile computes the same
    # function on its own slice. Last bits can differ (see ENV_SCORE_MAX_MB):
    # the head_dim contraction is a matmul, and its reduction order follows
    # the operand shape.
    # The untiled result's dtype is the promotion of q's and head_weights' --
    # a bf16 q with fp32 weights scores in fp32. Allocating in q's dtype would
    # silently round that down, so promote here too.
    dtype = torch.promote_types(q.dtype, head_weights.dtype)
    out = q.new_empty((q.shape[0], q.shape[1], n_blocks), dtype=dtype)
    # `relu_` in place, not `relu`: `part` is a fresh einsum output that
    # nothing else holds, and the out-of-place version would keep a second
    # tile-sized tensor alive beside it. The weighted product is still a third
    # one, so the live four-axis bytes are about twice the ceiling, not once
    # it -- the ceiling bounds the einsum output, which is what grows with the
    # prompt. The untiled branch above is left exactly as it was so that an
    # unset ceiling runs the code it always ran.
    for t0 in range(0, n_blocks, tile):
        t1 = min(t0 + tile, n_blocks)
        part = torch.einsum("bshd,btd->bsht", q, indexer_kv[:, t0:t1])
        out[:, :, t0:t1] = (part.relu_() * w).sum(dim=2)
    return out


def select_blocks(score: torch.Tensor, index_topk: int, ratio: int,
                  offset: int = 0, prefill: bool = True,
                  q_offset: int = 0,
                  lengths: torch.Tensor | None = None) -> torch.Tensor:
    """Top-k compressed block ids per query, with the ``-1`` sentinel.

    Args:
        score: ``[b, s, num_blocks]`` from :func:`index_scores`, UNMASKED.
        index_topk: 512 on V4-Flash, 1024 on V4-Pro.
        ratio: the layer's compression ratio.
        offset: added to every valid id, to place these ids in a global pool.
        prefill: apply the causal block mask and the sentinel. During decode
            every existing block is visible, so neither applies.
        lengths: ``[b]`` per-sequence actual lengths for batched prefill.
            Padding queries get all-``-1`` indices.

    Returns:
        ``[b, s, k]`` of block ids, where ``-1`` means "no valid block" and must
        not be read as block 0.
    """
    b, s, nb = score.shape
    k = min(index_topk, nb)
    if k <= 0:
        return score.new_full((b, s, 0), -1, dtype=torch.long)
    if prefill:
        mask = causal_block_mask(s, nb, ratio, device=score.device,
                                 q_offset=q_offset, lengths=lengths)
        # mask is [s, nb] or [b, s, nb]; broadcast-add onto [b, s, nb].
        score = score + torch.where(mask, float("-inf"), 0.0)
    # Ties to the lower index (`topk_low_index`): the same rule as the decode
    # selector, so a chunked prefill selects what a one-shot prefill selects.
    idxs = topk_low_index(score, k)[1]
    if prefill:
        # A query with fewer than k visible blocks still gets k ids back from
        # topk -- they are just all -inf ties. Those must become the sentinel,
        # or the caller attends blocks that do not exist yet.
        if lengths is not None:
            # Per-sequence visibility: query s in sequence b sees blocks
            # [0, min((s+q_offset+1)//ratio, lengths[b]//ratio)).
            q_pos = torch.arange(1, s + 1, device=score.device) + q_offset  # [s] abs (1-idx)
            visible_per_q = q_pos // ratio                                # [s]
            max_blocks = lengths.to(score.device) // ratio                # [b]
            visible = torch.minimum(
                visible_per_q.unsqueeze(0),
                max_blocks.unsqueeze(1))                                 # [b, s]
            # Padding queries (absolute 0-idx position >= lengths[b]) have all
            # -inf scores, so topk ties return arbitrary ids that never trip
            # `idxs >= visible` when visible > 0. Force visible to 0 there so
            # every survivor becomes the -1 sentinel. Compare against lengths
            # itself, NOT (lengths//ratio)*ratio — the rounded block boundary
            # misclassifies the tail of a partial block as padding.
            pad = (q_pos - 1).unsqueeze(0) >= lengths.to(score.device).unsqueeze(1)
            visible = torch.where(pad, visible.new_zeros(()), visible)
            return torch.where(idxs >= visible.unsqueeze(-1), -1, idxs + offset)
        visible = ((torch.arange(1, s + 1, device=score.device) + q_offset)
                   // ratio).unsqueeze(1)
        return torch.where(idxs >= visible, -1, idxs + offset)
    return idxs + offset


def topk_low_index(score: torch.Tensor, k: int):
    """``topk`` along the last dim with ties broken toward the LOWER index.

    WHY. ``torch.topk`` breaks ties in an order that depends on the width of
    the tensor. The indexer's scores tie often: a score is a weighted sum of
    ReLUs, so an entry every head scores negative is exactly 0.0. The decode
    step pads its entries to a width (the eager plan's real count, or a
    captured step's context bucket), and with plain ``topk`` the same sequence
    picked different entries at width 12 and at width 64 -- measured
    2026-09-28 on the MTP chain (`tests/test_v4_select_verify.py`). Here the
    answer is a function of the scores alone.

    HOW. One ``topk`` on an exact int64 key: the float's bits mapped to an
    order-preserving signed int (negative floats have their magnitude bits
    flipped), times 2^32, plus ``2^32 - 1 - index``. ``-0.0`` is folded onto
    ``+0.0`` first: a ReLU times a negative head weight gives ``-0.0``, and the
    two zeros are one score. Same cost class as ``topk``; no host read.

    Returns ``(values, indices)`` like ``topk``, values in descending order.

    MEMORY. The key is built in place (`low_index_key`) and ``-0.0`` is folded in
    the key, not in a copy of the scores: the call holds the int64 key plus one
    int32 temporary, 3.0x the fp32 scores, where the torch chain held 7.25x
    (measured, RTX 5080, 1,024 x 32,768: 384 MiB against 928 MiB above the
    input). A 4,096-row prompt chunk past a 65,536-token context scores 2,048 x
    32,768 rows at a time, so this is 0.75 GiB against 1.81 GiB per CSA layer at
    the step's peak (the forward out-of-memory analysis).
    """
    s = score.float()
    _, i = low_index_key(s, fold_neg_zero=True).topk(k, dim=-1)
    return s.gather(-1, i) + 0.0, i              # -0.0 -> +0.0 in the values too


def low_index_key(s: torch.Tensor, fold_neg_zero: bool = False) -> torch.Tensor:
    """`topk_low_index`'s exact int64 key for fp32 scores ``s``: high word the
    order-preserving bits (a negative float's magnitude bits flipped), low word
    ``2^32 - 1 - index``. ``fold_neg_zero``: map ``-0.0`` onto ``+0.0`` in the
    key; without it ``s`` must have no ``-0.0``. The decode score kernel writes
    the same key (`index_score_gathered(..., valid=)`, DEC-1 R2).

    The flip is done on int32 before the widening, in place: ``b ^ ((b >> 31) &
    0x7FFFFFFF)`` is ``b`` for ``b >= 0`` and ``b ^ 0x7FFFFFFF`` below, the same
    bits the int64 ``where`` gave, and sign extension keeps the sign bit. One
    int32 temporary, then the int64 key, multiplied and offset in place."""
    b = s.view(torch.int32)
    t = b >> 31
    t.bitwise_and_(0x7FFFFFFF)
    t.bitwise_xor_(b)
    if fold_neg_zero:
        t.masked_fill_(t == -1, 0)               # -0.0 (0x80000000) flips to -1
    key = t.to(torch.int64)
    del t
    key.mul_(1 << 32)
    key.add_((1 << 32) - 1 - torch.arange(s.shape[-1], device=s.device, dtype=torch.int64))
    return key


# The key's high word for a +inf / -inf score: `torch.isinf(vals)` is exactly
# these two, so a top key carrying one is the -1 sentinel.
KEY_HI_POS_INF = 0x7F800000
KEY_HI_NEG_INF = -0x7F800001                     # 0xFF800000 ^ 0x7FFFFFFF as int32


def select_flat_ref(score: torch.Tensor, valid: torch.Tensor, index_topk: int,
                    block_table: torch.Tensor, ratio: int, block_size: int,
                    entries_per_block: int) -> torch.Tensor:
    """Torch twin of the decode selection's KEY route (DEC-1 R2): the score
    kernel's key epilogue, ``topk`` on the keys, `_select_flat_kernel`.
    Returns int32 ``[B, k]`` FLAT ids into the attention arena (`block_table`
    and its geometry), ``-1`` where the score was +-inf -- what
    `select_blocks_decode` + `selected_flat_ids` + the ``where`` + the int32
    cast give, in their order."""
    s = score.masked_fill(~valid, float("-inf"))
    s = torch.where(s == 0, torch.zeros_like(s), s)  # the kernel's -0.0 fold
    top, _ = low_index_key(s).topk(min(index_topk, s.shape[-1]), dim=-1)
    hi = top >> 32
    j = (1 << 32) - 1 - (top & 0xFFFFFFFF)
    bi = (j * ratio) // block_size
    ok = (hi != KEY_HI_POS_INF) & (hi != KEY_HI_NEG_INF) & (bi < block_table.shape[1])
    blk = torch.gather(block_table.long(), 1, torch.where(ok, bi, torch.zeros_like(bi)))
    return torch.where(ok, blk * entries_per_block + j % entries_per_block,
                       torch.full_like(j, -1)).to(torch.int32)


def _reduced(reduce, score: torch.Tensor) -> torch.Tensor:
    """``reduce(score)`` or ``score``. Under tensor parallelism each rank's
    indexer heads give a PARTIAL score (`V4Indexer.tp_reduce`); the routes
    below call this between their score and their top-k, so every rank
    selects from the full sum and selects the same entries."""
    return score if reduce is None else reduce(score)


def select_blocks_decode_chunked(q: torch.Tensor, indexer_kv: torch.Tensor,
                                 head_weights: torch.Tensor, valid: torch.Tensor,
                                 index_topk: int,
                                 max_score_elems: int = 1 << 28,
                                 reduce=None) -> torch.Tensor:
    """`index_scores` + `select_blocks_decode` over a batch too large to score at once.

    WHY. The decode step -- and every chunk after the first of a chunked prefill,
    which runs AS a decode step with one row per token (`deepseek_v4_stack.py:440`)
    -- called `index_scores` directly on the whole batch. `build_dsa_index` has a
    `max_score_elems` chunker for exactly this allocation, but that call site
    bypassed it. For a 2,048-row chunk at 60k context (Kc = 15,000 entries) the
    two fp32 intermediates are `indexer_kv.float()` at [2048, 15000, 128] = 15.7 GB
    and `per_head` at [2048, 1, 64, 15000] = 7.9 GB, PER CSA LAYER. On a B300 that
    is a slowdown; on anything smaller it is an out-of-memory
    (V4 long-prompt parity work, Phase 1a).

    `build_dsa_index` chunks over the query axis ``s``; here ``s == 1`` and the
    batch axis ``B`` is what is large, so this chunks over ``B``. The top-k is
    per row and ``k = min(index_topk, Kc)`` is the same for every chunk because
    ``Kc`` is shared, so concatenating the per-chunk answers is EXACT -- a test
    pins it bit-equal to the unchunked call. ``indexer_kv`` is up-cast per chunk,
    never whole.

    Args match `index_scores` with ``s == 1`` plus `select_blocks_decode`'s
    ``valid`` ``[B, Kc]``. Returns ``[B, k]``.
    """
    B = q.shape[0]
    per_row = max(q.shape[2] * indexer_kv.shape[1], 1)          # heads x entries
    rows = B if B * per_row <= max_score_elems else max(1, max_score_elems // per_row)
    if rows >= B:
        score = _reduced(reduce, index_scores(q.float(), indexer_kv.float(), head_weights)[:, 0])
        return select_blocks_decode(score, valid, index_topk)
    out = []
    for i in range(0, B, rows):
        sl = slice(i, i + rows)
        score = _reduced(reduce, index_scores(q[sl].float(), indexer_kv[sl].float(),
                                              head_weights[sl])[:, 0])
        out.append(select_blocks_decode(score, valid[sl], index_topk))
    return torch.cat(out, dim=0)


def select_blocks_shared_keys(q: torch.Tensor, keys: torch.Tensor,
                              head_weights: torch.Tensor, valid: torch.Tensor,
                              index_topk: int,
                              max_score_elems: int = 1 << 28,
                              flat: torch.Tensor | None = None,
                              reduce=None,
                              n_vis: torch.Tensor | None = None,
                              tp: bool = False):
    """`select_blocks_decode_chunked` for rows that all score ONE key set.

    The rows of a mid-sequence prefill chunk are consecutive tokens of ONE
    sequence, so every row's entry list is the same prefix order (the plan's
    ``ent_blocks`` come from one block-table row); only ``valid`` -- how far
    into that order each row may look -- differs per row. `read_planned`
    gathered that list B times over, ``[B, Kc, d]``, and `index_scores` then
    up-cast every copy: for a 2,048-row chunk at 60k context, 7.9 GB bf16 +
    15.7 GB fp32 of the same 3.8 MB of keys, per CSA layer, before a single
    score was computed (V4 long-prompt parity work,
    Phase 3a). Here the keys are up-cast ONCE and every row's scores
    come from one matmul against them.

    Same arithmetic as `index_scores` + `select_blocks_decode`: fp32
    ``q . k`` per head, ReLU before the head-weighted sum. Chunked over ``B``
    under ``max_score_elems`` like the decode form. The reference it must
    agree with is that decode form on the B-fold gather (a test pins the
    selected sets equal).

    Args:
        q: ``[B, 1, H, d]``; keys: ``[Kc, d]``; head_weights: ``[B, 1, H]``;
        valid: ``[B, Kc]``. Returns ``[B, k]``.
        flat: optional ``[Kc]``, entry ``j``'s row in the compressor arena.
            Given, the call returns ``(sel, ent_flat)``: ``ent_flat`` is
            ``flat[sel]``, ``-1`` where ``sel`` is ``-1`` (`entry_rows`).
        reduce: tensor parallelism's sum of the heads' partial scores
            (`_reduced`), between the score and the top-k.
        n_vis: optional ``[B]`` int, how many leading entries each row sees,
            when ``valid`` is exactly that prefix (the chunk and ragged roads:
            ``(position + 1) // ratio``). On CUDA the score kernel then skips
            the entry tiles past every row's count and writes them ``-inf``,
            so the top-k needs no mask. Elsewhere, and with ``reduce`` or
            ``tp``, it is ignored.
        tp: a tensor-parallel call with no ``reduce`` to mark it: every head
            on this rank, scoring its share of the rows (the rows layout,
            `V4Indexer.select_shared_keys`, `select_rows_shared_keys`). It
            takes the same route as a call with ``reduce``.

    Under ``TND_V4_SELECT_FUSED=1`` the glue after the score -- the key, the
    sentinels and the arena rows -- runs in kernels
    (`_select_shared_keys_fused`); the answer is the same, bit for bit, as the
    torch glue's. On CUDA the default route (`topk_entries`) returns the same
    ids per row in entry order.
    """
    if _select_fused_on() and reduce is None:
        if valid is None:                            # this route reads the whole mask
            valid = tile_valid(None, n_vis, slice(None), keys.shape[0], q.device)
        sel, ent = _select_shared_keys_fused(q, keys, head_weights, valid, index_topk,
                                             flat, max_score_elems)
    else:
        # With ``reduce`` (tensor parallelism) the score must exist on its own
        # between the kernel and the top-k, so the key-fused route is not
        # taken: the score kernel, the all-reduce, then the torch glue.
        sel, ent = _select_shared_keys_glue(q, keys, head_weights, valid, index_topk,
                                            max_score_elems, flat, n_vis, reduce, tp)
    return sel if flat is None else (sel, ent)


#: Bytes of one prompt score tile (`_select_shared_keys_glue`): 2^26 fp32 scores.
SCORE_TILE_BYTES = 1 << 28


def tile_valid(valid, n_vis, sl: slice, Kc: int, device) -> torch.Tensor:
    """Rows ``sl`` of the ``[B, Kc]`` visibility mask: ``valid[sl]``, or, when the caller
    passed no mask (``valid`` None), built from each row's visible count ``n_vis`` for
    these rows only.

    WHY (V4 cold-TTFT work, change 2): the chunk and ragged roads built the
    whole ``[rows, entries]`` bool mask for every prompt step, and the one-GPU kernel
    route never reads it (it masks by ``n_vis``): 16,384 rows at 508k tokens of context
    is 127k entries, 2.0 GiB, held for the step's every layer and counted in the
    prompt-step transient the KV pool gives up. A route that needs a mask now builds
    one score tile's rows of it."""
    if valid is not None:
        return valid[sl]
    if n_vis is None:
        raise ValueError("tile_valid: neither a mask nor visible counts")
    js = torch.arange(int(Kc), device=device)
    return js.view(1, -1) < n_vis.reshape(-1)[sl].view(-1, 1)


def score_tile_rows(B: int, Kc: int, elem_bytes: int) -> int:
    """Rows per prompt score tile: as many as fit `SCORE_TILE_BYTES` at ``Kc`` scores of
    ``elem_bytes`` each, at least 1, at most ``B``. TND's fp32 score: 1,820 rows at 36,864
    entries (131k context). DeepGEMM's bf16 logits: twice that, so half the tiles and half
    the top-k launches per layer for the same 256 MB."""
    return max(1, min(B, SCORE_TILE_BYTES // max(int(Kc) * int(elem_bytes), 1)))


def prompt_tile_rows(B: int, Kc: int) -> int:
    """Rows of one fp32 prompt score tile in `_select_shared_keys_glue` (TND's score):
    a ``[rows, Kc]`` fp32 score stays <= `SCORE_TILE_BYTES`. The load-time probe
    (`measure_prompt_score_cell`) times both routes on this tile; the DeepGEMM route
    serves bf16 tiles of twice the rows (`score_tile_rows(B, Kc, 2)`)."""
    return score_tile_rows(int(B), int(Kc), 4)


# ---- the prompt score's route, chosen at load ---------------------------------------
# A prompt chunk's indexer score runs on TND's kernel (`index_score_prompt`, fp32
# scores) or on DeepGEMM's MXFP4 MQA logits (`tnd.kernels.v4_index_dg_prompt`, bf16
# scores). The runner times both on one tile per context bucket at load, checks that
# their top-k selections agree (`calibrate_prompt_score`), and stores the result
# here: ``{entries: DeepGEMM wins}``. Empty = TND's kernel everywhere.
_PROMPT_DG: dict[int, bool] = {}
PROMPT_SCORE_ENV = "TND_V4_PROMPT_SCORE"
PROMPT_SCORE_ROUTES = ("dg", "native")
#: Other spellings the override accepts: ``tnd`` is the name the 2026-11-22 V4 plans
#: and `tnd.kernels.v4_index_dg_prompt` give TND's kernel.
PROMPT_SCORE_ALIASES = {"tnd": "native"}


def prompt_score_override(env=None) -> str | None:
    """``TND_V4_PROMPT_SCORE``, an A/B override of the load-time choice: ``dg`` takes
    DeepGEMM wherever it can run, ``native`` (or ``tnd``) TND's kernel. Unset, empty or
    another value: None, and the load-time table decides (the runner logs a bad value)."""
    v = (os.environ if env is None else env).get(PROMPT_SCORE_ENV, "").strip().lower()
    v = PROMPT_SCORE_ALIASES.get(v, v)
    return v if v in PROMPT_SCORE_ROUTES else None


def set_prompt_score_table(table: dict) -> None:
    """Install the load-time choice, ``{entries: DeepGEMM wins}`` (`choose_prompt_score_routes`)."""
    _PROMPT_DG.clear()
    _PROMPT_DG.update({int(e): bool(w) for e, w in table.items()})


def prompt_dg_for(Kc: int, table: dict | None = None) -> bool:
    """The table's choice for a key set of ``Kc`` entries: the bucket with the most
    entries <= ``Kc``. Below the smallest bucket, or with no table: TND's kernel."""
    t = _PROMPT_DG if table is None else table
    b = max((e for e in t if e <= int(Kc)), default=None)
    return b is not None and bool(t[b])


def prompt_dg_in(lo: int, hi: int, table: dict | None = None, env=None) -> bool:
    """Whether a prompt score of ``lo`` .. ``hi`` entries may take DeepGEMM's bf16 scores:
    the override says ``dg``, or no override and the table chooses DeepGEMM at ``lo`` or at
    a bucket inside the range. `tnd.kernels.v4_variant_warm` then compiles the bf16 top-k
    for that width too."""
    ov = prompt_score_override(env)
    if ov is not None:
        return ov == "dg"
    t = _PROMPT_DG if table is None else table
    return prompt_dg_for(lo, t) or any(bool(w) for e, w in t.items() if int(lo) <= e <= int(hi))


def prompt_dg_wanted(q: torch.Tensor, keys: torch.Tensor) -> bool:
    """This prompt score call takes DeepGEMM: the override says ``dg``, or no override
    and the load-time table chose DeepGEMM for this many entries; and the call can
    run there (`v4_index_dg_prompt._route_reason`: CUDA, sm_100 family, 64 heads x 128,
    DeepGEMM importable). DeepGEMM compiles on its first call, so never first inside
    a capture."""
    if not q.is_cuda:
        return False
    ov = prompt_score_override()
    if ov == "native" or (ov is None and not prompt_dg_for(int(keys.shape[0]))):
        return False
    from tnd.kernels import v4_index_dg_prompt as dgp
    why = dgp._route_reason(q.device.index or 0, int(q.shape[-2]), int(q.shape[-1]))
    if why:
        dgp._log_once(why)
        return False
    return not (torch.cuda.is_current_stream_capturing() and not dgp._WARM)


#: bf16's unit roundoff: 8 significant bits, so one rounding moves a value by at
#: most 2^-8 of itself. fp32's is 2^-24. Format properties, not tuned values.
_BF16_U = 2.0 ** -8
_FP32_U = 2.0 ** -24


def prompt_selection_agrees(nat: torch.Tensor, dg: torch.Tensor, score: torch.Tensor,
                            abs_score: torch.Tensor, n_heads: int) -> dict:
    """Whether DeepGEMM's top-k ids ``dg`` agree with TND's ``nat`` (both ``[n, k]``,
    ``-1`` = nothing) up to rounding ties.

    DeepGEMM's score differs from TND's fp32 ``score`` ``[n, Kc]`` in two roundings
    (bf16 head weights, a bf16 output) and the fp32 summation order. Entry ``e``'s
    error is at most ``tol[e] = (2 u_bf16 + H u_fp32) * A[e]``, where ``A`` =
    ``abs_score`` = sum over heads of relu(q . k) * |w| (TND's score with ``|w|``).
    Let ``T`` be the row's lowest selected native score. An id DeepGEMM took that
    TND did not must lie within its own ``tol`` plus the largest ``tol`` of the ids
    it displaced below ``T``; an id it dropped, within the same distance above
    ``T``. Anything farther, an invisible id (``-inf``), an id outside ``[0, Kc)``
    or a different count of ids is a real disagreement.

    Returns ``rows``, ``rows_differ`` (any id differs), ``rows_outside_band`` and
    ``agree`` (no row outside the band)."""
    n, Kc = score.shape
    dev = score.device

    def as_mask(ids):
        bad = ((ids >= Kc) | (ids < -1)).any(-1)
        col = torch.where((ids >= 0) & (ids < Kc), ids, torch.full_like(ids, Kc))
        m = torch.zeros(n, Kc + 1, dtype=torch.bool, device=dev)
        m.scatter_(1, col.long(), True)
        return m[:, :Kc], bad

    mn, bad_n = as_mask(nat)
    md, bad_d = as_mask(dg)
    a = torch.where(torch.isfinite(abs_score), abs_score.float(), torch.zeros_like(abs_score.float()))
    tol = (2 * _BF16_U + int(n_heads) * _FP32_U) * a.abs()
    s = score.float()
    took, dropped = md & ~mn, mn & ~md
    T = torch.where(mn, s, torch.full_like(s, float("inf"))).amin(-1, keepdim=True)
    zero = torch.zeros_like(tol)
    tol_took = torch.where(took, tol, zero).amax(-1, keepdim=True)
    tol_dropped = torch.where(dropped, tol, zero).amax(-1, keepdim=True)
    # written as "not within": a NaN distance counts as outside
    out_took = took & ~((T - s) <= tol + tol_dropped)
    out_dropped = dropped & ~((s - T) <= tol + tol_took)
    outside = (out_took.any(-1) | out_dropped.any(-1) | (mn.sum(-1) != md.sum(-1))
               | bad_n | bad_d)
    return {"rows": int(n), "rows_differ": int((took.any(-1) | dropped.any(-1)).sum()),
            "rows_outside_band": int(outside.sum()), "agree": not bool(outside.any())}


def choose_prompt_score_routes(cells: dict, margin: float) -> tuple[dict, dict]:
    """The load-time choice per context bucket. ``cells``: ``{entries: cell}``, a cell
    ``{"native_ms", "dg_ms", "agree", "shape_ok"}`` or ``{"error": str}``
    (`measure_prompt_score_cell`). DeepGEMM wins a bucket only when its output has
    the shape the caller reads, its selection agrees, and it is faster than
    ``margin`` x TND's time. Returns ``({entries: dg wins}, {entries: reason})``."""
    table, why = {}, {}
    for e, c in sorted(cells.items()):
        if c.get("error"):
            table[e], why[e] = False, f"probe failed: {c['error']}"
        elif not c.get("shape_ok", False):
            table[e], why[e] = False, c.get("shape_why") or "DeepGEMM's output shape is not [rows, Kc]"
        elif not c.get("agree", False):
            table[e], why[e] = False, (f"top-k disagrees: {c.get('rows_outside_band', '?')} of "
                                       f"{c.get('rows', '?')} rows outside the bf16 band")
        elif c["dg_ms"] < margin * c["native_ms"]:
            table[e], why[e] = True, "faster"
        else:
            table[e], why[e] = False, f"not {margin:g}x faster"
    return table, why


def measure_prompt_score_cell(ctx: int, ratio: int, rows_budget: int, H: int, D: int,
                              topk: int, dev) -> dict:
    """One context bucket of the load-time choice: a prompt chunk at the end of a
    ``ctx``-token context, as one score tile of `_select_shared_keys_glue`
    (``prompt_tile_rows(rows_budget, ctx // ratio)`` rows, each seeing
    ``(position + 1) // ratio`` entries). Queries and keys on the MXFP4 grid V4 stores,
    head weights in fp32 (DeepGEMM rounds them to bf16, as served).

    Checks DeepGEMM's output shape against the ``[rows, Kc]`` the caller hands to
    `topk_entries`, then the selections (`prompt_selection_agrees`), then times score
    + top-k on each route (`v4_index_dg._graph_ms`, best of three; DeepGEMM's time
    includes packing the operands, `Prepared`, as served). Returns the cell for
    `choose_prompt_score_routes`."""
    from tnd.kernels import v4_index_dg_prompt as dgp
    from tnd.kernels.v4_index_dg import _fp4_grid, _graph_ms
    from tnd.kernels.v4_index_score import index_score_prompt, topk_entries
    Kc = int(ctx) // int(ratio)
    rows = min(prompt_tile_rows(rows_budget, Kc), int(ctx))
    g = torch.Generator(device=dev).manual_seed(0)
    keys = _fp4_grid((Kc, D), g, dev)
    q = _fp4_grid((rows, 1, H, D), g, dev)
    hw = torch.randn(rows, 1, H, device=dev, generator=g) * 0.05
    pos = torch.arange(int(ctx) - rows, int(ctx), device=dev)
    nv = torch.div(pos + 1, int(ratio), rounding_mode="floor").clamp(max=Kc)
    cell = {"rows": rows, "Kc": Kc}
    prep = dgp.Prepared(q, keys, hw)
    got = dgp.score(prep, slice(0, rows), nv)
    if tuple(got.shape) != (rows, Kc):
        cell.update(shape_ok=False, shape_why=(
            f"DeepGEMM returned {tuple(got.shape)} (stride {tuple(got.stride())}), "
            f"the caller reads ({rows}, {Kc})"))
        return cell
    cell["shape_ok"] = True
    s = index_score_prompt(q, keys, hw, n_vis=nv)
    nat = topk_entries(s, topk)[0]
    dg = topk_entries(got, topk, n_vis=nv)[0]
    a = index_score_prompt(q, keys, hw.abs(), n_vis=nv)
    cell.update(prompt_selection_agrees(nat, dg, s, a, H))
    del s, a, got, nat, dg
    if not cell["agree"]:
        return cell

    def native():
        topk_entries(index_score_prompt(q, keys, hw, n_vis=nv), topk)

    def deepgemm():
        p = dgp.Prepared(q, keys, hw)
        topk_entries(dgp.score(p, slice(0, rows), nv), topk, n_vis=nv)

    cell["native_ms"] = min(_graph_ms(native) for _ in range(3))
    cell["dg_ms"] = min(_graph_ms(deepgemm) for _ in range(3))
    return cell


#: The prompt score's buckets: every doubling from 4,096 to 262,144 tokens of context. A
#: context takes the measured point at or below it (`prompt_dg_for`), so the grid must hold
#: a point near where the two routes cross. The decode grid (`v4_index_dg.CAL_CTX`: 4k,
#: 16k, 64k, 256k) does not: on 1x B200 TND's kernel won at 4,096 (0.077 against 0.093 ms)
#: and DeepGEMM at 16,384 (0.905 against 0.633 ms), so every context from 4k to 16k took
#: TND's kernel, and `q_mt` (12-17k-token prompts) fell from 467.5 (DeepGEMM forced) to
#: 427.0 tok/s (V4 overlap and dynamic-budget measurement).
PROMPT_CAL_CTX = (4096, 8192, 16384, 32768, 65536, 131072, 262144)


def calibrate_prompt_score(device_index: int, H: int, D: int, topk: int, ratio: int,
                           rows_budget: int, max_ctx: int) -> tuple[dict, dict, dict]:
    """Measure, at load and outside any capture, which prompt score route each
    context bucket takes. The buckets are `PROMPT_CAL_CTX` up to ``max_ctx`` (at
    least the smallest); DeepGEMM must beat TND's time by the decode table's margin
    (`v4_index_dg._CAL_MARGIN`). Installs the table (`set_prompt_score_table`) and
    returns ``(table, cells, reasons)``, all keyed by entries."""
    from tnd import startup_cache as sc
    from tnd.kernels.v4_index_dg import _CAL_MARGIN
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("the prompt score route must be measured before a CUDA-graph capture")
    ctxs = [c for c in PROMPT_CAL_CTX if c <= int(max_ctx)] or [min(PROMPT_CAL_CTX)]
    dev = torch.device("cuda", int(device_index))

    def run():
        out = {}
        with torch.cuda.device(dev), torch.inference_mode():
            for ctx in ctxs:
                try:
                    out[ctx // int(ratio)] = measure_prompt_score_cell(ctx, ratio, rows_budget,
                                                                       H, D, topk, dev)
                except Exception as e:  # noqa: BLE001 -- a bucket that cannot run keeps TND's kernel
                    out[ctx // int(ratio)] = {"error": f"{type(e).__name__}: {str(e)[:160]}"}
                torch.cuda.empty_cache()
        return out

    # the measured cells, kept in the startup cache (`tnd.startup_cache`): a later
    # start on the same GPU model and software chooses from the same cells
    cells = sc.measured(
        "v4_prompt_score", {"H": int(H), "D": int(D), "topk": int(topk), "ratio": int(ratio),
                            "rows_budget": int(rows_budget), "ctxs": ctxs},
        run, code=(__file__, "tnd.kernels.v4_index_dg", "tnd.kernels.v4_index_dg_prompt",
                   "tnd.kernels.v4_index_score", "tnd.kernels.pdl"),
        encode=lambda c: {str(e): v for e, v in c.items()},
        decode=lambda js: {int(e): v for e, v in js.items()}, device=dev,
        describe=f"H={H} ratio={ratio} rows={rows_budget}")
    table, reasons = choose_prompt_score_routes(cells, _CAL_MARGIN)
    set_prompt_score_table(table)
    return table, cells, reasons


def _select_shared_keys_glue(q: torch.Tensor, keys: torch.Tensor,
                             head_weights: torch.Tensor, valid: torch.Tensor,
                             index_topk: int, max_score_elems: int,
                             flat: torch.Tensor | None = None,
                             n_vis: torch.Tensor | None = None,
                             reduce=None, tp: bool = False):
    """`select_blocks_shared_keys` without ``TND_V4_SELECT_FUSED``: the score,
    then the selection. Returns ``(sel [B, k], ent)``, ``ent`` = `entry_rows`
    of ``sel`` or None without ``flat``.

    On CUDA the score is `index_score_prompt` (the tiled prompt kernel; with
    ``n_vis`` it writes the invisible entries ``-inf`` itself) and the
    selection `topk_entries`, one launch for the mask, the top-k, the ``-1``
    sentinels and the arena rows; each row's ids come in entry order
    (`select_key_decode_on` has why the order is free). Under tensor
    parallelism (``reduce`` or ``tp``) the score is `index_score_fused` and
    the selection `select_blocks_decode`'s torch glue, in score order: the
    route TP was measured on; the two prompt kernels have not run under it.
    Elsewhere `select_blocks_decode`'s torch glue, in score order."""
    B, H = q.shape[0], q.shape[2]
    Kc = keys.shape[0]
    on_kernel = q.is_cuda and B > 0 and Kc > 0 and _index_kernel_on()
    # One kernel per chunk of rows: no [n, H, Kc] temporaries
    # (plan-2026-10-11 Phase E). Scores land in fp32 [n, Kc].
    rows = prompt_tile_rows(B, Kc)
    out = []
    if on_kernel and reduce is None and not tp:
        from tnd.kernels.v4_index_score import index_score_prompt, topk_entries
        from tnd.kernels import v4_index_dg_prompt as _dgp
        # DeepGEMM's MXFP4 MQA logits (bf16 scores) where the load-time table chose
        # it for this context (`prompt_dg_wanted`), or under the A/B override
        dg = _dgp.Prepared(q, keys, head_weights) if prompt_dg_wanted(q, keys) else None
        if dg is not None:
            rows = score_tile_rows(B, Kc, 2)                     # bf16: twice the rows
            if n_vis is not None:                                # int32 once, not per tile
                n_vis = n_vis.reshape(-1).to(torch.int32).contiguous()
        for i in range(0, B, rows):
            sl = slice(i, i + rows)
            nv = None if n_vis is None else n_vis[sl]
            if dg is not None:
                if _dgp.agree_on():
                    _dgp.record_agreement(q[sl], keys, head_weights[sl], nv, index_topk)
                score = _dgp.score(dg, sl, nv)
                out.append(topk_entries(score, index_topk, valid=valid[sl] if nv is None else None,
                                        flat=flat, n_vis=nv))
                continue
            score = index_score_prompt(q[sl], keys, head_weights[sl], n_vis=nv)
            # n_vis again: the score is -inf past it, and the top-k then never reads those columns
            out.append(topk_entries(score, index_topk, valid=valid[sl] if nv is None else None,
                                    flat=flat, n_vis=nv))
        if len(out) == 1:
            return out[0]
        return (torch.cat([o[0] for o in out], dim=0),
                None if flat is None else torch.cat([o[1] for o in out], dim=0))
    if on_kernel:
        from tnd.kernels.v4_index_score import index_score_fused
        for i in range(0, B, rows):
            sl = slice(i, i + rows)
            score = index_score_fused(q[sl].reshape(-1, H, q.shape[-1]).to(torch.bfloat16),
                                      keys.to(torch.bfloat16),
                                      head_weights[sl].reshape(-1, H))
            out.append(select_blocks_decode(_reduced(reduce, score),
                                            tile_valid(valid, n_vis, sl, Kc, q.device), index_topk))
    else:
        k_t = keys.float().t()                                   # [d, Kc], once
        per_row = max(H * Kc, 1)
        rows = B if B * per_row <= max_score_elems else max(1, max_score_elems // per_row)
        for i in range(0, B, rows):
            sl = slice(i, i + rows)
            score = _reduced(reduce, _shared_scores(q[sl], k_t, head_weights[sl]))
            out.append(select_blocks_decode(score, tile_valid(valid, n_vis, sl, Kc, q.device),
                                            index_topk))
    sel = out[0] if len(out) == 1 else torch.cat(out, dim=0)
    return sel, (None if flat is None else entry_rows(sel, flat))


def _shared_scores(q: torch.Tensor, k_t: torch.Tensor, head_weights: torch.Tensor) -> torch.Tensor:
    """The torch score of `select_blocks_shared_keys`: fp32 ``q . k`` per head,
    ReLU, times the head weight, summed over heads. q ``[n, 1, H, d]``, k_t
    ``[d, Kc]`` fp32, head_weights ``[n, 1, H]``; returns fp32 ``[n, Kc]``."""
    qs = q.float()
    n, H = qs.shape[0], qs.shape[2]
    per_head = torch.matmul(qs.reshape(n * H, -1), k_t).view(n, H, k_t.shape[1])
    return (per_head.relu() * head_weights.float().view(n, H, 1)).sum(dim=1)


def entry_rows(sel: torch.Tensor, flat: torch.Tensor) -> torch.Tensor:
    """``flat[sel]``, ``-1`` where ``sel`` is ``-1``: entry numbers -> arena rows.
    The torch form of `select_finish`'s lookup (census §0 row 5)."""
    return torch.where(sel >= 0, flat[sel.clamp(min=0)], torch.full_like(sel, -1))


def select_key_ref(score: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Torch twin of `_index_score_kernel`'s ``KEY`` epilogue: the int64 key of
    `topk_low_index` for ``score.masked_fill(~valid, -inf)``, from integer ops
    on the score's fp32 bits.

    Old chain (`select_blocks_decode`): ``masked_fill``, ``+ 0.0`` (folds
    ``-0.0`` onto ``+0.0``), ``view(int32).to(int64)``, flip the low 31 bits of
    a negative, ``* 2^32 + (2^32 - 1 - entry)``. Here the fold compares bits
    (``0x80000000``) instead of adding: the same result for every value but a
    NaN, whose bits ``+ 0.0`` may quieten. The score kernel's NaN is the GPU's
    canonical ``0x7FFFFFFF``, which ``+ 0.0`` leaves alone.
    """
    bits = score.float().view(torch.int32).to(torch.int64)          # sign-extended
    bits = torch.where(bits == -(1 << 31), torch.zeros_like(bits), bits)
    bits = torch.where(valid, bits, torch.full_like(bits, -0x800000))   # 0xFF800000 = -inf
    bits = torch.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
    idx = torch.arange(score.shape[-1], device=score.device, dtype=torch.int64)
    return bits * (1 << 32) + ((1 << 32) - 1 - idx)


def select_finish_ref(top_keys: torch.Tensor, top_idx: torch.Tensor,
                      flat: torch.Tensor | None = None):
    """Torch twin of `select_finish`: ``topk``'s winning keys and indices ->
    ``(sel, ent)``. ``sel`` is ``-1`` where the key's score is infinite (the
    ``isinf(vals)`` of `select_blocks_decode`), else the index; ``ent`` is
    `entry_rows` of ``sel``, None without ``flat``."""
    hi = top_keys >> 32                                             # the mapped bits
    bits = torch.where(hi < 0, hi ^ 0x7FFFFFFF, hi)                 # the fp32 bits
    inf = (bits & 0x7FFFFFFF) == 0x7F800000
    sel = torch.where(inf, torch.full_like(top_idx, -1), top_idx)
    return sel, (None if flat is None else entry_rows(sel, flat))


def _select_shared_keys_fused(q: torch.Tensor, keys: torch.Tensor, head_weights: torch.Tensor,
                              valid: torch.Tensor, index_topk: int,
                              flat: torch.Tensor | None = None,
                              max_score_elems: int = 1 << 28):
    """`select_blocks_shared_keys` with the glue after the score in kernels.
    Returns ``(sel, ent)``: ``[B, k]`` entry numbers and, given ``flat``, their
    arena rows (else None); ``-1`` in both where nothing is selected.

    The torch glue it replaces, per CSA layer: ``~valid`` + ``masked_fill``,
    ``+ 0.0``, the int64 key's int32 -> int64 cast and five int64 ops,
    ``gather``, ``isinf`` + ``where``, then the arena-row lookup -- 21 launches
    and ~4.6 GB (estimated) on an 8,192-row chunk at position 8,192, growing
    with the visible entries (the
    2026-10-14 V4 chunk copy census, rows 2 and 5, and rows B3-B6).
    On CUDA with the fused score (``TND_V4_INDEX_KERNEL=1``) the score kernel
    stores the key itself (`index_key_fused`), ``topk`` runs on it unchanged,
    and `select_finish` writes ``sel`` and the arena rows in one pass.
    Elsewhere the same steps run as torch twins (`select_key_ref`,
    `select_finish_ref`) on the torch score. Row chunks match the unfused
    path's. Static shapes, no host read: a captured chunk replays it.
    """
    B, H, d = q.shape[0], q.shape[2], q.shape[-1]
    Kc = keys.shape[0]
    k = max(min(index_topk, Kc), 0)
    if flat is not None and (flat.dim() != 1 or flat.shape[0] < Kc):
        raise ValueError(f"flat must be [>= {Kc}] arena rows, got {tuple(flat.shape)}")
    sel = torch.empty((B, k), dtype=torch.long, device=q.device)
    ent = None if flat is None else torch.empty_like(sel)
    if B == 0 or k == 0:
        return sel, ent
    kernel = q.is_cuda and _index_kernel_on()
    if kernel:
        from tnd.kernels.v4_index_score import index_key_fused, select_finish
        q3 = q.reshape(B, H, d).to(torch.bfloat16)
        k16 = keys.to(torch.bfloat16)
        hw = head_weights.reshape(B, H)
        rows = max(1, min(B, (1 << 26) // Kc))
    else:
        k_t = keys.float().t()
        per_row = max(H * Kc, 1)
        rows = B if B * per_row <= max_score_elems else max(1, max_score_elems // per_row)
    for i in range(0, B, rows):
        sl = slice(i, i + rows)
        if kernel:
            key = index_key_fused(q3[sl], k16, hw[sl], valid[sl])
        else:
            key = select_key_ref(_shared_scores(q[sl], k_t, head_weights[sl]), valid[sl])
        top_keys, top_idx = key.topk(k, dim=-1)
        if kernel:
            select_finish(top_keys, top_idx, flat, sel[sl], None if ent is None else ent[sl])
        else:
            s_sel, s_ent = select_finish_ref(top_keys, top_idx, flat)
            sel[sl] = s_sel
            if ent is not None:
                ent[sl] = s_ent
    return sel, ent


def index_score_gathered_ref(q: torch.Tensor, entries_flat: torch.Tensor,
                             ids: torch.Tensor, head_weights: torch.Tensor) -> torch.Tensor:
    """Torch twin of `tnd.kernels.v4_index_score.index_score_gathered`.

    Same arithmetic as `index_scores` on `read_planned`'s gather: fp32
    ``q . e`` per head, ReLU, times the head weight, summed over heads.
    ``ids`` ``[B, Kc]`` are flat entry ids (``-1`` = padding) into
    ``entries_flat`` ``[N, d]``; padding scores are ``-inf``. Runs anywhere
    (the CPU tests, and the reference the kernel is checked against); it does
    materialise the ``[B, Kc, d]`` gather the kernel avoids.
    """
    B, H = q.shape[0], q.shape[1]
    valid = ids >= 0
    ent = entries_flat[ids.clamp(min=0)].float()                       # [B, Kc, d]
    per_head = torch.einsum("bhd,bkd->bhk", q.float(), ent)            # [B, H, Kc]
    score = (per_head.relu() * head_weights.float().view(B, H, 1)).sum(dim=1)
    return score.masked_fill(~valid, float("-inf"))


def select_blocks_decode_gathered(q: torch.Tensor, entries_flat: torch.Tensor,
                                  ids: torch.Tensor, valid: torch.Tensor,
                                  head_weights: torch.Tensor, index_topk: int,
                                  max_score_elems: int = 1 << 28,
                                  flat_of: tuple | None = None,
                                  reduce=None, n_vis: torch.Tensor | None = None) -> torch.Tensor:
    """`select_blocks_decode_chunked` without the ``[B, Kc, d]`` gather.

    WHY. The selecting decode step read every planned entry into a ``[B, Kc,
    d]`` tensor (`V4PagedCompressor.read_planned`) and then scored it with a
    ``[B, 1, H, Kc]`` fp32 temporary. At 64 live sequences of 10k+ tokens
    that chain is where a 6.9 s decode step goes (two V4
    benchmark runs). Here the entries are gathered by flat id
    inside one kernel per row-tile (`index_score_gathered`,
    ``TND_V4_INDEX_KERNEL=1`` on CUDA) and only the ``[B, Kc]`` scores exist;
    the torch twin `index_score_gathered_ref` serves the CPU and is the
    reference the kernel is checked against.

    Static shapes and no host read, so a captured selecting step can replay
    it. ``valid`` is the plan's mask (``ent_valid``); the ids of invalid
    entries are forced to ``-1`` here so both routes mask identically.
    Returns ``[B, k]`` entry numbers.

    ``flat_of`` = ``(block_table, ratio, block_size, entries_per_block)`` of the
    ATTENTION arena (DEC-1 R2) returns instead the int32 flat ids the split
    attention kernel reads (``-1`` = none): the score kernel writes the
    top-k key and `topk_flat_from_keys` selects and maps in one launch with
    the same tie rule, where ``topk``, the masks, the key build, the sentinel,
    `selected_flat_ids`, the ``where`` and the cast took ~30. The same ids as
    `select_flat_ref` per row, in entry order rather than score order. Opt-in,
    so every other caller still gets entry numbers.

    ``n_vis`` ``[B]``: ``valid`` is ``arange(Kc) < n_vis`` (the plan's ``n_comp``).
    With it, on sm_100+, the key route scores on tcgen05
    (`tnd.kernels.v4_index_score_tc.index_score_decode_tc`): the same keys up to the
    fp32 summation order.
    """
    B, H = q.shape[0], q.shape[2]
    Kc = ids.shape[1]
    q3 = q.reshape(B, H, q.shape[-1])
    hw = head_weights.reshape(B, H)
    if q.is_cuda and B > 0 and Kc > 0 and _index_kernel_on():
        from tnd.kernels.v4_index_score import index_score_gathered, topk_flat_from_keys
        if flat_of is not None and reduce is None:
            from tnd.kernels.v4_index_score import (TOPK_FLAT_MAX_KC, topk_flat_wide,
                                                    wide_topk_available)
            from tnd.kernels.v4_index_score_tc import decode_tc_ok, index_score_decode_tc
            score_k, topk_k = decode_score_route(
                Kc, wide_ok=Kc > TOPK_FLAT_MAX_KC and wide_topk_on() and wide_topk_available(),
                has_n_vis=n_vis is not None, tc_ok=decode_tc_ok(q3, entries_flat))
            if topk_k == "wide":
                # Opt-in (`wide_topk_on`). Past 64k tokens of context (ratio 4) the key
                # route's top-k fell back to torch topk + sort: radix-sort kernels of 2.35 ms
                # per decode step at 190k context on one B300 (4 rows), against 0.24 ms for
                # vLLM / SGLang. FlashInfer's multi-CTA radix top_k over the masked fp32 score
                # picks the same entries (ties to the lower entry), in entry order (2026-11-05).
                # `TND_V4_WIDE_SCORE_TC=1`: the tcgen05 score with the masked fp32 epilogue
                # (V4 decode-step gap row G1). On sm_90+ the top-k is one
                # cluster launch (`topk_flat_cluster`, V4 decode-step gap row G3)
                score = (index_score_decode_tc(q3.to(torch.bfloat16), entries_flat, ids, n_vis, hw,
                                               as_key=False) if score_k == "tc" else
                         index_score_gathered(q3.to(torch.bfloat16), entries_flat, ids, hw,
                                              valid=valid, as_key=False))
                # the cluster op (`topk_flat_cluster`) reads only the first n_vis columns
                return topk_flat_wide(score, index_topk, *flat_of, n_vis=n_vis)
            if score_k == "tc":
                key = index_score_decode_tc(q3.to(torch.bfloat16), entries_flat, ids, n_vis, hw)
            else:
                key = index_score_gathered(q3.to(torch.bfloat16), entries_flat, ids, hw, valid=valid)
            return topk_flat_from_keys(key, index_topk, *flat_of)
        ids = torch.where(valid, ids, torch.full_like(ids, -1))
        score = _reduced(reduce, index_score_gathered(q3.to(torch.bfloat16), entries_flat, ids, hw))
        if flat_of is not None:
            # Tensor parallelism: the score exists on its own for the
            # all-reduce, so the torch twin of the key route selects from it.
            return select_flat_ref(score, valid, index_topk, flat_of[0], *flat_of[1:])
        return select_blocks_decode(score, valid, index_topk)
    ids = torch.where(valid, ids, torch.full_like(ids, -1))
    per_row = max(H * Kc, 1)
    rows = B if B * per_row <= max_score_elems else max(1, max_score_elems // per_row)
    out = []
    for i in range(0, B, rows):
        sl = slice(i, i + rows)
        score = _reduced(reduce, index_score_gathered_ref(q3[sl], entries_flat, ids[sl], hw[sl]))
        out.append(select_blocks_decode(score, valid[sl], index_topk) if flat_of is None
                   else select_flat_ref(score, valid[sl], index_topk, flat_of[0][sl], *flat_of[1:]))
    return out[0] if len(out) == 1 else torch.cat(out, dim=0)


def select_blocks_decode(score: torch.Tensor, valid: torch.Tensor,
                         index_topk: int) -> torch.Tensor:
    """Top-k over a PADDED batch of compressed entries, one query per sequence.

    ``score`` is ``[B, Kc]`` (heads already collapsed), ``valid`` ``[B, Kc]``
    says which of the padded entries exist for each sequence. Returns
    ``[B, k]`` entry indices into the Kc axis, ``-1`` where a sequence has fewer
    than k entries. ``k = min(index_topk, Kc)``: while a sequence's entries fit
    under ``index_topk`` every one of them is returned, which is exactly the
    attend-everything answer the decode path gave before the indexer ran here.
    Equal scores go to the lower entry index (`topk_low_index`), so the answer
    does not depend on how far ``Kc`` is padded.
    """
    B, Kc = score.shape
    k = min(index_topk, Kc)
    if k <= 0:
        return score.new_full((B, 0), -1, dtype=torch.long)
    masked = score.masked_fill(~valid, float("-inf"))
    vals, idxs = topk_low_index(masked, k)
    return torch.where(torch.isinf(vals), torch.full_like(idxs, -1), idxs)


def build_dsa_index(q: torch.Tensor, indexer_kv: torch.Tensor,
                    head_weights: torch.Tensor, index_topk: int, ratio: int,
                    offset: int = 0, prefill: bool = True,
                    max_score_elems: int = 1 << 28,
                    lengths: torch.Tensor | None = None,
                    reduce=None) -> torch.Tensor:
    """Score, mask, and select in one call. See the module docstring.

    Returns ``[b, s, k]`` block ids with ``-1`` for "nothing visible".

    CHUNKED OVER QUERIES, and exactly. `index_scores` builds
    ``[b, s, n_heads, num_blocks]`` before collapsing the heads, and both ``s``
    and ``num_blocks`` grow with the prompt. Prefilling 50k tokens of V4-Flash
    asks for

        [1, 50000, 64, 12500] fp32 = 149 GiB

    in one allocation -- measured on a B300 (2026-09-08), and it is the FIRST
    thing that OOMs at 50k, before the attention logits that look like the
    obvious culprit.

    The top-k is per query, so queries are independent and slicing ``s``
    changes nothing about which blocks get selected. What it does change is
    that visibility is computed from a query's ABSOLUTE position, hence
    `q_offset` -- without it every chunk after the first would let its early
    queries see blocks from the future.

    ``lengths``: ``[b]`` per-sequence actual lengths for a batched prefill.
    Padding queries get all-``-1`` indices; blocks past ``lengths[b]//ratio``
    are masked for sequence ``b``. Top-k stays PER QUERY.
    """
    s = q.shape[1]
    per_query = max(q.shape[2] * indexer_kv.shape[1], 1)
    if s > 1 and s * per_query > max_score_elems:
        chunk = max(1, max_score_elems // per_query)
        return torch.cat(
            [select_blocks(
                _reduced(reduce, index_scores(q[:, i:i + chunk], indexer_kv,
                                              head_weights[:, i:i + chunk])),
                index_topk, ratio, offset=offset, prefill=prefill, q_offset=i,
                lengths=lengths)
             for i in range(0, s, chunk)], dim=1)
    return select_blocks(
        _reduced(reduce, index_scores(q, indexer_kv, head_weights)),
        index_topk, ratio, offset=offset, prefill=prefill, lengths=lengths)


def window_slot_idxs(window_size: int, seqlen: int, start_pos: int,
                     device=None) -> torch.Tensor:
    """Ring-buffer slots of the uncompressed sliding-window pool.

    The window pool (2c) is a ring of ``window_size`` slots per sequence, and the
    recent-token attention branch reads it. Which slot holds which token depends
    on where the ring has wrapped, so the mapping is position-dependent and has
    three distinct regimes -- collapsing them is how a window branch ends up
    attending its own future or a stale slot:

      * ``start_pos == 0`` (prefill): every query gets its own row of up to
        ``window_size`` token positions, clamped at 0 and with anything past the
        query masked to ``-1``.
      * ``0 < start_pos < window_size - 1`` (decode, ring not yet full): slots
        ``0..start_pos`` are live, the rest are ``-1``.
      * ``start_pos >= window_size - 1`` (decode, wrapped): all slots are live,
        rotated so the oldest comes first.

    Returns ``[seqlen_or_1, window_size]`` for prefill / ``[window_size]`` for
    decode, with ``-1`` meaning "no token in this slot". Ported from the
    reference's ``get_window_topk_idxs``.
    """
    if window_size <= 0:
        raise ValueError(f"window_size must be positive, got {window_size}")
    if start_pos >= window_size - 1:
        sp = start_pos % window_size
        return torch.cat([torch.arange(sp + 1, window_size, device=device),
                          torch.arange(0, sp + 1, device=device)], dim=0)
    if start_pos > 0:
        idx = torch.arange(start_pos + 1, device=device)
        pad = torch.full((window_size - start_pos - 1,), -1,
                         dtype=idx.dtype, device=device)
        return torch.cat([idx, pad], dim=0)
    base = torch.arange(seqlen, device=device).unsqueeze(1)
    m = ((base - window_size + 1).clamp(min=0)
         + torch.arange(min(seqlen, window_size), device=device))
    return torch.where(m > base, -1, m)

def window_slot_idxs_batched(window_size: int, seqlen: int,
                             lengths: torch.Tensor,
                             device=None) -> torch.Tensor:
    """Sliding-window KV indices for every (batch, seq) position.

    Batched prefill version of :func:`window_slot_idxs`. ``lengths`` is ``[b]``;
    returns ``[b, seqlen, window_size]``. For sequence ``b``, queries past
    ``lengths[b]`` are padding and get all-``-1``; queries within the prompt see
    the same causal window as the single-sequence version.
    """
    base_single = window_slot_idxs(window_size, seqlen, 0, device=device)
    # base_single: [seqlen, window_size]
    b = lengths.shape[0]
    out = base_single.unsqueeze(0).expand(b, -1, -1).clone()
    q_pos = torch.arange(seqlen, device=device)                       # [s]
    q_valid = q_pos.unsqueeze(0) < lengths.to(device).unsqueeze(1)    # [b, s]
    out = torch.where(~q_valid.unsqueeze(2), torch.full_like(out, -1), out)
    return out


def compress_slot_idxs(ratio: int, seqlen: int, start_pos: int, offset: int,
                       device=None,
                       lengths: torch.Tensor | None = None) -> torch.Tensor:
    """Every compressed block, unselected -- the HCA (ratio-128) path.

    HCA does NOT use the lightning indexer. The reference builds an ``Indexer``
    only under ``compress_ratio == 4``; a ratio-128 layer attends *all* of its
    compressed blocks, so its index list is simply "every block that exists yet",
    shifted by ``offset`` into the unified cache index space.

    That asymmetry is easy to miss and expensive to get wrong in either
    direction: running the indexer on an HCA layer selects a subset of an already
    128x-compressed history, and skipping it on a CSA layer attends 21 layers'
    worth of blocks it was supposed to filter.

    Returns ``[seqlen, n_blocks]`` for prefill (with ``-1`` where the block is not
    yet complete) or ``[n_blocks]`` for decode. With ``lengths`` ``[b]`` returns
    ``[b, seqlen, n_blocks]`` for a batched prefill, masking blocks past
    ``lengths[b]//ratio`` and padding queries with ``-1``.
    """
    if ratio <= 0:
        raise ValueError(f"compress_slot_idxs needs ratio>0, got {ratio}")
    if start_pos > 0:
        return torch.arange(0, (start_pos + 1) // ratio, device=device) + offset
    nb = seqlen // ratio
    m = torch.arange(nb, device=device).repeat(seqlen, 1)
    visible = (torch.arange(1, seqlen + 1, device=device) // ratio).unsqueeze(1)
    base = torch.where(m >= visible, -1, m + offset)
    if lengths is None:
        return base
    b = lengths.shape[0]
    q_pos = torch.arange(seqlen, device=device)                       # [s]
    q_valid = q_pos.unsqueeze(0) < lengths.to(device).unsqueeze(1)    # [b, s]
    max_blocks = (lengths.to(device) // ratio).clamp(min=0)           # [b]
    blk_valid = m[0].unsqueeze(0) < max_blocks.unsqueeze(1)           # [b, nb]
    # base is [s, nb]; expand to [b, s, nb] and mask padding rows/blocks.
    out = base.unsqueeze(0).expand(b, -1, -1).clone()                 # [b, s, nb]
    out = torch.where(~q_valid.unsqueeze(2), torch.full_like(out, -1), out)
    out = torch.where(~blk_valid.unsqueeze(1), torch.full_like(out, -1), out)
    return out
