"""DeepSeek-V4 sparse attention — torch fast path (reference mirror).

Transcribed from the checkpoint's ``inference/`` directory, byte-for-byte:
  - ``get_window_topk_idxs``  — model.py:254-265
  - ``get_compress_topk_idxs`` — model.py:268-276
  - ``sparse_attn``           — kernel.py:276-368 (the math, in torch)

The slow per-(b,s,h) reference used by the tests lives in the test file, not
here. This module is the *fast path*: vectorised torch that performs the same
online-softmax-with-attn-sink math the Triton kernel does, so the test can
compare both against one ground truth without a GPU.

Shapes (caller view, matching the reference):

    q           [b, s, h, d]   bf16 — query heads
    kv          [b, n, d]      bf16 — shared KV latent (window + compressed)
    attn_sink   [h]            fp32 — per-head learnable sink bias
    topk_idxs   [b, s, topk]   int32 — KV indices, ``-1`` = padding/skip
    softmax_scale  float        = head_dim ** -0.5

Output:        [b, s, h, d]   bf16

The three regimes of ``window_topk_idxs`` (model.py:256-264):

  1. ``start_pos >= window_size - 1``: ring buffer full → wrap around
     (model.py:256-258).
  2. ``0 < start_pos < window_size - 1``: partial fill → pad tail with ``-1``
     (model.py:259-260).
  3. ``start_pos == 0``: prefill → causal lower-triangular window matrix
     (model.py:261-264).

``compress_topk_idxs`` (model.py:268-276):
  - decode (``start_pos > 0``): ``arange(0, (start_pos+1)//ratio) + offset``
  - prefill (``start_pos == 0``): full HCA selection with causal mask, ``-1``
    for positions not yet valid.

``sparse_attn_ref``: online (FlashAttention-style) softmax with the
``attn_sink`` term added once after the reduction loop
(``sum_exp += exp(attn_sink - scores_max)``, kernel.py:346). ``-1`` sentinel
indices are skipped (kernel.py:323-327). Heads are padded to a multiple of 16
for kernel efficiency (kernel.py:360-362); the torch path replicates the pad
so the test compares like-for-like, then strips it.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


__all__ = [
    "window_topk_idxs",
    "compress_topk_idxs",
    "sparse_attn_ref",
    "gather_kv",
    "sparse_attn",
]


# ---------------------------------------------------------------------------
# Index construction — model.py:254-265 / 268-276
# ---------------------------------------------------------------------------
# The reference caches with @lru_cache keyed on (window_size, bsz, seqlen,
# start_pos). The index tensors are small and purely positional, so caching is
# correct; we mirror it but key on a hashable tuple of the int args.


def window_topk_idxs(
    window_size: int, bsz: int, seqlen: int, start_pos: int,
    lengths: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sliding-window KV indices for every (batch, seq) position.

    Returns ``IntTensor[bsz, seqlen, window_size]``. Three regimes
    (model.py:256-264); ``-1`` marks a slot with no valid KV yet.

    ``lengths``: ``[b]`` per-sequence actual lengths for a batched prefill.
    Padding queries (past ``lengths[b]``) get all-``-1`` rows.
    """
    if start_pos >= window_size - 1:
        # Ring buffer is full: the window wraps around the buffer.
        # model.py:256-258
        sp = start_pos % window_size
        matrix = torch.cat(
            [
                torch.arange(sp + 1, window_size, dtype=torch.int32),
                torch.arange(0, sp + 1, dtype=torch.int32),
            ],
            dim=0,
        )
        # matrix is [window_size]; broadcast to [seqlen, window_size].
        matrix = matrix.unsqueeze(0).expand(seqlen, -1)
    elif start_pos > 0:
        # Partial fill: only start_pos+1 valid slots, rest padded with -1.
        # model.py:259-260
        matrix = F.pad(
            torch.arange(start_pos + 1, dtype=torch.int32),
            (0, window_size - start_pos - 1),
            value=-1,
        )
        matrix = matrix.unsqueeze(0).expand(seqlen, -1)
    else:
        # Prefill: build a per-token causal window matrix.
        # model.py:261-264
        base = torch.arange(seqlen, dtype=torch.int32).unsqueeze(1)  # [S,1]
        w = min(seqlen, window_size)
        matrix = (base - window_size + 1).clamp(0) + torch.arange(
            w, dtype=torch.int32
        )  # [S, w]
        matrix = torch.where(matrix > base, -1, matrix)
        if w < window_size:
            # The reference uses min(seqlen, window_size) columns; when
            # seqlen < window_size the matrix has fewer columns. Expand to
            # window_size by padding with -1 so downstream cat is consistent.
            pad = torch.full(
                (seqlen, window_size - w), -1, dtype=torch.int32
            )
            matrix = torch.cat([matrix, pad], dim=1)
    out = matrix.unsqueeze(0).expand(bsz, -1, -1).contiguous()
    if lengths is not None and start_pos == 0:
        q_pos = torch.arange(seqlen, device=out.device)               # [s]
        q_valid = q_pos.unsqueeze(0) < lengths.to(out.device).unsqueeze(1)
        out = torch.where(~q_valid.unsqueeze(2), torch.full_like(out, -1), out)
    return out


def compress_topk_idxs(
    ratio: int, bsz: int, seqlen: int, start_pos: int, offset: int,
    lengths: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compressed-KV (HCA) indices for every (batch, seq) position.

    Returns ``IntTensor[bsz, seqlen, n_compress]`` where ``n_compress`` is
    ``(start_pos+1)//ratio`` in decode (model.py:270-271) or
    ``seqlen//ratio`` in prefill (model.py:273-275). ``-1`` marks invalid
    (not-yet-compressed) positions in the prefill causal mask.

    ``lengths``: ``[b]`` per-sequence actual lengths for a batched prefill.
    Blocks past ``lengths[b]//ratio`` and padding queries are masked ``-1``.
    """
    if start_pos > 0:
        # Decode: all compressed positions up to now are valid.
        # model.py:270-271
        n = (start_pos + 1) // ratio
        matrix = torch.arange(0, n, dtype=torch.int32) + offset
        matrix = matrix.unsqueeze(0).expand(seqlen, -1)
        base = matrix
    else:
        # Prefill: full HCA selection with a causal mask.
        # model.py:273-275
        n = seqlen // ratio
        matrix = torch.arange(n, dtype=torch.int32).repeat(seqlen, 1)  # [S, n]
        mask = matrix >= torch.arange(1, seqlen + 1, dtype=torch.int32).unsqueeze(
            1
        ) // ratio
        base = torch.where(mask, -1, matrix + offset)
    if lengths is not None and start_pos == 0:
        out = base.unsqueeze(0).expand(bsz, -1, -1).contiguous()
        q_pos = torch.arange(seqlen, device=out.device)               # [s]
        q_valid = q_pos.unsqueeze(0) < lengths.to(out.device).unsqueeze(1)
        max_blocks = (lengths.to(out.device) // ratio).clamp(min=0)   # [b]
        blk_valid = torch.arange(n, device=out.device).unsqueeze(0) < max_blocks.unsqueeze(1)
        out = torch.where(~q_valid.unsqueeze(2), torch.full_like(out, -1), out)
        out = torch.where(~blk_valid.unsqueeze(1), torch.full_like(out, -1), out)
        return out
    return base.unsqueeze(0).expand(bsz, -1, -1).contiguous()


# ---------------------------------------------------------------------------
# Sparse attention — kernel.py:276-368 (the math, in torch)
# ---------------------------------------------------------------------------


def sparse_attn_ref(
    q: torch.Tensor,
    kv: torch.Tensor,
    attn_sink: torch.Tensor,
    topk_idxs: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    """Online-softmax sparse attention with an ``attn_sink`` bias.

    Mirrors ``kernel.py`` ``sparse_attn`` (the tilelang kernel's math) in
    vectorised torch:

      * For each (b, s, h): gather ``kv[topk_idxs]`` (skip ``-1``), score
        ``q · kv^T * scale``, online running max / sum, accumulate output.
      * After the loop, add the sink term:
        ``sum_exp += exp(attn_sink[h] - scores_max[h])`` (kernel.py:346).
      * Divide ``acc_o`` by ``sum_exp``.
      * Pad heads to a multiple of 16 (kernel.py:360-362), run, strip.

    ``q``: [b, s, h, d] bf16, ``kv``: [b, n, d] bf16, ``attn_sink``: [h] fp32,
    ``topk_idxs``: [b, s, topk] int32, returns [b, s, h, d] bf16.
    """
    b, s, h, d = q.size()
    orig_h = h

    # Pad heads to a multiple of 16 (kernel.py:360-362).
    pad_h = (16 - (h % 16)) % 16
    if pad_h:
        q = torch.cat([q, q.new_zeros(b, s, pad_h, d)], dim=2)
        attn_sink = torch.cat(
            [attn_sink, attn_sink.new_zeros(pad_h)], dim=0
        )
    h_p = h + pad_h

    topk = topk_idxs.size(-1)
    o = torch.empty(b, s, h_p, d, dtype=q.dtype, device=q.device)

    # Work in float32 for the accumulation (kernel accumulates in FP32).
    for bi in range(b):
        for si in range(s):
            idxs = topk_idxs[bi, si]  # [topk] int32
            valid = idxs >= 0
            n_valid = int(valid.sum().item())
            qh = q[bi, si].to(torch.float32)  # [h_p, d]
            scores_max = torch.full(
                (h_p,), float("-inf"), dtype=torch.float32, device=q.device
            )
            sum_exp = torch.zeros(h_p, dtype=torch.float32, device=q.device)
            acc_o = torch.zeros(
                h_p, d, dtype=torch.float32, device=q.device
            )

            if n_valid > 0:
                vi = idxs[valid]  # [n_valid]
                kv_sel = kv[bi, vi].to(torch.float32)  # [n_valid, d]
                # scores: [h_p, n_valid]
                scores = (qh @ kv_sel.t()) * softmax_scale
                block_max = scores.amax(dim=1)  # [h_p]
                # Online update of running max.
                new_max = torch.maximum(scores_max, block_max)
                scores_scale = torch.exp(scores_max - new_max)  # [h_p]
                exp_scores = torch.exp(scores - new_max.unsqueeze(1))  # [h_p, n_valid]
                block_sum = exp_scores.sum(dim=1)  # [h_p]
                sum_exp = sum_exp * scores_scale + block_sum
                acc_o = acc_o * scores_scale.unsqueeze(1)
                acc_o = acc_o + exp_scores @ kv_sel  # [h_p, d]
                scores_max = new_max
            else:
                # No valid KV: scores_max stays -inf; the sink term below
                # sets sum_exp = exp(attn_sink - (-inf)) = exp(inf) = inf,
                # which would NaN. The kernel handles this because the
                # reduce_max over an all-(-inf) block leaves scores_max at
                # its init (-inf); exp(sink - (-inf)) = exp(inf) = inf.
                # In practice attn_sink is finite and the output is
                # acc_o/sum_exp = 0/inf = 0. Replicate: leave scores_max=-inf.
                pass

            # Sink term (kernel.py:346):
            #   sum_exp += exp(attn_sink[h] - scores_max[h])
            # When scores_max is -inf (no valid keys), exp(sink - (-inf)) = inf.
            sink = attn_sink.to(torch.float32)  # [h_p]
            # Guard the -inf case: exp(x - (-inf)) = exp(inf) = inf.
            safe_max = torch.where(
                torch.isinf(scores_max),
                torch.zeros_like(scores_max),
                scores_max,
            )
            sum_exp = sum_exp + torch.exp(sink - safe_max)
            # Where scores_max was -inf, sum_exp becomes inf → 0/inf = 0.
            # Also handle sum_exp == 0 (no valid keys, sink <= 0 edge): output 0.
            denom = torch.where(
                sum_exp == 0,
                torch.ones_like(sum_exp),
                sum_exp,
            )
            o[bi, si] = (acc_o / denom.unsqueeze(1)).to(q.dtype)

    if pad_h:
        o = o.narrow(2, 0, orig_h).contiguous()
    return o


# -------------------------------------------------------------------------
# `sparse_attn_ref` above is the whole-sequence reference; `sparse_attn` is
# the gathered-MQA form the decode path calls, and `gather_kv` is its index
# gather. Disjoint names, one module.
# -------------------------------------------------------------------------

def gather_kv(kv: torch.Tensor, topk_idxs: torch.Tensor, check: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather ``[b, n, d]`` by ``[b, m, k]`` indices -> ``[b, m, k, d]``.

    Returns ``(gathered, valid)``. Invalid (``-1``) slots are zeroed in
    ``gathered`` and False in ``valid``; the caller must also mask their logits,
    since a zero KV vector still yields a logit of 0, which after softmax is a
    perfectly ordinary weight.
    """
    b, n, d = kv.shape
    bm, m, k = topk_idxs.shape
    if bm != b:
        raise ValueError(f"batch mismatch: kv has {b}, topk_idxs has {bm}")
    valid = topk_idxs >= 0
    # A clear refusal beats torch's "index 16 is out of bounds for dimension 1".
    # An id past the end of the cache means the index space and the cache
    # disagree -- typically a compressed region indexed while absent, or the
    # decode offset (window_size) used during prefill (where it is seqlen).
    #
    # `check=False` SKIPS IT, and only one caller may pass that: the batched
    # decode path, where `topk_idxs` is `arange(kv.shape[1])` masked to -1, so
    # every index is in range by construction. Asking costs two device->host
    # reads per call -- `valid.any()` and `.max()` -- which is ~86 pipeline
    # drains per decode step across 43 layers, to re-derive a fact the caller
    # just built. Without the check an out-of-range id still raises, just with
    # torch's message instead of this one.
    if check and valid.any():
        hi = int(topk_idxs[valid].max())
        if hi >= n:
            raise IndexError(
                f"topk_idxs names cache slot {hi} but the cache has {n} entries. "
                f"The index space and the cache disagree: either the compressed "
                f"region was indexed without being concatenated, or a prefill "
                f"call used the decode offset (window_size) where it should use "
                f"seqlen.")
    safe = topk_idxs.clamp(min=0).to(torch.long)
    flat = safe.reshape(b, m * k, 1).expand(b, m * k, d)
    gathered = kv.gather(1, flat).reshape(b, m, k, d)
    return gathered * valid.unsqueeze(-1).to(gathered.dtype), valid

def sparse_attn(q: torch.Tensor, kv: torch.Tensor, attn_sink: torch.Tensor,
                topk_idxs: torch.Tensor, softmax_scale: float | None = None,
                check: bool = True,
                max_logit_elems: int = 1 << 28) -> torch.Tensor:
    """Gathered MQA with an attention sink, chunked over queries.

    Args:
        q: ``[b, m, h, d]``
        kv: ``[b, n, d]`` -- no head dim; shared across heads.
        attn_sink: ``[h]`` learned per-head sink logit (fp32 in the reference).
        topk_idxs: ``[b, m, k]`` int; ``-1`` = attend nothing.
        softmax_scale: defaults to ``d ** -0.5``.
        check: bounds-check the indices (see `gather_kv`).
        max_logit_elems: split the query dim so one block's fp32 temporaries,
            the logits ``m * h * k`` plus the gathered keys ``m * k * d``, never
            exceed it. Each query's output depends only on its own row, so the
            split does not change the result.

    Returns:
        ``[b, m, h, d]`` in ``q``'s dtype.

    THE CHUNKING IS EXACT, NOT AN APPROXIMATION. The softmax runs over ``k``
    independently for every ``(b, m, h)``, so queries never see one another and
    splitting ``m`` changes only the size of the largest live tensor. There is
    no tolerance to tune and no accuracy to trade.

    WHY IT IS NEEDED. Prefill attends every query against the window plus every
    compressed entry, and both grow with prompt length. At 50k tokens on
    V4-Flash that is

        [1, 50000 queries, 64 heads, 12628 keys] fp32 = 150.6 GiB

    of logits in ONE allocation -- measured on a B300 (2026-09-08) as "tried to
    allocate 149.01 GiB". The KV at that length is only 51 MB, so the logits
    were the entire problem and bounding them is the entire fix. The default
    budget of 2**28 elements is ~1 GiB of fp32 logits.
    """
    if q.dim() != 4:
        raise ValueError(f"q must be [b, m, h, d], got {tuple(q.shape)}")
    if kv.dim() != 3:
        raise ValueError(
            f"kv must be [b, n, d] with NO head dim -- V4 attention is MQA over "
            f"a single latent -- got {tuple(kv.shape)}")
    b, m, h, d = q.shape
    if kv.shape[-1] != d:
        raise ValueError(f"head_dim mismatch: q {d}, kv {kv.shape[-1]}")
    if attn_sink.shape != (h,):
        raise ValueError(
            f"attn_sink must be one logit per head, [{h}], got "
            f"{tuple(attn_sink.shape)}")
    if softmax_scale is None:
        softmax_scale = d ** -0.5

    # The gathered keys count too: with d = 512 they are 8x the logits at h = 64.
    # Counting the logits alone let an 8,192-row V4.1 prefill ask for an 8 GiB
    # gather on a full B200 (2026-10-15).
    per_query = max((h + d) * topk_idxs.shape[-1], 1)
    if m > 1 and m * per_query > max_logit_elems:
        chunk = max(1, max_logit_elems // per_query)
        return torch.cat(
            [_sparse_attn_chunk(q[:, i:i + chunk], kv, attn_sink,
                                topk_idxs[:, i:i + chunk], softmax_scale, check)
             for i in range(0, m, chunk)], dim=1)
    return _sparse_attn_chunk(q, kv, attn_sink, topk_idxs, softmax_scale, check)


def _sparse_attn_chunk(q, kv, attn_sink, topk_idxs, softmax_scale, check):
    """One query block. Shapes are validated by `sparse_attn`."""
    h = q.shape[2]
    gathered, valid = gather_kv(kv, topk_idxs, check=check)
    gathered = gathered.float()                      # once: it is read twice below
    logits = torch.einsum("bmhd,bmkd->bmhk", q.float(), gathered) * softmax_scale
    logits = logits.masked_fill(~valid.unsqueeze(2), float("-inf"))

    mx = logits.amax(dim=-1)                         # [b, m, h]
    any_valid = valid.any(dim=-1).unsqueeze(-1)      # [b, m, 1]
    # Neutralise the shift on all-invalid rows so exp(-inf - -inf) never runs.
    mx = torch.where(any_valid.expand_as(mx), mx, torch.zeros_like(mx))

    p = (logits - mx.unsqueeze(-1)).exp()
    p = torch.where(valid.unsqueeze(2), p, torch.zeros_like(p))
    # The sink enters the DENOMINATOR only. Nothing is added to the numerator.
    denom = p.sum(dim=-1) + (attn_sink.to(mx.dtype).view(1, 1, h) - mx).exp()
    out = torch.einsum("bmhk,bmkd->bmhd", p, gathered) / denom.unsqueeze(-1)
    return out.to(q.dtype)
