"""DeepSeek-V4 compressor — torch fast path (reference mirror).

Transcribed from the checkpoint's ``inference/model.py`` (``Compressor``,
lines 279-377) and ``inference/kernel.py`` (``act_quant`` / ``fp4_act_quant``,
lines 40-200). Everything below is transcribed from those, not inferred.

The compressor pools ``compress_ratio`` consecutive KV projections into one
compressed entry via a learned gated softmax:

    kv_compressed = sum_r ( softmax_r(score + ape) * kv )

Two regimes:

  * **c4 (overlap, ratio=4):** each compressed entry sees 2×ratio=8 tokens
    (the current window's second half + the previous window's first half),
    giving smooth compression boundaries.  ``overlap_transform``
    (model.py:307-314) rearranges ``[b, s, ratio, 2d]`` into
    ``[b, s, 2*ratio, d]`` for this.
  * **c128 (non-overlap, ratio=128):** plain non-overlapping windows.

Decode maintains an online state (``kv_state`` / ``score_state``) that
accumulates per-token projections and compresses at the boundary
``(start_pos + 1) % ratio == 0``.

After pooling: RMSNorm → RoPE (last ``rope_head_dim`` dims) → quant sim
(FP8 block-64 for non-rotate, FP4 block-32 + Hadamard for rotate).

Functional signature (no nn.Module state): the caller owns
``kv_state`` / ``score_state`` / ``kv_cache_out`` so wave 2 can reuse this
for the indexer at ``rotate=True, head_dim=128``.

Shapes (caller view, matching the reference Compressor.__init__):

    x              [b, s, dim]          model dtype (bf16 or fp32)
    wkv_w          [coff*head_dim, dim] fp32
    wgate_w        [coff*head_dim, dim] fp32
    ape            [ratio, coff*head_dim] fp32
    norm_weight    [head_dim]           fp32
    kv_state       [b, coff*ratio, coff*head_dim] fp32  (init zeros)
    score_state    [b, coff*ratio, coff*head_dim] fp32  (init -inf)
    kv_cache_out   [b, max_seq//ratio, head_dim]  fp32/bf16
    freqs_cis      [max_seq, rd//2] complex64

where ``coff = 1 + overlap`` (2 for ratio=4, 1 for ratio=128),
``rd = rope_head_dim``.

The return is the compressed ``kv`` tensor (``[b, n, head_dim]`` prefill or
``[b, 1, head_dim]`` decode) when at a compress boundary, ``None`` otherwise.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

__all__ = [
    "overlap_transform",
    "compressor_forward",
    # incremental pooling, used by the model + serving track
    "is_overlap_ratio",
    "coff_for_ratio",
    "compress_prefill",
    "CompressorState",
    "compress_decode_step",
]

# Block sizes from the reference (model.py:17-18, kernel.py:130).
_FP8_BLOCK = 64       # act_quant block_size in the compressor (model.py:372)
_FP4_BLOCK = 32       # fp4_block_size (model.py:18, kernel.py:130)
_FP8_MAX = 448.0      # e4m3fn max (kernel.py:48)
_FP4_MAX = 6.0        # e2m1 max (kernel.py:134)


# ---------------------------------------------------------------------------
# overlap_transform — model.py:307-314
# ---------------------------------------------------------------------------

def overlap_transform(t: torch.Tensor, value: float = 0.0) -> torch.Tensor:
    """Rearrange ``[b, s, ratio, 2d]`` into ``[b, s, 2*ratio, d]``.

    The second half of each window (``d:2d``) goes to positions
    ``[ratio:2*ratio]`` of the *current* compressed entry.  The first half
    (``:d``) of each window goes to positions ``[:ratio]`` of the *next*
    compressed entry (shifted by one along the sequence axis).  Position 0
    has no previous window, so its ``[:ratio]`` slots are filled with
    ``value`` (0 for kv, ``-inf`` for score).

    Transcribed verbatim from model.py:307-314.
    """
    b, s, _, _ = t.size()
    # Infer ratio and d from the tensor shape: [b, s, ratio, coff*d] with
    # coff=2 for overlap.  The last dim is 2*d.
    ratio = t.size(2)
    d = t.size(3) // 2
    new_t = t.new_full((b, s, 2 * ratio, d), value)
    new_t[:, :, ratio:] = t[:, :, :, d:]        # current window, second half
    new_t[:, 1:, :ratio] = t[:, :-1, :, :d]     # previous window, first half
    return new_t


# ---------------------------------------------------------------------------
# Quant sims — kernel.py:40-200 (power-of-2 scale, ue8m0)
# ---------------------------------------------------------------------------

def _fast_round_scale(amax: torch.Tensor, max_inv: float) -> torch.Tensor:
    """``2^ceil(log2(amax * max_inv))`` — kernel.py:36-37 (fast_round_scale).

    The reference uses IEEE 754 bit manipulation; the torch equivalent is
    ``pow2(ceil(log2(x)))``.  For normal fp32 numbers this is bit-identical.
    """
    return torch.pow(2.0, torch.ceil(torch.log2(amax * max_inv)))


def _act_quant_sim(x: torch.Tensor, block_size: int = _FP8_BLOCK) -> torch.Tensor:
    """Block-wise FP8 e4m3 quant+dequant with power-of-2 scale (ue8m0).

    Transcribed from ``act_quant_kernel`` (kernel.py:40-102) with
    ``round_scale=True`` (config ``scale_fmt="ue8m0"``) and ``inplace=True``
    semantics (quantize then dequantize back to the input dtype).

    The kernel computes, per block of ``block_size`` elements:
      1. ``amax = max(|x|, 1e-4)``  (kernel.py:79)
      2. ``scale = 2^ceil(log2(amax / 448))``  (kernel.py:81, round_scale)
      3. ``q = clamp(x / scale, -448, 448)`` cast to FP8 e4m3  (kernel.py:86-91)
      4. ``y = q * scale`` cast back to input dtype  (kernel.py:86-91)

    Returns the quantized+dequantized tensor (same shape and dtype as input).
    """
    N = x.size(-1)
    assert N % block_size == 0, (
        f"_act_quant_sim: last dim {N} not divisible by block_size {block_size}"
    )
    orig_shape = x.shape
    x_flat = x.reshape(-1, N)
    n_rows = x_flat.size(0)
    n_blocks = N // block_size

    x_blocks = x_flat.reshape(n_rows, n_blocks, block_size)
    amax = x_blocks.abs().amax(dim=-1, keepdim=True)       # [M, n_blocks, 1]
    amax = torch.clamp(amax, min=1e-4)                      # kernel.py:79

    scale = _fast_round_scale(amax, 1.0 / _FP8_MAX)        # power-of-2

    # Quantize → FP8 e4m3 → dequantize (kernel.py:86-91, inplace path)
    q = (x_blocks / scale).clamp(-_FP8_MAX, _FP8_MAX)
    q = q.to(torch.float8_e4m3fn).to(torch.float32)
    dq = q * scale

    return dq.reshape(orig_shape).to(x.dtype)


def _fp4_act_quant_sim(x: torch.Tensor, block_size: int = _FP4_BLOCK) -> torch.Tensor:
    """Block-wise FP4 e2m1 quant+dequant with power-of-2 scale.

    Transcribed from ``fp4_quant_kernel`` (kernel.py:128-183) with
    ``inplace=True`` semantics.  The kernel always uses ``fast_round_scale``
    (no conditional, kernel.py:164).

    FP4 e2m1 representable values (bias=1):
      e=0 (subnormal): ±0, ±0.5
      e=1: ±1, ±1.5
      e=2: ±2, ±3
      e=3: ±4, ±6

    The kernel computes, per block:
      1. ``amax = max(|x|, 6*2^-126)``  (kernel.py:163)
      2. ``scale = 2^ceil(log2(amax / 6))``  (kernel.py:164)
      3. ``q = clamp(x / scale, -6, 6)`` round to nearest e2m1  (kernel.py:166-172)
      4. ``y = q * scale`` cast back to input dtype

    torch on CPU cannot cast to ``float4_e2m1fn_x2``, so the rounding is done
    via a 16-entry LUT with argmin (round-to-nearest).
    """
    N = x.size(-1)
    assert N % block_size == 0, (
        f"_fp4_act_quant_sim: last dim {N} not divisible by block_size {block_size}"
    )
    orig_shape = x.shape
    x_flat = x.reshape(-1, N).float()
    n_rows = x_flat.size(0)
    n_blocks = N // block_size

    x_blocks = x_flat.reshape(n_rows, n_blocks, block_size)
    amax = x_blocks.abs().amax(dim=-1, keepdim=True)       # [M, n_blocks, 1]
    amax = torch.clamp(amax, min=6.0 * (2.0 ** -126))      # kernel.py:163

    scale = _fast_round_scale(amax, 1.0 / _FP4_MAX)        # power-of-2

    # Normalize and clamp (kernel.py:166-172)
    q = (x_blocks / scale).clamp(-_FP4_MAX, _FP4_MAX)

    # Round to nearest FP4 e2m1 via LUT
    fp4_lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
         0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32, device=x.device,
    )
    # [M, n_blocks, block_size, 16]
    diffs = (q.unsqueeze(-1) - fp4_lut).abs()
    indices = diffs.argmin(dim=-1)
    q_rounded = fp4_lut[indices]

    dq = q_rounded * scale
    return dq.reshape(orig_shape).to(x.dtype)


# ---------------------------------------------------------------------------
# RMSNorm — model.py:183-196
# ---------------------------------------------------------------------------

def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm: ``(weight * x * rsqrt(mean(x^2) + eps)).to(dtype)``.

    Transcribed from model.py:191-196.  Computes in fp32, casts back to
    input dtype.
    """
    dtype = x.dtype
    xf = x.float()
    var = xf.square().mean(-1, keepdim=True)
    xf = xf * torch.rsqrt(var + eps)
    return (weight.float() * xf).to(dtype)


# ---------------------------------------------------------------------------
# apply_rotary_emb — model.py:232-244
# ---------------------------------------------------------------------------

def _apply_rotary_emb(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    """Apply rotary positional embedding in-place (model.py:232-244).

    ``x``: ``[..., rd]`` real.  ``freqs_cis``: ``[..., rd//2]`` complex.
    Modifies ``x`` in-place and returns it.
    """
    y = x
    xc = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
    if xc.ndim == 3:
        fc = freqs_cis.view(1, xc.size(1), xc.size(-1))
    else:
        fc = freqs_cis.view(1, xc.size(1), 1, xc.size(-1))
    xc = torch.view_as_real(xc * fc).flatten(-2)
    y.copy_(xc)
    return y


# ---------------------------------------------------------------------------
# Hadamard rotation — model.py:247-251
# ---------------------------------------------------------------------------

def _hadamard_transform(x: torch.Tensor, scale: float | None = None) -> torch.Tensor:
    """In-place Walsh-Hadamard transform along the last dimension.

    Pure-torch butterfly implementation (no ``fast_hadamard_transform``
    dependency).  ``scale`` defaults to ``n ** -0.5``, matching
    ``rotate_activation`` (model.py:251).
    """
    n = x.size(-1)
    assert n & (n - 1) == 0, f"_hadamard_transform: last dim {n} not power of 2"
    if scale is None:
        scale = n ** -0.5
    result = x.float().clone()
    h = 1
    while h < n:
        result = result.reshape(*result.shape[:-1], n // (2 * h), 2, h)
        a = result[..., 0, :].clone()
        b = result[..., 1, :].clone()
        result[..., 0, :] = a + b
        result[..., 1, :] = a - b
        result = result.reshape(*result.shape[:-3], n)
        h *= 2
    return (result * scale).to(x.dtype)


# ---------------------------------------------------------------------------
# compressor_forward — model.py:316-377
# ---------------------------------------------------------------------------

def compressor_forward(
    x: torch.Tensor,
    start_pos: int,
    *,
    wkv_w: torch.Tensor,
    wgate_w: torch.Tensor,
    ape: torch.Tensor,
    norm_weight: torch.Tensor,
    kv_state: torch.Tensor,
    score_state: torch.Tensor,
    kv_cache_out: torch.Tensor,
    freqs_cis: torch.Tensor,
    compress_ratio: int,
    head_dim: int = 512,
    rope_head_dim: int = 64,
    rotate: bool = False,
    norm_eps: float = 1e-6,
) -> torch.Tensor | None:
    """Functional transcription of ``Compressor.forward`` (model.py:316-377).

    The caller owns ``kv_state``, ``score_state``, and ``kv_cache_out``;
    they are modified in-place to persist across calls.

    Returns the compressed ``kv`` tensor when at a compress boundary,
    ``None`` otherwise.
    """
    bsz, seqlen, _ = x.size()
    ratio = compress_ratio
    overlap = ratio == 4                                     # model.py:290
    coff = 1 + overlap                                       # model.py:292
    d = head_dim
    rd = rope_head_dim
    dtype = x.dtype

    # Compression runs in fp32 (model.py:322)
    x = x.float()
    kv = F.linear(x, wkv_w)                                  # [b, s, coff*d]
    score = F.linear(x, wgate_w)

    if start_pos == 0:
        # ---- Prefill (model.py:325-342) ----
        should_compress = seqlen >= ratio                    # model.py:326
        remainder = seqlen % ratio                           # model.py:327
        cutoff = seqlen - remainder                          # model.py:328
        offset = ratio if overlap else 0                     # model.py:329

        if overlap and cutoff >= ratio:                      # model.py:330
            kv_state[:bsz, :ratio] = kv[:, cutoff - ratio : cutoff]       # :331
            score_state[:bsz, :ratio] = score[:, cutoff - ratio : cutoff] + ape  # :332

        if remainder > 0:                                    # model.py:333
            kv, kv_state[:bsz, offset : offset + remainder] = kv.split(
                [cutoff, remainder], dim=1
            )                                                # :334
            score_state[:bsz, offset : offset + remainder] = (
                score[:, cutoff:] + ape[:remainder]          # :335
            )
            score = score[:, :cutoff]                        # :336

        kv = kv.unflatten(1, (-1, ratio))                    # :337  [b, n, ratio, coff*d]
        score = score.unflatten(1, (-1, ratio)) + ape        # :338

        if overlap:                                          # :339
            kv = overlap_transform(kv, 0.0)                  # :340
            score = overlap_transform(score, float("-inf"))  # :341

        kv = (kv * score.softmax(dim=2)).sum(dim=2)          # :342  [b, n, d]

    else:
        # ---- Decode (model.py:343-359) ----
        should_compress = (start_pos + 1) % ratio == 0       # :344
        score = score + ape[start_pos % ratio]               # :345

        if overlap:                                          # :346
            kv_state[:bsz, ratio + start_pos % ratio] = kv.squeeze(1)     # :347
            score_state[:bsz, ratio + start_pos % ratio] = score.squeeze(1)  # :348
            if should_compress:                              # :349
                kv_state_cat = torch.cat(                   # :350
                    [kv_state[:bsz, :ratio, :d], kv_state[:bsz, ratio:, d:]], dim=1
                )
                score_state_cat = torch.cat(                # :351
                    [score_state[:bsz, :ratio, :d], score_state[:bsz, ratio:, d:]], dim=1
                )
                kv = (kv_state_cat * score_state_cat.softmax(dim=1)).sum(
                    dim=1, keepdim=True
                )                                            # :352
                kv_state[:bsz, :ratio] = kv_state[:bsz, ratio:]           # :353
                score_state[:bsz, :ratio] = score_state[:bsz, ratio:]     # :354
        else:                                                # :355
            kv_state[:bsz, start_pos % ratio] = kv.squeeze(1)             # :356
            score_state[:bsz, start_pos % ratio] = score.squeeze(1)       # :357
            if should_compress:                              # :358
                kv = (
                    kv_state[:bsz] * score_state[:bsz].softmax(dim=1)
                ).sum(dim=1, keepdim=True)                   # :359

    if not should_compress:                                  # :360-361
        return None

    # ---- Norm + RoPE + quant (model.py:362-376) ----
    kv = _rms_norm(kv.to(dtype), norm_weight, norm_eps)      # :362

    if start_pos == 0:                                       # :363
        fc = freqs_cis[:cutoff:ratio]                        # :364
    else:                                                    # :365
        fc = freqs_cis[start_pos + 1 - ratio].unsqueeze(0)   # :366
    _apply_rotary_emb(kv[..., -rd:], fc)                     # :367

    if rotate:                                               # :368
        kv = _hadamard_transform(kv, scale=kv.size(-1) ** -0.5)  # :369
        kv_quant = _fp4_act_quant_sim(kv.contiguous(), _FP4_BLOCK)  # :370
        kv.copy_(kv_quant)                                   # inplace
    else:                                                    # :371
        nope = kv[..., :-rd]                                 # :372
        nope_quant = _act_quant_sim(nope.contiguous(), _FP8_BLOCK)
        nope.copy_(nope_quant)                               # inplace

    if start_pos == 0:                                       # :373
        kv_cache_out[:bsz, : seqlen // ratio] = kv           # :374
    else:                                                    # :375
        kv_cache_out[:bsz, start_pos // ratio] = kv.squeeze(1)  # :376

    return kv                                                # :377


# ---------------------------------------------------------------------------
# INCREMENTAL POOLING (the 2d track). `compressor_forward` above runs a whole
# sequence through the compressor in one call; these run the same pooling one
# window at a time, which is what a decode step can do. Both use the
# `overlap_transform` above -- there is one implementation of the rearrangement,
# and the ratio and head dim come from the tensor shape rather than the caller.
# ---------------------------------------------------------------------------

def is_overlap_ratio(ratio: int) -> bool:
    """True when this ratio uses overlapping windows (ratio 4 / CSA)."""
    return ratio == 4

def coff_for_ratio(ratio: int) -> int:
    """Feature-width multiplier for ``wkv``/``wgate`` at this ratio.

    2 for an overlapping ratio, 1 otherwise. This is why a c4 layer's projection
    weights are twice as wide as a c128 layer's, and why the two cannot share an
    allocation.
    """
    return 1 + int(is_overlap_ratio(ratio))

def compress_prefill(kv: torch.Tensor, score: torch.Tensor, ape: torch.Tensor,
                     ratio: int, head_dim: int):
    """Pool a prefill sequence into one entry per ``ratio`` tokens.

    Args:
        kv:    ``[b, s, coff*head_dim]`` -- ``wkv(x)``, fp32.
        score: ``[b, s, coff*head_dim]`` -- ``wgate(x)``, fp32.
        ape:   ``[ratio, coff*head_dim]`` -- learned per-slot positional bias.
        ratio: compression ratio (0 means uncompressed; caller must not call).
        head_dim: the cache entry width (512 on both V4 variants).

    Returns:
        ``(pooled, tail_kv, tail_score, cutoff)``

        ``pooled`` is ``[b, s // ratio, head_dim]``, pre-norm and pre-RoPE.
        ``tail_*`` are the ``s % ratio`` leftover tokens, which do NOT form an
        entry yet -- they are carried into decode state. Returning them rather
        than dropping them is the whole reason a partial window does not corrupt
        the next entry.
    """
    if ratio <= 0:
        raise ValueError("compress_prefill called with ratio<=0; uncompressed "
                         "layers must use the ordinary KV path")
    b, s, w = kv.shape
    overlap = is_overlap_ratio(ratio)
    d = head_dim
    if w != coff_for_ratio(ratio) * d:
        raise ValueError(
            f"kv width {w} does not match ratio {ratio}: expected "
            f"coff({coff_for_ratio(ratio)}) * head_dim({d}) = "
            f"{coff_for_ratio(ratio)*d}. A c4 layer's projections are twice as "
            f"wide as a c128 layer's; these weights are not interchangeable."
        )
    if kv.dtype != torch.float32 or score.dtype != torch.float32:
        raise ValueError("compression runs in fp32; cast wkv/wgate output first")

    remainder = s % ratio
    cutoff = s - remainder
    tail_kv = kv[:, cutoff:] if remainder else None
    tail_score = (score[:, cutoff:] + ape[:remainder]) if remainder else None

    if cutoff == 0:
        return None, tail_kv, tail_score, 0

    kvw = kv[:, :cutoff].unflatten(1, (-1, ratio))
    scw = score[:, :cutoff].unflatten(1, (-1, ratio)) + ape
    if overlap:
        kvw = overlap_transform(kvw, 0.0)
        scw = overlap_transform(scw, float("-inf"))
    pooled = (kvw * scw.softmax(dim=2)).sum(dim=2)
    return pooled, tail_kv, tail_score, cutoff

class CompressorState:
    """Per-sequence rolling window for incremental (decode) compression.

    Decode sees one token at a time, so an entry can only be emitted every
    ``ratio`` steps. Between emissions the tokens live here.

    With overlap the buffer is ``2*ratio`` deep: ``[:ratio]`` holds the previous
    window and ``[ratio:]`` the one being filled. On emit, the current window
    slides down into the previous half -- which is what carries the overlap
    across the boundary during decode, matching what ``overlap_transform`` does
    in one shot during prefill.
    """

    def __init__(self, batch: int, ratio: int, head_dim: int,
                 device="cpu", dtype=torch.float32):
        self.ratio = ratio
        self.head_dim = head_dim
        self.overlap = is_overlap_ratio(ratio)
        coff = coff_for_ratio(ratio)
        depth = coff * ratio
        width = coff * head_dim
        self.kv = torch.zeros((batch, depth, width), device=device, dtype=dtype)
        # -inf, not 0: an unfilled slot must take zero softmax weight.
        self.score = torch.full((batch, depth, width), float("-inf"),
                                device=device, dtype=dtype)

    def seed_from_prefill(self, tail_kv, tail_score, cutoff_kv=None, cutoff_score=None):
        """Load the leftovers a prefill could not turn into an entry.

        ``cutoff_*`` are the last full window, needed only in the overlap case so
        the first decode-emitted entry still sees its predecessor. Skipping this
        is a silent boundary error: the entry is produced, just with the previous
        window missing.
        """
        r = self.ratio
        if self.overlap and cutoff_kv is not None:
            self.kv[:, :r] = cutoff_kv
            self.score[:, :r] = cutoff_score
        off = r if self.overlap else 0
        if tail_kv is not None:
            n = tail_kv.shape[1]
            self.kv[:, off:off + n] = tail_kv
            self.score[:, off:off + n] = tail_score

def compress_decode_step(state: CompressorState, kv_t: torch.Tensor,
                         score_t: torch.Tensor, ape: torch.Tensor,
                         start_pos: int):
    """Feed one decoded token; return an entry only on a window boundary.

    Args:
        state: the rolling window for this sequence batch.
        kv_t / score_t: ``[b, 1, coff*head_dim]`` for this single token, fp32.
        ape: ``[ratio, coff*head_dim]``.
        start_pos: absolute position of this token.

    Returns:
        ``[b, 1, head_dim]`` on a boundary (``(start_pos+1) % ratio == 0``),
        else ``None``. Returning None is not a failure -- it is most steps.
    """
    r, d = state.ratio, state.head_dim
    slot = start_pos % r
    sc = score_t + ape[slot]
    if state.overlap:
        state.kv[:, r + slot] = kv_t.squeeze(1)
        state.score[:, r + slot] = sc.squeeze(1)
    else:
        state.kv[:, slot] = kv_t.squeeze(1)
        state.score[:, slot] = sc.squeeze(1)

    if (start_pos + 1) % r != 0:
        return None

    if state.overlap:
        # Previous window contributes its FIRST half dims, current window its
        # SECOND half -- the same split overlap_transform makes in prefill.
        kvs = torch.cat([state.kv[:, :r, :d], state.kv[:, r:, d:]], dim=1)
        scs = torch.cat([state.score[:, :r, :d], state.score[:, r:, d:]], dim=1)
        out = (kvs * scs.softmax(dim=1)).sum(dim=1, keepdim=True)
        state.kv[:, :r] = state.kv[:, r:]
        state.score[:, :r] = state.score[:, r:]
        return out
    out = (state.kv * state.score.softmax(dim=1)).sum(dim=1, keepdim=True)
    return out
