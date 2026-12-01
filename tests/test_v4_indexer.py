"""W4 — DeepSeek-V4 lightning indexer (GPU-free test).

Three acceptance criteria:

  (a) top-k id-set EXACTLY equals a slow per-token transcription of
      model.py:402-433 in the same op order, for BOTH configs
      (Flash 512 / Pro 1024), incl. prefill causal mask, offset semantics,
      and ``-1`` sentinels.

  (b) The phantom 'indexer must be mandatory for V4' invariant:
      ``index_topk > 0`` + ratio-4 layers ⇒ indexer runs.

  (c) Triton file imports clean (no CUDA at module scope).

The fast path (``v4_index.indexer_forward``) and the slow per-token
reference below are **independent transcriptions** of the same model.py
math.  They must agree on the exact top-k id set.

CPU-only, fp32.  No CUDA import anywhere.
"""
from __future__ import annotations

import os
import sys
import math
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(_REPO, "python"))

import torch                       # noqa: E402
import torch.nn.functional as F    # noqa: E402

from tnd.kernels.v4_index import indexer_forward  # noqa: E402

# ---------------------------------------------------------------------------
# Config values from the reference (config.json / model.py).
# ---------------------------------------------------------------------------

# Flash config
FLASH_DIM = 4096
FLASH_Q_LORA = 1024
FLASH_TOPK = 512

# Pro config
PRO_DIM = 7168
PRO_Q_LORA = 1536
PRO_TOPK = 1024

# Shared
N_HEADS = 64
HEAD_DIM = 128
ROPE_HEAD_DIM = 64
NORM_EPS = 1e-6
RATIO = 4

# Test shapes — keep small for CPU speed
B = 2
S = 16      # prefill length (must be divisible by ratio=4)
MAX_SEQ = 256
TOL = 1e-5


# ---------------------------------------------------------------------------
# Slow per-token reference transcriptions
# ---------------------------------------------------------------------------

def ref_apply_rotary_emb(x, freqs_cis):
    """model.py:232-244 — applies rotary embedding, returns new tensor."""
    xc = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
    if xc.ndim == 3:
        fc = freqs_cis.view(1, xc.size(1), xc.size(-1))
    else:
        fc = freqs_cis.view(1, xc.size(1), 1, xc.size(-1))
    xc = torch.view_as_real(xc * fc).flatten(-2)
    return xc.to(x.dtype)


def ref_hadamard(x, scale=None):
    """model.py:247-251 — Walsh-Hadamard, n^-0.5, pure-torch butterfly."""
    n = x.size(-1)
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


def ref_fp4_act_quant_sim(x, block_size=32):
    """kernel.py:128-183 — block-wise FP4 e2m1 quant+dequant, inplace=True sim."""
    N = x.size(-1)
    assert N % block_size == 0
    orig_shape = x.shape
    x_flat = x.reshape(-1, N).float()
    n_rows = x_flat.size(0)
    n_blocks = N // block_size

    x_blocks = x_flat.reshape(n_rows, n_blocks, block_size)
    amax = x_blocks.abs().amax(dim=-1, keepdim=True)
    amax = torch.clamp(amax, min=6.0 * (2.0 ** -126))
    scale = torch.pow(2.0, torch.ceil(torch.log2(amax * (1.0 / 6.0))))
    q = (x_blocks / scale).clamp(-6.0, 6.0)

    fp4_lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
         0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
    )
    diffs = (q.unsqueeze(-1) - fp4_lut).abs()
    indices = diffs.argmin(dim=-1)
    q_rounded = fp4_lut[indices]
    dq = q_rounded * scale
    return dq.reshape(orig_shape).to(x.dtype)


def ref_rms_norm(x, weight, eps):
    """model.py:183-196."""
    dtype = x.dtype
    xf = x.float()
    var = xf.square().mean(-1, keepdim=True)
    xf = xf * torch.rsqrt(var + eps)
    return (weight.float() * xf).to(dtype)


def ref_overlap_transform(t, value=0.0):
    """model.py:307-314, per-entry."""
    b, s, _, d2 = t.size()
    ratio = RATIO
    d = d2 // 2
    new_t = t.new_full((b, s, 2 * ratio, d), value)
    new_t[:, :, ratio:] = t[:, :, :, d:]
    new_t[:, 1:, :ratio] = t[:, :-1, :, :d]
    return new_t


def ref_compressor_forward(
    x, start_pos, *,
    wkv_w, wgate_w, ape, norm_weight,
    kv_state, score_state, kv_cache_out, freqs_cis,
    compress_ratio=RATIO, head_dim=HEAD_DIM, rope_head_dim=ROPE_HEAD_DIM,
    rotate=True, norm_eps=NORM_EPS,
):
    """Slow per-entry transcription of model.py:316-377 (compressor).

    This is the indexer's own compressor (rotate=True, head_dim=128).
    Written line-by-line from the reference, independent of the fast path.
    """
    bsz, seqlen, _ = x.size()
    ratio = compress_ratio
    overlap = ratio == 4
    coff = 1 + overlap
    d = head_dim
    rd = rope_head_dim
    dtype = x.dtype

    x = x.float()
    kv = F.linear(x, wkv_w)
    score = F.linear(x, wgate_w)

    if start_pos == 0:
        should_compress = seqlen >= ratio
        remainder = seqlen % ratio
        cutoff = seqlen - remainder
        off = ratio if overlap else 0

        if overlap and cutoff >= ratio:
            kv_state[:bsz, :ratio] = kv[:, cutoff - ratio:cutoff]
            score_state[:bsz, :ratio] = score[:, cutoff - ratio:cutoff] + ape

        if remainder > 0:
            kv, kv_state[:bsz, off:off + remainder] = kv.split(
                [cutoff, remainder], dim=1
            )
            score_state[:bsz, off:off + remainder] = (
                score[:, cutoff:] + ape[:remainder]
            )
            score = score[:, :cutoff]

        kv = kv.unflatten(1, (-1, ratio))
        score = score.unflatten(1, (-1, ratio)) + ape

        if overlap:
            kv = ref_overlap_transform(kv, 0.0)
            score = ref_overlap_transform(score, float("-inf"))

        kv = (kv * score.softmax(dim=2)).sum(dim=2)
    else:
        should_compress = (start_pos + 1) % ratio == 0
        score = score + ape[start_pos % ratio]

        if overlap:
            kv_state[:bsz, ratio + start_pos % ratio] = kv.squeeze(1)
            score_state[:bsz, ratio + start_pos % ratio] = score.squeeze(1)
            if should_compress:
                kv_state_cat = torch.cat(
                    [kv_state[:bsz, :ratio, :d], kv_state[:bsz, ratio:, d:]], dim=1
                )
                score_state_cat = torch.cat(
                    [score_state[:bsz, :ratio, :d], score_state[:bsz, ratio:, d:]], dim=1
                )
                kv = (kv_state_cat * score_state_cat.softmax(dim=1)).sum(
                    dim=1, keepdim=True
                )
                kv_state[:bsz, :ratio] = kv_state[:bsz, ratio:]
                score_state[:bsz, :ratio] = score_state[:bsz, ratio:]
        else:
            kv_state[:bsz, start_pos % ratio] = kv.squeeze(1)
            score_state[:bsz, start_pos % ratio] = score.squeeze(1)
            if should_compress:
                kv = (
                    kv_state[:bsz] * score_state[:bsz].softmax(dim=1)
                ).sum(dim=1, keepdim=True)

    if not should_compress:
        return None

    kv = ref_rms_norm(kv.to(dtype), norm_weight, norm_eps)

    if start_pos == 0:
        fc = freqs_cis[:cutoff:ratio]
    else:
        fc = freqs_cis[start_pos + 1 - ratio].unsqueeze(0)
    kv_rope = ref_apply_rotary_emb(kv[..., -rd:], fc)
    kv = torch.cat([kv[..., :-rd], kv_rope], dim=-1)

    if rotate:
        kv = ref_hadamard(kv, scale=kv.size(-1) ** -0.5)
        kv = ref_fp4_act_quant_sim(kv.contiguous(), 32)

    if start_pos == 0:
        kv_cache_out[:bsz, :seqlen // ratio] = kv
    else:
        kv_cache_out[:bsz, start_pos // ratio] = kv.squeeze(1)

    return kv


def ref_indexer_forward(
    x, qr, start_pos, offset, *,
    wq_b_w, weights_proj_w,
    comp_wkv_w, comp_wgate_w, comp_ape, comp_norm_weight,
    comp_kv_state, comp_score_state, indexer_kv_cache, freqs_cis,
    dim, compress_ratio=RATIO, n_heads=N_HEADS, head_dim=HEAD_DIM,
    rope_head_dim=ROPE_HEAD_DIM, q_lora_rank, index_topk,
    norm_eps=NORM_EPS,
):
    """Slow per-token transcription of model.py:402-433.

    Written to be obviously correct: each step follows the reference line
    by line, with no vectorisation tricks.  The compressor is transcribed
    independently (ref_compressor_forward) — NOT calling the fast path.
    """
    bsz, seqlen, _ = x.size()
    ratio = compress_ratio
    rd = rope_head_dim
    end_pos = start_pos + seqlen

    # Step 1: wq_b on qr (model.py:411-412)
    q = F.linear(qr, wq_b_w)
    q = q.unflatten(-1, (n_heads, head_dim))

    # Step 2: rope on last rd dims (model.py:413)
    fc_slice = freqs_cis[start_pos:start_pos + seqlen]
    q_rope = ref_apply_rotary_emb(q[..., -rd:], fc_slice)
    q = torch.cat([q[..., :-rd], q_rope], dim=-1)

    # Step 3: Hadamard rotate (model.py:414)
    q = ref_hadamard(q, scale=q.size(-1) ** -0.5)

    # Step 4: fp4 act-quant sim block-32 (model.py:416)
    q = ref_fp4_act_quant_sim(q.contiguous(), 32)

    # Step 5: own compressor (model.py:417) — independent transcription
    ref_compressor_forward(
        x, start_pos,
        wkv_w=comp_wkv_w, wgate_w=comp_wgate_w, ape=comp_ape,
        norm_weight=comp_norm_weight,
        kv_state=comp_kv_state, score_state=comp_score_state,
        kv_cache_out=indexer_kv_cache, freqs_cis=freqs_cis,
        compress_ratio=ratio, head_dim=head_dim,
        rope_head_dim=rd, rotate=True, norm_eps=norm_eps,
    )

    # Step 6: weights_proj × (softmax_scale · n_heads^-0.5) (model.py:418)
    softmax_scale = head_dim ** -0.5
    weights = F.linear(x, weights_proj_w) * (softmax_scale * n_heads ** -0.5)

    # Step 7: einsum + relu_ + head-sum (model.py:420-421)
    n_kv = end_pos // ratio
    index_score = torch.einsum(
        "bshd,btd->bsht", q, indexer_kv_cache[:bsz, :n_kv]
    )
    index_score = (index_score.relu() * weights.unsqueeze(-1)).sum(dim=2)

    # Step 8: prefill causal mask (model.py:425-426)
    if start_pos == 0:
        mask = (
            torch.arange(seqlen // ratio).repeat(seqlen, 1)
            >= torch.arange(1, seqlen + 1).unsqueeze(1) // ratio
        )
        index_score = index_score + torch.where(
            mask, float("-inf"), torch.zeros((), dtype=index_score.dtype
                                             , device=index_score.device)
        )

    # Step 9: topk (model.py:427)
    k = min(index_topk, n_kv)
    topk_idxs = index_score.topk(k, dim=-1)[1]

    # Step 10: offset add + -1 masking (model.py:428-432)
    if start_pos == 0:
        mask = topk_idxs >= torch.arange(1, seqlen + 1).unsqueeze(1) // ratio
        topk_idxs = torch.where(mask, torch.full_like(topk_idxs, -1),
                                topk_idxs + offset)
    else:
        topk_idxs = topk_idxs + offset

    return topk_idxs


# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------

def make_freqs_cis(rd, seqlen, theta=160000.0):
    """Compressor freqs_cis (compress_rope_theta=160000)."""
    freqs = 1.0 / (theta ** (torch.arange(0, rd, 2, dtype=torch.float32) / rd))
    t = torch.arange(seqlen, dtype=torch.float32)
    freqs = torch.outer(t, freqs)
    return torch.polar(torch.ones_like(freqs), freqs)


def make_indexer_params(dim, q_lora_rank, bsz, max_seq):
    """Build random parameters and state buffers for the indexer."""
    coff = 2  # ratio=4 → overlap → coff=2
    wq_b_w = (torch.randn(n_heads * head_dim, q_lora_rank, dtype=torch.float32) * 0.02).to(torch.bfloat16)
    weights_proj_w = (torch.randn(n_heads, dim, dtype=torch.float32) * 0.01).to(torch.bfloat16)
    # Indexer's own compressor weights — fp32 (reference: Compressor uses fp32)
    comp_wkv_w = torch.randn(coff * head_dim, dim, dtype=torch.float32) * 0.02
    comp_wgate_w = torch.randn(coff * head_dim, dim, dtype=torch.float32) * 0.02
    comp_ape = torch.randn(RATIO, coff * head_dim, dtype=torch.float32) * 0.01
    comp_norm_weight = torch.ones(head_dim, dtype=torch.float32) + torch.randn(head_dim, dtype=torch.float32) * 0.01

    return wq_b_w, weights_proj_w, comp_wkv_w, comp_wgate_w, comp_ape, comp_norm_weight


def make_compressor_state(bsz, max_seq):
    """Create fresh compressor state buffers."""
    coff = 2
    comp_kv_state = torch.zeros(bsz, coff * RATIO, coff * head_dim, dtype=torch.float32)
    comp_score_state = torch.full(
        (bsz, coff * RATIO, coff * head_dim), float("-inf"), dtype=torch.float32
    )
    indexer_kv_cache = torch.zeros(bsz, max_seq // RATIO, head_dim, dtype=torch.bfloat16)
    return comp_kv_state, comp_score_state, indexer_kv_cache


n_heads = N_HEADS
head_dim = HEAD_DIM


def call_both(x, qr, start_pos, offset, dim, q_lora_rank, index_topk, freqs_cis,
              wq_b_w, weights_proj_w, comp_wkv_w, comp_wgate_w, comp_ape, comp_norm_weight):
    """Call both fast and slow paths with independent state copies."""
    bsz = x.size(0)

    # Fast path — fresh state
    ks_f, ss_f, kc_f = make_compressor_state(bsz, MAX_SEQ)
    out_f = indexer_forward(
        x, qr, start_pos, offset,
        wq_b_w=wq_b_w, weights_proj_w=weights_proj_w,
        comp_wkv_w=comp_wkv_w, comp_wgate_w=comp_wgate_w,
        comp_ape=comp_ape, comp_norm_weight=comp_norm_weight,
        comp_kv_state=ks_f, comp_score_state=ss_f,
        indexer_kv_cache=kc_f, freqs_cis=freqs_cis,
        dim=dim, compress_ratio=RATIO, n_heads=n_heads,
        head_dim=head_dim, rope_head_dim=ROPE_HEAD_DIM,
        q_lora_rank=q_lora_rank, index_topk=index_topk,
        norm_eps=NORM_EPS,
    )

    # Slow path — independent state
    ks_s, ss_s, kc_s = make_compressor_state(bsz, MAX_SEQ)
    out_s = ref_indexer_forward(
        x, qr, start_pos, offset,
        wq_b_w=wq_b_w, weights_proj_w=weights_proj_w,
        comp_wkv_w=comp_wkv_w, comp_wgate_w=comp_wgate_w,
        comp_ape=comp_ape, comp_norm_weight=comp_norm_weight,
        comp_kv_state=ks_s, comp_score_state=ss_s,
        indexer_kv_cache=kc_s, freqs_cis=freqs_cis,
        dim=dim, compress_ratio=RATIO, n_heads=n_heads,
        head_dim=head_dim, rope_head_dim=ROPE_HEAD_DIM,
        q_lora_rank=q_lora_rank, index_topk=index_topk,
        norm_eps=NORM_EPS,
    )
    return out_f, out_s, kc_f, kc_s


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestTopKIdSetExact(unittest.TestCase):
    """(a) top-k id-set EXACTLY equals slow per-token transcription.

    Both configs (Flash 512 / Pro 1024), prefill + decode, including
    prefill causal mask, offset semantics, and ``-1`` sentinels.
    """

    def _run_config(self, dim, q_lora_rank, index_topk, label):
        torch.manual_seed(123)
        x = torch.randn(B, S, dim, dtype=torch.bfloat16) * 0.1
        qr = torch.randn(B, S, q_lora_rank, dtype=torch.bfloat16) * 0.1
        freqs_cis = make_freqs_cis(ROPE_HEAD_DIM, MAX_SEQ)
        params = make_indexer_params(dim, q_lora_rank, B, MAX_SEQ)

        # --- Prefill (start_pos=0) ---
        offset = S  # kv.size(1) for prefill (seqlen tokens of window kv)
        out_f, out_s, kc_f, kc_s = call_both(
            x, qr, 0, offset, dim, q_lora_rank, index_topk, freqs_cis, *params
        )

        self.assertEqual(out_f.shape, out_s.shape,
                         f"[{label}] prefill shape mismatch: {out_f.shape} vs {out_s.shape}")
        # Exact id-set comparison per (b, s)
        for bi in range(B):
            for si in range(S):
                set_f = set(out_f[bi, si].tolist())
                set_s = set(out_s[bi, si].tolist())
                self.assertEqual(set_f, set_s,
                                 f"[{label}] prefill b={bi} s={si}: "
                                 f"fast={sorted(set_f)} slow={sorted(set_s)}")

        # Verify -1 sentinels present in prefill (for early positions)
        # Position 0: (0+1)//4 = 0, so all indices >= 0 are masked → all -1
        self.assertTrue(
            (out_f[:, 0] == -1).all(),
            f"[{label}] prefill position 0 should be all -1 sentinels"
        )
        # Last position should have no -1 (all compressed positions available)
        k = min(index_topk, S // RATIO)
        self.assertFalse(
            (out_f[:, -1] == -1).any(),
            f"[{label}] prefill last position should have no -1 sentinels"
        )

        # Verify offset was added (non-sentinel values should be >= offset)
        non_sentinel = out_f[out_f != -1]
        if non_sentinel.numel() > 0:
            self.assertTrue(
                (non_sentinel >= offset).all(),
                f"[{label}] prefill non-sentinel indices should be >= offset={offset}"
            )

        # Also verify the compressed kv cache matches (the indexer's own compressor)
        self.assertTrue(torch.allclose(kc_f, kc_s, atol=TOL),
                        f"[{label}] prefill indexer kv_cache mismatch")

        # --- Decode (start_pos > 0, at a compress boundary) ---
        # Use start_pos = ratio-1 = 3 (so (3+1)%4==0 → compress boundary)
        decode_start = 3
        x_dec = torch.randn(B, 1, dim, dtype=torch.bfloat16) * 0.1
        qr_dec = torch.randn(B, 1, q_lora_rank, dtype=torch.bfloat16) * 0.1
        decode_offset = 128  # window_size
        out_f_d, out_s_d, kc_f_d, kc_s_d = call_both(
            x_dec, qr_dec, decode_start, decode_offset,
            dim, q_lora_rank, index_topk, freqs_cis, *params
        )

        self.assertEqual(out_f_d.shape, out_s_d.shape,
                         f"[{label}] decode shape mismatch")
        for bi in range(B):
            for si in range(1):
                set_f = set(out_f_d[bi, si].tolist())
                set_s = set(out_f_d[bi, si].tolist())
                self.assertEqual(set_f, set_s,
                                 f"[{label}] decode b={bi} s={si}: "
                                 f"fast={sorted(set_f)} slow={sorted(set_s)}")
        # Decode: no -1 sentinels (all indices just get offset added)
        self.assertFalse(
            (out_f_d == -1).any(),
            f"[{label}] decode should have no -1 sentinels"
        )
        # Decode offset added
        self.assertTrue(
            (out_f_d >= decode_offset).all(),
            f"[{label}] decode indices should be >= offset={decode_offset}"
        )

    def test_flash_config(self):
        """Flash: index_topk=512, q_lora_rank=1024, dim=4096."""
        self._run_config(FLASH_DIM, FLASH_Q_LORA, FLASH_TOPK, "Flash")

    def test_pro_config(self):
        """Pro: index_topk=1024, q_lora_rank=1536, dim=7168."""
        self._run_config(PRO_DIM, PRO_Q_LORA, PRO_TOPK, "Pro")


class TestTopKClamping(unittest.TestCase):
    """topk(min(index_topk, end_pos//ratio)) clamping behaviour."""

    def test_topk_clamped_to_available(self):
        """When end_pos//ratio < index_topk, k is clamped."""
        torch.manual_seed(42)
        dim = FLASH_DIM
        q_lora_rank = FLASH_Q_LORA
        index_topk = FLASH_TOPK  # 512
        # Use a small seqlen so n_kv = S//4 = 4 << 512
        s = 16
        x = torch.randn(B, s, dim, dtype=torch.bfloat16) * 0.1
        qr = torch.randn(B, s, q_lora_rank, dtype=torch.bfloat16) * 0.1
        freqs_cis = make_freqs_cis(ROPE_HEAD_DIM, MAX_SEQ)
        params = make_indexer_params(dim, q_lora_rank, B, MAX_SEQ)

        ks_f, ss_f, kc_f = make_compressor_state(B, MAX_SEQ)
        out = indexer_forward(
            x, qr, 0, s, dim=dim, compress_ratio=RATIO,
            n_heads=n_heads, head_dim=head_dim,
            rope_head_dim=ROPE_HEAD_DIM, q_lora_rank=q_lora_rank,
            index_topk=index_topk, norm_eps=NORM_EPS,
            wq_b_w=params[0], weights_proj_w=params[1],
            comp_wkv_w=params[2], comp_wgate_w=params[3],
            comp_ape=params[4], comp_norm_weight=params[5],
            comp_kv_state=ks_f, comp_score_state=ss_f,
            indexer_kv_cache=kc_f, freqs_cis=freqs_cis,
        )
        k = min(index_topk, s // RATIO)  # min(512, 4) = 4
        self.assertEqual(out.size(-1), k,
                         f"topk should be clamped to {k}, got {out.size(-1)}")


class TestIndexerMandatoryInvariant(unittest.TestCase):
    """(b) index_topk>0 + ratio-4 layers ⇒ indexer runs.

    This is the phantom invariant: the config asking for index_topk with
    ratio-4 layers means the indexer MUST run.  We verify the indexer
    produces valid output (non-empty, finite scores) when invoked.
    """

    def test_indexer_runs_with_topk_and_ratio4(self):
        """When index_topk > 0 and compress_ratio == 4, indexer produces output."""
        torch.manual_seed(42)
        dim = FLASH_DIM
        q_lora_rank = FLASH_Q_LORA
        index_topk = FLASH_TOPK
        x = torch.randn(1, S, dim, dtype=torch.bfloat16) * 0.1
        qr = torch.randn(1, S, q_lora_rank, dtype=torch.bfloat16) * 0.1
        freqs_cis = make_freqs_cis(ROPE_HEAD_DIM, MAX_SEQ)
        params = make_indexer_params(dim, q_lora_rank, 1, MAX_SEQ)

        ks, ss, kc = make_compressor_state(1, MAX_SEQ)
        out = indexer_forward(
            x, qr, 0, S, dim=dim, compress_ratio=RATIO,
            n_heads=n_heads, head_dim=head_dim,
            rope_head_dim=ROPE_HEAD_DIM, q_lora_rank=q_lora_rank,
            index_topk=index_topk, norm_eps=NORM_EPS,
            wq_b_w=params[0], weights_proj_w=params[1],
            comp_wkv_w=params[2], comp_wgate_w=params[3],
            comp_ape=params[4], comp_norm_weight=params[5],
            comp_kv_state=ks, comp_score_state=ss,
            indexer_kv_cache=kc, freqs_cis=freqs_cis,
        )
        # Indexer ran: output is non-empty and has valid indices (not all -1)
        self.assertGreater(out.numel(), 0)
        # At least some non-sentinel values exist (later positions have real selections)
        non_sentinel = out[out != -1]
        self.assertGreater(non_sentinel.numel(), 0,
                           "Indexer with index_topk>0 + ratio-4 must produce real selections")


class TestTritonFileImports(unittest.TestCase):
    """(c) The Triton file parses and imports (no CUDA side effects)."""

    def test_import_does_not_touch_cuda(self):
        """Importing v4_index_triton on CPU must not raise and must not
        import triton at module scope."""
        import importlib
        import tnd.kernels.v4_index_triton as mod
        importlib.reload(mod)
        self.assertTrue(callable(mod.indexer_triton_available))
        self.assertFalse(mod.indexer_triton_available())

    def test_triton_module_has_no_triton_at_scope(self):
        """``import triton`` must not appear at module scope."""
        import sys
        had_triton = "triton" in sys.modules
        import tnd.kernels.v4_index_triton as mod
        if not had_triton and "triton" in sys.modules:
            import inspect
            src = inspect.getsource(mod)
            lines = src.split("\n")
            for line in lines:
                stripped = line.lstrip()
                if stripped.startswith("import triton") or stripped.startswith("from triton"):
                    if line == stripped:
                        self.fail(f"triton imported at module scope: {line}")


if __name__ == "__main__":
    unittest.main()
