"""Their compressor suite -- `compressor_forward`, the whole-sequence path.

Split out of `test_v4_compress.py` when the two V4 tracks merged. Both
suites test `tnd.kernels.v4_compress`, which now carries both APIs, but
they define helpers of the same name (`ref_overlap_transform`) with
different signatures -- in one file the second definition would silently
win and quietly disable the other suite.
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

from tnd.kernels.v4_compress import (  # noqa: E402
    overlap_transform,
    compressor_forward,
)

# Config values from the reference (config.json / model.py).
DIM = 4096
HEAD_DIM = 512
ROPE_HEAD_DIM = 64
NORM_EPS = 1e-6
TOL = 1e-5


# ---------------------------------------------------------------------------
# Slow per-entry reference transcriptions
# ---------------------------------------------------------------------------

def ref_overlap_transform(t, value=0.0):
    """model.py:307-314, per-entry."""
    b, s, ratio, _ = t.size()
    d = t.size(3) // 2
    new_t = t.new_full((b, s, 2 * ratio, d), value)
    new_t[:, :, ratio:] = t[:, :, :, d:]
    new_t[:, 1:, :ratio] = t[:, :-1, :, :d]
    return new_t


def ref_rms_norm(x, weight, eps):
    """model.py:183-196."""
    dtype = x.dtype
    xf = x.float()
    var = xf.square().mean(-1, keepdim=True)
    xf = xf * torch.rsqrt(var + eps)
    return (weight.float() * xf).to(dtype)


def ref_apply_rotary_emb(x, freqs_cis):
    """model.py:232-244."""
    y = x
    xc = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
    if xc.ndim == 3:
        fc = freqs_cis.view(1, xc.size(1), xc.size(-1))
    else:
        fc = freqs_cis.view(1, xc.size(1), 1, xc.size(-1))
    xc = torch.view_as_real(xc * fc).flatten(-2)
    y.copy_(xc)
    return y


def ref_hadamard(x, scale=None):
    """model.py:247-251 — Walsh-Hadamard, n^-0.5."""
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


def ref_act_quant_sim(x, block_size=64):
    """kernel.py:40-102, round_scale=True, inplace=True."""
    N = x.size(-1)
    assert N % block_size == 0
    orig_shape = x.shape
    x_flat = x.reshape(-1, N).float()
    M = x_flat.size(0)
    nb = N // block_size
    xb = x_flat.reshape(M, nb, block_size)
    amax = xb.abs().amax(dim=-1, keepdim=True)
    amax = torch.clamp(amax, min=1e-4)
    scale = torch.pow(2.0, torch.ceil(torch.log2(amax / 448.0)))
    q = (xb / scale).clamp(-448.0, 448.0)
    q = q.to(torch.float8_e4m3fn).to(torch.float32)
    dq = q * scale
    return dq.reshape(orig_shape).to(x.dtype)


def ref_fp4_act_quant_sim(x, block_size=32):
    """kernel.py:128-183, inplace=True."""
    N = x.size(-1)
    assert N % block_size == 0
    orig_shape = x.shape
    x_flat = x.reshape(-1, N).float()
    M = x_flat.size(0)
    nb = N // block_size
    xb = x_flat.reshape(M, nb, block_size)
    amax = xb.abs().amax(dim=-1, keepdim=True)
    amax = torch.clamp(amax, min=6.0 * (2.0 ** -126))
    scale = torch.pow(2.0, torch.ceil(torch.log2(amax / 6.0)))
    q = (xb / scale).clamp(-6.0, 6.0)
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
         0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
    )
    diffs = (q.unsqueeze(-1) - lut).abs()
    idx = diffs.argmin(dim=-1)
    q_r = lut[idx]
    dq = q_r * scale
    return dq.reshape(orig_shape).to(x.dtype)


def ref_compressor_forward(
    x, start_pos, *,
    wkv_w, wgate_w, ape, norm_weight,
    kv_state, score_state, kv_cache_out, freqs_cis,
    compress_ratio, head_dim=512, rope_head_dim=64,
    rotate=False, norm_eps=1e-6,
):
    """Slow per-entry transcription of model.py:316-377.

    Written to be obviously correct: each step follows the reference line by
    line, with no vectorisation tricks.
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
        offset = ratio if overlap else 0

        if overlap and cutoff >= ratio:
            kv_state[:bsz, :ratio] = kv[:, cutoff - ratio : cutoff]
            score_state[:bsz, :ratio] = score[:, cutoff - ratio : cutoff] + ape

        if remainder > 0:
            kv, kv_state[:bsz, offset : offset + remainder] = kv.split(
                [cutoff, remainder], dim=1
            )
            score_state[:bsz, offset : offset + remainder] = (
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
    ref_apply_rotary_emb(kv[..., -rd:], fc)

    if rotate:
        kv = ref_hadamard(kv, scale=kv.size(-1) ** -0.5)
        kv_q = ref_fp4_act_quant_sim(kv.contiguous(), 32)
        kv = kv_q
    else:
        nope = kv[..., :-rd]
        nope_q = ref_act_quant_sim(nope.contiguous(), 64)
        kv = torch.cat([nope_q, kv[..., -rd:]], dim=-1)

    if start_pos == 0:
        kv_cache_out[:bsz, : seqlen // ratio] = kv
    else:
        kv_cache_out[:bsz, start_pos // ratio] = kv.squeeze(1)

    return kv


# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------

def make_freqs_cis(rd, seqlen, theta=160000.0):
    """Compressor freqs_cis (compress_rope_theta=160000)."""
    freqs = 1.0 / (theta ** (torch.arange(0, rd, 2, dtype=torch.float32) / rd))
    t = torch.arange(seqlen, dtype=torch.float32)
    freqs = torch.outer(t, freqs)
    return torch.polar(torch.ones_like(freqs), freqs)


def make_params(ratio, head_dim, dim, bsz, max_seq, coff=None):
    """Build random parameters and state buffers for the compressor."""
    if coff is None:
        coff = 1 + (1 if ratio == 4 else 0)
    torch.manual_seed(42)
    wkv_w = torch.randn(coff * head_dim, dim, dtype=torch.float32) * 0.02
    wgate_w = torch.randn(coff * head_dim, dim, dtype=torch.float32) * 0.02
    ape = torch.randn(ratio, coff * head_dim, dtype=torch.float32) * 0.01
    norm_weight = torch.ones(head_dim, dtype=torch.float32) + torch.randn(head_dim, dtype=torch.float32) * 0.01
    kv_state = torch.zeros(bsz, coff * ratio, coff * head_dim, dtype=torch.float32)
    score_state = torch.full(
        (bsz, coff * ratio, coff * head_dim), float("-inf"), dtype=torch.float32
    )
    kv_cache = torch.zeros(bsz, max_seq // ratio, head_dim, dtype=torch.float32)
    return wkv_w, wgate_w, ape, norm_weight, kv_state, score_state, kv_cache


def call_both(x, start_pos, ratio, head_dim, rotate, *,
              wkv_w, wgate_w, ape, norm_weight, freqs_cis, max_seq):
    """Call both fast and slow paths with independent state copies."""
    bsz = x.size(0)
    coff = 1 + (1 if ratio == 4 else 0)
    rd = ROPE_HEAD_DIM if head_dim == HEAD_DIM else head_dim // 8

    # Fast path
    ks_f = torch.zeros(bsz, coff * ratio, coff * head_dim, dtype=torch.float32)
    ss_f = torch.full(
        (bsz, coff * ratio, coff * head_dim), float("-inf"), dtype=torch.float32
    )
    kc_f = torch.zeros(bsz, max_seq // ratio, head_dim, dtype=torch.float32)
    out_f = compressor_forward(
        x, start_pos, wkv_w=wkv_w, wgate_w=wgate_w, ape=ape,
        norm_weight=norm_weight, kv_state=ks_f, score_state=ss_f,
        kv_cache_out=kc_f, freqs_cis=freqs_cis,
        compress_ratio=ratio, head_dim=head_dim, rope_head_dim=rd,
        rotate=rotate, norm_eps=NORM_EPS,
    )

    # Slow path (independent state)
    ks_s = torch.zeros(bsz, coff * ratio, coff * head_dim, dtype=torch.float32)
    ss_s = torch.full(
        (bsz, coff * ratio, coff * head_dim), float("-inf"), dtype=torch.float32
    )
    kc_s = torch.zeros(bsz, max_seq // ratio, head_dim, dtype=torch.float32)
    out_s = ref_compressor_forward(
        x, start_pos, wkv_w=wkv_w, wgate_w=wgate_w, ape=ape,
        norm_weight=norm_weight, kv_state=ks_s, score_state=ss_s,
        kv_cache_out=kc_s, freqs_cis=freqs_cis,
        compress_ratio=ratio, head_dim=head_dim, rope_head_dim=rd,
        rotate=rotate, norm_eps=NORM_EPS,
    )
    return out_f, out_s, kc_f, kc_s


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestOverlapTransform(unittest.TestCase):
    """overlap_transform — model.py:307-314."""

    def test_matches_reference_shape_and_values(self):
        torch.manual_seed(0)
        b, s, ratio, d = 2, 5, 4, 32
        t = torch.randn(b, s, ratio, 2 * d, dtype=torch.float32)
        ours = overlap_transform(t, 0.0)
        theirs = ref_overlap_transform(t, 0.0)
        self.assertEqual(tuple(ours.shape), (b, s, 2 * ratio, d))
        self.assertTrue(torch.equal(ours, theirs))

    def test_score_fill_is_neg_inf(self):
        t = torch.randn(1, 3, 4, 64, dtype=torch.float32)
        ours = overlap_transform(t, float("-inf"))
        theirs = ref_overlap_transform(t, float("-inf"))
        self.assertTrue(torch.equal(ours, theirs))
        # Position 0, first-half slots should be -inf
        self.assertTrue(torch.all(ours[0, 0, :4] == float("-inf")))


class TestPrefillDecodeParity(unittest.TestCase):
    """(a) Fast path vs slow per-entry loop, all combos."""

    def _run_combo(self, ratio, rotate, seqlen, bsz=2):
        overlap = ratio == 4
        coff = 1 + (1 if overlap else 0)
        max_seq = max(seqlen, 512)
        torch.manual_seed(42)
        wkv_w = torch.randn(coff * HEAD_DIM, DIM, dtype=torch.float32) * 0.02
        wgate_w = torch.randn(coff * HEAD_DIM, DIM, dtype=torch.float32) * 0.02
        ape = torch.randn(ratio, coff * HEAD_DIM, dtype=torch.float32) * 0.01
        norm_weight = torch.ones(HEAD_DIM, dtype=torch.float32) * 1.0
        freqs_cis = make_freqs_cis(ROPE_HEAD_DIM, max_seq)

        x = torch.randn(bsz, seqlen, DIM, dtype=torch.float32) * 0.1

        out_f, out_s, kc_f, kc_s = call_both(
            x, 0, ratio, HEAD_DIM, rotate,
            wkv_w=wkv_w, wgate_w=wgate_w, ape=ape,
            norm_weight=norm_weight, freqs_cis=freqs_cis, max_seq=max_seq,
        )
        if out_f is None:
            self.assertIsNone(out_s)
            return
        self.assertIsNotNone(out_s)
        self.assertLess(
            (out_f - out_s).abs().max().item(), TOL,
            f"ratio={ratio} rotate={rotate} seqlen={seqlen}: "
            f"max diff {(out_f - out_s).abs().max().item()}",
        )
        self.assertLess(
            (kc_f - kc_s).abs().max().item(), TOL,
            f"kv_cache mismatch: ratio={ratio} rotate={rotate} seqlen={seqlen}",
        )

    def test_ratio4_overlap_prefill(self):
        for rotate in [False, True]:
            for seqlen in [8, 12, 16, 20]:
                self._run_combo(4, rotate, seqlen)

    def test_ratio128_nonoverlap_prefill(self):
        for rotate in [False, True]:
            for seqlen in [128, 256, 384]:
                self._run_combo(128, rotate, seqlen)

    def test_ratio4_overlap_decode(self):
        """Decode: feed tokens one at a time from start_pos=3 to a boundary."""
        ratio = 4
        overlap = True
        coff = 2
        bsz = 2
        max_seq = 64
        torch.manual_seed(42)
        wkv_w = torch.randn(coff * HEAD_DIM, DIM, dtype=torch.float32) * 0.02
        wgate_w = torch.randn(coff * HEAD_DIM, DIM, dtype=torch.float32) * 0.02
        ape = torch.randn(ratio, coff * HEAD_DIM, dtype=torch.float32) * 0.01
        norm_weight = torch.ones(HEAD_DIM, dtype=torch.float32) * 1.0
        freqs_cis = make_freqs_cis(ROPE_HEAD_DIM, max_seq)

        for rotate in [False, True]:
            for start in [3, 7, 11]:
                x = torch.randn(bsz, 1, DIM, dtype=torch.float32) * 0.1
                out_f, out_s, kc_f, kc_s = call_both(
                    x, start, ratio, HEAD_DIM, rotate,
                    wkv_w=wkv_w, wgate_w=wgate_w, ape=ape,
                    norm_weight=norm_weight, freqs_cis=freqs_cis, max_seq=max_seq,
                )
                if out_f is None:
                    self.assertIsNone(out_s)
                else:
                    self.assertIsNotNone(out_s)
                    self.assertLess(
                        (out_f - out_s).abs().max().item(), TOL,
                        f"decode ratio=4 rotate={rotate} start={start}",
                    )
                    self.assertLess(
                        (kc_f - kc_s).abs().max().item(), TOL,
                        f"decode kv_cache ratio=4 rotate={rotate} start={start}",
                    )

    def test_ratio128_nonoverlap_decode(self):
        """Decode at ratio 128: boundary at start_pos=127."""
        ratio = 128
        coff = 1
        bsz = 2
        max_seq = 256
        torch.manual_seed(42)
        wkv_w = torch.randn(coff * HEAD_DIM, DIM, dtype=torch.float32) * 0.02
        wgate_w = torch.randn(coff * HEAD_DIM, DIM, dtype=torch.float32) * 0.02
        ape = torch.randn(ratio, coff * HEAD_DIM, dtype=torch.float32) * 0.01
        norm_weight = torch.ones(HEAD_DIM, dtype=torch.float32) * 1.0
        freqs_cis = make_freqs_cis(ROPE_HEAD_DIM, max_seq)

        for rotate in [False, True]:
            for start in [127, 255]:
                x = torch.randn(bsz, 1, DIM, dtype=torch.float32) * 0.1
                out_f, out_s, kc_f, kc_s = call_both(
                    x, start, ratio, HEAD_DIM, rotate,
                    wkv_w=wkv_w, wgate_w=wgate_w, ape=ape,
                    norm_weight=norm_weight, freqs_cis=freqs_cis, max_seq=max_seq,
                )
                if out_f is None:
                    self.assertIsNone(out_s)
                else:
                    self.assertIsNotNone(out_s)
                    self.assertLess(
                        (out_f - out_s).abs().max().item(), TOL,
                        f"decode ratio=128 rotate={rotate} start={start}",
                    )


class TestDecodeSequence(unittest.TestCase):
    """(b) 257 tokens one-at-a-time == prefill of the same 257."""

    def test_257_decode_equals_prefill(self):
        ratio = 4
        overlap = True
        coff = 2
        bsz = 1
        seqlen = 257
        max_seq = 512
        torch.manual_seed(42)
        wkv_w = torch.randn(coff * HEAD_DIM, DIM, dtype=torch.float32) * 0.02
        wgate_w = torch.randn(coff * HEAD_DIM, DIM, dtype=torch.float32) * 0.02
        ape = torch.randn(ratio, coff * HEAD_DIM, dtype=torch.float32) * 0.01
        norm_weight = torch.ones(HEAD_DIM, dtype=torch.float32) * 1.0
        freqs_cis = make_freqs_cis(ROPE_HEAD_DIM, max_seq)

        x_all = torch.randn(bsz, seqlen, DIM, dtype=torch.float32) * 0.1

        # --- Prefill of all 257 ---
        ks_p = torch.zeros(bsz, coff * ratio, coff * HEAD_DIM, dtype=torch.float32)
        ss_p = torch.full(
            (bsz, coff * ratio, coff * HEAD_DIM), float("-inf"), dtype=torch.float32
        )
        kc_p = torch.zeros(bsz, max_seq // ratio, HEAD_DIM, dtype=torch.float32)
        compressor_forward(
            x_all, 0, wkv_w=wkv_w, wgate_w=wgate_w, ape=ape,
            norm_weight=norm_weight, kv_state=ks_p, score_state=ss_p,
            kv_cache_out=kc_p, freqs_cis=freqs_cis,
            compress_ratio=ratio, head_dim=HEAD_DIM, rope_head_dim=ROPE_HEAD_DIM,
            rotate=False, norm_eps=NORM_EPS,
        )

        # --- Decode: tokens one at a time ---
        # The prefill already consumed start_pos=0..256. We need to replicate
        # the SAME sequence of compressions. The prefill with seqlen=257 at
        # start_pos=0 compresses positions 0..256 into 64 entries (cutoff=256,
        # remainder=1). The decode path starts at start_pos=0 and feeds 1
        # token at a time.
        #
        # But decode starts with start_pos>0. So we first do a prefill of
        # the first token (start_pos=0, seqlen=1 — no compression), then
        # decode the rest. The compressed entries should match the prefill's
        # first 64 entries (positions 0..255), since 257 = 64*4 + 1.
        ks_d = torch.zeros(bsz, coff * ratio, coff * HEAD_DIM, dtype=torch.float32)
        ss_d = torch.full(
            (bsz, coff * ratio, coff * HEAD_DIM), float("-inf"), dtype=torch.float32
        )
        kc_d = torch.zeros(bsz, max_seq // ratio, HEAD_DIM, dtype=torch.float32)

        # Token 0: prefill with seqlen=1 (no compression, remainder=1)
        compressor_forward(
            x_all[:, :1], 0, wkv_w=wkv_w, wgate_w=wgate_w, ape=ape,
            norm_weight=norm_weight, kv_state=ks_d, score_state=ss_d,
            kv_cache_out=kc_d, freqs_cis=freqs_cis,
            compress_ratio=ratio, head_dim=HEAD_DIM, rope_head_dim=ROPE_HEAD_DIM,
            rotate=False, norm_eps=NORM_EPS,
        )

        # Tokens 1..256: decode one at a time
        for i in range(1, seqlen):
            compressor_forward(
                x_all[:, i : i + 1], i, wkv_w=wkv_w, wgate_w=wgate_w, ape=ape,
                norm_weight=norm_weight, kv_state=ks_d, score_state=ss_d,
                kv_cache_out=kc_d, freqs_cis=freqs_cis,
                compress_ratio=ratio, head_dim=HEAD_DIM, rope_head_dim=ROPE_HEAD_DIM,
                rotate=False, norm_eps=NORM_EPS,
            )

        # The prefill compressed 256 tokens (cutoff=256) into 64 entries.
        # The decode compressed 257 tokens but the first token was a prefill
        # of seqlen=1 (remainder=1, stored in state), then 256 decode steps.
        # Compressions happen at start_pos=3,7,11,...,255 → 64 entries.
        n_compressed = 256 // ratio  # 64
        self.assertLess(
            (kc_p[:bsz, :n_compressed] - kc_d[:bsz, :n_compressed]).abs().max().item(),
            TOL,
            f"decode vs prefill kv_cache mismatch: "
            f"max diff {(kc_p[:bsz, :n_compressed] - kc_d[:bsz, :n_compressed]).abs().max().item()}",
        )


class TestRemainderAndNone(unittest.TestCase):
    """(c) Remainder-cutoff and None-when-not-boundary cases."""

    def test_none_when_seqlen_below_ratio(self):
        """Prefill with seqlen < ratio → should_compress=False → None."""
        ratio = 4
        coff = 2
        bsz = 1
        max_seq = 64
        torch.manual_seed(42)
        wkv_w = torch.randn(coff * HEAD_DIM, DIM, dtype=torch.float32) * 0.02
        wgate_w = torch.randn(coff * HEAD_DIM, DIM, dtype=torch.float32) * 0.02
        ape = torch.randn(ratio, coff * HEAD_DIM, dtype=torch.float32) * 0.01
        norm_weight = torch.ones(HEAD_DIM, dtype=torch.float32)
        freqs_cis = make_freqs_cis(ROPE_HEAD_DIM, max_seq)
        x = torch.randn(bsz, 3, DIM, dtype=torch.float32) * 0.1  # seqlen=3 < ratio=4

        ks = torch.zeros(bsz, coff * ratio, coff * HEAD_DIM, dtype=torch.float32)
        ss = torch.full(
            (bsz, coff * ratio, coff * HEAD_DIM), float("-inf"), dtype=torch.float32
        )
        kc = torch.zeros(bsz, max_seq // ratio, HEAD_DIM, dtype=torch.float32)
        out = compressor_forward(
            x, 0, wkv_w=wkv_w, wgate_w=wgate_w, ape=ape,
            norm_weight=norm_weight, kv_state=ks, score_state=ss,
            kv_cache_out=kc, freqs_cis=freqs_cis,
            compress_ratio=ratio, head_dim=HEAD_DIM, rope_head_dim=ROPE_HEAD_DIM,
            rotate=False, norm_eps=NORM_EPS,
        )
        self.assertIsNone(out)
        # Remainder=3 should be stored in state (offset=ratio for overlap)
        # The first 3 positions of the overlap state's second half should be set
        self.assertFalse(torch.all(ks[:bsz, ratio : ratio + 3] == 0))

    def test_none_when_not_at_decode_boundary(self):
        """Decode at start_pos where (start_pos+1)%ratio != 0 → None."""
        ratio = 4
        coff = 2
        bsz = 1
        max_seq = 64
        torch.manual_seed(42)
        wkv_w = torch.randn(coff * HEAD_DIM, DIM, dtype=torch.float32) * 0.02
        wgate_w = torch.randn(coff * HEAD_DIM, DIM, dtype=torch.float32) * 0.02
        ape = torch.randn(ratio, coff * HEAD_DIM, dtype=torch.float32) * 0.01
        norm_weight = torch.ones(HEAD_DIM, dtype=torch.float32)
        freqs_cis = make_freqs_cis(ROPE_HEAD_DIM, max_seq)
        x = torch.randn(bsz, 1, DIM, dtype=torch.float32) * 0.1

        ks = torch.zeros(bsz, coff * ratio, coff * HEAD_DIM, dtype=torch.float32)
        ss = torch.full(
            (bsz, coff * ratio, coff * HEAD_DIM), float("-inf"), dtype=torch.float32
        )
        kc = torch.zeros(bsz, max_seq // ratio, HEAD_DIM, dtype=torch.float32)

        # start_pos=4: (4+1)%4 = 1 ≠ 0 → None
        out = compressor_forward(
            x, 4, wkv_w=wkv_w, wgate_w=wgate_w, ape=ape,
            norm_weight=norm_weight, kv_state=ks, score_state=ss,
            kv_cache_out=kc, freqs_cis=freqs_cis,
            compress_ratio=ratio, head_dim=HEAD_DIM, rope_head_dim=ROPE_HEAD_DIM,
            rotate=False, norm_eps=NORM_EPS,
        )
        self.assertIsNone(out)

    def test_remainder_cutoff_prefill(self):
        """Prefill with remainder: cutoff tokens compressed, remainder stored."""
        ratio = 4
        coff = 2
        bsz = 1
        max_seq = 64
        torch.manual_seed(42)
        wkv_w = torch.randn(coff * HEAD_DIM, DIM, dtype=torch.float32) * 0.02
        wgate_w = torch.randn(coff * HEAD_DIM, DIM, dtype=torch.float32) * 0.02
        ape = torch.randn(ratio, coff * HEAD_DIM, dtype=torch.float32) * 0.01
        norm_weight = torch.ones(HEAD_DIM, dtype=torch.float32)
        freqs_cis = make_freqs_cis(ROPE_HEAD_DIM, max_seq)
        # seqlen=10: cutoff=8, remainder=2 → 2 compressed entries
        x = torch.randn(bsz, 10, DIM, dtype=torch.float32) * 0.1

        ks = torch.zeros(bsz, coff * ratio, coff * HEAD_DIM, dtype=torch.float32)
        ss = torch.full(
            (bsz, coff * ratio, coff * HEAD_DIM), float("-inf"), dtype=torch.float32
        )
        kc = torch.zeros(bsz, max_seq // ratio, HEAD_DIM, dtype=torch.float32)
        out = compressor_forward(
            x, 0, wkv_w=wkv_w, wgate_w=wgate_w, ape=ape,
            norm_weight=norm_weight, kv_state=ks, score_state=ss,
            kv_cache_out=kc, freqs_cis=freqs_cis,
            compress_ratio=ratio, head_dim=HEAD_DIM, rope_head_dim=ROPE_HEAD_DIM,
            rotate=False, norm_eps=NORM_EPS,
        )
        self.assertIsNotNone(out)
        self.assertEqual(out.shape, (bsz, 2, HEAD_DIM))  # 10//4=2 compressed
        # Remainder=2 stored in state at offset=ratio (overlap)
        # kv_cache should have 2 entries
        self.assertFalse(torch.all(kc[:bsz, :2] == 0))
        # Entries beyond 2 should be zero
        self.assertTrue(torch.all(kc[:bsz, 2:] == 0))

    def test_nonoverlap_none_when_below_ratio(self):
        """Non-overlap, seqlen < 128 → None."""
        ratio = 128
        coff = 1
        bsz = 1
        max_seq = 256
        torch.manual_seed(42)
        wkv_w = torch.randn(coff * HEAD_DIM, DIM, dtype=torch.float32) * 0.02
        wgate_w = torch.randn(coff * HEAD_DIM, DIM, dtype=torch.float32) * 0.02
        ape = torch.randn(ratio, coff * HEAD_DIM, dtype=torch.float32) * 0.01
        norm_weight = torch.ones(HEAD_DIM, dtype=torch.float32)
        freqs_cis = make_freqs_cis(ROPE_HEAD_DIM, max_seq)
        x = torch.randn(bsz, 100, DIM, dtype=torch.float32) * 0.1

        ks = torch.zeros(bsz, coff * ratio, coff * HEAD_DIM, dtype=torch.float32)
        ss = torch.full(
            (bsz, coff * ratio, coff * HEAD_DIM), float("-inf"), dtype=torch.float32
        )
        kc = torch.zeros(bsz, max_seq // ratio, HEAD_DIM, dtype=torch.float32)
        out = compressor_forward(
            x, 0, wkv_w=wkv_w, wgate_w=wgate_w, ape=ape,
            norm_weight=norm_weight, kv_state=ks, score_state=ss,
            kv_cache_out=kc, freqs_cis=freqs_cis,
            compress_ratio=ratio, head_dim=HEAD_DIM, rope_head_dim=ROPE_HEAD_DIM,
            rotate=False, norm_eps=NORM_EPS,
        )
        self.assertIsNone(out)


class TestTritonFileImports(unittest.TestCase):
    """The Triton file parses and imports (no CUDA side effects)."""

    def test_import_does_not_touch_cuda(self):
        """Importing v4_compress_triton on CPU must not raise and must not
        import triton at module scope."""
        import importlib
        import tnd.kernels.v4_compress_triton as mod
        importlib.reload(mod)
        # The module should expose the availability check
        self.assertTrue(callable(mod.compress_triton_available))
        # On a CPU-only box, this should return False, not raise
        self.assertFalse(mod.compress_triton_available())

    def test_triton_module_has_no_triton_at_scope(self):
        """``import triton`` must not appear at module scope."""
        import sys
        # Remove any prior triton import state
        had_triton = "triton" in sys.modules
        import tnd.kernels.v4_compress_triton as mod
        if not had_triton and "triton" in sys.modules:
            # If triton got imported, it wasn't by us — check the module
            # source doesn't have a top-level import
            import inspect
            src = inspect.getsource(mod)
            # The only triton imports should be inside functions
            lines = src.split("\n")
            for line in lines:
                stripped = line.lstrip()
                if stripped.startswith("import triton") or stripped.startswith("from triton"):
                    # Must be indented (inside a function)
                    if line == stripped:
                        self.fail(f"triton imported at module scope: {line}")


if __name__ == "__main__":
    unittest.main()
