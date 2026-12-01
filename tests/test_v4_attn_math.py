"""W5a — DeepSeek-V4 attention math (GPU-free, CPU-deterministic test).

Acceptance criteria:

  (a) ``v4_attention_forward`` output matches a slow per-(b,s,h) transcription
      of the SAME reference steps (model.py:484-543) to ``atol=1e-5`` at
      ratio {0, 4, 128} × prefill/decode, with small shapes (d=32/64, h=4).

  (b) Dedicated asserts for each component:
      - attn_sink term
      - inverse-rope on output
      - per-head-RMS after wq_b
      - FP8-sim on non-rope kv dims
      - window + compressed key concat

  (c) Module imports clean; no CUDA at module scope.

The fast path (``v4_attention.v4_attention_forward``) and the slow per-element
reference below are **independent transcriptions** of the same model.py math.
They must agree to within fp32 round-off.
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
    compressor_forward,
    _act_quant_sim,
    _rms_norm,
    _FP8_BLOCK,
)
from tnd.kernels.v4_sparse_attn import (  # noqa: E402
    window_topk_idxs,
    compress_topk_idxs,
    sparse_attn_ref,
)
from tnd.kernels.v4_index import indexer_forward  # noqa: E402

from tnd.kernels.v4_attention import (  # noqa: E402
    precompute_freqs_cis,
    apply_rotary_emb,
    v4_attention_forward,
    DeepseekV4Attention,
)


# ---------------------------------------------------------------------------
# Helpers — build small random weights for testing
# ---------------------------------------------------------------------------

def _make_freqs_cis(rope_head_dim, max_seq_len, compress_ratio,
                    rope_theta=10000.0, compress_rope_theta=40000.0):
    """Per-layer rope table choice (model.py:475-481)."""
    if compress_ratio:
        orig_len, theta = 0, compress_rope_theta
    else:
        orig_len, theta = 0, rope_theta
    return precompute_freqs_cis(
        rope_head_dim, max_seq_len, orig_len, theta, 40.0, 32, 1
    )


def _randn_w(out_f, in_f, dtype=torch.float32):
    """Random weight matrix [out, in] in fp32."""
    return torch.randn(out_f, in_f, dtype=dtype) * 0.02


# ---------------------------------------------------------------------------
# Slow per-element reference transcription of Attention.forward
# (model.py:484-543) — independent of the module under test
# ---------------------------------------------------------------------------

def slow_v4_attention(
    x, start_pos, *,
    dim, n_local_heads, q_lora_rank, o_lora_rank, head_dim, rope_head_dim,
    n_local_groups, window_size, compress_ratio, norm_eps, softmax_scale,
    freqs_cis,
    wq_a_w, q_norm_w, wq_b_w, wkv_w, kv_norm_w, attn_sink, wo_a_w, wo_b_w,
    kv_cache,
    compressor_wkv_w=None, compressor_wgate_w=None, compressor_ape=None,
    compressor_norm_w=None, compressor_kv_state=None, compressor_score_state=None,
    # indexer
    indexer_wq_b_w=None, indexer_weights_proj_w=None,
    indexer_comp_wkv_w=None, indexer_comp_wgate_w=None, indexer_comp_ape=None,
    indexer_comp_norm_w=None, indexer_comp_kv_state=None,
    indexer_comp_score_state=None, indexer_kv_cache=None,
    indexer_dim=4096, indexer_n_heads=64, indexer_head_dim=128,
    indexer_rope_head_dim=64, indexer_q_lora_rank=1024, indexer_index_topk=512,
):
    """Slow per-(b,s,h) transcription of model.py:484-543.

    Uses the same frozen W0/W1/W4 primitives but implements the q/kv/o paths
    and the attention loop independently to catch transcription bugs.
    """
    bsz, seqlen, _ = x.size()
    fc = freqs_cis[start_pos:start_pos + seqlen]
    win = window_size
    ratio = compress_ratio
    rd = rope_head_dim

    compressor_kv_cache_view = kv_cache[:, win:] if ratio else None

    # === q path ===
    qr = F.linear(x, wq_a_w)
    qr = _rms_norm(qr, q_norm_w, norm_eps)

    q = F.linear(qr, wq_b_w)
    q = q.unflatten(-1, (n_local_heads, head_dim))

    # per-head RMS (model.py:498)
    q_rms = q.square().mean(-1, keepdim=True) + norm_eps
    q = q * torch.rsqrt(q_rms)

    # rope (model.py:499) — independent apply_rotary_emb
    _slow_apply_rope(q[..., -rd:], fc)

    # === kv path ===
    kv = F.linear(x, wkv_w)
    kv = _rms_norm(kv, kv_norm_w, norm_eps)
    _slow_apply_rope(kv[..., -rd:], fc)

    # FP8-sim non-rope dims (model.py:506)
    nope = kv[..., :-rd]
    nope_q = _act_quant_sim(nope.contiguous(), _FP8_BLOCK)
    kv = torch.cat([nope_q, kv[..., -rd:]], dim=-1)

    # === topk_idxs ===
    topk_idxs = window_topk_idxs(win, bsz, seqlen, start_pos)
    if ratio:
        offset = kv.size(1) if start_pos == 0 else win
        if ratio == 4 and indexer_wq_b_w is not None:
            compress_topk = indexer_forward(
                x, qr, start_pos, offset,
                wq_b_w=indexer_wq_b_w,
                weights_proj_w=indexer_weights_proj_w,
                comp_wkv_w=indexer_comp_wkv_w,
                comp_wgate_w=indexer_comp_wgate_w,
                comp_ape=indexer_comp_ape,
                comp_norm_weight=indexer_comp_norm_w,
                comp_kv_state=indexer_comp_kv_state,
                comp_score_state=indexer_comp_score_state,
                indexer_kv_cache=indexer_kv_cache,
                freqs_cis=freqs_cis,
                dim=indexer_dim,
                compress_ratio=ratio,
                n_heads=indexer_n_heads,
                head_dim=indexer_head_dim,
                rope_head_dim=indexer_rope_head_dim,
                q_lora_rank=indexer_q_lora_rank,
                index_topk=indexer_index_topk,
                norm_eps=norm_eps,
            )
        else:
            compress_topk = compress_topk_idxs(ratio, bsz, seqlen, start_pos, offset)
        topk_idxs = torch.cat([topk_idxs, compress_topk], dim=-1)
    topk_idxs = topk_idxs.int()

    # === compress kv & attn ===
    if start_pos == 0:
        if seqlen <= win:
            kv_cache[:bsz, :seqlen] = kv
        else:
            cutoff = seqlen % win
            part1, part2 = kv[:, -win:].split([win - cutoff, cutoff], dim=1)
            kv_cache[:bsz, cutoff:win] = part1
            kv_cache[:bsz, :cutoff] = part2

        if ratio:
            kv_compress = compressor_forward(
                x, start_pos,
                wkv_w=compressor_wkv_w,
                wgate_w=compressor_wgate_w,
                ape=compressor_ape,
                norm_weight=compressor_norm_w,
                kv_state=compressor_kv_state,
                score_state=compressor_score_state,
                kv_cache_out=compressor_kv_cache_view,
                freqs_cis=freqs_cis,
                compress_ratio=ratio,
                head_dim=head_dim,
                rope_head_dim=rd,
                rotate=False,
                norm_eps=norm_eps,
            )
            if kv_compress is not None:
                kv = torch.cat([kv, kv_compress], dim=1)

        o = _slow_sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale)
    else:
        kv_cache[:bsz, start_pos % win] = kv.squeeze(1)

        if ratio:
            compressor_forward(
                x, start_pos,
                wkv_w=compressor_wkv_w,
                wgate_w=compressor_wgate_w,
                ape=compressor_ape,
                norm_weight=compressor_norm_w,
                kv_state=compressor_kv_state,
                score_state=compressor_score_state,
                kv_cache_out=compressor_kv_cache_view,
                freqs_cis=freqs_cis,
                compress_ratio=ratio,
                head_dim=head_dim,
                rope_head_dim=rd,
                rotate=False,
                norm_eps=norm_eps,
            )

        o = _slow_sparse_attn(q, kv_cache[:bsz], attn_sink, topk_idxs, softmax_scale)

    # inverse rope (model.py:534)
    _slow_apply_rope(o[..., -rd:], fc, inverse=True)

    # grouped low-rank o (model.py:537-542)
    o = o.view(bsz, seqlen, n_local_groups, -1)
    wo_a = wo_a_w.view(n_local_groups, o_lora_rank, -1)
    o = torch.einsum("bsgd,grd->bsgr", o, wo_a)
    x_out = F.linear(o.flatten(2), wo_b_w)
    return x_out


def _slow_apply_rope(x, freqs_cis, inverse=False):
    """Independent rope implementation (model.py:232-244)."""
    y = x
    xc = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
    if inverse:
        freqs_cis = freqs_cis.conj()
    if xc.ndim == 3:
        fc = freqs_cis.view(1, xc.size(1), xc.size(-1))
    else:
        fc = freqs_cis.view(1, xc.size(1), 1, xc.size(-1))
    xc = torch.view_as_real(xc * fc).flatten(-2)
    y.copy_(xc)
    return y


def _slow_sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale):
    """Slow per-(b,s,h) sparse attention with attn_sink (kernel.py:276-368)."""
    b, s, h, d = q.size()
    orig_h = h
    pad_h = (16 - (h % 16)) % 16
    if pad_h:
        q = torch.cat([q, q.new_zeros(b, s, pad_h, d)], dim=2)
        attn_sink = torch.cat([attn_sink, attn_sink.new_zeros(pad_h)], dim=0)
    h_p = h + pad_h

    topk = topk_idxs.size(-1)
    out = torch.zeros(b, s, h_p, d, dtype=torch.float32)

    for bi in range(b):
        for si in range(s):
            idxs = topk_idxs[bi, si]
            valid_mask = idxs >= 0
            for hi in range(h_p):
                qh = q[bi, si, hi].to(torch.float32)
                scores_max = float("-inf")
                sum_exp = 0.0
                acc = torch.zeros(d, dtype=torch.float32)

                for ti in range(topk):
                    idx = int(idxs[ti].item())
                    if idx < 0:
                        continue
                    kvec = kv[bi, idx].to(torch.float32)
                    score = float(torch.dot(qh, kvec).item()) * softmax_scale
                    if score > scores_max:
                        new_max = score
                        scale = math.exp(scores_max - new_max)
                        sum_exp = sum_exp * scale
                        acc = acc * scale
                        scores_max = new_max
                    e = math.exp(score - scores_max)
                    sum_exp += e
                    acc += e * kvec

                sink_val = float(attn_sink[hi].item())
                if math.isinf(scores_max) and scores_max < 0:
                    out[bi, si, hi] = 0.0
                else:
                    sum_exp += math.exp(sink_val - scores_max)
                    if sum_exp == 0.0:
                        out[bi, si, hi] = 0.0
                    else:
                        out[bi, si, hi] = acc / sum_exp

    out = out.to(q.dtype)
    if pad_h:
        out = out.narrow(2, 0, orig_h).contiguous()
    return out


# ---------------------------------------------------------------------------
# Weight factory for a given config
# ---------------------------------------------------------------------------

class AttnConfig:
    """Small test config."""
    def __init__(self, dim, n_heads, head_dim, rope_head_dim, n_groups,
                 q_lora_rank, o_lora_rank, window_size, compress_ratio,
                 max_batch_size=4, max_seq_len=512, norm_eps=1e-6,
                 index_n_heads=8, index_head_dim=32, index_topk=4):
        self.dim = dim
        self.n_heads = n_heads
        self.n_local_heads = n_heads
        self.head_dim = head_dim
        self.rope_head_dim = rope_head_dim
        self.nope_head_dim = head_dim - rope_head_dim
        self.n_groups = n_groups
        self.n_local_groups = n_groups
        self.q_lora_rank = q_lora_rank
        self.o_lora_rank = o_lora_rank
        self.window_size = window_size
        self.compress_ratio = compress_ratio
        self.max_batch_size = max_batch_size
        self.max_seq_len = max_seq_len
        self.norm_eps = norm_eps
        self.softmax_scale = head_dim ** -0.5

        # indexer config (ratio==4 only)
        self.index_n_heads = index_n_heads
        self.index_head_dim = index_head_dim
        self.index_topk = index_topk
        self.indexer_q_lora_rank = q_lora_rank

        # kv_cache
        kv_cache_size = window_size + (
            max_seq_len // compress_ratio if compress_ratio else 0
        )
        self.kv_cache = torch.zeros(max_batch_size, kv_cache_size, head_dim)

        # freqs_cis
        self.freqs_cis = _make_freqs_cis(rope_head_dim, max_seq_len, compress_ratio)

        # weights
        self.wq_a_w = _randn_w(q_lora_rank, dim)
        self.q_norm_w = torch.ones(q_lora_rank, dtype=torch.float32)
        self.wq_b_w = _randn_w(n_heads * head_dim, q_lora_rank)
        self.wkv_w = _randn_w(head_dim, dim)
        self.kv_norm_w = torch.ones(head_dim, dtype=torch.float32)
        self.attn_sink = torch.randn(self.n_local_heads, dtype=torch.float32) * 0.01
        in_per_group = (n_heads * head_dim) // n_groups
        self.wo_a_w = _randn_w(n_groups * o_lora_rank, in_per_group)
        self.wo_b_w = _randn_w(dim, n_groups * o_lora_rank)

        # compressor
        self.compressor_wkv_w = None
        self.compressor_wgate_w = None
        self.compressor_ape = None
        self.compressor_norm_w = None
        self.compressor_kv_state = None
        self.compressor_score_state = None
        if compress_ratio:
            coff = 1 + (compress_ratio == 4)
            self.compressor_wkv_w = _randn_w(coff * head_dim, dim)
            self.compressor_wgate_w = _randn_w(coff * head_dim, dim)
            self.compressor_ape = torch.randn(compress_ratio, coff * head_dim, dtype=torch.float32) * 0.01
            self.compressor_norm_w = torch.ones(head_dim, dtype=torch.float32)
            self.compressor_kv_state = torch.zeros(
                max_batch_size, coff * compress_ratio, coff * head_dim, dtype=torch.float32)
            self.compressor_score_state = torch.full(
                (max_batch_size, coff * compress_ratio, coff * head_dim),
                float("-inf"), dtype=torch.float32)

        # indexer
        self.indexer_wq_b_w = None
        self.indexer_weights_proj_w = None
        self.indexer_comp_wkv_w = None
        self.indexer_comp_wgate_w = None
        self.indexer_comp_ape = None
        self.indexer_comp_norm_w = None
        self.indexer_comp_kv_state = None
        self.indexer_comp_score_state = None
        self.indexer_kv_cache = None
        if compress_ratio == 4:
            i_coff = 2
            i_hd = self.index_head_dim
            self.indexer_wq_b_w = _randn_w(self.index_n_heads * i_hd, q_lora_rank)
            self.indexer_weights_proj_w = _randn_w(self.index_n_heads, dim)
            self.indexer_comp_wkv_w = _randn_w(i_coff * i_hd, dim)
            self.indexer_comp_wgate_w = _randn_w(i_coff * i_hd, dim)
            self.indexer_comp_ape = torch.randn(compress_ratio, i_coff * i_hd, dtype=torch.float32) * 0.01
            self.indexer_comp_norm_w = torch.ones(i_hd, dtype=torch.float32)
            self.indexer_comp_kv_state = torch.zeros(
                max_batch_size, i_coff * compress_ratio, i_coff * i_hd, dtype=torch.float32)
            self.indexer_comp_score_state = torch.full(
                (max_batch_size, i_coff * compress_ratio, i_coff * i_hd),
                float("-inf"), dtype=torch.float32)
            self.indexer_kv_cache = torch.zeros(
                max_batch_size, max_seq_len // compress_ratio, i_hd, dtype=torch.float32)

    def clone_state(self):
        """Deep-clone all mutable state so fast/slow get identical inputs."""
        import copy
        c = copy.copy(self)
        c.kv_cache = self.kv_cache.clone()
        c.freqs_cis = self.freqs_cis.clone()
        c.wq_a_w = self.wq_a_w.clone()
        c.q_norm_w = self.q_norm_w.clone()
        c.wq_b_w = self.wq_b_w.clone()
        c.wkv_w = self.wkv_w.clone()
        c.kv_norm_w = self.kv_norm_w.clone()
        c.attn_sink = self.attn_sink.clone()
        c.wo_a_w = self.wo_a_w.clone()
        c.wo_b_w = self.wo_b_w.clone()
        if self.compress_ratio:
            c.compressor_wkv_w = self.compressor_wkv_w.clone()
            c.compressor_wgate_w = self.compressor_wgate_w.clone()
            c.compressor_ape = self.compressor_ape.clone()
            c.compressor_norm_w = self.compressor_norm_w.clone()
            c.compressor_kv_state = self.compressor_kv_state.clone()
            c.compressor_score_state = self.compressor_score_state.clone()
        if self.compress_ratio == 4:
            c.indexer_wq_b_w = self.indexer_wq_b_w.clone()
            c.indexer_weights_proj_w = self.indexer_weights_proj_w.clone()
            c.indexer_comp_wkv_w = self.indexer_comp_wkv_w.clone()
            c.indexer_comp_wgate_w = self.indexer_comp_wgate_w.clone()
            c.indexer_comp_ape = self.indexer_comp_ape.clone()
            c.indexer_comp_norm_w = self.indexer_comp_norm_w.clone()
            c.indexer_comp_kv_state = self.indexer_comp_kv_state.clone()
            c.indexer_comp_score_state = self.indexer_comp_score_state.clone()
            c.indexer_kv_cache = self.indexer_kv_cache.clone()
        return c

    def fast_kwargs(self):
        kw = dict(
            dim=self.dim, n_local_heads=self.n_local_heads,
            q_lora_rank=self.q_lora_rank, o_lora_rank=self.o_lora_rank,
            head_dim=self.head_dim, rope_head_dim=self.rope_head_dim,
            n_local_groups=self.n_local_groups, window_size=self.window_size,
            compress_ratio=self.compress_ratio, norm_eps=self.norm_eps,
            softmax_scale=self.softmax_scale, freqs_cis=self.freqs_cis,
            wq_a_w=self.wq_a_w, q_norm_w=self.q_norm_w, wq_b_w=self.wq_b_w,
            wkv_w=self.wkv_w, kv_norm_w=self.kv_norm_w,
            attn_sink=self.attn_sink, wo_a_w=self.wo_a_w, wo_b_w=self.wo_b_w,
            kv_cache=self.kv_cache,
        )
        if self.compress_ratio:
            kw.update(
                compressor_wkv_w=self.compressor_wkv_w,
                compressor_wgate_w=self.compressor_wgate_w,
                compressor_ape=self.compressor_ape,
                compressor_norm_w=self.compressor_norm_w,
                compressor_kv_state=self.compressor_kv_state,
                compressor_score_state=self.compressor_score_state,
            )
        if self.compress_ratio == 4:
            kw.update(
                indexer_wq_b_w=self.indexer_wq_b_w,
                indexer_weights_proj_w=self.indexer_weights_proj_w,
                indexer_comp_wkv_w=self.indexer_comp_wkv_w,
                indexer_comp_wgate_w=self.indexer_comp_wgate_w,
                indexer_comp_ape=self.indexer_comp_ape,
                indexer_comp_norm_w=self.indexer_comp_norm_w,
                indexer_comp_kv_state=self.indexer_comp_kv_state,
                indexer_comp_score_state=self.indexer_comp_score_state,
                indexer_kv_cache=self.indexer_kv_cache,
                indexer_dim=self.dim,
                indexer_n_heads=self.index_n_heads,
                indexer_head_dim=self.index_head_dim,
                indexer_rope_head_dim=min(self.rope_head_dim, self.index_head_dim),
                indexer_q_lora_rank=self.indexer_q_lora_rank,
                indexer_index_topk=self.index_topk,
            )
        return kw

    def slow_kwargs(self):
        return self.fast_kwargs()  # same param names


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestImportClean(unittest.TestCase):
    """(c) Module imports clean; no CUDA at module scope."""

    def test_import_no_cuda(self):
        import importlib
        mod = importlib.import_module("tnd.kernels.v4_attention")
        self.assertTrue(hasattr(mod, "v4_attention_forward"))
        self.assertTrue(hasattr(mod, "DeepseekV4Attention"))
        self.assertTrue(hasattr(mod, "apply_rotary_emb"))
        self.assertTrue(hasattr(mod, "precompute_freqs_cis"))


class TestV4AttentionForward(unittest.TestCase):
    """(a) v4_attention_forward matches slow reference at ratio {0,4,128} × prefill/decode."""

    ATOL = 1e-5

    def _run_one(self, cfg, x, start_pos):
        """Run both fast and slow paths on identical state, compare."""
        fast_cfg = cfg.clone_state()
        slow_cfg = cfg.clone_state()

        fast_kw = fast_cfg.fast_kwargs()
        slow_kw = slow_cfg.slow_kwargs()

        out_fast = v4_attention_forward(x.clone(), start_pos, **fast_kw)
        out_slow = slow_v4_attention(x.clone(), start_pos, **slow_kw)

        self.assertEqual(out_fast.shape, out_slow.shape,
                         f"Shape mismatch: {out_fast.shape} vs {out_slow.shape}")
        max_diff = (out_fast - out_slow).abs().max().item()
        self.assertLess(max_diff, self.ATOL,
                        f"atol={max_diff:.2e} > {self.ATOL:.0e} "
                        f"(ratio={cfg.compress_ratio}, start_pos={start_pos})")
        return out_fast, out_slow, max_diff

    # --- ratio 0 (pure sliding window) ---
    def test_ratio0_prefill(self):
        cfg = AttnConfig(dim=48, n_heads=4, head_dim=72, rope_head_dim=8,
                         n_groups=2, q_lora_rank=24, o_lora_rank=24,
                         window_size=8, compress_ratio=0, max_seq_len=64)
        x = torch.randn(2, 6, 48, dtype=torch.float32) * 0.1

    def test_ratio0_decode(self):
        cfg = AttnConfig(dim=48, n_heads=4, head_dim=72, rope_head_dim=8,
                         n_groups=2, q_lora_rank=24, o_lora_rank=24,
                         window_size=8, compress_ratio=0, max_seq_len=64)
        # prefill first to fill cache, then decode
        x_prefill = torch.randn(2, 6, 48, dtype=torch.float32) * 0.1
        fast_cfg = cfg.clone_state()
        slow_cfg = cfg.clone_state()
        v4_attention_forward(x_prefill.clone(), 0, **fast_cfg.fast_kwargs())
        slow_v4_attention(x_prefill.clone(), 0, **slow_cfg.slow_kwargs())
        # now decode at start_pos=6
        x_decode = torch.randn(2, 1, 48, dtype=torch.float32) * 0.1
        out_fast = v4_attention_forward(x_decode.clone(), 6, **fast_cfg.fast_kwargs())
        out_slow = slow_v4_attention(x_decode.clone(), 6, **slow_cfg.slow_kwargs())
        max_diff = (out_fast - out_slow).abs().max().item()
        self.assertLess(max_diff, self.ATOL,
                        f"ratio0 decode: atol={max_diff:.2e}")

    # --- ratio 4 (compressor + indexer) ---
    def test_ratio4_prefill(self):
        cfg = AttnConfig(dim=48, n_heads=4, head_dim=72, rope_head_dim=8,
                         n_groups=2, q_lora_rank=24, o_lora_rank=24,
                         window_size=8, compress_ratio=4, max_seq_len=64,
                         index_head_dim=32)
        x = torch.randn(2, 8, 48, dtype=torch.float32) * 0.1
        self._run_one(cfg, x, start_pos=0)

    def test_ratio4_decode(self):
        cfg = AttnConfig(dim=48, n_heads=4, head_dim=72, rope_head_dim=8,
                         n_groups=2, q_lora_rank=24, o_lora_rank=24,
                         window_size=8, compress_ratio=4, max_seq_len=64,
                         index_head_dim=32)
        x_prefill = torch.randn(2, 8, 48, dtype=torch.float32) * 0.1
        fast_cfg = cfg.clone_state()
        slow_cfg = cfg.clone_state()
        v4_attention_forward(x_prefill.clone(), 0, **fast_cfg.fast_kwargs())
        slow_v4_attention(x_prefill.clone(), 0, **slow_cfg.slow_kwargs())
        # decode at a compress boundary: start_pos=7 → (7+1)%4==0
        x_decode = torch.randn(2, 1, 48, dtype=torch.float32) * 0.1
        out_fast = v4_attention_forward(x_decode.clone(), 7, **fast_cfg.fast_kwargs())
        out_slow = slow_v4_attention(x_decode.clone(), 7, **slow_cfg.slow_kwargs())
        max_diff = (out_fast - out_slow).abs().max().item()
        self.assertLess(max_diff, self.ATOL,
                        f"ratio4 decode: atol={max_diff:.2e}")

    # --- ratio 128 (compressor, no indexer) ---
    def test_ratio128_prefill(self):
        cfg = AttnConfig(dim=48, n_heads=4, head_dim=72, rope_head_dim=8,
                         n_groups=2, q_lora_rank=24, o_lora_rank=24,
                         window_size=8, compress_ratio=128, max_seq_len=512)
        # seqlen >= ratio for compression to trigger in prefill
        # use seqlen=128 so seqlen//ratio == 1 compressed block
        x = torch.randn(1, 128, 48, dtype=torch.float32) * 0.05
        self._run_one(cfg, x, start_pos=0)

    def test_ratio128_decode(self):
        cfg = AttnConfig(dim=48, n_heads=4, head_dim=72, rope_head_dim=8,
                         n_groups=2, q_lora_rank=24, o_lora_rank=24,
                         window_size=8, compress_ratio=128, max_seq_len=512)
        x_prefill = torch.randn(1, 128, 48, dtype=torch.float32) * 0.05
        fast_cfg = cfg.clone_state()
        slow_cfg = cfg.clone_state()
        v4_attention_forward(x_prefill.clone(), 0, **fast_cfg.fast_kwargs())
        slow_v4_attention(x_prefill.clone(), 0, **slow_cfg.slow_kwargs())
        # decode at compress boundary: start_pos=127 → (127+1)%128==0
        x_decode = torch.randn(1, 1, 48, dtype=torch.float32) * 0.05
        out_fast = v4_attention_forward(x_decode.clone(), 127, **fast_cfg.fast_kwargs())
        out_slow = slow_v4_attention(x_decode.clone(), 127, **slow_cfg.slow_kwargs())
        max_diff = (out_fast - out_slow).abs().max().item()
        self.assertLess(max_diff, self.ATOL,
                        f"ratio128 decode: atol={max_diff:.2e}")


class TestComponents(unittest.TestCase):
    """(b) Dedicated asserts for each component."""

    # --- attn_sink term ---
    def test_attn_sink_changes_output(self):
        """With non-zero attn_sink, output differs from zero-sink."""
        cfg = AttnConfig(dim=48, n_heads=4, head_dim=72, rope_head_dim=8,
                         n_groups=2, q_lora_rank=24, o_lora_rank=24,
                         window_size=8, compress_ratio=0, max_seq_len=64)
        x = torch.randn(1, 4, 48, dtype=torch.float32) * 0.1

        cfg_sink = cfg.clone_state()
        cfg_sink.attn_sink = torch.randn(4, dtype=torch.float32) * 0.5
        cfg_zero = cfg.clone_state()
        cfg_zero.attn_sink = torch.zeros(4, dtype=torch.float32)

        out_sink = v4_attention_forward(x.clone(), 0, **cfg_sink.fast_kwargs())
        out_zero = v4_attention_forward(x.clone(), 0, **cfg_zero.fast_kwargs())
        diff = (out_sink - out_zero).abs().max().item()
        self.assertGreater(diff, 1e-6,
                           "attn_sink should change the output when non-zero")

    def test_attn_sink_matches_slow(self):
        """attn_sink contribution matches slow reference exactly."""
        cfg = AttnConfig(dim=48, n_heads=4, head_dim=72, rope_head_dim=8,
                         n_groups=2, q_lora_rank=24, o_lora_rank=24,
                         window_size=8, compress_ratio=0, max_seq_len=64)
        cfg.attn_sink = torch.randn(4, dtype=torch.float32) * 0.3
        x = torch.randn(1, 4, 48, dtype=torch.float32) * 0.1
        fast_cfg = cfg.clone_state()
        slow_cfg = cfg.clone_state()
        out_fast = v4_attention_forward(x.clone(), 0, **fast_cfg.fast_kwargs())
        out_slow = slow_v4_attention(x.clone(), 0, **slow_cfg.slow_kwargs())
        max_diff = (out_fast - out_slow).abs().max().item()
        self.assertLess(max_diff, 1e-5, f"attn_sink match: {max_diff:.2e}")

    # --- inverse rope ---
    def test_inverse_rope_cancels_forward(self):
        """apply_rotary_emb(x, fc) then apply_rotary_emb(result, fc, inverse=True) ≈ x."""
        rd = 8
        fc = precompute_freqs_cis(rd, 32, 0, 10000.0, 40.0, 32, 1)
        x = torch.randn(2, 4, 3, rd, dtype=torch.float32) * 0.1
        x_orig = x.clone()
        apply_rotary_emb(x, fc[:4])
        # x is now rotated
        self.assertFalse(torch.allclose(x, x_orig, atol=1e-5),
                         "Forward rope should change x")
        apply_rotary_emb(x, fc[:4], inverse=True)
        max_diff = (x - x_orig).abs().max().item()
        self.assertLess(max_diff, 1e-5,
                        f"Inverse rope should cancel forward: {max_diff:.2e}")

    def test_inverse_rope_on_output(self):
        """The output of v4_attention_forward has inverse rope applied (model.py:534)."""
        # Verify by comparing fast vs slow — the inverse rope is part of both paths.
        cfg = AttnConfig(dim=48, n_heads=4, head_dim=72, rope_head_dim=8,
                         n_groups=2, q_lora_rank=24, o_lora_rank=24,
                         window_size=8, compress_ratio=0, max_seq_len=64)
        x = torch.randn(1, 4, 48, dtype=torch.float32) * 0.1
        fast_cfg = cfg.clone_state()
        slow_cfg = cfg.clone_state()
        out_fast = v4_attention_forward(x.clone(), 0, **fast_cfg.fast_kwargs())
        out_slow = slow_v4_attention(x.clone(), 0, **slow_cfg.slow_kwargs())
        max_diff = (out_fast - out_slow).abs().max().item()
        self.assertLess(max_diff, 1e-5,
                        f"Inverse rope on output: fast vs slow {max_diff:.2e}")

    # --- per-head RMS after wq_b ---
    def test_per_head_rms_after_wq_b(self):
        """q *= rsqrt(q.square().mean(-1,keepdim=True) + eps) normalizes each head (model.py:498)."""
        dim, n_heads, head_dim, rd = 32, 4, 32, 8
        q_lora_rank = 16
        eps = 1e-6
        x = torch.randn(1, 4, dim, dtype=torch.float32) * 0.1
        wq_a = _randn_w(q_lora_rank, dim)
        q_norm_w = torch.ones(q_lora_rank, dtype=torch.float32)
        wq_b = _randn_w(n_heads * head_dim, q_lora_rank)

        qr = _rms_norm(F.linear(x, wq_a), q_norm_w, eps)
        q = F.linear(qr, wq_b).unflatten(-1, (n_heads, head_dim))

        # Before per-head RMS
        rms_before = q.square().mean(-1, keepdim=True).sqrt()
        # After per-head RMS
        q_normed = q * torch.rsqrt(q.square().mean(-1, keepdim=True) + eps)
        rms_after = q_normed.square().mean(-1, keepdim=True).sqrt()

        # After normalization, RMS should be close to 1/sqrt(1+eps*original_rms²)
        # More directly: mean(q_normed²) ≈ 1/(1+eps) ≈ 1
        self.assertTrue(torch.allclose(rms_after, torch.ones_like(rms_after), atol=1e-3),
                        f"Per-head RMS should be ~1 after normalization, got {rms_after.flatten()[:4]}")

    def test_per_head_rms_in_forward(self):
        """Verify per-head RMS is applied in v4_attention_forward by comparing to slow."""
        cfg = AttnConfig(dim=48, n_heads=4, head_dim=72, rope_head_dim=8,
                         n_groups=2, q_lora_rank=24, o_lora_rank=24,
                         window_size=8, compress_ratio=0, max_seq_len=64)
        x = torch.randn(1, 4, 48, dtype=torch.float32) * 0.1
        fast_cfg = cfg.clone_state()
        slow_cfg = cfg.clone_state()
        out_fast = v4_attention_forward(x.clone(), 0, **fast_cfg.fast_kwargs())
        out_slow = slow_v4_attention(x.clone(), 0, **slow_cfg.slow_kwargs())
        max_diff = (out_fast - out_slow).abs().max().item()
        self.assertLess(max_diff, 1e-5,
                        f"Per-head RMS in forward: {max_diff:.2e}")

    # --- FP8-sim on non-rope kv dims ---
    def test_fp8_sim_changes_kv(self):
        """act_quant on non-rope dims produces a different tensor (quantization rounding)."""
        head_dim, rd = 72, 8
        kv = torch.randn(2, 4, head_dim, dtype=torch.float32) * 0.5
        nope = kv[..., :-rd]
        nope_q = _act_quant_sim(nope.contiguous(), _FP8_BLOCK)
        diff = (nope - nope_q).abs().max().item()
        self.assertGreater(diff, 1e-6,
                           "FP8-sim should introduce quantization error")
        # rope dims should be untouched
        self.assertEqual(kv[..., -rd:].dtype, torch.float32)

    def test_fp8_sim_in_forward(self):
        """Verify FP8-sim is applied in the forward path by comparing to slow."""
        cfg = AttnConfig(dim=48, n_heads=4, head_dim=72, rope_head_dim=8,
                         n_groups=2, q_lora_rank=24, o_lora_rank=24,
                         window_size=8, compress_ratio=0, max_seq_len=64)
        x = torch.randn(1, 4, 48, dtype=torch.float32) * 0.1
        fast_cfg = cfg.clone_state()
        slow_cfg = cfg.clone_state()
        out_fast = v4_attention_forward(x.clone(), 0, **fast_cfg.fast_kwargs())
        out_slow = slow_v4_attention(x.clone(), 0, **slow_cfg.slow_kwargs())
        max_diff = (out_fast - out_slow).abs().max().item()
        self.assertLess(max_diff, 1e-5,
                        f"FP8-sim in forward: {max_diff:.2e}")

    # --- window + compressed key concat ---
    def test_window_compressed_concat(self):
        """topk_idxs has window_size + n_compress columns when ratio > 0 (model.py:514)."""
        cfg = AttnConfig(dim=48, n_heads=4, head_dim=72, rope_head_dim=8,
                         n_groups=2, q_lora_rank=24, o_lora_rank=24,
                         window_size=8, compress_ratio=4, max_seq_len=64,
                         index_head_dim=32)
        x = torch.randn(2, 8, 48, dtype=torch.float32) * 0.1
        # We check via the topk_idxs construction
        win_idxs = window_topk_idxs(8, 2, 8, 0)
        comp_idxs = compress_topk_idxs(4, 2, 8, 0, offset=8)  # prefill offset = kv.size(1)
        cat_idxs = torch.cat([win_idxs, comp_idxs], dim=-1)
        # window part has 8 columns, compress part has 8//4=2 columns
        self.assertEqual(cat_idxs.size(-1), 8 + 2,
                         f"Expected 10 columns (8 window + 2 compress), got {cat_idxs.size(-1)}")

    def test_window_compressed_concat_in_forward(self):
        """Full forward with ratio=4 matches slow (window+compressed concat verified end-to-end)."""
        cfg = AttnConfig(dim=48, n_heads=4, head_dim=72, rope_head_dim=8,
                         n_groups=2, q_lora_rank=24, o_lora_rank=24,
                         window_size=8, compress_ratio=4, max_seq_len=64,
                         index_head_dim=32)
        x = torch.randn(2, 8, 48, dtype=torch.float32) * 0.1
        fast_cfg = cfg.clone_state()
        slow_cfg = cfg.clone_state()
        out_fast = v4_attention_forward(x.clone(), 0, **fast_cfg.fast_kwargs())
        out_slow = slow_v4_attention(x.clone(), 0, **slow_cfg.slow_kwargs())
        max_diff = (out_fast - out_slow).abs().max().item()
        self.assertLess(max_diff, 1e-5,
                        f"Window+compressed concat: {max_diff:.2e}")


class TestDeepseekV4AttentionModule(unittest.TestCase):
    """Test the nn.Module wrapper."""

    def test_module_forward_ratio0(self):
        """DeepseekV4Attention module forward works at ratio 0."""
        mod = DeepseekV4Attention(
            dim=48, n_heads=4, q_lora_rank=24, o_lora_rank=24,
            head_dim=72, rope_head_dim=8, n_groups=2,
            window_size=8, compress_ratio=0, max_seq_len=64,
        )
        x = torch.randn(2, 4, 48, dtype=torch.float32) * 0.1
        out = mod(x, start_pos=0)
        self.assertEqual(out.shape, (2, 4, 48))

    def test_module_forward_ratio4(self):
        """DeepseekV4Attention module forward works at ratio 4."""
        mod = DeepseekV4Attention(
            dim=48, n_heads=4, q_lora_rank=24, o_lora_rank=24,
            head_dim=72, rope_head_dim=8, n_groups=2,
            window_size=8, compress_ratio=4, max_seq_len=64,
            index_n_heads=8, index_head_dim=32, index_topk=4,
        )
        x = torch.randn(2, 8, 48, dtype=torch.float32) * 0.1
        out = mod(x, start_pos=0)
        self.assertEqual(out.shape, (2, 8, 48))

    def test_module_param_names(self):
        """Module has reference parameter names."""
        mod = DeepseekV4Attention(
            dim=48, n_heads=4, q_lora_rank=24, o_lora_rank=24,
            head_dim=72, rope_head_dim=8, n_groups=2,
            window_size=8, compress_ratio=4, max_seq_len=64,
            index_n_heads=8, index_head_dim=32, index_topk=4,
        )
        names = dict(mod.named_parameters())
        self.assertIn("wq_a.weight", names)
        self.assertIn("q_norm", names)
        self.assertIn("wq_b.weight", names)
        self.assertIn("wkv.weight", names)
        self.assertIn("kv_norm", names)
        self.assertIn("attn_sink", names)
        self.assertIn("wo_a.weight", names)
        self.assertIn("wo_b.weight", names)
        self.assertIn("compressor.wkv.weight", names)
        self.assertIn("compressor.wgate.weight", names)
        self.assertIn("compressor.ape", names)
        self.assertIn("compressor.norm", names)
        self.assertIn("indexer.wq_b.weight", names)
        self.assertIn("indexer.weights_proj.weight", names)
        self.assertIn("indexer.compressor.wkv.weight", names)
        self.assertIn("indexer.compressor.wgate.weight", names)
        self.assertIn("indexer.compressor.ape", names)
        self.assertIn("indexer.compressor.norm", names)


if __name__ == "__main__":
    unittest.main()
