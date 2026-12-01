"""DeepSeek-V4 attention math — torch functional path (W5a).

Transcribes ``Attention.forward`` (``inference/model.py:484-543``) as a
functional op ``v4_attention_forward`` and a thin ``DeepseekV4Attention``
``nn.Module`` that mirrors the reference's parameter names.

The heavy primitives are NOT re-transcribed here — they are consumed from the
GREEN W0/W1/W4 modules:

  - ``compressor_forward``        — ``tnd.kernels.v4_compress``
  - ``window_topk_idxs``          \
  - ``compress_topk_idxs``         |  ``tnd.kernels.v4_sparse_attn``
  - ``sparse_attn_ref``           /
  - ``indexer_forward``           — ``tnd.kernels.v4_index``

What this module *does* own:

  - ``precompute_freqs_cis``  — YaRN-scaled rotary table (model.py:200-229).
  - ``apply_rotary_emb``      — in-place RoPE with ``inverse=True`` support
                                (model.py:232-244, the inverse path at :534).
  - ``v4_attention_forward``  — the full attention math in reference order.
  - ``DeepseekV4Attention``   — ``nn.Module`` wrapper with reference param names.

CPU-only, fp32. No CUDA import anywhere at module scope.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from tnd.kernels.v4_compress import (
    compressor_forward,
    _act_quant_sim,
    _rms_norm,
    _FP8_BLOCK,
)
from tnd.kernels.v4_sparse_attn import (
    window_topk_idxs,
    compress_topk_idxs,
    sparse_attn_ref,
)
from tnd.kernels.v4_index import indexer_forward

__all__ = [
    "precompute_freqs_cis",
    "apply_rotary_emb",
    "v4_attention_forward",
    "DeepseekV4Attention",
]


# ---------------------------------------------------------------------------
# precompute_freqs_cis — model.py:200-229
# ---------------------------------------------------------------------------

def precompute_freqs_cis(
    dim: int,
    seqlen: int,
    original_seq_len: int,
    base: float,
    factor: float,
    beta_fast: int,
    beta_slow: int,
) -> torch.Tensor:
    """Precompute complex exponentials for RoPE with YaRN scaling.

    When ``original_seq_len > 0`` applies frequency interpolation with a smooth
    linear ramp between ``beta_fast`` and ``beta_slow`` correction ranges
    (model.py:200-229).  When ``original_seq_len == 0`` YaRN is disabled and
    the table uses the plain ``base`` theta (model.py:478-479).
    """
    def _find_correction_dim(num_rotations, dim, base, max_seq_len):
        return dim * math.log(max_seq_len / (num_rotations * 2 * math.pi)) / (
            2 * math.log(base)
        )

    def _find_correction_range(low_rot, high_rot, dim, base, max_seq_len):
        low = math.floor(_find_correction_dim(low_rot, dim, base, max_seq_len))
        high = math.ceil(_find_correction_dim(high_rot, dim, base, max_seq_len))
        return max(low, 0), min(high, dim - 1)

    def _linear_ramp_factor(min_val, max_val, dim):
        if min_val == max_val:
            max_val += 0.001
        linear_func = (torch.arange(dim, dtype=torch.float32) - min_val) / (
            max_val - min_val
        )
        return torch.clamp(linear_func, 0, 1)

    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if original_seq_len > 0:
        low, high = _find_correction_range(
            beta_fast, beta_slow, dim, base, original_seq_len
        )
        smooth = 1 - _linear_ramp_factor(low, high, dim // 2)
        freqs = freqs / factor * (1 - smooth) + freqs * smooth

    t = torch.arange(seqlen, dtype=torch.float32)
    freqs = torch.outer(t, freqs)
    return torch.polar(torch.ones_like(freqs), freqs)


# ---------------------------------------------------------------------------
# apply_rotary_emb — model.py:232-244 (with inverse support for :534)
# ---------------------------------------------------------------------------

def apply_rotary_emb(
    x: torch.Tensor, freqs_cis: torch.Tensor, inverse: bool = False
) -> torch.Tensor:
    """Apply rotary positional embedding in-place (model.py:232-244).

    ``x``: ``[..., rd]`` real.  ``freqs_cis``: ``[..., rd//2]`` complex.
    When ``inverse=True`` the conjugate of ``freqs_cis`` is used (de-rotation,
    model.py:534).  Modifies ``x`` in-place and returns it.
    """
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


# ---------------------------------------------------------------------------
# v4_attention_forward — model.py:484-543
# ---------------------------------------------------------------------------

def v4_attention_forward(
    x: torch.Tensor,
    start_pos: int,
    *,
    # --- config scalars ---
    dim: int,
    n_local_heads: int,
    q_lora_rank: int,
    o_lora_rank: int,
    head_dim: int,
    rope_head_dim: int,
    n_local_groups: int,
    window_size: int,
    compress_ratio: int,
    norm_eps: float,
    softmax_scale: float,
    # --- freqs_cis (precomputed by caller) ---
    freqs_cis: torch.Tensor,
    # --- q path weights ---
    wq_a_w: torch.Tensor,
    q_norm_w: torch.Tensor,
    wq_b_w: torch.Tensor,
    # --- kv path weights ---
    wkv_w: torch.Tensor,
    kv_norm_w: torch.Tensor,
    # --- attn sink ---
    attn_sink: torch.Tensor,
    # --- output projection ---
    wo_a_w: torch.Tensor,
    wo_b_w: torch.Tensor,
    # --- kv cache (caller-owned, modified in-place) ---
    kv_cache: torch.Tensor,
    # --- compressor (only when compress_ratio > 0) ---
    compressor_wkv_w: torch.Tensor | None = None,
    compressor_wgate_w: torch.Tensor | None = None,
    compressor_ape: torch.Tensor | None = None,
    compressor_norm_w: torch.Tensor | None = None,
    compressor_kv_state: torch.Tensor | None = None,
    compressor_score_state: torch.Tensor | None = None,
    # --- indexer (only when compress_ratio == 4) ---
    indexer_wq_b_w: torch.Tensor | None = None,
    indexer_weights_proj_w: torch.Tensor | None = None,
    indexer_comp_wkv_w: torch.Tensor | None = None,
    indexer_comp_wgate_w: torch.Tensor | None = None,
    indexer_comp_ape: torch.Tensor | None = None,
    indexer_comp_norm_w: torch.Tensor | None = None,
    indexer_comp_kv_state: torch.Tensor | None = None,
    indexer_comp_score_state: torch.Tensor | None = None,
    indexer_kv_cache: torch.Tensor | None = None,
    # --- indexer config (only when compress_ratio == 4) ---
    indexer_dim: int = 4096,
    indexer_n_heads: int = 64,
    indexer_head_dim: int = 128,
    indexer_rope_head_dim: int = 64,
    indexer_q_lora_rank: int = 1024,
    indexer_index_topk: int = 512,
    lengths: torch.Tensor | None = None,
) -> torch.Tensor:
    """Functional transcription of ``Attention.forward`` (model.py:484-543).

    Parameters mirror the reference ``Attention`` class.  All weight tensors
    are plain ``[out, in]`` matrices (``F.linear`` convention).  The caller
    owns ``kv_cache``, compressor state, and indexer state — they are modified
    in-place to persist across calls, exactly as the reference does.

    Returns ``x_out``: ``[bsz, seqlen, dim]``.
    """
    bsz, seqlen, _ = x.size()

    # --- model.py:486 — freqs_cis slice ---
    freqs_cis_slice = freqs_cis[start_pos : start_pos + seqlen]
    win = window_size
    ratio = compress_ratio
    rd = rope_head_dim

    # --- model.py:490-494 — compressor kv_cache lazy binding ---
    # In the functional form the caller passes the correct slices directly,
    # so we just compute the kv_cache view for the compressor.
    compressor_kv_cache_view = None
    if ratio:
        compressor_kv_cache_view = kv_cache[:, win:]

    # === q path (model.py:496-499) ===
    # qr = q = q_norm(wq_a(x))                              :496
    qr = F.linear(x, wq_a_w)
    qr = _rms_norm(qr, q_norm_w, norm_eps)

    # q = wq_b(q).unflatten(-1, (n_local_heads, head_dim))  :497
    q = F.linear(qr, wq_b_w)
    q = q.unflatten(-1, (n_local_heads, head_dim))

    # per-head RMS: q *= rsqrt(q.square().mean(-1, keepdim=True) + eps)  :498
    q = q * torch.rsqrt(q.square().mean(-1, keepdim=True) + norm_eps)

    # rope last rope_head_dim                              :499
    apply_rotary_emb(q[..., -rd:], freqs_cis_slice)

    # === kv path (model.py:502-506) ===
    kv = F.linear(x, wkv_w)                                # :502
    kv = _rms_norm(kv, kv_norm_w, norm_eps)               # :503
    apply_rotary_emb(kv[..., -rd:], freqs_cis_slice)      # :504

    # FP8-sim non-rope dims (model.py:506): act_quant(kv[..., :-rd], 64, ...)
    nope = kv[..., :-rd]
    nope_quant = _act_quant_sim(nope.contiguous(), _FP8_BLOCK)
    kv = torch.cat([nope_quant, kv[..., -rd:]], dim=-1)

    # === topk_idxs (model.py:507-515) ===
    topk_idxs = window_topk_idxs(win, bsz, seqlen, start_pos, lengths=lengths)  # :507
    if ratio:
        # model.py:509
        offset = kv.size(1) if start_pos == 0 else win
        if ratio == 4 and indexer_wq_b_w is not None:
            # model.py:510-511 — indexer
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
                lengths=lengths,
            )
        else:
            # model.py:512-513 — compress_topk_idxs
            compress_topk = compress_topk_idxs(ratio, bsz, seqlen, start_pos,
                                               offset, lengths=lengths)
        # model.py:514
        topk_idxs = torch.cat([topk_idxs, compress_topk], dim=-1)
    # model.py:515
    topk_idxs = topk_idxs.int()

    # === compress kv & attn (model.py:517-533) ===
    if start_pos == 0:
        # --- prefill (model.py:518-528) ---
        # window cache split-rotate                              :518-523
        if seqlen <= win:
            kv_cache[:bsz, :seqlen] = kv
        else:
            cutoff = seqlen % win
            part1, part2 = kv[:, -win:].split([win - cutoff, cutoff], dim=1)
            kv_cache[:bsz, cutoff:win] = part1
            kv_cache[:bsz, :cutoff] = part2

        if ratio:
            # model.py:524-526 — compressor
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
                kv = torch.cat([kv, kv_compress], dim=1)   # :526

        # model.py:528
        o = sparse_attn_ref(q, kv, attn_sink, topk_idxs, softmax_scale)
    else:
        # --- decode (model.py:529-533) ---
        kv_cache[:bsz, start_pos % win] = kv.squeeze(1)    # :530

        if ratio:
            # model.py:531-532 — compressor (decode, return value not used for kv)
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

        # model.py:533 — attention against the full cache
        o = sparse_attn_ref(q, kv_cache[:bsz], attn_sink, topk_idxs, softmax_scale)

    # === inverse rope on output (model.py:534) ===
    apply_rotary_emb(o[..., -rd:], freqs_cis_slice, inverse=True)

    # === grouped low-rank output projection (model.py:537-542) ===
    o = o.view(bsz, seqlen, n_local_groups, -1)            # :537
    wo_a = wo_a_w.view(n_local_groups, o_lora_rank, -1)    # :538
    o = torch.einsum("bsgd,grd->bsgr", o, wo_a)            # :541
    x_out = F.linear(o.flatten(2), wo_b_w)                 # :542 (wo_b)
    return x_out


# ---------------------------------------------------------------------------
# DeepseekV4Attention — thin nn.Module mirroring reference param names
# ---------------------------------------------------------------------------

class DeepseekV4Attention(nn.Module):
    """Thin ``nn.Module`` wrapper around ``v4_attention_forward``.

    Parameter names mirror the reference ``Attention`` class
    (model.py:436-482): ``wq_a``, ``q_norm``, ``wq_b``, ``wkv``, ``kv_norm``,
    ``attn_sink``, ``wo_a``, ``wo_b``, ``compressor``, ``indexer``.

    The ``compressor`` and ``indexer`` sub-modules are stored as plain
    ``nn.Parameter`` / ``nn.Linear`` collections so the checkpoint loader can
    remap keys later.  For W5a we only need the forward path to work.
    """

    def __init__(
        self,
        dim: int,
        n_heads: int,
        q_lora_rank: int,
        o_lora_rank: int,
        head_dim: int,
        rope_head_dim: int,
        n_groups: int,
        window_size: int,
        compress_ratio: int,
        norm_eps: float = 1e-6,
        max_batch_size: int = 4,
        max_seq_len: int = 4096,
        # YaRN / rope config
        rope_theta: float = 10000.0,
        compress_rope_theta: float = 40000.0,
        original_seq_len: int = 0,
        rope_factor: float = 40.0,
        beta_fast: int = 32,
        beta_slow: int = 1,
        # indexer config (compress_ratio == 4 only)
        index_n_heads: int = 64,
        index_head_dim: int = 128,
        index_topk: int = 512,
        indexer_q_lora_rank: int = 1024,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.n_local_heads = n_heads  # world_size == 1
        self.q_lora_rank = q_lora_rank
        self.o_lora_rank = o_lora_rank
        self.head_dim = head_dim
        self.rope_head_dim = rope_head_dim
        self.nope_head_dim = head_dim - rope_head_dim
        self.n_groups = n_groups
        self.n_local_groups = n_groups  # world_size == 1
        self.window_size = window_size
        self.compress_ratio = compress_ratio
        self.eps = norm_eps
        self.softmax_scale = head_dim ** -0.5
        # indexer config (used in forward when compress_ratio == 4)
        self._index_n_heads = index_n_heads
        self._index_head_dim = index_head_dim
        self._index_topk = index_topk
        self._indexer_q_lora_rank = indexer_q_lora_rank
        self._indexer_rope_head_dim = min(rope_head_dim, index_head_dim)

        # --- parameters (reference names) ---
        self.attn_sink = nn.Parameter(
            torch.empty(self.n_local_heads, dtype=torch.float32)
        )
        nn.init.zeros_(self.attn_sink)

        self.wq_a = nn.Linear(self.dim, self.q_lora_rank, bias=False)
        self.q_norm = nn.Parameter(torch.ones(self.q_lora_rank, dtype=torch.float32))
        self.wq_b = nn.Linear(self.q_lora_rank, self.n_local_heads * self.head_dim, bias=False)

        self.wkv = nn.Linear(self.dim, self.head_dim, bias=False)
        self.kv_norm = nn.Parameter(torch.ones(self.head_dim, dtype=torch.float32))

        # output projection: grouped low-rank
        in_per_group = (self.n_local_heads * self.head_dim) // self.n_local_groups
        self.wo_a = nn.Linear(in_per_group, self.n_local_groups * self.o_lora_rank, bias=False)
        self.wo_b = nn.Linear(self.n_local_groups * self.o_lora_rank, self.dim, bias=False)

        # --- compressor (ratio > 0) ---
        self.compressor = None
        self._compressor_kv_state = None
        self._compressor_score_state = None
        if self.compress_ratio:
            coff = 1 + (self.compress_ratio == 4)
            # compressor sub-module holds Linears + raw parameters
            self.compressor = nn.Module()
            self.compressor.wkv = nn.Linear(self.dim, coff * self.head_dim, bias=False)
            self.compressor.wgate = nn.Linear(self.dim, coff * self.head_dim, bias=False)
            self.compressor.ape = nn.Parameter(
                torch.zeros(self.compress_ratio, coff * self.head_dim, dtype=torch.float32)
            )
            self.compressor.norm = nn.Parameter(
                torch.ones(self.head_dim, dtype=torch.float32)
            )
            self._compressor_kv_state = torch.zeros(
                max_batch_size, coff * self.compress_ratio, coff * self.head_dim,
                dtype=torch.float32,
            )
            self._compressor_score_state = torch.full(
                (max_batch_size, coff * self.compress_ratio, coff * self.head_dim),
                float("-inf"), dtype=torch.float32,
            )

        # --- indexer (ratio == 4) ---
        self.indexer = None
        self._indexer_comp_kv_state = None
        self._indexer_comp_score_state = None
        self._indexer_kv_cache = None
        if self.compress_ratio == 4:
            i_coff = 2  # overlap always True for ratio==4
            self.indexer = nn.Module()
            self.indexer.wq_b = nn.Linear(self.q_lora_rank, index_n_heads * index_head_dim, bias=False)
            self.indexer.weights_proj = nn.Linear(self.dim, index_n_heads, bias=False)
            # Indexer's own compressor — sub-module named ``compressor`` to
            # match the checkpoint key layout ``indexer.compressor.*`` (the
            # reference's ``Indexer.__init__`` creates ``self.compressor =
            # Compressor(...)``).  The previous ``comp_*`` prefix was a W5a
            # shorthand that diverged from the checkpoint; the loader remap
            # relies on the wrapper names matching the checkpoint names.
            self.indexer.compressor = nn.Module()
            self.indexer.compressor.wkv = nn.Linear(self.dim, i_coff * index_head_dim, bias=False)
            self.indexer.compressor.wgate = nn.Linear(self.dim, i_coff * index_head_dim, bias=False)
            self.indexer.compressor.ape = nn.Parameter(
                torch.zeros(self.compress_ratio, i_coff * index_head_dim, dtype=torch.float32)
            )
            self.indexer.compressor.norm = nn.Parameter(
                torch.ones(index_head_dim, dtype=torch.float32)
            )
            self._indexer_comp_kv_state = torch.zeros(
                max_batch_size, i_coff * self.compress_ratio, i_coff * index_head_dim,
                dtype=torch.float32,
            )
            self._indexer_comp_score_state = torch.full(
                (max_batch_size, i_coff * self.compress_ratio, i_coff * index_head_dim),
                float("-inf"), dtype=torch.float32,
            )
            self._indexer_kv_cache = torch.zeros(
                max_batch_size, max_seq_len // self.compress_ratio, index_head_dim,
                dtype=torch.float32,
            )

        # --- kv_cache buffer (model.py:473-474) ---
        kv_cache_size = window_size + (
            max_seq_len // self.compress_ratio if self.compress_ratio else 0
        )
        self.register_buffer(
            "kv_cache",
            torch.zeros(max_batch_size, kv_cache_size, self.head_dim),
            persistent=False,
        )

        # --- freqs_cis (model.py:475-482) ---
        if self.compress_ratio:
            orig_len, theta = original_seq_len, compress_rope_theta
        else:
            orig_len, theta = 0, rope_theta
        freqs_cis = precompute_freqs_cis(
            self.rope_head_dim, max_seq_len, orig_len,
            theta, rope_factor, beta_fast, beta_slow,
        )
        self.register_buffer("freqs_cis", freqs_cis, persistent=False)

    def forward(self, x: torch.Tensor, start_pos: int) -> torch.Tensor:
        kwargs = dict(
            dim=self.dim,
            n_local_heads=self.n_local_heads,
            q_lora_rank=self.q_lora_rank,
            o_lora_rank=self.o_lora_rank,
            head_dim=self.head_dim,
            rope_head_dim=self.rope_head_dim,
            n_local_groups=self.n_local_groups,
            window_size=self.window_size,
            compress_ratio=self.compress_ratio,
            norm_eps=self.eps,
            softmax_scale=self.softmax_scale,
            freqs_cis=self.freqs_cis,
            wq_a_w=self.wq_a.weight,
            q_norm_w=self.q_norm,
            wq_b_w=self.wq_b.weight,
            wkv_w=self.wkv.weight,
            kv_norm_w=self.kv_norm,
            attn_sink=self.attn_sink,
            wo_a_w=self.wo_a.weight,
            wo_b_w=self.wo_b.weight,
            kv_cache=self.kv_cache,
        )
        if self.compress_ratio:
            kwargs.update(
                compressor_wkv_w=self.compressor.wkv.weight,
                compressor_wgate_w=self.compressor.wgate.weight,
                compressor_ape=self.compressor.ape,
                compressor_norm_w=self.compressor.norm,
                compressor_kv_state=self._compressor_kv_state,
                compressor_score_state=self._compressor_score_state,
            )
        if self.compress_ratio == 4:
            kwargs.update(
                indexer_wq_b_w=self.indexer.wq_b.weight,
                indexer_weights_proj_w=self.indexer.weights_proj.weight,
                indexer_comp_wkv_w=self.indexer.compressor.wkv.weight,
                indexer_comp_wgate_w=self.indexer.compressor.wgate.weight,
                indexer_dim=self.dim,
                indexer_n_heads=self._index_n_heads,
                indexer_head_dim=self._index_head_dim,
                indexer_rope_head_dim=self._indexer_rope_head_dim,
                indexer_q_lora_rank=self._indexer_q_lora_rank,
                indexer_index_topk=self._index_topk,
                indexer_comp_ape=self.indexer.compressor.ape,
                indexer_comp_norm_w=self.indexer.compressor.norm,
                indexer_comp_kv_state=self._indexer_comp_kv_state,
                indexer_comp_score_state=self._indexer_comp_score_state,
                indexer_kv_cache=self._indexer_kv_cache,
            )
        return v4_attention_forward(x, start_pos, **kwargs)
