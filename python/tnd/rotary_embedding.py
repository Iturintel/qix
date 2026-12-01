"""Rotary Position Embedding (RoPE) + scaling-variant factory (A5).

Before this module, ``TndLlamaForCausalLM`` built un-scaled RoPE and ignored
``config.rope_scaling`` entirely — so Llama-3.1 / 3.3 (which ship
``rope_scaling={"rope_type": "llama3", ...}``) silently degraded past ~8K
tokens with no error. This module adds the four HF scaling variants (llama3,
yarn, linear, dynamic) behind a memoized ``get_rope`` factory.

Design, enhanced from vLLM ``vllm/model_executor/layers/rotary_embedding/``
(Apache-2): a base class owns the cos/sin cache build, and each variant
overrides ONLY the freq/cache hooks — the NeoX ``_apply_rotary`` hot path is
untouched, and TND's half-dim *separate* ``cos_cached``/``sin_cached`` layout
is preserved (vLLM concatenates; the math is identical). The factory
fails OPEN to un-scaled RoPE for unknown ``rope_type`` so models without
``rope_scaling`` (TinyLlama, Llama-2) stay bit-identical to the pre-A5 path.
"""

from __future__ import annotations

import math
import os

import torch
import torch.nn as nn

# Resolved once (Triton import + env read are not hot-path work), then latched
# off permanently if the fused kernel ever raises.
_FUSED_ROPE: bool | None = None


def _fused_rope_enabled() -> bool:
    """Fused RoPE is DEFAULT-OFF: it is a measured throughput REGRESSION.

    H100 bracketed A/B (600 req, conc 128, n=512+cp1024, Qwen2.5-7B fp16),
    control run twice around the treatment:

        rope_off_1  3,432 gen tok/s
        rope_on     3,229 gen tok/s   <- -5.5% vs control mean
        rope_off_2  3,405 gen tok/s
        control spread 0.79%  =>  the delta is 7x the noise floor

    It wins 5.6x as an isolated op and collapses 18 launches per layer to 1,
    and is still a net loss in the engine. Two reasons, in order:

    1. Decode is CUDA-graphed, so the launch-count saving was already
       captured -- graphs make those 18 launches nearly free on the host.
    2. This kernel is under-vectorised: at head_dim//2 = 64 lanes with
       num_warps=2 each thread moves ONE fp16 (2-byte accesses), whereas the
       ATen elementwise kernels it replaces vectorise to float4 (8 halves per
       thread). Fusing removed HBM round-trips but moved the remaining bytes
       ~4-8x less efficiently, and that dominates.

    Kept in-tree, off by default, because the fusion is correct (33 parity
    tests) and the fix is known: give each program several heads so a thread
    covers multiple contiguous elements. Re-enable with TND_FUSED_ROPE=1 to
    measure a revised kernel; do NOT flip the default without a fresh
    bracketed A/B on the target arch.
    """
    global _FUSED_ROPE
    if _FUSED_ROPE is None:
        if os.environ.get("TND_FUSED_ROPE", "0") != "1":
            _FUSED_ROPE = False
        else:
            try:
                import triton  # noqa: F401

                from tnd.kernels.triton_kernels import fused_rope  # noqa: F401
                _FUSED_ROPE = True
            except Exception:
                _FUSED_ROPE = False
    return _FUSED_ROPE


def _disable_fused_rope() -> None:
    global _FUSED_ROPE
    _FUSED_ROPE = False


class RotaryEmbedding(nn.Module):
    """Rotary Position Embedding (RoPE), NeoX style.

    Subclasses customize the frequency/cache build via four hooks
    (``_compute_inv_freq``, ``_cache_len``, ``_position_scale``,
    ``_post_scale``); ``forward``/``_apply_rotary`` are shared and unchanged.
    """

    def __init__(self, head_dim: int, max_position: int = 131072, base: float = 10000.0):
        super().__init__()
        self.head_dim = head_dim
        self.max_position = max_position
        self.base = base
        self._build_cache()

    # ---- hooks (overridable by scaling variants) --------------------------
    def _compute_inv_freq(self) -> torch.Tensor:
        """Base inverse frequencies (no scaling)."""
        return 1.0 / (
            self.base ** (
                torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim
            )
        )

    def _cache_len(self) -> int:
        """Number of positions to materialize in the cos/sin cache."""
        return self.max_position

    def _position_scale(self) -> float:
        """Multiplier on the position axis (linear interpolation = 1/factor)."""
        return 1.0

    def _post_scale(self, cos: torch.Tensor, sin: torch.Tensor):
        """Post-scale cos/sin (YaRN attention-temperature mscale)."""
        return cos, sin

    # ---- cache build ------------------------------------------------------
    def _build_cache(self) -> None:
        inv_freq = self._compute_inv_freq()
        t = torch.arange(self._cache_len(), dtype=torch.float32)
        scale = self._position_scale()
        if scale != 1.0:
            t = t * scale
        freqs = torch.outer(t, inv_freq)
        cos = freqs.cos().to(torch.float32)
        sin = freqs.sin().to(torch.float32)
        cos, sin = self._post_scale(cos, sin)
        self.register_buffer("cos_cached", cos, persistent=False)
        self.register_buffer("sin_cached", sin, persistent=False)

    # ---- apply (unchanged from the original inline class) -----------------
    def forward(
        self, q: torch.Tensor, k: torch.Tensor, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply RoPE to query and key.

        Args:
            q: [num_tokens, num_heads, head_dim]
            k: [num_tokens, num_kv_heads, head_dim]
            positions: [num_tokens] position indices.
        """
        # Fused path: one Triton kernel for q and k together, replacing ~18
        # eager launches per layer (2 gathers, 8 muls, 4 add/sub, 2 cats,
        # 2 dtype casts).
        #
        # DEFAULT OFF — measured -5.5% end-to-end on H100 despite winning 5.6x
        # as an isolated op. See _fused_rope_enabled() for the A/B and the
        # two reasons (decode is already CUDA-graphed; this kernel is
        # under-vectorised). Opt in with TND_FUSED_ROPE=1.
        if q.is_cuda and _fused_rope_enabled():
            try:
                from tnd.kernels.triton_kernels import fused_rope
                return fused_rope(
                    q, k,
                    self.cos_cached.to(q.device, non_blocking=True)
                    if self.cos_cached.device != q.device else self.cos_cached,
                    self.sin_cached.to(q.device, non_blocking=True)
                    if self.sin_cached.device != q.device else self.sin_cached,
                    positions,
                )
            except Exception:
                # Any shape/layout/import problem -> eager path below. Disable
                # for the rest of the process so this is not re-attempted per
                # layer per step.
                _disable_fused_rope()

        cos = self.cos_cached[positions].unsqueeze(1)  # [num_tokens, 1, head_dim//2]
        sin = self.sin_cached[positions].unsqueeze(1)

        # Ensure buffers are on the same device as inputs during forward tracking
        if cos.device != q.device:
            cos = cos.to(q.device)
            sin = sin.to(q.device)

        q_embed = self._apply_rotary(q, cos, sin)
        k_embed = self._apply_rotary(k, cos, sin)
        return q_embed, k_embed

    @staticmethod
    def _apply_rotary(
        x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        half = x.shape[-1] // 2
        x1 = x[..., :half]
        x2 = x[..., half:]
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(x.dtype)


class Llama3RotaryEmbedding(RotaryEmbedding):
    """Llama-3.1 / 3.3 RoPE scaling (``rope_type="llama3"``).

    Piecewise NTK interpolation of the base inv_freq, ported from vLLM
    ``llama3_rope.py:33-54`` (== HF ``ROPE_INIT_FUNCTIONS["llama3"]``).
    """

    def __init__(
        self, head_dim: int, max_position: int, base: float, *,
        factor: float, low_freq_factor: float, high_freq_factor: float,
        orig_max_position: int,
    ):
        self.factor = factor
        self.low_freq_factor = low_freq_factor
        self.high_freq_factor = high_freq_factor
        self.orig_max_position = orig_max_position
        super().__init__(head_dim, max_position, base)

    def _compute_inv_freq(self) -> torch.Tensor:
        inv = super()._compute_inv_freq()
        low_wl = self.orig_max_position / self.low_freq_factor
        high_wl = self.orig_max_position / self.high_freq_factor
        wave_len = 2 * math.pi / inv
        if self.high_freq_factor != self.low_freq_factor:
            smooth = (
                (self.orig_max_position / wave_len - self.low_freq_factor)
                / (self.high_freq_factor - self.low_freq_factor)
            )
        else:
            smooth = torch.zeros_like(inv)
        scaled = torch.where(
            wave_len < high_wl,
            inv,                                   # high-freq: no scaling
            torch.where(
                wave_len > low_wl,
                inv / self.factor,                 # low-freq: full NTK scaling
                (1 - smooth) * inv / self.factor + smooth * inv,  # blend
            ),
        )
        return scaled


class LinearScalingRotaryEmbedding(RotaryEmbedding):
    """Position interpolation (``rope_type="linear"``): t -> t / factor."""

    def __init__(self, head_dim: int, max_position: int, base: float, *, factor: float):
        self.factor = factor
        super().__init__(head_dim, max_position, base)

    def _position_scale(self) -> float:
        return 1.0 / self.factor


class DynamicNTKScalingRotaryEmbedding(RotaryEmbedding):
    """Dynamic-NTK scaling (``rope_type="dynamic"``/``"ntk"``).

    Rescales ``base`` by the NTK-by-parts factor, ported from vLLM
    ``dynamic_ntk_scaling_rope.py:58-66``. The cache is built at the extended
    ``max_position`` so positions up to ``factor * orig`` stay coherent.
    """

    def __init__(
        self, head_dim: int, max_position: int, base: float, *,
        factor: float, orig_max_position: int,
    ):
        self.factor = factor
        self.orig_max_position = orig_max_position
        super().__init__(head_dim, max_position, base)

    def _cache_len(self) -> int:
        return max(self.max_position, int(self.orig_max_position * self.factor))

    def _compute_inv_freq(self) -> torch.Tensor:
        seq_len = self._cache_len()
        base = self.base * (
            (self.factor * seq_len / self.orig_max_position) - (self.factor - 1)
        ) ** (self.head_dim / (self.head_dim - 2))
        return 1.0 / (
            base ** (
                torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim
            )
        )


# ---- YaRN helpers (vLLM common.py:33-75) ----------------------------------
def _yarn_find_correction_dim(num_rotations, dim, base, max_position):
    return (dim * math.log(max_position / (num_rotations * 2 * math.pi))) / (
        2 * math.log(base)
    )


def _yarn_find_correction_range(low_rot, high_rot, dim, base, max_position, truncate=True):
    # `truncate` (rope_scaling key, default True as in vLLM and HF): floor/ceil the
    # range to whole dimensions. gpt-oss sets it False, and HF then keeps the
    # fractional bounds, which moves every inv_freq inside the ramp.
    low = _yarn_find_correction_dim(low_rot, dim, base, max_position)
    high = _yarn_find_correction_dim(high_rot, dim, base, max_position)
    if truncate:
        low, high = math.floor(low), math.ceil(high)
    return max(low, 0), min(high, dim - 1)


def _yarn_linear_ramp_mask(low, high, dim):
    if low == high:
        high += 0.001  # avoid div/0
    linear = (torch.arange(dim, dtype=torch.float32) - low) / (high - low)
    return torch.clamp(linear, 0, 1)


def _yarn_get_mscale(scale: float = 1.0, mscale: float = 1.0) -> float:
    # DeepSeek's two-arg form: 0.1 * mscale * ln(scale) + 1 (mscale=1.0 → the
    # standard YaRN attention-temperature factor).
    if scale <= 1:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


class YaRNScalingRotaryEmbedding(RotaryEmbedding):
    """YaRN scaling (``rope_type="yarn"``).

    Blends extrapolation/interpolation inv_freq over a correction range and
    applies the attention-temperature mscale to cos/sin. Ported from vLLM
    ``yarn_scaling_rope.py`` + ``common.py``. ``max_position`` passed in is the
    ORIGINAL context; the cache is extended to ``orig * factor``.
    """

    def __init__(
        self, head_dim: int, max_position: int, base: float, *,
        factor: float, orig_max_position: int,
        beta_fast: float = 32.0, beta_slow: float = 1.0, attn_factor: float = 1.0,
        mscale: float | None = None, mscale_all_dim: float | None = None,
        truncate: bool = True,
    ):
        self.factor = factor
        self.truncate = bool(truncate)
        self.orig_max_position = orig_max_position
        self.beta_fast = beta_fast
        self.beta_slow = beta_slow
        self.attn_factor = attn_factor
        # cos/sin magnitude scale. DeepSeek-V2/V3 define the NET rope mscale as
        # the ratio yarn_get_mscale(factor, mscale) / yarn_get_mscale(factor,
        # mscale_all_dim) — which CANCELS to 1.0 when mscale == mscale_all_dim
        # (e.g. V2-Lite, both 0.707). The attention-logits term
        # (mscale_all_dim²) is applied to sm_scale by the model layer, NOT here.
        # Standard YaRN (no mscale_all_dim in config) uses the single-arg form.
        if mscale is not None and mscale_all_dim is not None:
            m = _yarn_get_mscale(factor, mscale) / _yarn_get_mscale(factor, mscale_all_dim)
        else:
            m = _yarn_get_mscale(factor)
        self.mscale = float(m) * attn_factor
        super().__init__(head_dim, max_position, base)

    def _cache_len(self) -> int:
        return int(self.orig_max_position * self.factor)

    def _compute_inv_freq(self) -> torch.Tensor:
        dim = self.head_dim
        pos_freqs = self.base ** (
            torch.arange(0, dim, 2, dtype=torch.float32) / dim
        )
        inv_freq_extrapolation = 1.0 / pos_freqs
        inv_freq_interpolation = 1.0 / (self.factor * pos_freqs)
        low, high = _yarn_find_correction_range(
            self.beta_fast, self.beta_slow, dim, self.base, self.orig_max_position,
            truncate=self.truncate,
        )
        # 1 - ramp: 1 in the extrapolation region, 0 in the interpolation region.
        inv_freq_mask = 1.0 - _yarn_linear_ramp_mask(low, high, dim // 2)
        return (
            inv_freq_interpolation * (1 - inv_freq_mask)
            + inv_freq_extrapolation * inv_freq_mask
        )

    def _post_scale(self, cos: torch.Tensor, sin: torch.Tensor):
        return cos * self.mscale, sin * self.mscale


def resolve_rope_theta(config) -> float:
    """RoPE base theta across transformers v4/v5 config layouts.

    v4 configs carry a top-level ``rope_theta`` attribute; transformers v5 moved
    it into ``rope_parameters`` (``{"rope_theta": ..., "rope_type": ...}``) and
    dropped the attribute — GLM-5.2 ships ``rope_parameters.rope_theta = 8e6``
    with no top-level key, so ``getattr(config, "rope_theta", 10000)`` would
    silently default (measured 2026-11-19 on transformers 5.8: a Llama
    config.json with ``rope_theta: 500000`` loads with no attribute). Every model reads it
    here: ``TndLlamaForCausalLM`` (and gpt-oss through it), DeepSeek, GLM. Read the attribute first, then the v5 container (dict or
    object), else the 10000 default (unchanged for existing models).
    """
    rope_theta = getattr(config, "rope_theta", None)
    if rope_theta is not None:
        return rope_theta
    rope_parameters = getattr(config, "rope_parameters", None)
    if rope_parameters is not None:
        if isinstance(rope_parameters, dict):
            theta = rope_parameters.get("rope_theta")
        else:
            theta = getattr(rope_parameters, "rope_theta", None)
        if theta is not None:
            return theta
    return 10000.0


# ---- factory --------------------------------------------------------------
_ROPE_CACHE: dict = {}


def _rope_scaling_key(rope_scaling):
    if not rope_scaling:
        return None
    return tuple(sorted(
        (k, (tuple(v) if isinstance(v, list) else v))
        for k, v in rope_scaling.items()
    ))


def get_rope(head_dim: int, max_position: int, base: float, rope_scaling=None):
    """Build (memoized) the RoPE module for a model config.

    Reads ``config.rope_scaling`` and dispatches to the right variant.
    Memoized on (head_dim, max_position, base, rope_scaling) so the
    (potentially large) cos/sin cache is built once per unique config.
    Fails OPEN to un-scaled RoPE for unknown ``rope_type``.
    """
    key = (head_dim, max_position, base, _rope_scaling_key(rope_scaling))
    cached = _ROPE_CACHE.get(key)
    if cached is not None:
        return cached

    if not rope_scaling:
        emb = RotaryEmbedding(head_dim, max_position, base)
    else:
        # HF uses "rope_type" (current) or "type" (legacy).
        rope_type = rope_scaling.get("rope_type", rope_scaling.get("type", "default"))
        if rope_type in ("default", "mrope"):
            emb = RotaryEmbedding(head_dim, max_position, base)
        elif rope_type == "llama3":
            emb = Llama3RotaryEmbedding(
                head_dim, max_position, base,
                factor=rope_scaling["factor"],
                low_freq_factor=rope_scaling["low_freq_factor"],
                high_freq_factor=rope_scaling["high_freq_factor"],
                orig_max_position=rope_scaling["original_max_position_embeddings"],
            )
        elif rope_type == "linear":
            emb = LinearScalingRotaryEmbedding(
                head_dim, max_position, base, factor=rope_scaling["factor"],
            )
        elif rope_type in ("dynamic", "ntk"):
            emb = DynamicNTKScalingRotaryEmbedding(
                head_dim, max_position, base,
                factor=rope_scaling["factor"],
                orig_max_position=rope_scaling.get(
                    "original_max_position_embeddings", max_position
                ),
            )
        elif rope_type == "yarn":
            emb = YaRNScalingRotaryEmbedding(
                head_dim,
                rope_scaling.get("original_max_position_embeddings", max_position),
                base,
                factor=rope_scaling["factor"],
                orig_max_position=rope_scaling.get(
                    "original_max_position_embeddings", max_position
                ),
                beta_fast=rope_scaling.get("beta_fast", 32.0),
                beta_slow=rope_scaling.get("beta_slow", 1.0),
                attn_factor=rope_scaling.get("attention_factor", 1.0) or 1.0,
                mscale=rope_scaling.get("mscale"),
                mscale_all_dim=rope_scaling.get("mscale_all_dim"),
                truncate=bool(rope_scaling.get("truncate", True)),
            )
        else:
            # Unknown — fail OPEN to un-scaled RoPE (never silently regress).
            emb = RotaryEmbedding(head_dim, max_position, base)

    _ROPE_CACHE[key] = emb
    return emb
