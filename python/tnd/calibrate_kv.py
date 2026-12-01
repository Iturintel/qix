"""FP8 KV cache calibration (B1-P4).

Per-layer scale calibration for fp8 (E4M3) KV cache. Given a model and a small
calibration dataset, observe each layer's K/V projection outputs and compute
the per-layer scale that maps the observed dynamic range onto fp8 e4m3's
representable range:

    scale_L = max(|K_L|) / 448.0     (and likewise for V)

448 is the maximum finite value representable in fp8 e4m3 (4 exp bits, 3
mantissa bits). Calibration runs ONCE at model load (or offline), the
resulting scales are written into `PagedKVCache.{k,v}_scale` (GPU + CPU
mirror) via `PagedKVCache.update_scales`, and consumed by the
quantize-on-write (P2) and dequant-on-load (P3) kernels.

Usage:
    from tnd.calibrate_kv import calibrate_kv_scales
    calibrate_kv_scales(llm, calibration_prompts, num_batches=8)

The function records absolute K/V maxima per layer from the K/V that reach
`write_kv_cache` (after the Qwen3 q/k-norm and RoPE, i.e. what the cache
stores), with forward hooks on the K/V projections as the fallback for a layer
whose attention does not call it, then writes the resulting scales back via
`kv_cache.update_scales`.
A small headroom multiplier (default 1.0) preserves max-faithful mapping;
set >1 to leave room for distribution shift between calibration and
inference (at the cost of fp8 resolution).
"""
from __future__ import annotations

import contextlib
import logging
from typing import Iterable, Sequence

import torch

logger = logging.getLogger(__name__)


# fp8 e4m3 maximum finite representable value.
FP8_E4M3_MAX = 448.0


def _fused_kv_size(attn_module, qkv_proj) -> int:
    """Width of the K span (== V span) inside a fused `qkv_proj` output.

    `python/tnd/models/llama.py::LlamaAttention` (the default TND path,
    `TND_DISABLE_QKV_FUSION` unset) builds `qkv_proj` as one
    `nn.Linear(hidden, q_size + 2*kv_size)` where `q_size = num_heads*head_dim`
    and `kv_size = num_kv_heads*head_dim`, and splits its output as
    `q, k, v = qkv.split([q_size, kv_size, kv_size], dim=-1)` — i.e. K and V
    are equal-width spans (GQA collapses num_kv_heads, not per-span width)
    occupying the LAST `2*kv_size` columns, in K-then-V order. The module
    already stores `kv_size` directly, so read it; fall back to recomputing
    from `num_kv_heads`/`head_dim`. Raises for attention modules exposing
    neither — silently assuming an even three-way (MHA) split of `qkv_proj`'s
    output width would mis-slice K/V on GQA models (wrong scale, not a
    crash — the worst failure class).
    """
    if hasattr(attn_module, "kv_size"):
        return int(attn_module.kv_size)
    if hasattr(attn_module, "num_kv_heads") and hasattr(attn_module, "head_dim"):
        return int(attn_module.num_kv_heads) * int(attn_module.head_dim)
    raise RuntimeError(
        f"_fused_kv_size: {type(attn_module).__name__} exposes a fused "
        "qkv_proj but neither a `kv_size` attribute nor `num_kv_heads` + "
        "`head_dim` — cannot determine the K/V span width without risking a "
        "silent MHA-assumption mis-slice on GQA models. Expose `kv_size` (or "
        "`num_kv_heads`/`head_dim`) on the attention module to support fp8 "
        "KV calibration."
    )


def _layer_kv_modules(model) -> Sequence:
    """Best-effort extractor of per-layer K and V projection hook points.

    Returns a list of per-layer descriptors, in layer order:
      - `("separate", k_proj, v_proj)` — the common HuggingFace Llama /
        Mistral / Qwen layout where `self_attn` exposes distinct
        `k_proj`/`v_proj` Linears (also the TND path under
        `TND_DISABLE_QKV_FUSION=1`).
      - `("fused", qkv_proj, kv_size)` — TND's default fused-QKV `self_attn`
        (see `python/tnd/models/llama.py::LlamaAttention`), which exposes a
        single `qkv_proj` whose output must be sliced into Q/K/V. `kv_size`
        is the width of the K (and V) span; see `_fused_kv_size`.
    """
    candidates = []
    for name, m in model.named_modules():
        if not name.endswith(".self_attn"):
            continue
        if hasattr(m, "k_proj") and hasattr(m, "v_proj"):
            candidates.append(("separate", m.k_proj, m.v_proj))
        elif hasattr(m, "qkv_proj"):
            candidates.append(("fused", m.qkv_proj, _fused_kv_size(m, m.qkv_proj)))
    return candidates


@contextlib.contextmanager
def _observe_written_kv(k_seen: list, v_seen: list):
    """Record each layer's absmax of the K and V that ``write_kv_cache`` is handed.

    The projection hooks below see K BEFORE the Qwen3 q/k RMSNorm and before RoPE, but the
    cache stores K after both (`models/llama.py::_project_qkv`; the fused kernel is
    `kernels/triton_kernels.py::_try_fused_qkv_norm_rope`). The norm rescales K by its learned
    weight, and RoPE can raise one element by up to sqrt(2) of its pre-rotation pair, so a
    scale taken from the projection output can be too small or too large for what is stored.
    Wrapping the name ``tnd.models.llama.write_kv_cache`` (the one call every attention
    built on `LlamaAttention` makes) sees the tensors that reach the cache. It adds no cost
    outside calibration: the name is restored on exit.

    A model whose attention does not call that name leaves its entries at 0.0, and
    `calibrate_kv_scales` keeps the projection-hook maximum for those layers.
    """
    try:
        from tnd.models import llama as _llama
    except ImportError:        # no llama module here: nothing to observe, hooks only
        yield
        return
    real = _llama.write_kv_cache

    def recording(layer_idx, kv_cache, key, value, slot_mapping):
        if 0 <= layer_idx < len(k_seen):
            k_seen[layer_idx] = max(k_seen[layer_idx], float(key.detach().abs().max().item()))
            v_seen[layer_idx] = max(v_seen[layer_idx], float(value.detach().abs().max().item()))
        return real(layer_idx, kv_cache, key, value, slot_mapping)

    _llama.write_kv_cache = recording
    try:
        yield
    finally:
        _llama.write_kv_cache = real


@torch.no_grad()
def calibrate_kv_scales(
    llm,
    prompts: Iterable[str],
    *,
    num_batches: int = 8,
    headroom: float = 1.0,
    verbose: bool = False,
) -> tuple[list[float], list[float]]:
    """Run calibration prompts through the model, record per-layer K/V maxima,
    write calibrated fp8 scales into the LLM's KV cache.

    Args:
        llm: a `tnd.LLM` (or anything exposing `.model_runner.model` and
            `.model_runner.kv_cache`).
        prompts: iterable of prompt strings; consumed up to `num_batches`.
        num_batches: cap on calibration forwards. More batches = better max
            estimate at the cost of calibration time.
        headroom: multiplied into the per-layer scale (>1.0 reserves fp8
            range for unseen distribution; e.g. 1.1 = 10% headroom). 1.0 by
            default — max-faithful mapping.
        verbose: print per-layer scales when done.

    Returns:
        (k_scales, v_scales): per-layer calibrated scales as plain floats.

    Raises:
        RuntimeError if no `(k_proj, v_proj)` pair or fused `qkv_proj` is
            discoverable on the model — calibrate manually for other custom
            attention projection layouts.
    """
    # LLM exposes .runner (the GenerationModelRunner); we also accept the
    # runner directly (anything that exposes .model and .kv_cache).
    runner = (
        llm.runner if hasattr(llm, "runner")
        else llm.model_runner if hasattr(llm, "model_runner")
        else llm
    )
    model = runner.model
    kv_cache = runner.kv_cache

    layer_kv_pairs = _layer_kv_modules(model)
    if not layer_kv_pairs:
        raise RuntimeError(
            "calibrate_kv_scales: no (k_proj, v_proj) or qkv_proj attention "
            "modules found on the model — calibrate manually by hooking the "
            "projection output(s) and slicing K / V."
        )
    if len(layer_kv_pairs) != kv_cache.num_layers:
        raise RuntimeError(
            f"calibrate_kv_scales: discovered {len(layer_kv_pairs)} attention "
            f"modules but kv_cache has {kv_cache.num_layers} layers — model/cache mismatch."
        )

    k_max = [0.0] * kv_cache.num_layers
    v_max = [0.0] * kv_cache.num_layers
    handles = []

    def _hook(layer_idx, slot):
        def fn(_mod, _inp, out):
            # Linear output: shape [..., dim]; absmax over all dims.
            arr = k_max if slot == 0 else v_max
            cur = float(out.detach().abs().max().item())
            if cur > arr[layer_idx]:
                arr[layer_idx] = cur
        return fn

    def _fused_hook(layer_idx, kv_size):
        def fn(_mod, _inp, out):
            # out: [..., q_size + 2*kv_size] = [..., q | k | v] (see
            # _fused_kv_size); K and V are the trailing 2*kv_size columns,
            # in that order. Same amax reduction as the separate-proj hook,
            # just applied to a slice instead of the whole tensor.
            k_span = out[..., -2 * kv_size:-kv_size]
            v_span = out[..., -kv_size:]
            k_cur = float(k_span.detach().abs().max().item())
            if k_cur > k_max[layer_idx]:
                k_max[layer_idx] = k_cur
            v_cur = float(v_span.detach().abs().max().item())
            if v_cur > v_max[layer_idx]:
                v_max[layer_idx] = v_cur
        return fn

    for i, desc in enumerate(layer_kv_pairs):
        if desc[0] == "separate":
            _, k_proj, v_proj = desc
            handles.append(k_proj.register_forward_hook(_hook(i, 0)))
            handles.append(v_proj.register_forward_hook(_hook(i, 1)))
        else:
            _, qkv_proj, kv_size = desc
            handles.append(qkv_proj.register_forward_hook(_fused_hook(i, kv_size)))

    k_written = [0.0] * kv_cache.num_layers
    v_written = [0.0] * kv_cache.num_layers
    try:
        # Drive the calibration forwards. For a generation LLM the cheapest
        # path is `LLM.generate(prompts, max_new_tokens=1)` — only the prefill
        # populates K/V, no decode loop. For other harnesses, swap this for
        # the equivalent.
        prompts_list = list(prompts)[:num_batches]
        if hasattr(llm, "generate"):
            from tnd.sampler import SamplingParams
            params = SamplingParams(temperature=0.0, max_new_tokens=1)
            with _observe_written_kv(k_written, v_written):
                for p in prompts_list:
                    llm.generate([p], params)
        else:
            # Fallback: caller already drove the model; only the hooks matter.
            pass
    finally:
        for h in handles:
            h.remove()

    # What the cache stores wins; the projection output stands in for a layer whose
    # attention never reached `write_kv_cache` (see `_observe_written_kv`).
    from_write = sum(1 for m in k_written if m > 0)
    if from_write != kv_cache.num_layers:
        logger.warning(
            "fp8 KV calibration: K/V seen at the cache write for %d of %d layers; the rest "
            "use the projection output, which is K before q/k-norm and RoPE.",
            from_write, kv_cache.num_layers)
    k_max = [w if w > 0 else h for w, h in zip(k_written, k_max)]
    v_max = [w if w > 0 else h for w, h in zip(v_written, v_max)]

    k_scales = [headroom * (m / FP8_E4M3_MAX) if m > 0 else 1.0 for m in k_max]
    v_scales = [headroom * (m / FP8_E4M3_MAX) if m > 0 else 1.0 for m in v_max]

    kv_cache.update_scales(k_scales, v_scales)

    # fp8 FI-bucket graphs baked scale=1.0 at init-time capture_all(); rewarm
    # them here, off the hot path, so the first live decode replays warm
    # graphs instead of paying a lazy in-serving recapture (design §2.6).
    graph_runner = getattr(runner, "_graph_runner", None)
    if graph_runner is not None:
        graph_runner.rewarm_fi_after_scale_update()

    if verbose:
        for i, (ks, vs, kmx, vmx) in enumerate(zip(k_scales, v_scales, k_max, v_max)):
            print(f"  layer {i:3d}: k_max={kmx:.4f}  v_max={vmx:.4f}  "
                  f"k_scale={ks:.6f}  v_scale={vs:.6f}")

    return k_scales, v_scales
