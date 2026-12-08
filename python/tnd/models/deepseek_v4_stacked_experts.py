"""All of a layer's routed experts in one stacked, packed buffer.

WHY THE LAYOUT CHANGES. With one ``PackedMxFp4Linear`` per expert, a token's six
selected experts need six separate launches per weight -- 774 per decode step
across 43 layers, measured at 108.1 ms against a 130 us per-call kernel floor.
The GEMMs are not slow; there are too many of them, and 256 separate buffers
cannot be addressed by a single kernel.

Stacked as ``[E, N, K//2]``, one program picks its expert by index, so all six
run concurrently:

    43 layers x 6 experts x 3 weights = 774 launches
    43 layers x 2 grouped calls       =  86 launches

W1 AND W3 SHARE A BUFFER as ``[E, 2I, K//2]``. They take the same input and have
the same shape, so one grouped call produces both halves of the SwiGLU. The gate
half is rows ``[0, I)`` and the up half ``[I, 2I)`` -- swapping them silently
exchanges the clamped and unclamped operands, since V4's clamp is ASYMMETRIC.

MEMORY IS UNCHANGED. The same packed bytes, contiguous instead of scattered:
137 GiB for the routed experts either way.

THE TRT-LLM LAYOUT (`TND_V4_MOE_KERNEL=trtllm`) keeps the same four buffers and
the same byte counts, but moves rows and scale bytes to where FlashInfer's
`trtllm_fp4_block_scale_routed_moe` reads them (`trtllm_relayout`). The bytes
are written there by `assign`, once, at load. No other kernel can read them, so
the choice is a load-time one and the two are refused in each other's place.
"""
from __future__ import annotations

import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from tnd import flashinfer_toolchain  # stdlib only at import time

__all__ = ["V4StackedExperts"]

MXFP4_BLOCK = 32


_MOE_KERNELS = ("gemv", "tiled", "tiled-fp8", "mx4", "fi", "trtllm", "fi-sm12x")
_W13_LAYOUTS = ("halves", "interleave64", "trtllm")


def _trtllm_fits(dim: int | None, inter: int | None) -> bool:
    """The trtllm layout's shape rule (see `V4StackedExperts.__init__`); unknown fits."""
    return dim is None or inter is None or (dim % 256 == 0 and inter % 128 == 0)


def _non_trtllm_kernel() -> str:
    """The route a stack takes when trtllm is only the default and its shape does not fit."""
    return "fi" if _fi_available() else _no_fi_kernel()


_NO_FI_KERNEL: str | None = None


# FlashInfer's sm_120 expert GEMM (`fi-sm12x`) is NOT the default on sm_120: the only served test of
# it failed. Turning it on later is this one line, once a served-correctness gate passes.
FI_SM12X_DEFAULT = False
FI_SM12X_DEFAULT_REASON = (
    "UNMEASURED: served correctness on the real model. The only served test, a 16-expert test model on one RTX PRO "
    "6000 (results/vast_rtxpro6000x2_2026-12-04_sm120_flashinfer_route/node_results/results/R1, "
    "2026-12-04), failed: 0 of 4 replies equal to the reference at c1, wrong from token 0")


def _no_fi_kernel() -> str:
    """The default route where FlashInfer's fused MoE cannot run: mx4 where torch's
    block-scaled grouped matmul accepts the GPU (sm_90, the sm_100 family) or no GPU
    is seen, the tile elsewhere. On the sm_120 family the tile serves every pair count
    (`SM120_TILED_MIN_PAIRS`); FlashInfer's sm_120 expert GEMM (`fi-sm12x`) would serve
    instead when `FI_SM12X_DEFAULT` is on and `_fi_sm12x_unavailable` returns "" -- it is
    off (`FI_SM12X_DEFAULT_REASON`), so `fi-sm12x` is reachable only by
    `TND_V4_MOE_KERNEL=fi-sm12x`. The tile builds no blocked scale copy, which only mx4 and
    fi read. Decided once, like `_fi_available` (`moe_kernel_name` runs on every eager MoE
    call), except while a CUDA graph captures, when nothing is decided or cached. One
    `[TND-V4-MOE]` line on sm_120 says which route serves and why."""
    global _NO_FI_KERNEL
    if _NO_FI_KERNEL is None:
        from tnd.kernels import scaled_grouped_mm_family, sm120_family
        refused = torch.cuda.is_available() and not scaled_grouped_mm_family(0)
        if refused and sm120_family(0):
            why = FI_SM12X_DEFAULT_REASON
            name = "tiled"
            if FI_SM12X_DEFAULT:
                why = _fi_sm12x_unavailable()
                if why.startswith("a CUDA graph is capturing"):
                    return "tiled"                  # not decided: ask again outside the capture
                name = "tiled" if why else "fi-sm12x"
            import logging
            if name == "fi-sm12x":
                logging.getLogger(__name__).info(
                    "[TND-V4-MOE] sm_120: DeepSeek-V4's experts take fi-sm12x (FlashInfer's "
                    "sm_120 expert GEMM) at every pair count, chosen by auto-config")
            else:
                logging.getLogger(__name__).info(
                    "[TND-V4-MOE] sm_120: DeepSeek-V4's experts take the tiled route, the tile at "
                    "every pair count (the pair-GEMV never: %s). FlashInfer's sm_120 expert GEMM is "
                    "not the default: %s. Opt in with TND_V4_MOE_KERNEL=fi-sm12x.",
                    SM120_TILED_MIN_PAIRS_RUN, why)
            _NO_FI_KERNEL = name
        else:
            _NO_FI_KERNEL = "tiled" if refused else "mx4"
    return _NO_FI_KERNEL


_FI_SM12X: str | None = None


def _fi_sm12x_unavailable() -> str:
    """Why FlashInfer's sm_120 expert GEMM (`kernels/v4_moe_fi_sm12x`) cannot serve here,
    or "" when it can. Asked only when `fi-sm12x` is chosen (by `TND_V4_MOE_KERNEL` or, with
    `FI_SM12X_DEFAULT` on, by auto-config), decided once per process (not while a CUDA graph
    captures) and logged once. A device fault raises (`flashinfer_toolchain.GpuDeviceFault`)
    and caches nothing."""
    global _FI_SM12X
    if _FI_SM12X is None:
        import logging
        from tnd.kernels import v4_moe_fi_sm12x
        why = v4_moe_fi_sm12x.unavailable_reason()
        if why.startswith("a CUDA graph is capturing"):
            return why                          # not decided; ask again outside the capture
        _FI_SM12X = why
        log = logging.getLogger(__name__)
        if why:
            log.warning("[TND-V4-MOE] FlashInfer's sm_120 expert GEMM cannot serve here: %s", why)
        else:
            try:
                import flashinfer
                version = getattr(flashinfer, "__version__", "unknown")
            except Exception:  # noqa: BLE001
                version = "unknown"
            log.info("[TND-V4-MOE] FlashInfer's sm_120 expert GEMM can serve here: "
                     "flashinfer.fused_moe.cute_dsl_sm12x_moe_gemm_mxfp8_mxfp4 (FlashInfer %s), "
                     "the probe launch returned its exact products (e4m3 activations, ue8m0 per "
                     "128; MXFP4 weights; bf16 out)", version)
    return _FI_SM12X


def _require_fi_sm12x() -> None:
    """`TND_V4_MOE_KERNEL=fi-sm12x` on a host where the kernel cannot serve: refuse at
    construction, before any weight loads or any scale grid is rewritten, as `trtllm` does
    in `w13_layout_name`. On a host without CUDA the CPU twins serve, as for every route."""
    if not torch.cuda.is_available():
        return
    why = _fi_sm12x_unavailable()
    if why:
        raise RuntimeError(f"TND_V4_MOE_KERNEL=fi-sm12x cannot run on this host: {why}. "
                           "Unset it; the default route serves this GPU.")
    global _FI_SM12X_OPTIN_LOGGED
    if not _FI_SM12X_OPTIN_LOGGED:
        _FI_SM12X_OPTIN_LOGGED = True
        import logging
        logging.getLogger(__name__).info(
            "[TND-V4-MOE] DeepSeek-V4's experts take fi-sm12x (FlashInfer's sm_120 expert GEMM) at "
            "every pair count, eager and captured: set by TND_V4_MOE_KERNEL=fi-sm12x (not the "
            "default: %s)", FI_SM12X_DEFAULT_REASON)


_FI_SM12X_OPTIN_LOGGED = False


def w13_layout_name(dim: int | None = None, inter: int | None = None) -> str:
    """How the w1|w3 rows of `w13_packed` are laid out. "halves": gate rows
    [0, inter), up rows [inter, 2*inter) -- the checkpoint's order. "interleave64":
    64-row blocks alternating (up block j, gate block j) -- what FlashInfer's fused
    MXFP8 x MXFP4 MoE (`TND_V4_MOE_KERNEL=fi`) reads (its OAI-SwiGLU takes the
    "linear" half first; `tests/moe/test_cute_dsl_mxfp8_mxfp4_fused_moe.py`).
    "trtllm": the row and scale order FlashInfer's TRT-LLM MoE reads
    (`trtllm_relayout`); it applies to w2 as well as w1|w3.
    Decided at load, since the rows are written once; the `fi` kernel forces
    interleave64 and the `trtllm` kernel forces trtllm.

    The trtllm layout and the trtllm kernel go together or not at all: no other
    kernel reads that layout, and the trtllm kernel reads no other layout. A
    mismatch raises here, at construction, instead of serving wrong experts."""
    name = os.environ.get("TND_V4_W13_LAYOUT")
    kernel_trtllm = moe_kernel_name() == "trtllm"
    if (kernel_trtllm and name is None and os.environ.get("TND_V4_MOE_KERNEL") is None
            and not _trtllm_fits(dim, inter)):
        # trtllm is only the default here and this stack's shape does not fit it
        # (a toy model): the stack keeps the route it had before trtllm was the default.
        return "interleave64" if _non_trtllm_kernel() == "fi" else "halves"
    if name is None:
        if kernel_trtllm:
            name = "trtllm"
        else:
            name = "interleave64" if moe_kernel_name() == "fi" else "halves"
    if name not in _W13_LAYOUTS:
        raise ValueError(f"TND_V4_W13_LAYOUT={name!r}; expected one of {_W13_LAYOUTS}")
    if kernel_trtllm != (name == "trtllm"):
        raise ValueError(
            f"TND_V4_W13_LAYOUT={name!r} with TND_V4_MOE_KERNEL="
            f"{os.environ.get('TND_V4_MOE_KERNEL')!r}: the trtllm layout is read only by the "
            "trtllm kernel, and the trtllm kernel reads only the trtllm layout. Set both or neither.")
    if name == "trtllm" and torch.cuda.is_available():
        # Refuse now, before 149 GB of weights load into a layout nothing here can read.
        reason = _trtllm_unavailable()
        if reason:
            raise RuntimeError(f"TND_V4_MOE_KERNEL=trtllm cannot run on this host: {reason}. "
                               "Unset it; the default route serves this GPU.")
    return name


_TRTLLM_PROBE: str | None = None


def _trtllm_unavailable() -> str:
    """Why FlashInfer's trtllm MoE cannot run on this CUDA host, or "" when it can.
    Four checks, in order, probed once:

    1. the entry point imports;
    2. the GPU is SM100-family (B200/B300), the only targets of the kernel's
       trtllm-gen cubins;
    3. the prebuilt modules the route loads (fused_moe_trtllm_sm100,
       mxfp8_quantization_sm100) hold a kernel image for this GPU, read from their
       fatbins (`tnd.flashinfer_toolchain.module_has_image`, CPU only). A cu128
       jit-cache has sm_100a images and none for sm_103 (B300): on 1x B300 with
       torch 2.8.0+cu128 the server passed checks 1-2 and died at warm-up with
       "no kernel image" (2026-11-30);
    4. one launch of `mxfp8_quantize` runs (`mxfp8_quantize_usable`).

    The answer comes before `w13_layout_name` picks the weight layout, so a host
    that fails falls back (fi, then `_no_fi_kernel`) before any weight loads."""
    global _TRTLLM_PROBE
    if _TRTLLM_PROBE is None:
        # The verdict is built in a local and stored only once both checks have
        # answered: a GpuDeviceFault raised by the second check must leave nothing
        # cached, or the next call reads "" (usable) on the faulted GPU.
        try:
            from flashinfer import mxfp8_quantize  # noqa: F401
            from flashinfer.fused_moe import trtllm_fp4_block_scale_routed_moe  # noqa: F401
            major, minor = torch.cuda.get_device_capability(0)
            why = "" if major == 10 else (
                f"the GPU is sm_{major}{minor}, and the kernel's trtllm-gen cubins exist for the "
                "SM100 family (B200/B300) only")
        except Exception as e:  # noqa: BLE001
            why = f"FlashInfer's trtllm MoE does not import ({e})"
        if not why:
            try:
                why = _flashinfer_image_missing(
                    ("fused_moe_trtllm_sm100", "mxfp8_quantization_sm100"))
            except flashinfer_toolchain.GpuDeviceFault:
                raise  # the GPU failed; no route verdict, nothing cached
            except Exception as e:  # noqa: BLE001 -- a failed check is a reason, not a crash
                why = f"FlashInfer's kernel image check failed ({type(e).__name__}: {e})"
        _TRTLLM_PROBE = why
    return _TRTLLM_PROBE


def _flashinfer_image_missing(modules) -> str:
    """"" when every FlashInfer module in ``modules`` has a kernel image for GPU 0
    and one `mxfp8_quantize` launch runs; else why not, naming the missing image."""
    from tnd import flashinfer_toolchain
    major, minor = torch.cuda.get_device_capability(0)
    for name in modules:
        ok, why = flashinfer_toolchain.module_has_image(name, (major, minor))
        if not ok:
            return f"FlashInfer's {name} has no kernel image for sm_{major}{minor}: {why}"
    ok, why = flashinfer_toolchain.mxfp8_quantize_usable()
    if not ok:
        return f"FlashInfer's mxfp8_quantize does not run on sm_{major}{minor}: {why}"
    return ""


_FI_AVAILABLE: bool | None = None


def _fi_available() -> bool:
    """Whether FlashInfer's fused MXFP8 x MXFP4 MoE can run here: the module imports
    (FlashInfer >= 0.6.18 with the CuTe DSL) and the GPU is Blackwell (sm_100 family).
    Decided once; a box without it serves on the mx4 route with one warning, since the
    weight layout is chosen from this at load and cannot change afterwards."""
    global _FI_AVAILABLE
    if _FI_AVAILABLE is None:
        from tnd.kernels import sm100_family
        ok = False
        try:
            from flashinfer.fused_moe import cute_dsl_fused_moe_mxfp8_mxfp4  # noqa: F401
            from flashinfer import mxfp8_quantize  # noqa: F401
            from flashinfer.cute_dsl.utils import convert_sf_to_mma_layout  # noqa: F401
            ok = torch.cuda.is_available() and sm100_family(0)
            if ok:
                # The CuTe DSL MoE compiles at run time for this GPU, but its
                # input goes through the prebuilt mxfp8_quantization_sm100 module.
                missing = _flashinfer_image_missing(("mxfp8_quantization_sm100",))
                if missing:
                    ok = False
                    import logging
                    logging.getLogger(__name__).warning(
                        "FlashInfer's fused MXFP8 x MXFP4 MoE cannot run here (%s); DeepSeek-V4's "
                        "experts take the %s route.", missing, _no_fi_kernel())
        except flashinfer_toolchain.GpuDeviceFault:
            raise  # the GPU failed; no route verdict
        except Exception as e:  # noqa: BLE001
            import logging
            logging.getLogger(__name__).warning(
                "FlashInfer's fused MXFP8 x MXFP4 MoE is not available (%s); DeepSeek-V4's "
                "experts take the %s route. Install flashinfer >= 0.6.18 on a B200/B300 for "
                "the fused kernel (ladder v97: +22 %% at c128).", e, _no_fi_kernel())
        if not ok and torch.cuda.is_available() and not sm100_family(0):
            import logging
            logging.getLogger(__name__).warning(
                "DeepSeek-V4's fused MoE needs an sm_100-family GPU (B200/B300); this device is "
                "sm_%d%d, the experts take the %s route.",
                *torch.cuda.get_device_capability(0), _no_fi_kernel())
        _FI_AVAILABLE = ok
    return _FI_AVAILABLE


def moe_kernel_name() -> str:
    """Which grouped GEMM serves the experts: ``TND_V4_MOE_KERNEL``.

    ``gemv``: one program per (token, slot) pair (`v4_grouped_moe`), the
    2026-09-08 kernel. ``tiled``: tensor-core tiles over pairs sorted by expert,
    bf16 activations (`v4_grouped_moe_tiled`). ``tiled-fp8``: the same with fp8
    activations quantised as DeepSeek's `act_quant` (ue8m0, block 128) -- the
    reference's own expert numerics. ``mx4``: cuBLASLt's block-scaled grouped
    matmul over the whole expert stack with MXFP4 activations in
    ``TND_V4_MOE_MX4_TERMS`` residual terms (2 = fp8-class precision), see
    `kernels/v4_moe_mx4.py`. Default ``mx4`` since 2026-09-11 (ladder v89): it
    serves the CAPTURED decode step above `_TILED_MIN_PAIRS` pairs, the tile
    serves eager steps and prefill width, the pair-GEMV batch 1-5 -- see
    `_moe_gemm`.

    Default `fi` since ladder v97 (2026-09-14): FlashInfer's fused MXFP8 x MXFP4 MoE for
    every decode step and for eager prefills >= 6,144 pairs; narrower eager prefills
    keep the mx4 route (both read the interleave64 weight layout). `mx4` restores the
    v89-v96 default; `tiled` / `gemv` are the reference twins.

    ``trtllm``: FlashInfer's
    `trtllm_fp4_block_scale_routed_moe` -- MXFP4 weights x MXFP8 activations, the
    kernel vLLM and SGLang serve V4 with -- for every call, decode and prefill,
    eager and captured. Its weights are re-laid out at load (`trtllm_relayout`),
    so it is chosen before the model is built and no other kernel can stand in.
    Default since 2026-10-13 wherever it runs (`_trtllm_unavailable` is empty) and
    no other expert layout is pinned: on one B300 with the dense GEMM default,
    c16/c32/c64 out tok/s 194.3/221.2/230.5 -> 200.5/225.2/234.0.

    ``fi-sm12x``: FlashInfer's sm_120 grouped GEMM
    (`cute_dsl_sm12x_moe_gemm_mxfp8_mxfp4`, `kernels/v4_moe_fi_sm12x`) for every call on
    CUDA, eager and captured. Opt-in only (`FI_SM12X_DEFAULT` is off, `FI_SM12X_DEFAULT_REASON`):
    the sm_120 default is the tile. Refused at construction where it cannot serve
    (`_require_fi_sm12x`).
    """
    name = os.environ.get("TND_V4_MOE_KERNEL")
    if name is None:
        layout = os.environ.get("TND_V4_W13_LAYOUT")
        if layout in (None, "trtllm") and torch.cuda.is_available() and not _trtllm_unavailable():
            name = "trtllm"
        else:
            name = "fi" if _fi_available() else _no_fi_kernel()
    if name not in _MOE_KERNELS:
        raise ValueError(f"TND_V4_MOE_KERNEL={name!r}; expected one of {_MOE_KERNELS}")
    return name


# Below this many pairs the tiled kernel's fixed cost (the aligner's four
# launches, the zeroed output) exceeds what the tiles save: at batch 1 (6
# pairs) it measured 0.33 ms per layer against the pair-GEMV's 0.26; at batch
# 32 (192 pairs) 1.36 against 5.32. A host shape decides, so a captured graph
# sees one kernel per bucket. Those numbers are a B300's; `_tiled_min_pairs` holds the
# value per GPU family.
_TILED_MIN_PAIRS = 32
# The pair-GEMV / tile switch-over on the sm_120 family, where the tile serves (FlashInfer's
# sm_120 expert GEMM off). On an RTX PRO 6000 the tile's whole layer (both GEMMs, SwiGLU,
# sum; one CUDA graph) beat the pair-GEMV at every pair count measured, so the GEMV never
# serves there: 0.
SM120_TILED_MIN_PAIRS = 0
SM120_TILED_MIN_PAIRS_RUN = (
    "RTX PRO 6000 Blackwell, 2026-12-04, tests/gpu/sm120_expert_gemm/run_fi_sm12x_route.py "
    "stage time (results k2_time.json): one layer per call, tile vs pair-GEMV, us: V4-Flash "
    "widths E=256 at 6 pairs 130.9 vs 185.5, 24 pairs 321.1 vs 658.0, 384 pairs 2555.0 vs "
    "6696.4; the 16-expert test model (E=16) at 6 pairs 114.3 vs 182.0, 384 pairs 303.4 vs 6051.5")


_SM120_GPU: bool | None = None


def _tiled_min_pairs() -> int:
    """Below this many (token, expert) pairs the tile and mx4 routes hand the call to the
    pair-GEMV. One rule: ``TND_V4_MOE_TILED_MIN_PAIRS``, read here at every call, overrides;
    otherwise `SM120_TILED_MIN_PAIRS` on the sm_120 family and `_TILED_MIN_PAIRS` (32, the
    B300 measurement above) on every other GPU and on a CPU host. The GPU family is read
    once per process (`_SM120_GPU`)."""
    env = os.environ.get("TND_V4_MOE_TILED_MIN_PAIRS")
    if env is not None:
        return int(env)
    global _SM120_GPU
    if _SM120_GPU is None:
        from tnd.kernels import sm120_family
        _SM120_GPU = bool(torch.cuda.is_available() and sm120_family(0))
    return SM120_TILED_MIN_PAIRS if _SM120_GPU else _TILED_MIN_PAIRS


# mx4's buffers grow with P + E * 127 rows (every expert padded to a 128-row
# group) times the activation terms: at 8,192 prompt tokens (49k pairs) the
# w1|w3 output is ~1.3 GB bf16 for one layer. Above this many pairs the tile
# serves; the default admits the largest padded prefill call (`TND_V4_PREFILL_BATCH_TOKENS`).
_MX4_MAX_PAIRS = int(os.environ.get("TND_V4_MOE_MX4_MAX_PAIRS", "65536"))

# Eager steps below this many pairs take the tile: mx4's ~10 launches per call
# are the cost there (the decode step is captured, so it never pays them). From
# this many pairs up, the tile's software dequant of every weight byte
# (`tl.dot_scaled` on sm_103 upcasts in software; 2.93 ms/layer for w1|w3 + w2
# at 512 tokens) costs more than the launches, and mx4 reads the stack on the
# block-scaled MMA at 5.7 TB/s (ladder v89): prefill's MoE was 57 % of a fused
# 512-token step (v93) on the tile.
_MX4_EAGER_MIN_PAIRS = int(os.environ.get("TND_V4_MOE_MX4_EAGER_MIN_PAIRS", "512"))


# Eager calls below this many (token, expert) pairs keep the mx4 route even when
# `fi` is the kernel: the CuTe DSL launch path costs ~1.5 ms of host time per layer
# (65 ms of a 128-token prefill, measured 2026-09-14: 78 -> 96 ms with fi, although
# its kernels were 31 vs 40 ms). Inside the captured decode step that cost is gone,
# and from ~1,000 prompt tokens the kernel's gain exceeds it (2,048 tokens: 183 ->
# 148 ms). Both routes read the same interleave64 weights.
_FI_EAGER_MIN_PAIRS = int(os.environ.get("TND_V4_MOE_FI_EAGER_MIN_PAIRS", "6144"))
# Decode-sized calls (up to the largest graph bucket x top_k) ALWAYS take fi, eager or
# not: the graph runner warms a bucket up eagerly before it captures, and if the
# warmup took mx4 the fused kernel's first call for that shape -- FlashInfer's JIT
# compile and autotuning, several trial launches -- happened INSIDE the capture.
# GSM8K went 194 -> 163/200 with 32 truncated answers that way (2026-09-14).
_FI_DECODE_MAX_PAIRS = int(os.environ.get("TND_V4_MOE_FI_DECODE_MAX_PAIRS", "0"))
# Default 0: a 128-token prefill is also 768 pairs and would pay the launch cost
# (101 vs 78 ms). Instead `V4ForCausalLM.prepare_for_graph_capture` runs the fused
# kernel once per decode bucket shape BEFORE any capture (`warm_fi_shape`).


# THE DECODE STEP ALWAYS TAKES THE SAME ROUTE, EAGER OR CAPTURED. `V4ForCausalLM.
# _decode_paged` sets this around the stack call (`decode_step_route`). The graph
# runner warms a bucket up eagerly and then captures the same call; when the two
# took different MoE routes (mx4 warmup, fi capture) GSM8K fell 194 -> 163 and 174
# of 200 with truncated answers -- twice, 2026-09-14 -- and a pre-warm of the fused
# kernel per bucket did not cure it. Keying the route on the step type does.
_DECODE_STEP = False


# `captured_route()`: decide the MoE route AS IF the stream were capturing. The
# prefill graphs (`V4ForCausalLM._PrefillGraphs`) warm a bucket up eagerly and then
# capture the same call; a mid-size eager prefill would otherwise take mx4 in the
# warmup and fi in the capture, leaving FlashInfer's JIT and autotune to run inside
# the capture -- the failure `decode_step_route` exists for, on the prefill side.
_CAPTURE_ROUTE = False


class captured_route:
    """`with captured_route():` -- `_moe_gemm` picks the route a capture would."""

    def __enter__(self):
        global _CAPTURE_ROUTE
        self._prev = _CAPTURE_ROUTE
        _CAPTURE_ROUTE = True

    def __exit__(self, *a):
        global _CAPTURE_ROUTE
        _CAPTURE_ROUTE = self._prev


class decode_step_route:
    """`with decode_step_route():` -- MoE calls inside are decode-step calls."""
    def __enter__(self):
        global _DECODE_STEP
        self._prev = _DECODE_STEP; _DECODE_STEP = True
    def __exit__(self, *a):
        global _DECODE_STEP
        _DECODE_STEP = self._prev


_MX4_OP_WARNED = False


def _mx4_op_available() -> bool:
    """Whether the mx4 route's op exists in this torch. `grouped_mx4_y` calls
    `torch.nn.functional.scaled_grouped_mm`, which is torch 2.10+; the deb is
    built against torch 2.8.0. Every non-Blackwell GPU lands on mx4 (the `fi`
    route is sm_100+), so without this check the captured decode step raised
    AttributeError in every bucket, the failed captures kept ~26 GiB per rank,
    and the first request OOMed (DeepSeek-V4-Flash, 8x H100, 2026-09-23).
    The op must also accept the GPU: torch 2.11 has it on an sm_120 card and
    raises "only supported on CUDA devices with compute capability = [9.0, 10.0]"
    at the first call (RTX PRO 6000, 2026-11-23).
    Read at call time so a test can patch the flag."""
    global _MX4_OP_WARNED
    from tnd.kernels import scaled_grouped_mm_family, v4_moe_mx4
    ok = bool(v4_moe_mx4.HAVE_SCALED_GROUPED_MM)
    why = f"torch {torch.__version__} has no torch.nn.functional.scaled_grouped_mm (torch 2.10+)"
    if ok and torch.cuda.is_available() and not scaled_grouped_mm_family(0):
        # sm_120 and sm_8x: torch has the op but refuses the GPU at the call
        ok = False
        why = ("torch's scaled_grouped_mm runs on sm_90 and the sm_100 family only; this GPU "
               "is sm_%d%d" % torch.cuda.get_device_capability(0))
    if not ok and not _MX4_OP_WARNED:
        _MX4_OP_WARNED = True
        import logging
        logging.getLogger(__name__).warning(
            "%s; DeepSeek-V4's experts take the tiled route instead of mx4.", why)
    return ok


def _moe_gemm(pairs: int | None = None, cuda: bool = True, name: str | None = None):
    name = name or moe_kernel_name()
    if name == "fi-sm12x":
        # Every pair count, eager or captured, on CUDA
        # §6, §7). The CPU twins have no FlashInfer: the tile's torch transcription.
        return "fi-sm12x" if cuda else _moe_gemm_named("tiled", pairs)
    if name == "trtllm":
        # Every size, eager or captured. The weights are in the trtllm layout, which
        # no other route reads, so there is nothing to fall back to: a CPU call is
        # refused in `V4StackedExperts._forward_trtllm`.
        return "trtllm"
    if name == "fi":
        if not cuda:
            return _moe_gemm_named("tiled", pairs)          # CPU twins: no cuBLASLt, no FlashInfer
        capturing = _CAPTURE_ROUTE or (torch.cuda.is_available()
                                       and torch.cuda.is_current_stream_capturing())
        if os.environ.get("TND_V4_MOE_FORCE_MX4") == "1" or os.environ.get("TND_V4_MOE_FORCE_FI") == "1":
            capturing = True
        if (capturing or _DECODE_STEP or pairs is None
                or pairs <= _FI_DECODE_MAX_PAIRS or pairs >= _FI_EAGER_MIN_PAIRS):
            return "fi"
        name = "mx4"                                         # mid-size eager prefills: the mx4 rules below
    if name == "mx4":
        capturing = _CAPTURE_ROUTE or (torch.cuda.is_available()
                                       and torch.cuda.is_current_stream_capturing())
        if not cuda:
            capturing = False; pairs = 0          # CPU twins have no cuBLASLt route: the tile

        # TND_V4_MOE_FORCE_MX4=1: take the captured step's route eagerly at any
        # size, so a profile of an eager step (the kernel census) sees the served kernels.
        if os.environ.get("TND_V4_MOE_FORCE_MX4") == "1":
            capturing = True
        if pairs is not None and pairs > _MX4_MAX_PAIRS:
            name = "tiled"
        elif not capturing and (pairs is None or pairs < _MX4_EAGER_MIN_PAIRS):
            name = "tiled"          # small eager steps: launches dominate, the tile is cheaper
        if name == "mx4" and not _mx4_op_available():
            name = "tiled"          # no F.scaled_grouped_mm in this torch: see _mx4_op_available
    if name in ("tiled", "mx4") and pairs is not None and pairs < _tiled_min_pairs():
        name = "gemv"          # B300 batch 1-5: the GEMV's 0.25 ms beats both (mx4 0.3, tile 0.38)
    if name == "gemv":
        from tnd.kernels.v4_grouped_moe import grouped_mxfp4_gemm
        return grouped_mxfp4_gemm
    if name == "mx4":
        return "mx4"          # needs the layer's blocked scales; V4StackedExperts.forward handles it
    from tnd.kernels.v4_grouped_moe_tiled import grouped_mxfp4_gemm_tiled
    if name == "tiled":
        return grouped_mxfp4_gemm_tiled
    return lambda *a, **kw: grouped_mxfp4_gemm_tiled(*a, a_fp8=True, **kw)


_SM12X_CLASSES_SEEN: set = set()


def _log_sm12x_pairs(pairs: int) -> None:
    """One INFO line the first time `fi-sm12x` runs in each power-of-two class of pair
    counts ([1, 2), [2, 4), ... ), once eager and once inside a capture, so the server log
    shows the route at every size it served in a few dozen lines at most."""
    cls = max(int(pairs), 1).bit_length() - 1
    capturing = torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
    if (cls, capturing) in _SM12X_CLASSES_SEEN:
        return
    _SM12X_CLASSES_SEEN.add((cls, capturing))
    import logging
    logging.getLogger(__name__).info(
        "[TND-V4-MOE] fi-sm12x ran: %d pairs (first call in [%d, %d) pairs, %s)",
        pairs, 1 << cls, 2 << cls, "inside a CUDA-graph capture" if capturing else "eager")


def fi_mask_sentinel(expert_ids: torch.Tensor, weights: torch.Tensor,
                     n_experts: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Fold every out-of-range expert id onto expert 0 with weight 0.

    The EP dispatcher pads its packet with rows whose expert id is the slab
    capacity (49,152 on V4-Flash) -- a sentinel every TND grouped kernel
    understands: `mx4` drops that bin, `tiled`/`gemv` treat an id >= E as zero.
    FlashInfer's fused MoE has no such contract. Handed the sentinel on
    2026-09-21 it indexed a weight slab at expert 49,152, built a TMA
    descriptor on address 0 and failed every CUDA-graph capture on all 8 H200
    ranks (`runs/deepseek-ai_DeepSeek-V4-Flash/tnd/1790015053.log`).

    Both ends of the range fold (`id < 0` and `id >= E` alike -- the rule in
    `docs/models/ARCHITECTURE.md`, "a sentinel is only safe if every stage
    agrees which one it is"). A pad row is zero activation, so expert 0 at
    weight 0 contributes exactly nothing. Two `torch.where`, no host sync:
    this runs inside the captured decode step.
    """
    live = (expert_ids >= 0) & (expert_ids < n_experts)
    ids = torch.where(live, expert_ids, torch.zeros_like(expert_ids))
    wts = torch.where(live, weights, torch.zeros_like(weights))
    return ids, wts


_FI_WRAPPERS: dict = {}
_FI_MAX_TOKENS = int(os.environ.get("TND_V4_MOE_FI_MAX_TOKENS", "8192"))


def _fi_wrapper(n_experts: int, dim: int, inter: int, top_k: int, limit: float, device):
    """One `CuteDslMxfp8Mxfp4MoEWrapper` per (shape, device): the whole model's layers
    share it, since only the weights differ per call. `max_num_tokens` bounds the
    workspace: the largest padded prefill call (`TND_V4_PREFILL_BATCH_TOKENS`)."""
    key = (n_experts, dim, inter, top_k, float(limit), str(device))
    w = _FI_WRAPPERS.get(key)
    if w is None:
        from flashinfer.fused_moe import CuteDslMxfp8Mxfp4MoEWrapper
        w = CuteDslMxfp8Mxfp4MoEWrapper(
            num_experts=n_experts, top_k=top_k, hidden_size=dim, intermediate_size=inter,
            max_num_tokens=_FI_MAX_TOKENS, device=str(device), activation_type=3,
            swiglu_alpha=1.0, swiglu_beta=0.0, swiglu_limit=limit)
        _FI_WRAPPERS[key] = w
    return w


def _moe_gemm_named(name: str, pairs: int | None = None):
    with unittest_free_env("TND_V4_MOE_KERNEL", name):
        return _moe_gemm(pairs, cuda=False)


class unittest_free_env:
    """Set one env var for a `with` block (no unittest dependency)."""
    def __init__(self, key, value):
        self.key, self.value = key, value
    def __enter__(self):
        self.old = os.environ.get(self.key); os.environ[self.key] = self.value
    def __exit__(self, *a):
        if self.old is None:
            os.environ.pop(self.key, None)
        else:
            os.environ[self.key] = self.old


# ---- FlashInfer's TRT-LLM MoE (`TND_V4_MOE_KERNEL=trtllm`) ---------------------
#
# The kernel is `flashinfer.fused_moe.trtllm_fp4_block_scale_routed_moe` (FlashInfer
# 0.6.18, SM100 family): one call runs the routed MoE for precomputed routing --
# MXFP8 activations, MXFP4 weights, fused SwiGLU with clamp, routing-weighted sum.
# It reads its weights in a layout of its own. The index maps below build that
# layout from the checkpoint's; each is a pure function of the shape, so a
# CPU test checks them and their inverse byte for byte, and a GPU test checks
# them against FlashInfer's own `shuffle_matrix_a` / `block_scale_interleave`.

# FlashInfer `srcToDstBlk32RowMap` (flashinfer/utils.py): inside every block of 32
# rows, source row i moves to row _TRTLLM_BLK32[i]. This is the row shuffle
# `get_shuffle_matrix_a_row_indices` applies for `epilogue_tile_m=128`, the value
# vLLM and FlashInfer's own MoE tests use.
_TRTLLM_BLK32 = (0, 8, 16, 24, 1, 9, 17, 25, 2, 10, 18, 26, 3, 11, 19, 27,
                 4, 12, 20, 28, 5, 13, 21, 29, 6, 14, 22, 30, 7, 15, 23, 31)
# flashinfer.ActivationType.Swiglu and flashinfer.RoutingMethodType.Renormalize.
# The routing method is ignored for precomputed routing; Renormalize is what vLLM
# passes, and the launcher accepts it for any top_k <= 32.
_TRTLLM_ACT_SWIGLU = 3
_TRTLLM_ROUTING_RENORMALIZE = 1
# The largest token count the autotuner profiles; larger calls take its tactic.
# Default 16,384: the prompt step budget, so no prompt call runs past the tuned range.
_TRTLLM_TUNE_MAX = int(os.environ.get("TND_V4_MOE_TRTLLM_TUNE_MAX", "16384"))
# Which token counts get a tactic. A call's token count rounds UP to the
# next tuned count and uses that count's tactic.
#   "tnd" (default): `trtllm_tune_buckets` -- FlashInfer's own counts to 4,096, then
#       every 1,024 to 8,192, then every 4,096 to `_TRTLLM_TUNE_MAX`.
#   "flashinfer": FlashInfer's own "hybrid" counts (powers of two to 256, steps of 256
#       to 2,048, steps of 512 to 4,096, then powers of two). With TUNE_MAX=4096 this is
#       the behaviour before the finer tuned counts.
# Why not FlashInfer's own counts at 16,384: above 4,096 they are 8,192 and 16,384
# only, so a 6,144-token call runs the 8,192 tactic. On 1x B200 (2026-11-23,
# `bench_v4_moe_trtllm_tune_max.py`, one layer, 12 rounds) that made 6,144 tokens 29 %
# slower than the 4,096 tactic while 8,192 tokens got 24 % faster.
_TRTLLM_BUCKETS = os.environ.get("TND_V4_MOE_TRTLLM_BUCKETS", "tnd").strip().lower()
_TRTLLM_BUCKET_MODES = ("tnd", "flashinfer")


def trtllm_tune_buckets(tune_max: int) -> tuple[int, ...]:
    """The token counts TND tunes the trtllm MoE at, up to ``tune_max``.

    To 4,096 they are FlashInfer's own (`get_hybrid_num_tokens_buckets`): powers of
    two to 256, steps of 256 to 2,048, steps of 512 to 4,096 -- 20 counts. Above that,
    steps of 1,024 to 8,192 (5,120, 6,144, 7,168, 8,192), then steps of 4,096 to
    ``tune_max`` (12,288, 16,384). ``tune_max`` itself is always included."""
    tune_max = max(1, int(tune_max))
    out = []
    m = 1
    while m <= min(256, tune_max):
        out.append(m)
        m *= 2
    for lo, hi, step in ((256, 2048, 256), (2048, 4096, 512), (4096, 8192, 1024),
                         (8192, tune_max, 4096)):
        v = lo + step
        while v <= min(hi, tune_max):
            out.append(v)
            v += step
    out.append(tune_max)
    return tuple(sorted(set(out)))


_TRTLLM_BUCKET_CACHE: dict = {}


def _trtllm_bucket_list() -> tuple[int, ...] | None:
    """TND's token counts, or None to leave FlashInfer's own in place. Built once
    per (mode, limit): calls read it on the host path of every prompt layer."""
    key = (_TRTLLM_BUCKETS, _TRTLLM_TUNE_MAX)
    if key not in _TRTLLM_BUCKET_CACHE:
        if _TRTLLM_BUCKETS not in _TRTLLM_BUCKET_MODES:
            raise ValueError(f"TND_V4_MOE_TRTLLM_BUCKETS={_TRTLLM_BUCKETS!r}; "
                             f"expected one of {_TRTLLM_BUCKET_MODES}")
        _TRTLLM_BUCKET_CACHE[key] = (trtllm_tune_buckets(_TRTLLM_TUNE_MAX)
                                     if _TRTLLM_BUCKETS == "tnd" else None)
    return _TRTLLM_BUCKET_CACHE[key]


def trtllm_call_tune_max(rows: int) -> int:
    """The ``tune_max_num_tokens`` one kernel call of ``rows`` token rows passes.

    FlashInfer looks a call's tactic up by rounding its row count up to the next of
    its own counts (`map_to_hybrid_bucket`: powers of two above 4,096) and clamping
    the result to ``tune_max_num_tokens``. Passing the TND count the rows round up to
    as that limit makes the clamp land on it: 5,500 rows round to 8,192 and clamp to
    6,144, the count TND tuned. Exact for every row count 1..16,384 (checked against
    FlashInfer 0.6.18, `tests/test_v4_moe_trtllm.py`). FlashInfer reads the value
    for nothing else on this kernel (`fused_moe/core.py`, `_make_tuning_config`).

    The other way, `autotune(False, tuning_buckets=...)` around every call, costs
    ~50 us of host time per call (FlashInfer re-derives the override config each
    call), measured on an EP4-shaped 512-row call on a B200, where the host time
    is the call time. With ``TND_V4_MOE_TRTLLM_BUCKETS=flashinfer`` every call
    passes `_TRTLLM_TUNE_MAX`, as before the finer tuned counts."""
    import bisect
    buckets = _trtllm_bucket_list()
    if buckets is None:
        return _TRTLLM_TUNE_MAX
    i = bisect.bisect_left(buckets, int(rows))
    return buckets[min(i, len(buckets) - 1)]


def trtllm_bucket_scope(cache: str | None = None):
    """The FlashInfer autotuner context `trtllm_autotune` profiles inside: TND's
    counts (`trtllm_tune_buckets`) as the tuned token counts, or FlashInfer's own
    with ``TND_V4_MOE_TRTLLM_BUCKETS=flashinfer``. Calls need no context: each
    passes `trtllm_call_tune_max`, which lands FlashInfer's own lookup on these counts."""
    from flashinfer.autotuner import autotune
    buckets = _trtllm_bucket_list()
    if buckets is None:
        return autotune(True, cache=cache)
    return autotune(True, cache=cache, tuning_buckets=buckets, round_up=True)
# Set by the first eager call: from then on FlashInfer's module is built and its
# cubins are loaded, so a call inside a CUDA-graph capture only looks up a tactic.
_TRTLLM_READY = False
# (n_experts, swiglu_limit, device) -> (alpha, beta, clamp), shared by all layers.
_TRTLLM_CONSTS: dict = {}


def trtllm_shuffle_rows(m: int) -> torch.Tensor:
    """Gather index of FlashInfer's row shuffle (`shuffle_matrix_a`, epilogue tile
    128): shuffled row r is source row ``index[r]``. ``m`` must be a multiple of 32."""
    if m % 32:
        raise ValueError(f"the trtllm row shuffle works in blocks of 32 rows; got {m} rows")
    old = torch.arange(m, dtype=torch.long)
    new = (old // 32) * 32 + torch.tensor(_TRTLLM_BLK32, dtype=torch.long)[old % 32]
    index = torch.empty(m, dtype=torch.long)
    index[new] = old
    return index


def trtllm_w13_rows(inter: int) -> torch.Tensor:
    """Gather index from the checkpoint's w1|w3 rows to the trtllm rows: trtllm row
    r holds checkpoint row ``index[r]`` (gate rows [0, inter), up rows [inter, 2*inter)).

    Two steps, as vLLM's `convert_weight_to_mxfp4_moe_kernel_format` does them:
    the rows interleave one by one, up first -- [up_0, gate_0, up_1, gate_1, ...],
    FlashInfer's `reorder_rows_for_gated_act_gemm` of [w3; w1] -- and then the
    32-row block shuffle. Up comes first because the kernel's SwiGLU clamps its
    first operand on both sides and activates its second; V4's clamp is
    asymmetric, so the order decides which half is clamped how."""
    j = torch.arange(inter, dtype=torch.long)
    pair = torch.empty(2 * inter, dtype=torch.long)
    pair[0::2] = inter + j          # up (w3): the kernel's linear operand
    pair[1::2] = j                  # gate (w1): the operand it activates
    return pair[trtllm_shuffle_rows(2 * inter)]


def trtllm_w2_rows(dim: int) -> torch.Tensor:
    """Gather index for w2: the 32-row block shuffle only."""
    return trtllm_shuffle_rows(dim)


def trtllm_sf_offsets(rows: int, cols: int) -> torch.Tensor:
    """``[rows, cols]`` -> flat offset of each E8M0 scale byte in the 128x4 swizzled
    layout FlashInfer's `block_scale_interleave` writes (and cuBLASLt reads:
    `tnd.kernels.v4_moe_mx4.blocked_scales` is the same order). Tiles of 128 rows
    x 4 columns, row-major over tiles; inside a tile, row r and column c sit at
    (r % 32) * 16 + (r // 32) * 4 + c. Exact sizes only: no padding to undo."""
    if rows % 128 or cols % 4:
        raise ValueError(f"the 128x4 scale layout needs rows % 128 == 0 and cols % 4 == 0; "
                         f"got {rows} x {cols}")
    r = torch.arange(rows, dtype=torch.long).unsqueeze(1)
    c = torch.arange(cols, dtype=torch.long).unsqueeze(0)
    return (((r // 128) * (cols // 4) + c // 4) * 512
            + (r % 32) * 16 + ((r % 128) // 32) * 4 + c % 4)


def _relayout_stack(packed: torch.Tensor, scale: torch.Tensor, rows_index: torch.Tensor):
    E, rows, cols = scale.shape
    g = rows_index.to(packed.device)
    offs = trtllm_sf_offsets(rows, cols).reshape(-1).to(scale.device)
    out = torch.empty_like(scale).reshape(E, rows * cols)
    out[:, offs] = scale[:, g].reshape(E, rows * cols)
    return packed[:, g].contiguous(), out.reshape(E, rows, cols)


def _relayout_stack_inverse(packed: torch.Tensor, scale: torch.Tensor, rows_index: torch.Tensor):
    E, rows, cols = scale.shape
    inv = torch.argsort(rows_index).to(packed.device)        # checkpoint row h sits at trtllm row inv[h]
    offs = trtllm_sf_offsets(rows, cols).to(scale.device)[inv].reshape(-1)
    return (packed[:, inv].contiguous(),
            scale.reshape(E, rows * cols)[:, offs].reshape(E, rows, cols))


def trtllm_relayout(w13_packed, w13_scale, w2_packed, w2_scale):
    """Checkpoint ("halves") expert stacks -> the trtllm layout. All four are
    ``[E, rows, cols]`` uint8: w13 ``[E, 2I, D/2]`` + ``[E, 2I, D/32]``, w2
    ``[E, D, I/2]`` + ``[E, D, I/32]``. Rows move by `trtllm_w13_rows` /
    `trtllm_w2_rows`; each scale byte then moves to its `trtllm_sf_offsets` slot.
    `V4StackedExperts.assign` writes the same bytes slab by slab at load; this
    whole-stack form is the reference the tests hold it to."""
    inter = w13_packed.shape[1] // 2
    dim = w2_packed.shape[1]
    p13, s13 = _relayout_stack(w13_packed, w13_scale, trtllm_w13_rows(inter))
    p2, s2 = _relayout_stack(w2_packed, w2_scale, trtllm_w2_rows(dim))
    return p13, s13, p2, s2


def trtllm_relayout_inverse(w13_packed, w13_scale, w2_packed, w2_scale):
    """The exact inverse of `trtllm_relayout`: trtllm stacks -> checkpoint bytes."""
    inter = w13_packed.shape[1] // 2
    dim = w2_packed.shape[1]
    p13, s13 = _relayout_stack_inverse(w13_packed, w13_scale, trtllm_w13_rows(inter))
    p2, s2 = _relayout_stack_inverse(w2_packed, w2_scale, trtllm_w2_rows(dim))
    return p13, s13, p2, s2


def trtllm_routing(expert_ids: torch.Tensor, weights: torch.Tensor,
                   n_experts: int) -> tuple[torch.Tensor, torch.Tensor]:
    """TND's routing -> the kernel's unpacked precomputed routing ``(ids, weights)``.

    ``expert_ids`` ``[T, S]`` (int64 from the gate's topk or from a hash layer's
    `tid2eid` table, int32 from the EP dispatcher) become int32; ``weights``
    ``[T, S]`` become fp32, which the kernel consumes as-is -- the packed format
    (``id << 16 | bf16 weight``) would round every routing weight to bf16. Hash
    layers need nothing else: the kernel sees ids and weights, not how they were
    chosen. Out-of-range ids (the EP dispatcher's padding sentinel) fold onto
    expert 0 at weight 0 (`fi_mask_sentinel`), so no id outside [0, n_experts)
    reaches the kernel. On CUDA all of it is one launch (`route_prep`); the
    chain below is its twin."""
    from tnd.kernels.v4_decode_fused import part_on, route_prep
    if expert_ids.is_cuda and part_on("moe"):
        return route_prep(expert_ids, weights, n_experts)
    ids = expert_ids if expert_ids.dtype == torch.int32 else expert_ids.to(torch.int32)
    wts = weights if weights.dtype == torch.float32 else weights.float()
    ids, wts = fi_mask_sentinel(ids, wts, n_experts)
    return ids.contiguous(), wts.contiguous()


def trtllm_gemm1_consts(n_experts: int, swiglu_limit: float, device) -> tuple:
    """The per-expert SwiGLU controls, ``[n_experts]`` fp32 each.

    The kernel computes, per expert, with x0 the first (up) half and x1 the
    second (gate) half of the w1|w3 product:
        x1 = min(x1, clamp); x0 = clamp(x0, -clamp, clamp)
        h  = x1 * sigmoid(alpha * x1) * (x0 + beta)
    (`gatedSilu`, csrc/fused_moe/trtllm_backend/trtllm_fused_moe_dev_kernel.cu:63).
    V4 is ``silu(min(gate, L)) * clamp(up, -L, L)``: alpha = 1, beta = 0, clamp = L,
    the same L for every expert. All three are passed explicitly rather than left
    to the kernel's defaults; with ``swiglu_limit <= 0`` (no clamp) clamp is None."""
    alpha = torch.ones(n_experts, dtype=torch.float32, device=device)
    beta = torch.zeros(n_experts, dtype=torch.float32, device=device)
    clamp = (torch.full((n_experts,), float(swiglu_limit), dtype=torch.float32, device=device)
             if swiglu_limit > 0 else None)
    return alpha, beta, clamp


def trtllm_max_rows(top_k: int, n_experts: int) -> int:
    """Most tokens one kernel call may take. The batched GEMM's grid Y is at most
    ``num_tokens * top_k / tile + n_experts`` CTAs and must stay <= 65,535; with the
    smallest tile (8 tokens) that bounds num_tokens (vLLM `TrtLlmMxfp4ExpertsModular.
    _max_supported_tokens`). V4-Flash: 87,038 tokens at top_k 6. A larger call is
    split into calls of this many tokens."""
    return max(1, (65535 - int(n_experts)) * 8 // int(top_k))


def trtllm_moe_kwargs(se: "V4StackedExperts", xq: torch.Tensor, xsf: torch.Tensor,
                      ids: torch.Tensor, wts: torch.Tensor, consts: tuple,
                      out: torch.Tensor, tune_max: int) -> dict:
    """The keyword arguments of one `trtllm_fp4_block_scale_routed_moe` call.

    ``xq`` ``[T, D]`` e4m3 and ``xsf`` ``[T, D/32]`` E8M0 bytes (uint8, row-major,
    NOT swizzled) from `flashinfer.mxfp8_quantize`; ``ids``/``wts`` from
    `trtllm_routing`; ``consts`` from `trtllm_gemm1_consts`; ``out`` ``[T, D]``
    bf16. The kernel checks the scale tensors' dtype (float8_e4m3fn) and derives
    the block size from their element count, so the E8M0 bytes are passed as an
    e4m3 VIEW -- the bytes do not change. All experts are local: offset 0, count
    E; under EP the stack already holds only this rank's experts and the ids are
    local ones."""
    alpha, beta, clamp = consts
    e4m3 = torch.float8_e4m3fn
    return dict(
        topk_ids=(ids, wts), routing_bias=None,
        hidden_states=xq, hidden_states_scale=xsf.view(e4m3),
        gemm1_weights=se.w13_packed, gemm1_weights_scale=se.w13_scale.view(e4m3),
        gemm1_bias=None, gemm1_alpha=alpha, gemm1_beta=beta, gemm1_clamp_limit=clamp,
        gemm2_weights=se.w2_packed, gemm2_weights_scale=se.w2_scale.view(e4m3),
        gemm2_bias=None,
        output1_scale_scalar=None, output1_scale_gate_scalar=None, output2_scale_scalar=None,
        num_experts=se.n_experts, top_k=int(ids.shape[1]), n_group=None, topk_group=None,
        intermediate_size=se.inter, local_expert_offset=0, local_num_experts=se.n_experts,
        routed_scaling_factor=None, routing_method_type=_TRTLLM_ROUTING_RENORMALIZE,
        do_finalize=True, activation_type=_TRTLLM_ACT_SWIGLU,
        output=out, tune_max_num_tokens=int(tune_max))


def tune_cache_root(env) -> str:
    """The directory start-up tactics and route tables persist in.

    The first of: ``$FLASHINFER_WORKSPACE_BASE/tnd_autotune`` (the disk
    FlashInfer's own JIT cache persists on; the autobench contracts set it to
    ``/mnt/tnd-cache/flashinfer-jit``), ``$HF_HOME/tnd_autotune`` or the parent
    of ``$HF_HUB_CACHE`` (the disk the weights live on), else
    ``${XDG_CACHE_HOME:-~/.cache}/tnd/autotune``.

    The weights disk comes before the home directory because the home directory
    is the boot disk on a rented node: a B300 slot with only ``HF_HOME`` set
    wrote its trtllm MoE tactics to ``~/.cache`` and its first start tuned for
    2,903 s; a start that found the file on the same disk took 0.8-1.1 s on a
    B200."""
    base = env.get("FLASHINFER_WORKSPACE_BASE")
    if base:
        return os.path.join(base, "tnd_autotune")
    hf_home = env.get("HF_HOME")
    if hf_home:
        return os.path.join(hf_home, "tnd_autotune")
    hub = (env.get("HF_HUB_CACHE") or "").rstrip("/")
    if hub:
        return os.path.join(os.path.dirname(hub) or hub, "tnd_autotune")
    home = env.get("HOME") or os.path.expanduser("~")
    return os.path.join(env.get("XDG_CACHE_HOME") or os.path.join(home, ".cache"),
                        "tnd", "autotune")


def _dir_writable(path: str) -> bool:
    """True when ``path`` exists or can be made, and can be written."""
    try:
        os.makedirs(path, exist_ok=True)
    except OSError:
        return False
    return os.access(path, os.W_OK | os.X_OK)


def trtllm_tune_cache_file(env, *args, **kw) -> str:
    """`trtllm_tune_cache_path`, made writable. The Hugging Face cache's disk is
    a new candidate (2026-11-30) and may be a read-only mount; there the file goes
    to the home cache, as before that change, instead of failing the start. An
    explicit ``TND_V4_MOE_TRTLLM_TUNE_CACHE`` and the FlashInfer workspace are
    used as given."""
    path = trtllm_tune_cache_path(env, *args, **kw)
    if (env.get("TND_V4_MOE_TRTLLM_TUNE_CACHE") or env.get("FLASHINFER_WORKSPACE_BASE")
            or _dir_writable(os.path.dirname(path) or ".")):
        return path
    home_env = {k: v for k, v in env.items() if k not in ("HF_HOME", "HF_HUB_CACHE")}
    return trtllm_tune_cache_path(home_env, *args, **kw)


def trtllm_tune_cache_path(env, gpu: str, fi_version: str, n_experts: int,
                           dim: int, inter: int, buckets: str | None = None) -> str:
    """Where the tuned tactics live between starts.

    ``TND_V4_MOE_TRTLLM_TUNE_CACHE`` names the file outright. Otherwise it goes
    under `tune_cache_root`: the FlashInfer workspace, else the Hugging Face
    cache's disk, else ``${XDG_CACHE_HOME:-~/.cache}/tnd/autotune/``.
    The name carries the expert geometry, the GPU and the FlashInfer version:
    FlashInfer keys a tactic by token count, hidden size and top_k only, so two
    MoE shapes sharing one file would trade tactics, and it refuses a file
    written on another GPU or version rather than overwriting it.

    ``buckets`` (e.g. ``"tnd16384"``, from `trtllm_tune_tag`) names the bucket
    mode and limit. With it, a file written under another mode or limit is
    never reused, and ``reused`` means every bucket was already tuned."""
    import re
    explicit = env.get("TND_V4_MOE_TRTLLM_TUNE_CACHE")
    if explicit:
        return explicit
    root = tune_cache_root(env)
    name = f"v4_moe_trtllm-E{n_experts}-H{dim}-I{inter}-{gpu}-fi{fi_version}"
    if buckets:
        name += f"-{buckets}"
    return os.path.join(root, re.sub(r"[^A-Za-z0-9._-]+", "_", name) + ".json")


def trtllm_tune_tag() -> str:
    """The bucket mode and limit as a file-name tag: ``"tnd16384"``, ``"flashinfer4096"``."""
    return f"{_TRTLLM_BUCKETS}{_TRTLLM_TUNE_MAX}"


def trtllm_autotune(se: "V4StackedExperts", top_ks, local: tuple | None = None) -> dict:
    """Tune FlashInfer's trtllm MoE for this expert geometry, once per top_k, before
    any CUDA-graph capture. Returns ``{buckets, top_ks, seconds, cache, reused}``.

    Inside `trtllm_bucket_scope(cache=path)` one call per top_k
    profiles every tactic at every token count of `trtllm_tune_buckets` up to
    `_TRTLLM_TUNE_MAX` (or FlashInfer's own counts with
    ``TND_V4_MOE_TRTLLM_BUCKETS=flashinfer``) and keeps the fastest; the context
    loads ``path`` first, so a bucket already in the file is not profiled again,
    and saves it on exit. Afterwards every call -- eager or replayed -- looks its
    tactic up by token count; nothing is profiled inside a capture. One layer
    suffices: a tactic depends on shapes, not on weight values.

    Under expert parallelism each rank tunes alone (no process group): the
    kernel has no collective inside it, so ranks choosing different tactics
    differ in speed only."""
    import flashinfer
    from flashinfer.fused_moe.utils import get_hybrid_num_tokens_buckets
    if not se.trtllm_layout:
        raise RuntimeError("trtllm_autotune: these experts are not in the trtllm layout")
    dev = se.w13_packed.device
    path = trtllm_tune_cache_file(os.environ, torch.cuda.get_device_name(dev),
                                  getattr(flashinfer, "__version__", "unknown"),
                                  se.n_experts, se.dim, se.inter, trtllm_tune_tag())
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    reused = os.path.isfile(path)
    buckets = _trtllm_bucket_list() or get_hybrid_num_tokens_buckets(_TRTLLM_TUNE_MAX)
    se._trtllm_consts(dev)                       # built outside the tuning context
    t0 = time.perf_counter()
    with torch.no_grad(), trtllm_bucket_scope(cache=path):
        for k in sorted({int(k) for k in top_ks}):
            # One row is enough: the tuner synthesises its own inputs per bucket.
            x = torch.zeros(1, se.dim, dtype=torch.bfloat16, device=dev)
            ids = (torch.arange(k, device=dev) % se.n_experts).view(1, k).to(torch.int32)
            wts = torch.full((1, k), 1.0 / k, device=dev)
            se._forward_trtllm(x, ids, wts)
            if local is not None:
                # Tensor parallelism: the serving call is `forward_local` (the
                # global expert count with this rank's local range), a
                # different kernel call that tunes on its own.
                E, off = int(local[0]), int(local[1])
                ids_g = (torch.arange(k, device=dev) % E).view(1, k).to(torch.int32)
                se.forward_local(x, ids_g, wts, E, off)
    torch.cuda.synchronize(dev)
    return {"buckets": len(buckets), "top_ks": sorted({int(k) for k in top_ks}),
            "seconds": time.perf_counter() - t0, "cache": path, "reused": reused}


class V4StackedExperts(nn.Module):
    """Routed experts for one layer, stacked and MXFP4-packed."""

    def __init__(self, n_experts: int, dim: int, inter: int,
                 swiglu_limit: float = 0.0, block: int = MXFP4_BLOCK,
                 dtype: torch.dtype = torch.bfloat16, layout: str | None = None):
        super().__init__()
        for name, k in (("dim", dim), ("inter", inter)):
            if k % block or k % 2:
                raise ValueError(
                    f"{name}={k} must be even and a multiple of the MX block "
                    f"{block}; a partial block has no scale of its own")
        self.n_experts = n_experts
        self.dim = dim
        self.inter = inter
        self.block = block
        self.swiglu_limit = swiglu_limit
        self.compute_dtype = dtype
        layout = w13_layout_name(dim, inter) if layout is None else layout
        if layout not in _W13_LAYOUTS:
            raise ValueError(f"layout={layout!r}; expected one of {_W13_LAYOUTS}")
        if layout == "interleave64" and inter % 64:
            raise ValueError(f"the interleave64 w13 layout needs inter % 64 == 0, got {inter}")
        if layout == "trtllm" and (dim % 256 or inter % 128):
            # 128-row scale tiles over w13 (2*inter rows) and w2 (dim rows), 4-column
            # scale tiles over dim/32 and inter/32, and FlashInfer's MXFP8 activation
            # alignment of 256 (vLLM rounds the same two sizes up for this kernel).
            raise ValueError(f"the trtllm layout needs dim % 256 == 0 and inter % 128 == 0, "
                             f"got dim={dim}, inter={inter}")
        if moe_kernel_name() == "fi-sm12x":
            _require_fi_sm12x()          # before any weight loads or any scale grid is rewritten
        self.w13_interleave64 = layout == "interleave64"
        # TRT-LLM layout: w13 AND w2 rows shuffled, scales in the 128x4 swizzle --
        # written that way by `assign`, readable only by `_forward_trtllm`.
        self.trtllm_layout = layout == "trtllm"
        # gate (w1) occupies rows [0, inter); up (w3) occupies [inter, 2*inter).
        self.register_buffer("w13_packed",
                             torch.zeros(n_experts, 2 * inter, dim // 2,
                                         dtype=torch.uint8), persistent=True)
        self.register_buffer("w13_scale",
                             torch.zeros(n_experts, 2 * inter, dim // block,
                                         dtype=torch.uint8), persistent=True)
        self.register_buffer("w2_packed",
                             torch.zeros(n_experts, dim, inter // 2,
                                         dtype=torch.uint8), persistent=True)
        self.register_buffer("w2_scale",
                             torch.zeros(n_experts, dim, inter // block,
                                         dtype=torch.uint8), persistent=True)

    # ---- loading ------------------------------------------------------------

    def rows_for(self, which: str):
        """Which buffer and row range a checkpoint weight belongs to."""
        if which == "w1":
            return "w13", 0, self.inter
        if which == "w3":
            return "w13", self.inter, 2 * self.inter
        if which == "w2":
            return "w2", 0, self.dim
        raise KeyError(f"unknown expert weight {which!r}; expected w1, w2 or w3")

    def assign(self, expert: int, which: str, packed: torch.Tensor,
               scale: torch.Tensor) -> None:
        """Write one checkpoint expert weight into its slice of the stack."""
        buf, lo, hi = self.rows_for(which)
        if getattr(self, "_sm12x_scales", False):
            raise RuntimeError("these experts' scales were moved to FlashInfer's sm_120 layout "
                               "by the first forward; load every weight before the first forward")
        if self.trtllm_layout:
            self._assign_trtllm(expert, which, buf, hi - lo, packed, scale)
            return
        idx = self._w13_row_index(which) if (buf == "w13" and self.w13_interleave64) else None
        # REINTERPRET THE BYTES; DO NOT CONVERT THE VALUES.
        #
        # `dst[...] = src` converts when the dtypes differ, and the checkpoint's
        # scale grid is F8_E8M0 -- a FLOAT8 dtype. Assigning it into a uint8
        # buffer therefore ran a float->int conversion and destroyed every
        # exponent byte: 2**-127 became 0. The packed weights are I8, and
        # int8 -> uint8 is modular, so those survived bit-exact.
        #
        # That asymmetry is the whole bug, and it is why it hid for so long:
        # `_packed` compared byte-identical against the checkpoint while
        # `_scale` differed in all 262,144 bytes. Measured on a B300
        # (2026-09-08): every one of 36 checked grids wrong, and the model
        # produced " the capital of the France? The capital of the France?".
        #
        # The per-expert path had this right all along --
        # `dst.copy_(src.view(dst.dtype) ...)` in deepseek_v4_weights.py -- so
        # the two storage forms were fed differently and only one was correct.
        #
        # The shape check now covers the SCALE too. It previously validated
        # only `packed`, so a mis-shaped grid would broadcast or throw from
        # torch rather than name the expert.
        for name, src, dstbuf in (("packed", packed, f"{buf}_packed"),
                                  ("scale", scale, f"{buf}_scale")):
            dst = getattr(self, dstbuf)[expert, lo:hi] if idx is None else getattr(self, dstbuf)[expert]
            if idx is not None and tuple(src.shape) != (hi - lo,) + tuple(dst.shape[1:]):
                raise ValueError(
                    f"expert {expert} {which} {name}: checkpoint {tuple(src.shape)} vs slot "
                    f"{(hi - lo,) + tuple(dst.shape[1:])} (interleave64 rows)")
            if idx is None and tuple(src.shape) != tuple(dst.shape):
                raise ValueError(
                    f"expert {expert} {which} {name}: checkpoint "
                    f"{tuple(src.shape)} vs slot {tuple(dst.shape)}")
            if src.dtype != dst.dtype:
                if src.element_size() != dst.element_size():
                    raise ValueError(
                        f"expert {expert} {which} {name}: cannot reinterpret "
                        f"{src.dtype} ({src.element_size()}B) as {dst.dtype} "
                        f"({dst.element_size()}B) -- a value conversion here "
                        f"would silently rewrite the payload")
                src = src.view(dst.dtype)
            if idx is None:
                dst.copy_(src)
            else:
                # `index_copy_` (unlike `copy_`) needs the source on the destination's
                # device: the checkpoint slab arrives on the CPU.
                dst.index_copy_(0, idx.to(dst.device), src.to(dst.device, non_blocking=True))

    def _w13_row_index(self, which: str) -> torch.Tensor:
        """Destination rows of a checkpoint w1 (gate) / w3 (up) slab in the
        interleave64 layout: block j of 64 rows goes to [128 j + off, 128 j + off + 64),
        off = 0 for up ("linear" half first), 64 for gate."""
        cache = getattr(self, "_w13_row_idx", None)
        if cache is None:
            cache = self._w13_row_idx = {}
        if which not in cache:
            off = 0 if which == "w3" else 64
            j = torch.arange(self.inter, dtype=torch.long)
            cache[which] = (j // 64) * 128 + off + (j % 64)
        return cache[which]

    def _assign_trtllm(self, expert: int, which: str, buf: str, rows: int,
                       packed: torch.Tensor, scale: torch.Tensor) -> None:
        """`assign` for the trtllm layout: each checkpoint row goes straight to its
        trtllm row, each scale byte straight to its swizzled slot -- the bytes
        `trtllm_relayout` would produce for the whole stack, with no second copy
        of the 137 GiB. Same byte reinterpretation and shape checks as `assign`."""
        dst_rows, dst_offs = self._trtllm_slab_index(which, getattr(self, f"{buf}_packed").device)
        for name, src, dstbuf in (("packed", packed, f"{buf}_packed"),
                                  ("scale", scale, f"{buf}_scale")):
            dst = getattr(self, dstbuf)[expert]
            want = (rows,) + tuple(dst.shape[1:])
            if tuple(src.shape) != want:
                raise ValueError(f"expert {expert} {which} {name}: checkpoint {tuple(src.shape)} "
                                 f"vs slot {want} (trtllm rows)")
            if src.dtype != dst.dtype:
                if src.element_size() != dst.element_size():
                    raise ValueError(
                        f"expert {expert} {which} {name}: cannot reinterpret {src.dtype} "
                        f"({src.element_size()}B) as {dst.dtype} ({dst.element_size()}B) -- a "
                        f"value conversion here would silently rewrite the payload")
                src = src.view(dst.dtype)
            src = src.to(dst.device, non_blocking=True)
            if name == "packed":
                dst.index_copy_(0, dst_rows, src)
            else:
                dst.view(-1).index_copy_(0, dst_offs, src.reshape(-1))

    def _trtllm_slab_index(self, which: str, device):
        """(destination rows ``[rows]``, destination scale offsets ``[rows * cols]``)
        of one checkpoint slab in the trtllm layout, cached per device."""
        cache = getattr(self, "_trtllm_idx", None)
        if cache is None:
            cache = self._trtllm_idx = {}
        key = (which, str(device))
        if key not in cache:
            buf, lo, hi = self.rows_for(which)
            if buf == "w13":
                gather, cols = trtllm_w13_rows(self.inter), self.dim // self.block
            else:
                gather, cols = trtllm_w2_rows(self.dim), self.inter // self.block
            inv = torch.argsort(gather)[lo:hi]          # checkpoint row lo + i -> trtllm row inv[i]
            offs = trtllm_sf_offsets(gather.numel(), cols)[inv].reshape(-1)
            cache[key] = (inv.to(device), offs.to(device))
        return cache[key]

    def _trtllm_consts(self, device=None) -> tuple:
        """The SwiGLU controls (`trtllm_gemm1_consts`), built once per (expert count,
        limit, device) and shared by every layer. Built on the first eager call;
        inside a capture they must already exist, or their fill kernels would
        become graph nodes owned by the capture's pool."""
        device = self.w13_packed.device if device is None else device
        key = (self.n_experts, float(self.swiglu_limit), str(device))
        consts = _TRTLLM_CONSTS.get(key)
        if consts is None:
            if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "V4StackedExperts: the trtllm SwiGLU controls must be built before a "
                    "CUDA-graph capture (any eager trtllm call or trtllm_autotune builds them)")
            consts = _TRTLLM_CONSTS[key] = trtllm_gemm1_consts(
                self.n_experts, self.swiglu_limit, device)
        return consts

    def _blocked_scales(self):
        """cuBLASLt's swizzled layout of this layer's E8M0 scale grids, built on
        first use from the checkpoint's row layout (`kernels/v4_moe_mx4`)."""
        if getattr(self, "_w13_scale_blk", None) is None:
            if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "V4StackedExperts: the blocked scale layout must be built before "
                    "a CUDA-graph capture (an eager forward does it); building it inside "
                    "the capture would replay ~500 kernels per layer every step")
            from tnd.kernels.v4_moe_mx4 import blocked_scales_stack
            self._w13_scale_blk = blocked_scales_stack(self.w13_scale)
            self._w2_scale_blk = blocked_scales_stack(self.w2_scale)
        return self._w13_scale_blk, self._w2_scale_blk

    # ---- forward ------------------------------------------------------------

    def forward(self, x: torch.Tensor, expert_ids: torch.Tensor,
                weights: torch.Tensor, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """``x`` ``[T, dim]``, ``expert_ids``/``weights`` ``[T, S]`` -> ``[T, dim]``.

        Two grouped launches: one for w1|w3 together, one for w2.

        ``out_dtype`` bf16 lets the trtllm and fi routes return their kernel's
        bf16 output without the fp32 copy. Every other route, and any other
        ``out_dtype``, returns fp32: rounding an fp32 sum here and again after the shared-expert
        add would round twice.
        """
        T, S = expert_ids.shape
        if self.trtllm_layout:
            # Only the trtllm kernel reads this layout; any other route would read
            # shuffled rows and swizzled scales as if they were the checkpoint's.
            if moe_kernel_name() != "trtllm":
                raise RuntimeError(
                    f"these experts were loaded in the trtllm layout, but TND_V4_MOE_KERNEL="
                    f"{moe_kernel_name()!r}; the layout is chosen at load and only "
                    "TND_V4_MOE_KERNEL=trtllm reads it")
            return self._forward_trtllm(x, expert_ids, weights, out_dtype)
        kernel = moe_kernel_name()
        if kernel == "trtllm" and os.environ.get("TND_V4_MOE_KERNEL") is None:
            kernel = _non_trtllm_kernel()       # default trtllm, a stack it did not fit (w13_layout_name)
        if kernel in ("mx4", "fi"):
            # Build the blocked scale layout on the FIRST forward, whichever
            # kernel this call routes to. Built lazily inside a CUDA-graph
            # capture, its ~500 small ops per layer became graph nodes and every
            # replay re-ran them: the batch-32 step went 83 -> 260 ms.
            self._blocked_scales()
        gemm = _moe_gemm(T * S, cuda=x.is_cuda, name=kernel)
        if getattr(self, "_sm12x_scales", False) and gemm != "fi-sm12x":
            # `_fi_sm12x_scales` replaced the checkpoint's scale grids with FlashInfer's
            # layout; any other route would read them as row-major E8M0 grids.
            raise RuntimeError(
                f"these experts' scales are in FlashInfer's sm_120 layout (fi-sm12x ran), but "
                f"this call routes to {gemm if isinstance(gemm, str) else 'a TND kernel'}; "
                "the layout is decided by the first forward and only fi-sm12x reads it")
        if gemm == "fi-sm12x":
            return self._forward_fi_sm12x(x, expert_ids, weights, out_dtype)
        if gemm == "trtllm":
            return self._forward_trtllm(x, expert_ids, weights)    # refuses this layout
        if gemm == "fi":
            return self._forward_fi(x, expert_ids, weights, out_dtype)
        if gemm == "mx4":
            from tnd.kernels.v4_moe_mx4 import grouped_mx4
            from tnd.kernels.v4_decode_fused import part_on
            terms = int(os.environ.get("TND_V4_MOE_MX4_TERMS", "2"))
            w13b, w2b = self._blocked_scales()
            if part_on("moe"):
                return self._forward_mx4_fused(x, expert_ids, weights, w13b, w2b, terms)
            if self.w13_interleave64:
                raise RuntimeError("the unfused mx4 epilogue does not read the interleave64 layout; "
                                   "use TND_V4_FUSED_PARTS including moe, or TND_V4_W13_LAYOUT=halves")
            gemm = lambda xx, packed, scale, ids, block, out_dtype: grouped_mx4(   # noqa: E731
                xx, packed, w13b if packed is self.w13_packed else w2b, ids, terms, out_dtype)
        if os.environ.get("TND_V4_CHECK_IDS") == "1":
            # OPT-IN, because `.min()`/`.max()` are GPU->CPU syncs and there are
            # 86 grouped calls per decode step. The kernel already treats an
            # out-of-range id as zero; this says so out loud instead. Hash
            # routing (layers 0-2) reads its ids from a checkpoint table rather
            # than a topk, so a mis-loaded `tid2eid` is the way they go bad.
            lo, hi = int(expert_ids.min()), int(expert_ids.max())
            if lo < 0 or hi >= self.n_experts:
                raise ValueError(
                    f"expert ids span [{lo}, {hi}] but this layer has "
                    f"{self.n_experts} experts. The per-expert path drops such "
                    f"ids silently, so the two paths would disagree here.")
        gu = gemm(x, self.w13_packed, self.w13_scale, expert_ids,
                  self.block, out_dtype=torch.float32)
        if self.w13_interleave64:
            v = gu.reshape(*gu.shape[:-1], self.inter // 64, 2, 64)
            up = v[..., 0, :].reshape(*gu.shape[:-1], self.inter)
            gate = v[..., 1, :].reshape(*gu.shape[:-1], self.inter)
        else:
            gate = gu[..., : self.inter]
            up = gu[..., self.inter:]
        if self.swiglu_limit > 0:
            # ASYMMETRIC, as in the reference: up bounded both sides, gate only
            # from above. Swapping the halves would silently exchange these.
            up = torch.clamp(up, min=-self.swiglu_limit, max=self.swiglu_limit)
            gate = torch.clamp(gate, max=self.swiglu_limit)
        h = F.silu(gate) * up                                  # [T, S, inter]

        # Each (token, slot) pair has its own input row now, so the pairs become
        # the rows and each carries a single expert.
        h_flat = h.reshape(T * S, self.inter).to(self.compute_dtype)
        ids_flat = expert_ids.reshape(T * S, 1)
        out = gemm(h_flat, self.w2_packed, self.w2_scale, ids_flat,
                   self.block, out_dtype=torch.float32)
        out = out.reshape(T, S, self.dim)
        return (out * weights.unsqueeze(-1).float()).sum(dim=1)

    def _forward_mx4_fused(self, x, expert_ids, weights, w13b, w2b, terms):
        """The mx4 route with ONE plan for both GEMMs and fused epilogues
        (plan-2026-09-11 step 4): gather + SwiGLU after w1|w3, gather + routing
        weights after w2. The torch chain in `forward` is the reference.

        With `TND_V4_MX4_ACT_FUSED=1` (fusion 1/5
        of the V4 serving fusions) the SwiGLU epilogue also writes
        the w2 GEMM's MXFP4 activation operands, so the `mx4_rows` launch for `h`
        disappears: one launch less per MoE layer."""
        from tnd.kernels.v4_moe_mx4 import _plan, grouped_mx4_y, grouped_mx4_y_act
        from tnd.kernels.v4_decode_fused import (mx4_act_fused_on, mx4_gather_swiglu,
                                                 mx4_gather_swiglu_quant, mx4_gather_wsum)
        T, S = expert_ids.shape
        plan = _plan(expert_ids, self.n_experts, terms=terms)          # one launch
        row_of = plan.row_of
        y1 = grouped_mx4_y(x, self.w13_packed, w13b, plan, S, terms)          # [R*terms, 2*inter]
        if mx4_act_fused_on():
            a, s = mx4_gather_swiglu_quant(y1, row_of, self.inter, terms, self.swiglu_limit,
                                           plan.R, interleave64=self.w13_interleave64)
            y2 = grouped_mx4_y_act(a, s, self.w2_packed, w2b, plan)            # [R*terms, dim]
        else:
            h = mx4_gather_swiglu(y1, row_of, self.inter, terms, self.swiglu_limit,
                                  interleave64=self.w13_interleave64)              # [T*S, inter]
            y2 = grouped_mx4_y(h, self.w2_packed, w2b, plan, 1, terms)            # [R*terms, dim]
        return mx4_gather_wsum(y2, row_of, weights, terms)                      # [T, dim] fp32

    # ---- FlashInfer's sm_120 expert GEMM (`fi-sm12x`) -------------------------------

    def _fi_sm12x_scales(self):
        """The weight-scale grids in the layout FlashInfer's sm_120 kernel reads
        (`v4_moe_fi_sm12x.pack_weight_scales`: four K-blocks per int32, MN-major).

        Built on the first forward and written IN PLACE of the checkpoint grids: the
        packed weights stay as loaded, and on sm_120 no other route reads the grids
        once this one serves (it serves every call on CUDA, `_moe_gemm`). So no second
        copy is held; the peak extra is one layer's grids while it is rebuilt (192 MiB
        at V4-Flash widths: 256 x 4096 x (128 + 64) bytes). After this, `forward` and
        `assign` refuse any other route (`_sm12x_scales`)."""
        if not getattr(self, "_sm12x_scales", False):
            if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "V4StackedExperts: FlashInfer's sm_120 scale layout must be built before a "
                    "CUDA-graph capture (an eager forward does it)")
            from tnd.kernels.v4_moe_fi_sm12x import pack_weight_scales
            for name in ("w13_scale", "w2_scale"):
                packed = pack_weight_scales(getattr(self, name))
                setattr(self, name, packed)      # the row-major grid's storage is freed here
            self._sm12x_scales = True
        return self.w13_scale, self.w2_scale

    def _forward_fi_sm12x(self, x: torch.Tensor, expert_ids: torch.Tensor,
                          weights: torch.Tensor, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """The routed experts on FlashInfer's sm_120 grouped GEMM (`kernels/v4_moe_fi_sm12x.layer`):
        one route plan for both GEMMs, w1|w3 on the token rows gathered per pair, SwiGLU
        on the sorted rows, w2 on those rows as they are, then the weighted sum of each
        token's pairs. Activations quantised as DeepSeek's ``act_quant`` (ue8m0 per 128).
        The kernel writes bf16, so gate, up and each pair's w2 output are bf16-rounded
        before the fp32 SwiGLU and sum; the other routes keep them fp32. Same SwiGLU as
        `forward` (halves layout, V4's asymmetric clamp); same contract: ``[T, dim]`` fp32,
        an id outside ``[0, E)`` contributes zero."""
        from tnd.kernels import v4_moe_fi_sm12x as k
        if self.w13_interleave64 or self.trtllm_layout:
            raise RuntimeError("fi-sm12x reads the halves w13 layout (decided at load)")
        T, S = expert_ids.shape
        if T == 0:
            return torch.zeros(0, self.dim, dtype=torch.float32, device=x.device)
        b13, b2 = self._fi_sm12x_scales()
        out = k.layer(x, expert_ids, weights, self.w13_packed, b13, self.w2_packed, b2,
                      self.inter, float(self.swiglu_limit), self.compute_dtype)
        _log_sm12x_pairs(T * S)
        return out

    # ---- FlashInfer's fused MXFP8 x MXFP4 MoE ------------------------------------

    def _fi_scale_views(self):
        """The 6-D MMA views of this layer's blocked scale grids (a view, no copy):
        (32, 4, m_tiles, 4, k_tiles, E) over the physical (E, m_tiles, k_tiles, 32, 4, 4)
        bytes that `blocked_scales_stack` produces -- byte-identical to
        `flashinfer.mxfp4_quantize`'s swizzle (checked 2026-09-14)."""
        views = getattr(self, "_fi_views", None)
        if views is None:
            from flashinfer.cute_dsl.utils import convert_sf_to_mma_layout
            w13b, w2b = self._blocked_scales()
            E = self.n_experts
            sf13 = convert_sf_to_mma_layout(w13b.reshape(-1), m=2 * self.inter, k=self.dim,
                                            num_groups=E, sf_vec_size=32)
            sf2 = convert_sf_to_mma_layout(w2b.reshape(-1), m=self.dim, k=self.inter,
                                           num_groups=E, sf_vec_size=32)
            ones = torch.ones(E, dtype=torch.float32, device=self.w13_packed.device)
            views = self._fi_views = (sf13, sf2, ones)
        return views

    def forward_fi_local(self, xq: torch.Tensor, xsf: torch.Tensor, expert_ids: torch.Tensor,
                         weights: torch.Tensor, num_experts: int, offset: int,
                         out: torch.Tensor) -> torch.Tensor:
        """This rank's experts on rows another rank's all-to-all delivered
        (`V4MoE._forward_a2a`), into ``out`` ``[rows, dim]`` bf16.

        ``xq``/``xsf`` are MXFP8 already (quantised once by the sender), so nothing
        is re-quantised here. ``expert_ids`` are GLOBAL; the kernel computes only
        the slots in ``[offset, offset + n_experts)`` (`num_local_experts`,
        `local_expert_offset`) and weighs each by its routing weight, so a row's
        output is its local share of the routed sum. Slots of other ranks and the
        all-to-all's empty rows (ids outside the range) contribute nothing."""
        if self.trtllm_layout:
            return self._forward_trtllm_local(xq, xsf, expert_ids, weights, num_experts,
                                              offset, out)
        from flashinfer.fused_moe import cute_dsl_fused_moe_mxfp8_mxfp4
        if not self.w13_interleave64:
            raise RuntimeError("the all-to-all expert call needs the interleave64 or the "
                               "trtllm w13 layout")
        sf13, sf2, ones = self._fi_scale_views()
        limit = float(self.swiglu_limit) if self.swiglu_limit > 0 else 3.4e38
        return cute_dsl_fused_moe_mxfp8_mxfp4(
            xq, xsf, expert_ids.contiguous(), weights.contiguous(),
            self.w13_packed, sf13, ones, self.w2_packed, sf2, ones,
            num_experts=int(num_experts), top_k=int(expert_ids.shape[1]),
            num_local_experts=self.n_experts, local_expert_offset=int(offset),
            moe_output=out, activation_type=3,
            swiglu_alpha=1.0, swiglu_beta=0.0, swiglu_limit=limit)

    def _forward_trtllm_local(self, xq, xsf, expert_ids, weights, num_experts: int,
                              offset: int, out: torch.Tensor) -> torch.Tensor:
        """`forward_fi_local` on the TRT-LLM expert layout (``TND_V4_MOE_KERNEL=trtllm``):
        `trtllm_fp4_block_scale_routed_moe` with the GLOBAL expert count and this
        rank's ``local_expert_offset`` / ``local_num_experts``, so it computes only
        the slots this rank owns. An empty received slot (id outside ``[0, E)``)
        is pointed at an expert of another rank with weight 0: in range for the
        kernel's routing, and skipped as non-local."""
        from flashinfer.fused_moe import trtllm_fp4_block_scale_routed_moe
        T, S = expert_ids.shape
        if T == 0:
            return out
        E = int(num_experts)
        other = (int(offset) + self.n_experts) % E             # first expert of the next rank
        from tnd.kernels.v4_decode_fused import part_on, route_prep
        if part_on("moe"):
            ids, wts = route_prep(expert_ids, weights, E, fill=other)    # the chain below, one launch
        else:
            ids = expert_ids if expert_ids.dtype == torch.int32 else expert_ids.to(torch.int32)
            wts = weights if weights.dtype == torch.float32 else weights.float()
            empty = (ids < 0) | (ids >= E)
            ids = torch.where(empty, torch.full_like(ids, other), ids).contiguous()
            wts = torch.where(empty, torch.zeros_like(wts), wts).contiguous()
        consts = self._trtllm_consts(xq.device)
        step = trtllm_max_rows(S, E)
        for lo in range(0, T, step):
            hi = min(T, lo + step)
            kw = trtllm_moe_kwargs(self, xq[lo:hi], xsf[lo:hi], ids[lo:hi], wts[lo:hi],
                                   consts, out[lo:hi], trtllm_call_tune_max(hi - lo))
            kw.update(num_experts=E, local_expert_offset=int(offset),
                      local_num_experts=self.n_experts)
            trtllm_fp4_block_scale_routed_moe(**kw)
        return out

    def warm_fi_shape(self, rows: int, top_k: int, num_experts: int | None = None,
                      offset: int = 0) -> None:
        """Run the fused kernel once, eagerly, at a decode bucket's shape so FlashInfer's
        JIT compile and autotuning (several trial launches) happen here and never
        inside a CUDA-graph capture -- GSM8K fell 194 -> 163/200 when they did.
        With ``num_experts`` (the GLOBAL count) and ``offset`` the warm call is
        the tensor-parallel local route (`forward_local`), whose kernel call
        differs (``local_num_experts < num_experts``) and tunes separately."""
        dev = self.w13_packed.device
        x = torch.zeros(rows, self.dim, dtype=torch.bfloat16, device=dev)
        E = int(num_experts) if num_experts is not None else self.n_experts
        ids = (torch.arange(rows * top_k, device=dev) % E).view(rows, top_k).to(torch.int32)
        wts = torch.full((rows, top_k), 1.0 / top_k, device=dev)
        if num_experts is not None:
            self.forward_local(x, ids, wts, E, offset)
            return
        self._forward_fi(x, ids, wts)

    # ---- tensor parallelism: this rank's experts on every token ----------------

    def local_route_ok(self, pairs: int | None = None, cuda: bool = True) -> bool:
        """Whether `forward_local` is the route for this call: the trtllm layout
        (always that kernel), or the ``fi`` kernel chosen for ``pairs`` on the
        interleave64 layout. Every other route (gemv, tiled, mx4, the CPU
        twins) takes the sentinel ids of `V4MoE._tp_local_ids`, which skip a
        non-local pair at no cost in those kernels."""
        if self.trtllm_layout:
            return bool(cuda)
        if not (cuda and self.w13_interleave64):
            return False
        kernel = moe_kernel_name()
        if kernel == "trtllm" and os.environ.get("TND_V4_MOE_KERNEL") is None:
            kernel = _non_trtllm_kernel()
        return kernel == "fi" and _moe_gemm(pairs, cuda=True, name="fi") == "fi"

    def forward_local(self, x: torch.Tensor, expert_ids: torch.Tensor, weights: torch.Tensor,
                      num_experts: int, offset: int,
                      out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """This rank's experts on ITS OWN tokens, under tensor parallelism:
        ``x`` ``[T, dim]`` every token of the batch, ``expert_ids`` ``[T, S]``
        GLOBAL ids from the gate (every rank scores all ``num_experts``),
        ``weights`` ``[T, S]``. Returns this rank's partial routed sum
        ``[T, dim]``; `V4MoE.forward`'s all-reduce completes it.

        The kernel is told the global count and this rank's
        ``local_expert_offset`` / ``local_num_experts`` (`forward_fi_local`), so
        a pair whose expert lives on another rank is SKIPPED. Before this (P0),
        such a pair was folded to expert 0 at weight 0: exact, but on average
        ``S - S/N`` of each token's ``S`` pairs ran expert 0 for nothing (P2 of
        the V4 tensor-parallel work). Activations are quantised to MXFP8
        here, once, as `_forward_trtllm` / `_forward_fi` do. Same capture rule
        as `_forward_trtllm`: the first trtllm call must be eager."""
        global _TRTLLM_READY
        T, S = expert_ids.shape
        if T == 0:
            return torch.zeros(0, self.dim, dtype=out_dtype, device=x.device)
        if not x.is_cuda:
            raise RuntimeError("forward_local runs FlashInfer's MoE kernels on a CUDA device; "
                               "the CPU twins take V4MoE._tp_local_ids' sentinel ids instead")
        if self.trtllm_layout:
            capturing = torch.cuda.is_current_stream_capturing()
            if capturing and not _TRTLLM_READY:
                raise RuntimeError(
                    "V4StackedExperts.forward_local: the first trtllm MoE call is inside a "
                    "CUDA-graph capture; run prepare_for_graph_capture or one eager call first")
        from flashinfer import mxfp8_quantize
        xb = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
        xq, xsf = mxfp8_quantize(xb.contiguous(), is_sf_swizzled_layout=False, alignment=256)
        xsf = xsf.view(torch.uint8).reshape(T, self.dim // 32).contiguous()
        ids = expert_ids if expert_ids.dtype == torch.int32 else expert_ids.to(torch.int32)
        wts = weights if weights.dtype == torch.float32 else weights.float()
        out = torch.empty(T, self.dim, dtype=torch.bfloat16, device=x.device)
        self.forward_fi_local(xq, xsf, ids.contiguous(), wts.contiguous(),
                              int(num_experts), int(offset), out)
        if self.trtllm_layout and not torch.cuda.is_current_stream_capturing():
            _TRTLLM_READY = True
        return out if out_dtype == torch.bfloat16 else out.float()

    def _forward_fi(self, x: torch.Tensor, expert_ids: torch.Tensor, weights: torch.Tensor,
                    out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """One launch for the whole routed MoE: `cute_dsl_fused_moe_mxfp8_mxfp4`
        (FlashInfer >= 0.6.18, SM100/SM103). Activations quantised to MXFP8 (e4m3,
        E8M0 per 32) by FlashInfer's `mxfp8_quantize`; weights and swizzled scales
        as loaded (interleave64 layout); routing ids and weights from the gate;
        OAI SwiGLU with V4's clamp (gate from above, up both sides; alpha 1, beta 0).
        The intermediate is fp8 inside the kernel, as in DeepSeek's own `fp4_gemm`
        path. Returns ``[T, dim]`` fp32; with ``out_dtype`` bf16, a bf16 kernel
        output as it is (no copy)."""
        if not self.w13_interleave64:
            raise RuntimeError("TND_V4_MOE_KERNEL=fi needs the interleave64 w13 layout "
                               "(decided at load: TND_V4_W13_LAYOUT or the kernel choice)")
        from flashinfer import mxfp8_quantize
        T, S = expert_ids.shape
        xb = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
        xq, xsf = mxfp8_quantize(xb.contiguous(), is_sf_swizzled_layout=False, alignment=256)
        xsf = xsf.view(torch.uint8).reshape(T, self.dim // 32).contiguous()
        sf13, sf2, ones = self._fi_scale_views()
        from tnd.kernels.v4_decode_fused import part_on, route_prep
        if part_on("moe"):
            ids, wts = route_prep(expert_ids, weights, self.n_experts)    # the chain below, one launch
        else:
            ids = expert_ids if expert_ids.dtype == torch.int32 else expert_ids.to(torch.int32)
            wts = weights if weights.dtype == torch.float32 else weights.float()
            # The dispatcher's padding sentinel must never reach FlashInfer (see
            # fi_mask_sentinel). Applied on every call, EP or not: it costs two
            # elementwise ops and removes a whole class of out-of-bounds reads.
            ids, wts = fi_mask_sentinel(ids, wts, self.n_experts)
            ids = ids.contiguous()
            wts = wts.contiguous()
        limit = float(self.swiglu_limit) if self.swiglu_limit > 0 else 3.4e38
        if os.environ.get("TND_V4_MOE_FI_WRAPPER", "0") == "1":
            # OPT-IN. The stateful wrapper binds itself to the CUDA stream of its
            # first run and refuses any other -- the server runs prefill on a side
            # stream and captures decode on a third. It also saved no host time over
            # the functional entry (96.9 vs 95.8 ms for a 128-token prefill): the
            # cost is the CuTe DSL launch path itself, which `_FI_EAGER_MIN_PAIRS`
            # routes around for narrow eager calls.
            out = _fi_wrapper(self.n_experts, self.dim, self.inter, S, limit, x.device).run(
                xq, xsf, ids, wts, self.w13_packed, sf13, ones, self.w2_packed, sf2, ones)
        else:
            from flashinfer.fused_moe import cute_dsl_fused_moe_mxfp8_mxfp4
            out = cute_dsl_fused_moe_mxfp8_mxfp4(
                xq, xsf, ids, wts, self.w13_packed, sf13, ones, self.w2_packed, sf2, ones,
                num_experts=self.n_experts, top_k=S, activation_type=3,
                swiglu_alpha=1.0, swiglu_beta=0.0, swiglu_limit=limit)
        bf16 = out_dtype == torch.bfloat16 and out.dtype == torch.bfloat16
        return out if bf16 else out.float()

    # ---- FlashInfer's TRT-LLM MoE --------------------------------------------------

    def _forward_trtllm(self, x: torch.Tensor, expert_ids: torch.Tensor,
                        weights: torch.Tensor, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """The whole routed MoE in one `trtllm_fp4_block_scale_routed_moe` call
        (FlashInfer >= 0.6.18, SM100 family): activations quantised to MXFP8 by
        `flashinfer.mxfp8_quantize` (e4m3, one E8M0 scale per 32, row-major
        scales), weights and scales as `assign` laid them out, routing from
        `trtllm_routing`, SwiGLU controls from `trtllm_gemm1_consts`; the
        intermediate is MXFP8 inside the kernel. The tactic comes from FlashInfer's
        autotuner cache (`trtllm_autotune`), or its default when untuned.
        Returns ``[T, dim]`` fp32 like every other route, or with ``out_dtype``
        bf16 the kernel's bf16 output as is (no copy)."""
        global _TRTLLM_READY
        if not self.trtllm_layout:
            raise RuntimeError("TND_V4_MOE_KERNEL=trtllm needs the trtllm expert layout, "
                               "decided at load (construct the model with the kernel set)")
        if not x.is_cuda:
            raise RuntimeError("the trtllm expert layout is read only by FlashInfer's kernel "
                               "on a CUDA device; there is no CPU route for it")
        T, S = expert_ids.shape
        if T == 0:
            return torch.zeros(0, self.dim, dtype=torch.float32, device=x.device)
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing and not _TRTLLM_READY:
            raise RuntimeError(
                "V4StackedExperts: the first trtllm MoE call is inside a CUDA-graph capture. "
                "FlashInfer builds its module and loads its cubins on that call; run "
                "trtllm_autotune (prepare_for_graph_capture does) or one eager call first")
        from flashinfer import mxfp8_quantize
        from flashinfer.fused_moe import trtllm_fp4_block_scale_routed_moe
        consts = self._trtllm_consts(x.device)
        xb = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
        xq, xsf = mxfp8_quantize(xb.contiguous(), is_sf_swizzled_layout=False, alignment=256)
        xsf = xsf.view(torch.uint8).reshape(T, self.dim // 32)
        ids, wts = trtllm_routing(expert_ids, weights, self.n_experts)
        out = torch.empty(T, self.dim, dtype=torch.bfloat16, device=x.device)
        step = trtllm_max_rows(S, self.n_experts)
        for lo in range(0, T, step):
            hi = min(T, lo + step)
            trtllm_fp4_block_scale_routed_moe(**trtllm_moe_kwargs(
                self, xq[lo:hi], xsf[lo:hi], ids[lo:hi], wts[lo:hi], consts,
                out[lo:hi], trtllm_call_tune_max(hi - lo)))
        if not capturing:
            _TRTLLM_READY = True
        return out if out_dtype == torch.bfloat16 else out.float()
