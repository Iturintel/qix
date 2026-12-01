"""Programmatic dependent launch (PDL) for the kernels of a decode step.

WHAT PDL IS. A kernel launched with the attribute
``cudaLaunchAttributeProgrammaticStreamSerialization`` may start while the kernel before
it on the stream is still finishing. It must run ``griddepcontrol.wait`` (Triton's
`gdc_wait`, CUDA's ``cudaGridDependencySynchronize``) before it touches memory the
earlier kernel writes or reads. The time between the earlier kernel's last block and
the next kernel's first instruction (launch, block scheduling, prologue) then overlaps
the earlier kernel's tail. A CUDA-graph capture keeps the attribute: the edge between
the two kernel nodes becomes a programmatic edge (CUDA 12.3+).

WHY. One decode step of DeepSeek-V4-Flash at 4 rows x 204,800 tokens on 1x B200
(2026-11-21, `benchmarks/bench_v4_deep_census.py`, graph replay): 1,453 kernels, GPU
busy 9.1 ms of a 10.1 ms span, so about 1.0 ms of the step is idle time between
kernels. SGLang 0.5.23 on the same node: 1,410 kernels, busy 8.3 ms of an 8.45 ms span.
SGLang launches its own JIT kernels with PDL (`kPDL` template flags) and turns it on in
DeepGEMM (``deep_gemm.set_pdl(True)``, ``SGLANG_DEEPGEMM_PDL`` default on); TND does
neither (phase P).

THE SAFETY RULE. A Triton kernel opted in here takes ``PDL: tl.constexpr = False`` and
its FIRST statement is ``if PDL: gdc_wait()``: no load, no store and no early return
comes before the wait, so the kernel sees every write of the kernel before it and
never overwrites memory that kernel still reads (a buffer the caching allocator handed
out again). `kw` returns the constexpr and the launch option together, so a kernel is
never launched with the attribute without its wait. `PDL_KERNELS` lists the opted-in
kernels; tests/test_pdl_switch.py checks the first statement of each from the source
text, on a CPU.

No opted-in kernel calls ``gdc_launch_dependents``: the next kernel launches when this
one's blocks have exited, never while they run, so it takes no SM from them.

THE SWITCH. ``TND_PDL``: ``1`` or unset on where it runs (sm_90+ CUDA, a Triton with
the ``launch_pdl`` launch option), ``0`` off. ON by default since 2026-11-22: it passed its
GPU tests on a B200 and shortened the decode step alone and with every other change of
; the full matrix is not run.
``griddepcontrol`` needs sm_90+, so the constexpr is never True on Ampere/Ada: the
kernels compile as before there.
"""
from __future__ import annotations

import functools
import os

import torch

__all__ = ["PDL_ENV", "PDL_KERNELS", "configure_deepgemm", "gdc_wait", "kw", "pdl_on",
           "requested", "reset", "unsupported_reason"]

PDL_ENV = "TND_PDL"

#: ``(module path, kernel name)`` of every Triton kernel launched through `kw`. Each must
#: take ``PDL: tl.constexpr = False`` and start with ``if PDL: gdc_wait()``.
PDL_KERNELS = (
    ("tnd/kernels/v4_decode_fused.py", "_rms_weighted_kernel"),
    ("tnd/kernels/v4_decode_fused.py", "_rms_weighted_mx_kernel"),
    ("tnd/kernels/v4_decode_fused.py", "_heads_rope_kernel"),
    ("tnd/kernels/v4_decode_fused.py", "_norm_rope_write_kernel"),
    ("tnd/kernels/v4_fp8_linear.py", "_act_quant_mx_kernel"),
    ("tnd/kernels/v4_fp8_linear.py", "_act_quant_mx32_kernel"),
    ("tnd/kernels/v4_index_score.py", "_order_flat_kernel"),
    # the rest of the decode step's Triton kernels
    ("tnd/kernels/v4_index_score.py", "_select_faults_kernel"),
    ("tnd/kernels/deepgemm_ops.py", "_act_quant_dg_kernel"),
    ("tnd/kernels/v4_index_prefill.py", "_index_query_kernel"),
    ("tnd/kernels/v4_fi_sparse_decode.py", "_table_kernel"),
    ("tnd/kernels/v4_decode_fused.py", "_compressor_step_kernel"),
    ("tnd/kernels/v4_decode_fused.py", "_heads_rope_fp8_dg_kernel"),
    ("tnd/kernels/v4_index_score_tc.py", "_score_decode_tc_kernel"),   # Gluon: its own gdc_wait
)

try:
    import triton
    import triton.language as tl

    @triton.jit
    def gdc_wait():
        """``griddepcontrol.wait``: block until the kernel before this one on the stream
        has finished and its writes are visible. A no-op in a kernel launched without
        PDL. Spelled here rather than imported: Triton 3.4.0's
        ``triton.language.extra.cuda.gdc_wait`` passes ``_builder`` where its own core
        expects ``_semantic`` and fails to compile (checked on an RTX 5080, 2026-11-21);
        3.6.0's works. Called only under ``if PDL:``, which `kw` sets on sm_90+ only."""
        tl.inline_asm_elementwise("griddepcontrol.wait; // dummy $0", "=r", [], dtype=tl.int32,
                                  is_pure=False, pack=1)
    _HAS_TRITON = True
except Exception:  # pragma: no cover - no Triton (a CPU-only install)
    triton = None
    gdc_wait = None
    _HAS_TRITON = False


def requested(env=None) -> bool:
    """Whether ``TND_PDL`` asks for PDL: ``1`` / unset yes, ``0`` no; anything else
    raises, so a typo cannot silently serve the other arm."""
    env = os.environ if env is None else env
    v = (env.get(PDL_ENV) or "1").strip()
    if v not in ("0", "1"):
        raise ValueError(f"{PDL_ENV}={v!r}; expected 0 or 1")
    return v == "1"


@functools.cache
def _triton_reason() -> str:
    """``""`` when this Triton launches with PDL, else why not."""
    if not _HAS_TRITON:
        return "no Triton"
    try:
        import dataclasses

        from triton.backends.nvidia.compiler import CUDAOptions
        if "launch_pdl" not in {f.name for f in dataclasses.fields(CUDAOptions)}:
            return f"Triton {triton.__version__} has no launch_pdl option"
    except Exception as e:  # noqa: BLE001 -- no NVIDIA backend
        return f"no NVIDIA Triton backend ({type(e).__name__})"
    return ""


def unsupported_reason(capability: tuple[int, int] | None) -> str:
    """``""`` when a GPU of ``capability`` (None: no CUDA device) runs PDL from Triton
    here, else why not. ``griddepcontrol`` is sm_90+."""
    if capability is None:
        return "no CUDA device"
    if capability[0] < 9:
        return f"sm_{capability[0]}{capability[1]} has no griddepcontrol (sm_90+)"
    return _triton_reason()


_ON: dict = {}


def pdl_on(device=None) -> bool:
    """Whether kernels on ``device`` launch with PDL: `requested` and supported there.
    Decided once per device and process (a captured graph keeps what it recorded)."""
    idx = _index(device)
    if idx not in _ON:
        cap = torch.cuda.get_device_capability(idx) if idx >= 0 else None
        _ON[idx] = requested() and not unsupported_reason(cap)
    return _ON[idx]


def _index(device) -> int:
    if device is None:
        return torch.cuda.current_device() if torch.cuda.is_available() else -1
    d = torch.device(device)
    if d.type != "cuda" or not torch.cuda.is_available():
        return -1
    return d.index if d.index is not None else torch.cuda.current_device()


_ON_KW = {"PDL": True, "launch_pdl": True}
_OFF_KW: dict = {}


def kw(device=None) -> dict:
    """The launch keywords of an opted-in kernel on ``device``: ``{"PDL": True,
    "launch_pdl": True}`` when `pdl_on`, else ``{}`` (the kernel's ``PDL`` default,
    False, and a plain launch). The two always travel together. Off, it returns
    after one dict lookup: no CUDA query on an eager launch."""
    req = _ON.get("requested")
    if req is None:
        req = _ON["requested"] = requested()
    if not req:
        return _OFF_KW
    return _ON_KW if pdl_on(device) else _OFF_KW


def reset() -> None:
    """Forget the decisions (tests change ``TND_PDL`` between cases)."""
    _ON.clear()


def configure_deepgemm(device=None) -> bool | None:
    """With PDL on: ``deep_gemm.set_pdl(True)``, so DeepGEMM launches its kernels with
    the attribute (each already calls ``cudaGridDependencySynchronize`` before it reads
    its inputs: `sm100_fp8_fp4_gemm_1d1d`, `sm100_mega_mhc`, `sm100_fp8_fp4_mega_moe`,
    `sm100_mqa_logits`, `sm100_tf32_hc_prenorm_gemm`). Must run before any capture.
    Off: DeepGEMM's own setting is left alone. Returns DeepGEMM's setting after the
    call (`get_pdl`), or None without DeepGEMM."""
    try:
        import deep_gemm
    except Exception:  # noqa: BLE001 -- no DeepGEMM, nothing to set
        return None
    if pdl_on(device) and hasattr(deep_gemm, "set_pdl"):
        deep_gemm.set_pdl(True)
    try:
        return bool(deep_gemm.get_pdl())
    except Exception:  # noqa: BLE001 -- a DeepGEMM without get_pdl, or no setting yet
        return None
