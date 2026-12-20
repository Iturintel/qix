"""``Fp8BlockLinear``: a dense V4 projection kept in the checkpoint's fp8 form.

The checkpoint stores `wq_a`, `wq_b`, `wkv`, `wo_b`, the indexer's `wq_b` and the
shared expert's `w1/w2/w3` as fp8 e4m3 ``[N, K]`` with one E8M0 scale per
128x128 block. `nn.Linear` needed them dequantised to bf16 at load (13.6 GB of
dense weights); this module keeps the bytes and runs the reference's own
`act_quant` + `fp8_gemm` (`kernels/v4_fp8_linear.py`).

Flags, read once at construction (``None`` = the environment):
  * ``TND_V4_FP8_GEMM=mx|triton|deepgemm|auto`` -- the dense projections above are
                             `Fp8BlockLinear`, and the GEMM that runs them:
                             ``mx`` = cuBLASLt's MXFP8 `scaled_mm`
                             (`kernels/v4_fp8_linear.mxfp8_block_linear`),
                             ``triton`` = the Triton `_fp8_gemm_kernel`,
                             ``deepgemm`` = DeepGEMM's `fp8_fp4_gemm_nt`
                             (`kernels/deepgemm_ops.fp8_block_linear_dg`; sm_90
                             and the sm_100 family; never a default yet),
                             ``auto`` = per weight shape and row count, the
                             route measured fastest at load
                             (`kernels/v4_dense_select.py`; opt-in);
                             ``0`` = bf16 `nn.Linear`. Unset = ``mx`` on the
                             sm_100 family (Triton + MX `scaled_mm` present),
                             else ``TND_V4_DENSE_FP8`` decides;
  * ``TND_V4_DENSE_FP8=1`` -- the 2026-09-09 name for ``TND_V4_FP8_GEMM=triton``;
  * ``TND_V4_KV_FP8=1``    -- the KV latent's and every compressed entry's non-rope
                             dims are rounded through fp8 (block 64) before they
                             enter the cache, as `model.py` does.
``mx`` is the default on the sm_100 family since 2026-10-13 (default + P3 on one B300:
c16/c32/c64 out tok/s 187.3/211.0/220.1 -> 194.3/221.2/230.5, GSM8K-200 gate passed);
the others stay off until each is measured (the V4 dense FP8 and MXFP8 linear work).
"""
from __future__ import annotations

import os

import torch
import torch.nn as nn

from tnd.fp_bits import e8m0_to_float32
from tnd.kernels.v4_fp8_linear import (fp8_block_linear, mx_weight_scales,
                                       mxfp8_block_linear, quantise_fp8_block)

__all__ = ["Fp8BlockLinear", "FP8_BLOCK", "FP8_GEMMS", "WO_A_BACKENDS", "dense_fp8_enabled",
           "fp8_gemm_backend", "kv_fp8_enabled", "make_linear", "wo_a_backend"]

FP8_BLOCK = 128
FP8_GEMMS = ("mx", "triton", "deepgemm", "auto")
WO_A_BACKENDS = ("bf16", "deepgemm", "auto")


def deepgemm_default_ok() -> bool:
    """Whether DeepGEMM's routes are the automatic default (``TND_V4_WO_A`` / ``TND_V4_FP8_GEMM``
    unset): one tensor-parallel rank (TP keeps its measured routes), a CUDA GPU of the sm_100
    family, and DeepGEMM importable with its FP8 probe passed (`deepgemm_ops.unavailable_reason`).
    Without DeepGEMM installed the defaults are what they were."""
    try:
        from tnd.config import tp_world_size
        if (tp_world_size() != 1 or not torch.cuda.is_available()
                or torch.cuda.get_device_capability()[0] != 10):
            return False
        from tnd.kernels.deepgemm_ops import unavailable_reason
        return unavailable_reason() == ""
    except Exception:  # noqa: BLE001 -- no DeepGEMM, no probe: today's defaults
        return False


def wo_a_backend() -> str:
    """How V4 attention runs `wo_a`, from ``TND_V4_WO_A`` (DeepGEMM integration, step P2).

    ``bf16`` (unset; today's path): the checkpoint's FP8 weight dequantised to bf16 at
    load, a cuBLAS batched GEMM per call. ``deepgemm``: the FP8 bytes and E8M0 grid
    kept as loaded (`Fp8BlockLinear`), the attention output de-rotated and quantised
    in one kernel (`v4_decode_fused.heads_rope_fp8_dg`) and contracted per group by
    ``deep_gemm.fp8_einsum``. 1xB200 kernel benchmark, attention output to `wo_a`
    output: 1.32-2.06x the bf16 path at 1-8,192 rows; the FP8 activations put the
    output 2.7% (relative L2) from fp32, the bf16 path 0.17%
    (measured on a B200, 2026-10-26). vLLM 0.30 also runs `wo_a`
    on FP8 activations (its inverse-rope + FP8 quant kernel). Any other value raises.

    ``auto`` (unset): ``deepgemm`` where `deepgemm_default_ok`, else ``bf16``. 1x B300, CUDA
    graphs, attention output to `wo_a` output (runs/M_k/wo_a.json, 2026-11-04): 64 rows
    21.4 -> 12.6 us, 128 25.6 -> 15.1, 256 34.8 -> 17.9, 2,048 192.7 -> 101.4, 8,192
    758.1 -> 402.8 (1.69-1.94x)."""
    name = os.environ.get("TND_V4_WO_A", "") or "auto"
    if name not in WO_A_BACKENDS:
        raise ValueError(f"TND_V4_WO_A={name!r}; expected one of {WO_A_BACKENDS}")
    if name == "auto":
        return "deepgemm" if deepgemm_default_ok() else "bf16"
    return name


def fp8_gemm_backend() -> str | None:
    """Which GEMM runs the fp8 dense projections, from the environment.

    ``TND_V4_FP8_GEMM`` names it (``mx``, ``triton``, ``deepgemm`` or ``auto``); ``0`` keeps the
    projections bf16 `nn.Linear` (None). Unset or empty, the older
    ``TND_V4_DENSE_FP8=1`` means ``triton``; with neither set, ``mx`` where it runs
    (`mx_gemm_supported`), else None. Any other value raises, so a typo cannot
    silently serve bf16.
    """
    name = os.environ.get("TND_V4_FP8_GEMM", "")
    if name == "0":
        return None
    if name:
        if name not in FP8_GEMMS:
            raise ValueError(f"TND_V4_FP8_GEMM={name!r}; expected one of {FP8_GEMMS} or 0")
        return name
    if os.environ.get("TND_V4_DENSE_FP8") == "1":
        return "triton"
    if not mx_gemm_supported():
        return None
    # With DeepGEMM present, `auto`: per weight shape and row count the route measured fastest
    # at load (`kernels/v4_dense_select.py`; mx unless DeepGEMM is >= 3% faster there). 1x B300
    # (runs/M_k/dense.json, 2026-11-04): DeepGEMM wins the decode rows of wq_a|wkv, wo_b and the
    # shared expert (1.05-1.74x) and loses wq_b and most prompt rows (0.76-0.95x), so neither
    # route alone is the fastest.
    return "auto" if deepgemm_default_ok() else "mx"


def mx_gemm_supported() -> bool:
    """Whether `mxfp8_block_linear` runs here: a CUDA GPU of the sm_100 family
    (B200/B300; cuBLASLt's MX block scaling) and Triton + `torch._scaled_mm` with
    E8M0 scales. The default dense GEMM follows this, so a GPU without it keeps bf16."""
    from tnd.kernels.v4_fp8_linear import HAVE_SCALED_MM_MX, HAVE_TRITON
    return (HAVE_TRITON and HAVE_SCALED_MM_MX and torch.cuda.is_available()
            and torch.cuda.get_device_capability(0)[0] == 10)


def dense_fp8_enabled(flag: bool | None = None, dims=()) -> bool:
    """``flag`` wins; None asks the environment. When mx is only the automatic
    default (no TND_V4_FP8_GEMM / TND_V4_DENSE_FP8), a module whose dense ``dims``
    are not all whole 128-blocks keeps bf16 (`nn.Linear`), as it did before mx
    was the default: the MX scale layout refuses them (a toy model). V4-Flash's
    dims all fit."""
    if flag is not None:
        return bool(flag)
    if fp8_gemm_backend() is None:
        return False
    auto = not os.environ.get("TND_V4_FP8_GEMM") and os.environ.get("TND_V4_DENSE_FP8") != "1"
    return not (auto and any(int(d) % FP8_BLOCK for d in dims))


def kv_fp8_enabled(flag: bool | None = None) -> bool:
    return bool(flag) if flag is not None else os.environ.get("TND_V4_KV_FP8") == "1"


#: The routes that only read a weight in 128x128 scale blocks: DeepGEMM's scale layout
#: (`deepgemm_ops.fp8_weight_scales`) is 128x128, and ``auto`` measures its routes on
#: 128x128 weights (`v4_dense_select.measure`).
_BLOCK128_ONLY = ("deepgemm", "auto")


def _gemm_for_block(gemm: str | None, block: int) -> str | None:
    """The environment's GEMM for a layer of ``block`` x ``block`` scales.
    DeepSeek-V4.1 stores 32x32 blocks. With DeepGEMM installed, `fp8_gemm_backend` says
    ``auto``, and the DeepGEMM route then died at load on the first V4.1 weight ("scale
    grid (40, 160) does not cover a [1280, 5120] weight in 128x128 blocks", 4x B200,
    2026-12-15). Such a layer takes ``mx`` (which reads any block, `act_block`) where it
    runs, else ``triton``."""
    if gemm in _BLOCK128_ONLY and block != FP8_BLOCK:
        return "mx" if mx_gemm_supported() else "triton"
    return gemm


class Fp8BlockLinear(nn.Module):
    """``F.linear`` whose weight is the checkpoint's fp8 bytes and E8M0 grid.

    ``gemm`` picks the CUDA GEMM (None = `fp8_gemm_backend()`, else ``triton``).
    Both compute the reference's arithmetic; on the CPU both run the torch twin
    `fp8_block_linear_torch`.
    """

    def __init__(self, in_features: int, out_features: int, block: int = FP8_BLOCK,
                 gemm: str | None = None, device=None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.block = block
        gemm = gemm or _gemm_for_block(fp8_gemm_backend(), block) or "triton"
        if gemm not in FP8_GEMMS:
            raise ValueError(f"gemm={gemm!r}; expected one of {FP8_GEMMS}")
        self.gemm = gemm
        # The MX route's B-operand scales (`mx_scale`): derived from `scale`, never
        # loaded, so a plain attribute and not a buffer. `_mx_key` says which
        # `scale` they were built from. The DeepGEMM route's (`dg_scale`) likewise.
        self._mx_scale = None
        self._mx_key = None
        self._dg_scale = None
        self._dg_key = None
        # THE PAYLOAD IS STORED AS BYTES, NOT AS float8. `model.to(bfloat16)` --
        # which the loader runs -- converts EVERY floating-point buffer, and
        # torch counts float8_e4m3fn as floating point: an e4m3 buffer came out
        # of the load as bf16 and the fp8 GEMM died on "Unsupported lhs dtype"
        # (B300, 2026-09-10). uint8 is left alone. `weight_fp8` views the bytes.
        self.register_buffer("weight", torch.zeros(out_features, in_features,
                                                   dtype=torch.uint8, device=device), persistent=True)
        self.register_buffer("scale", torch.zeros(-(-out_features // block), -(-in_features // block),
                                                  dtype=torch.uint8, device=device), persistent=True)

    @classmethod
    def from_bytes(cls, weight: torch.Tensor, scale: torch.Tensor, block: int = FP8_BLOCK,
                   gemm: str | None = None) -> "Fp8BlockLinear":
        """A layer over existing tensors -- ``weight`` ``[N, K]`` uint8 (e4m3 bytes),
        ``scale`` ``[ceil(N/block), ceil(K/block)]`` uint8 -- without copying them."""
        N, K = weight.shape
        m = cls(K, N, block, gemm=gemm, device="meta")
        m.weight = weight
        m.scale = scale
        return m

    def extra_repr(self) -> str:
        return (f"in_features={self.in_features}, out_features={self.out_features}, "
                f"fp8 e4m3, E8M0 block {self.block}x{self.block}, gemm={self.gemm}")

    @property
    def weight_fp8(self) -> torch.Tensor:
        """The e4m3 view of the stored bytes."""
        return self.weight.view(torch.float8_e4m3fn)

    @torch.no_grad()
    def load_dense(self, w: torch.Tensor) -> None:
        """Quantise a dense ``[N, K]`` weight into this layer (tests; tools)."""
        q, s = quantise_fp8_block(w, self.block)
        self.weight.copy_(q.view(torch.uint8))
        self.scale.copy_(s)
        self._mx_key = None                       # the MX layout is rebuilt from the new scales
        self._dg_key = None                       # and so is DeepGEMM's

    def dequantised(self, dtype=torch.bfloat16) -> torch.Tensor:
        N, K = self.weight.shape
        nb, kb = self.scale.shape
        b = self.block
        sw = e8m0_to_float32(self.scale)          # 2**(byte-127), no NVRTC (tnd/fp_bits.py)
        wf = torch.zeros(nb * b, kb * b, dtype=torch.float32, device=self.weight.device)
        wf[:N, :K] = self.weight_fp8.float()
        wf = (wf.reshape(nb, b, kb, b) * sw[:, None, :, None]).reshape(nb * b, kb * b)[:N, :K]
        return wf.to(dtype)

    def mx_scale(self) -> torch.Tensor:
        """The weight's scales for the MX route: `scale` expanded to one byte per
        (row, 32 columns) and swizzled (`mx_weight_scales`). Exact: every scale is
        a power of two.

        Built once from the loaded `scale`, on the first CUDA call -- which the
        runner makes eagerly before any graph capture -- and again when `scale`
        becomes another tensor (`.to()`, `concat_fp8_linears`) or `load_dense`
        rewrites it. The key is the storage, not the version counter: the runner
        calls the model under `torch.inference_mode()`, so a joint layer built
        there holds inference tensors, which have no version counter."""
        s = self.scale
        key = (s.data_ptr(), s.device)
        if self._mx_key != key:
            if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "Fp8BlockLinear: the MX scale layout must be built before a CUDA-graph "
                    "capture (an eager forward does it); building it inside the capture "
                    "would replay the expansion every step")
            N, K = self.weight.shape
            self._mx_scale = mx_weight_scales(s, N, K, self.block)
            self._mx_key = key
        return self._mx_scale

    def dg_scale(self) -> torch.Tensor:
        """The weight's scales in DeepGEMM's layout (`deepgemm_ops.fp8_weight_scales`):
        the fp32 grid on sm_90, packed per-row UE8M0 on the sm_100 family. Exact:
        every scale is a power of two.

        Built like `mx_scale`: once, on the first CUDA call (eager, before any
        graph capture), keyed on `scale`'s storage. The first build on a device
        also runs DeepGEMM's probe; a device where DeepGEMM cannot run raises
        here with the reason, because ``deepgemm`` was asked for by name."""
        s = self.scale
        key = (s.data_ptr(), s.device)
        if self._dg_key != key:
            from tnd.kernels import deepgemm_ops as dg
            if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "Fp8BlockLinear: the DeepGEMM scale layout must be built before a "
                    "CUDA-graph capture (an eager forward does it); DeepGEMM also compiles "
                    "each (N, K) on its first call")
            N, K = self.weight.shape
            reason = dg.shape_reason(N, K) or dg.unavailable_reason(s.device)
            if reason:
                raise RuntimeError(f"Fp8BlockLinear [{N}, {K}] gemm=deepgemm: {reason}")
            self._dg_scale = dg.fp8_weight_scales(s, N, K)
            self._dg_key = key
        return self._dg_scale

    def route(self, rows: int, device) -> str:
        """The GEMM route this weight takes at ``rows`` rows on ``device``: ``self.gemm``,
        or for ``auto`` on CUDA the route `v4_dense_select` measured fastest."""
        gemm = self.gemm
        if gemm == "auto" and torch.device(device).type == "cuda":
            # Per size: the route `v4_dense_select` measured fastest for this weight
            # shape at this row count (calibrated, and both scale layouts built, on the
            # first eager call; a captured graph keeps the route of its bucket).
            from tnd.kernels.v4_dense_select import route_for
            gemm = route_for(self, int(rows))
        return gemm

    def operand_kind(self, rows: int, device) -> str | None:
        """Which scale layout of an ``xq`` `FP8Operand` `forward` reads at ``rows`` rows:
        ``"mx"`` (the MXFP8 route) or ``"dg"`` (DeepGEMM on the sm_100 family), each with one
        scale per 128 activations (`tnd.kernels.v4_decode_fused.rms_weighted_mx`); None when
        the route quantises ``x`` its own way."""
        if self.block != 128:
            return None
        gemm = self.route(rows, device)
        if gemm == "mx":
            return "mx"
        if gemm == "deepgemm":
            d = torch.device(device)
            if d.type == "cuda":
                idx = d.index if d.index is not None else torch.cuda.current_device()
                if torch.cuda.get_device_capability(idx)[0] == 10:
                    return "dg"
        return None

    def forward(self, x: torch.Tensor, xq=None) -> torch.Tensor:
        """``xq``: an `FP8Operand` of ``x`` (`rms_weighted_mx`); the MXFP8 route reads its
        ``mx`` scales, DeepGEMM its ``dg`` scales (`operand_kind`); a route whose layout is
        missing, and every other route, quantises ``x`` itself."""
        gemm = self.route(x.numel() // self.in_features, x.device) if x.is_cuda else self.gemm
        if self.block != 128:
            xq = None
        if gemm == "mx" and x.is_cuda:
            return mxfp8_block_linear(x, self.weight_fp8, self.mx_scale(), out_dtype=x.dtype,
                                      act_block=self.block, xq=xq)
        if gemm == "deepgemm" and x.is_cuda:
            from tnd.kernels.deepgemm_ops import fp8_block_linear_dg
            return fp8_block_linear_dg(x, self.weight_fp8, self.dg_scale(), out_dtype=x.dtype, xq=xq)
        return fp8_block_linear(x, self.weight_fp8, self.scale, self.block, out_dtype=x.dtype)


def make_linear(in_features: int, out_features: int, dtype: torch.dtype,
                fp8: bool) -> nn.Module:
    """An `Fp8BlockLinear` when ``fp8``, else the bf16/fp32 `nn.Linear`."""
    if fp8:
        return Fp8BlockLinear(in_features, out_features)
    return nn.Linear(in_features, out_features, bias=False, dtype=dtype)
