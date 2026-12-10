"""DeepSeek-V4 decode attention through FlashInfer's TRT-LLM-gen sparse MLA kernel.

`flashinfer.decode.trtllm_batch_decode_sparse_mla_dsv4` (SM100/SM103) reads TND's
bf16 arenas in place, as `sparse_attn_2src` does, and replaces it on the decode
step for the row counts where `calibrate` measured it faster.

WHAT THE KERNEL TAKES (found by experiment on a B300, flashinfer 0.6.18):

* query ``[B, 1, H, 512]`` bf16; both caches as ``[rows, 1, 512]`` bf16 (HND,
  page size 1), so an index is a flat row: a window slot, or an entry flat id.
* one int32 table ``[B, 128 + K]``: columns 0..127 index the window cache, the
  rest index the compressed cache.
* ``seq_lens [B]``: the kernel attends the first ``min(seq_len, 128)`` window
  columns and ignores the rest. TND's window list is left-packed, so the count of
  its ids is that number. The kernel needs at least one: a row with no window id
  (only a padding row; a live row always holds its own token) attends window row 0.
* ``sparse_topk_lens [B]`` = 128 + the number of compressed columns to attend,
  read from column 128 on. A ``-1`` inside that count is NOT skipped: with ``-1``
  holes the output was wrong (rel err 0.74-0.98). So `index_table` left-packs the
  compressed ids and counts them.
* ``sinks [H]`` fp32, added to the softmax denominator; ``bmm1_scale`` is the
  softmax scale. Same function as `sparse_attn_2src`.

Measured per call, one CUDA graph replay, 13.4k context, 64 heads (2026-10-17,
1xB300): at 64 rows CSA 28 vs 65 us, HCA 21 vs 64 us, window-only 10 vs 24 us
(FlashInfer vs `sparse_attn_2src`).
"""
from __future__ import annotations

import contextlib
import functools
import logging
import os

import torch

from tnd.kernels import pdl as _pdl

logger = logging.getLogger(__name__)

__all__ = ["supported", "index_table", "decode", "decode_fp8_page", "calibrate",
           "calibrate_fp8_page", "use_fi", "use_fi_page", "fi_decode_fp8_page_allowed",
           "unpack_fp8_page_selected", "_unpack_fp8_page_selected_torch",
           "reserve_page_scratch", "capture_family", "PREFILL_SIDE",
           "FI_DECODE_FP8_PAGE_ENV"]

try:
    import triton
    import triton.language as tl
    from tnd.kernels.pdl import gdc_wait          # `if PDL: gdc_wait()` (phase P)
    _HAS_TRITON = True
except Exception:                                     # pragma: no cover
    _HAS_TRITON = False

WINDOW = 128                    # the kernel's fixed window width
_HEADS = (8, 16, 32, 64, 128)   # head counts the wrapper accepts
_WS_BYTES = 128 << 20           # vLLM's size for the same workspace
#: Largest row count FlashInfer is used for, per head count, set by `calibrate`.
#: Absent: not measured, so not used. Never above the largest size `calibrate` timed.
_FI_MAX_ROWS: dict[int, int] = {}
#: Largest row count FlashInfer's selected-entry FP8-page bridge is used for, per head
#: count, set by `calibrate_fp8_page` (or `calibrate(..., fp8_page=True)`).
_FI_PAGE_MAX_ROWS: dict[int, int] = {}
#: Top-k entry count used by `calibrate_fp8_page` per head count (derives family scratch size).
_FI_PAGE_TOPK: dict[int, int] = {}
#: A/B override: ``TND_V4_FI_DECODE_FP8_PAGE=0`` keeps `sparse_attn_2src` on FP8-page
#: decode attention even when `calibrate_fp8_page` measured FlashInfer faster.
FI_DECODE_FP8_PAGE_ENV = "TND_V4_FI_DECODE_FP8_PAGE"
_PAGE_TOPK_DEFAULT = 512
CALIBRATE_ROWS = (1, 16, 64, 128, 256, 512, 1024, 2048)
_ws: dict = {}                  # (device, stream key) -> (workspace, counter); see `_buffers`
_page_scratch: dict = {}        # (device, stream/family key) -> bf16 [rows, 1, D] scratch
_retired: list = []             # outgrown counters/scratch: a captured graph may still hold one
#: The graph families that replay on the PREFILL side of a mixed step (the side
#: stream of `model_runner._forward_overlap`) while the decode side's graphs replay
#: on the main stream: the prefill graphs under MTP (their MTP block runs this
#: kernel) and the P-bound selecting graphs. Their captured calls take this
#: family's own workspace set (`capture_family`).
PREFILL_SIDE = "prefill_side"
_FAMILY: list = [None]          # the family recording now; None = the shared captured set


@functools.cache
def _op():
    """The launcher behind `trtllm_batch_decode_sparse_mla_dsv4`, or None."""
    try:
        from flashinfer.mla._core import get_trtllm_gen_fmha_module
        return getattr(get_trtllm_gen_fmha_module(),
                       "trtllm_paged_attention_decode_sparse_mla_dsv4", None)
    except Exception:  # noqa: BLE001 -- no FlashInfer, or no such kernel
        return None


def supported(q: torch.Tensor, window, window_size: int = WINDOW) -> bool:
    """Whether this GPU, FlashInfer build and call shape can take the kernel:
    SM100/SM103, bf16 query of head dim 512, a head count it has cubins for, the
    kernel's fixed 128-token window, and a bf16 window arena (the fp8 window keeps
    `sparse_attn_2src`)."""
    if not (q.is_cuda and q.dtype == torch.bfloat16 and q.shape[-1] == 512
            and q.shape[-2] in _HEADS and window_size == WINDOW
            and not getattr(window, "fp8", False)):
        return False
    return torch.cuda.get_device_capability(q.device) in ((10, 0), (10, 3))


def use_fi(B: int, H: int) -> bool:
    """FlashInfer for ``B`` rows of ``H`` heads: only up to the measured row count."""
    return 0 < B <= _FI_MAX_ROWS.get(H, 0)


def fi_decode_fp8_page_allowed(env=None) -> bool:
    """``TND_V4_FI_DECODE_FP8_PAGE=0`` keeps `sparse_attn_2src` for FP8-page decode
    attention; unset or any other value lets `calibrate_fp8_page` decide per row count."""
    env = os.environ if env is None else env
    return env.get(FI_DECODE_FP8_PAGE_ENV, "1") != "0"


def use_fi_page(B: int, H: int, K: int | None = None, *, device=None, env=None) -> bool:
    """FlashInfer selected-entry FP8-page decode (`decode_fp8_page`) for ``B`` rows
    of ``H`` heads: enabled only when `fi_decode_fp8_page_allowed` is True, ``B`` is
    within the measured winning row count `_FI_PAGE_MAX_ROWS[H]`, and (when ``K`` is
    given) ``B * K`` fits the calibrated/reserved scratch capacity so eager warm-ups
    and CUDA-graph captures take the exact same branch."""
    if not fi_decode_fp8_page_allowed(env):
        return False
    max_rows = _FI_PAGE_MAX_ROWS.get(H, 0)
    if not (0 < B <= max_rows):
        return False
    if K is not None and int(K) > 0:
        need = int(B) * int(K)
        cap = max_rows * _FI_PAGE_TOPK.get(H, _PAGE_TOPK_DEFAULT)
        if device is not None:
            dev = device if isinstance(device, torch.device) else torch.device(device)
            if dev.type == "cuda" and torch.cuda.is_available():
                buf = _page_scratch.get(_set_key(dev, True, _FAMILY[0], None))
                if torch.cuda.is_current_stream_capturing():
                    if buf is None or buf.shape[0] < need:
                        return False
                    return True
                if buf is not None:
                    cap = max(cap, int(buf.shape[0]))
        if need > cap:
            return False
    return True


def _page_scratch_buf(device, need_rows: int, D: int = 512,
                      graph: bool | None = None) -> torch.Tensor:
    """Pre-allocated ``[>= need_rows, 1, D]`` bf16 scratch buffer for
    `decode_fp8_page`, keyed identically to `_buffers`: one per stream for eager
    calls and one per graph family for captured calls (`capture_family`). Raises
    if a CUDA-graph capture needs more rows than were reserved before capture."""
    dev = device if isinstance(device, torch.device) else torch.device(device)
    on_cuda = dev.type == "cuda" and torch.cuda.is_available()
    capturing = on_cuda and torch.cuda.is_current_stream_capturing()
    if graph is None:
        graph = capturing
    stream = None if (graph or not on_cuda) else torch.cuda.current_stream(dev).cuda_stream
    key = _set_key(dev, graph, _FAMILY[0], stream)
    buf = _page_scratch.get(key)
    need = max(int(need_rows), 1)
    if buf is None or buf.shape[0] < need or buf.shape[-1] != int(D):
        if capturing:
            raise RuntimeError(
                f"FlashInfer FP8-page decode scratch ({need} x {D}) must exist before "
                f"a CUDA graph capture (reserve via calibrate_fp8_page or reserve_page_scratch)")
        if buf is not None:
            _retired.append(buf)
        buf = torch.empty((need, 1, int(D)), dtype=torch.bfloat16, device=dev)
        _page_scratch[key] = buf
    return buf


def reserve_page_scratch(device, max_entries: int, D: int = 512, family=None) -> torch.Tensor:
    """Pre-allocate the captured FP8-page scratch buffer for ``family`` (None: shared
    decode family) on ``device`` to hold at least ``max_entries`` rows of width ``D``."""
    prev = _FAMILY[0]
    _FAMILY[0] = family
    try:
        return _page_scratch_buf(device, max_entries, D=D, graph=True)
    finally:
        _FAMILY[0] = prev


def _set_key(device, graph: bool, family=None, stream=None):
    """The `_ws` key of a call's workspace set. Eager: the stream it is enqueued
    on. Captured: ``(device, None)``, the set every family shares, unless a family
    is recording (`capture_family`), which keys ``(device, ("graph", family))``."""
    if not graph:
        return (device, stream)
    return (device, None) if family is None else (device, ("graph", family))


def _buffers(device, rows: int, H: int, graph: bool | None = None):
    """The workspace (128 MB: the multi-CTA partial outputs) and the multi-CTA
    counter. The kernel resets its counters at the end of each launch, so one
    zeroed set serves every call that cannot run at the same time as another.

    ONE SET PER STREAM, AND PER GRAPH FAMILY. Two launches running at once on one
    set corrupt each other's reductions with no error. An eager call uses the set
    of the stream it is enqueued on (allocated on first use). A captured call
    (``graph=True``; default: whether this stream is capturing now) uses the set
    of the family recording it: ``(device, None)`` for the decode side's graphs
    (the runner's decode graphs, `_SelectGraphs`, `_VerifyGraphs`), which replay
    one at a time on the decode stream, and its own set for `PREFILL_SIDE`, whose
    graphs replay on the side stream at the same time as the decode side's
    (`capture_family`). A captured set must exist before the capture (`calibrate`
    allocates the shared one, `capture_family` a family's)."""
    # The rule for a new graph family, with every family's row: docs/models/ARCHITECTURE.md,
    # "two CUDA graphs that can replay at once share no memory" (2026-11-13).
    from flashinfer.utils import get_trtllm_gen_multi_ctas_kv_counter_bytes
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    if graph is None:
        graph = torch.cuda.is_current_stream_capturing()
    key = _set_key(device, graph, _FAMILY[0],
                   None if graph else torch.cuda.current_stream(device).cuda_stream)
    ws, cnt = _ws.get(key, (None, None))
    if ws is None or cnt.numel() < get_trtllm_gen_multi_ctas_kv_counter_bytes(rows, H, sms):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "FlashInfer sparse decode buffers must exist before a CUDA graph "
                "capture (`calibrate` allocates the shared set, `capture_family` a "
                "family's)")
        if ws is None:
            ws = torch.zeros(_WS_BYTES, dtype=torch.uint8, device=device)
        else:
            _retired.append(cnt)
        # sized for at least 16,384 rows, so it is not outgrown in practice
        cnt = torch.zeros(get_trtllm_gen_multi_ctas_kv_counter_bytes(max(rows, 1 << 14), H, sms),
                          dtype=torch.uint8, device=device)
        _ws[key] = (ws, cnt)
    return ws, cnt, sms


def table_block(K2: int) -> int:
    """`_table_kernel`'s ``BLOCK2`` (a constexpr) for ``K2`` entry ids a row: ``K2`` rounded
    up to a power of two, 1 for none. One compile per value: `tnd.kernels.v4_variant_warm`
    compiles each one a served step can reach before the server is ready."""
    return 1 << (max(int(K2), 1) - 1).bit_length()


@contextlib.contextmanager
def capture_family(family, device=None):
    """Captured calls inside take ``family``'s own workspace set (None: the shared
    one, as without this). Entered OUTSIDE the recording: on entry the family's set
    is allocated for every head count `calibrate` measured, so the recording
    allocates nothing. Nothing is allocated where the kernel is not used (no
    calibration: `_FI_MAX_ROWS` holds no row count above 0)."""
    prev = _FAMILY[0]
    if family is not None:
        _reserve(family, device)
    _FAMILY[0] = family
    try:
        yield
    finally:
        _FAMILY[0] = prev


def _reserve(family, device=None) -> None:
    """``family``'s captured set, for every head count the kernel is used for, sized
    as `calibrate` sizes the shared one. Logs its size once."""
    heads = sorted({h for h, n in _FI_MAX_ROWS.items() if n > 0}
                   | {h for h, n in _FI_PAGE_MAX_ROWS.items() if n > 0})
    if not heads or not torch.cuda.is_available():
        return
    dev = torch.device("cuda", torch.cuda.current_device()) if device is None else torch.device(device)
    fresh = _set_key(dev, True, family) not in _ws
    page_need = max((n * _FI_PAGE_TOPK.get(h, _PAGE_TOPK_DEFAULT)
                     for h, n in _FI_PAGE_MAX_ROWS.items() if n > 0), default=0)
    prev = _FAMILY[0]
    _FAMILY[0] = family
    try:
        for h in heads:
            _buffers(dev, max(CALIBRATE_ROWS), h, graph=True)
        if page_need > 0:
            _page_scratch_buf(dev, page_need, 512, graph=True)
    finally:
        _FAMILY[0] = prev
    if fresh:
        ws, cnt = _ws[_set_key(dev, True, family)]
        logger.info("V4 FlashInfer sparse decode: workspace set for graph family %r, "
                    "%.1f MiB (workspace %d MiB + counter %d bytes)", family,
                    (ws.numel() + cnt.numel()) / 2**20, ws.numel() >> 20, cnt.numel())


if _HAS_TRITON:
    # ``K2`` (the step's entry width: ``index_topk``, fewer on a short lane, or a planned
    # width) and the strides that follow it (``stride_e`` = ``K2``, ``stride_t`` = 128 +
    # ``K2`` rounded up to 4) change with the step. Unspecialised, the entry-id load reads one
    # id a lane in place of four (one row of at most ``BLOCK2`` ids a program, unmeasured);
    # specialised, the eager decode steps of the 099c3bd64 EP4 run compiled 14 variants
    # inside served steps. ``BLOCK2`` (`table_block`) stays a constexpr:
    # `tnd.kernels.v4_variant_warm` compiles every bucket at load.
    @triton.jit(do_not_specialize=["K2", "stride_e", "stride_t"])
    def _table_kernel(w_ptr, e_ptr, tab_ptr, lens_ptr, sl_ptr, K2,
                      stride_w, stride_e, stride_t,
                      W: tl.constexpr, HAS2: tl.constexpr, BLOCK2: tl.constexpr,
                      PDL: tl.constexpr = False, REMAP: tl.constexpr = False):
        """One program per row: the window list (left-packed, -1 tail) to columns
        0..W-1 with -1 replaced by row 0, its count to ``seq_lens`` (at least 1:
        the kernel needs one window row); the compressed ids left-packed after it,
        the tail filled with row 0, and ``W + count`` to ``lens``. With ``REMAP``
        True, valid entry column ``j`` of row ``b`` stores compact id ``b * K2 + j``
        matching `unpack_fp8_page_selected`'s ``[B * K2, 1, D]`` scratch layout."""
        if PDL:            # before any load or store (`tnd.kernels.pdl`)
            gdc_wait()
        b = tl.program_id(0)
        offs = tl.arange(0, W)
        w = tl.load(w_ptr + b * stride_w + offs)
        tl.store(tab_ptr + b * stride_t + offs, tl.maximum(w, 0))
        tl.store(sl_ptr + b, tl.maximum(tl.sum((w >= 0).to(tl.int32), axis=0), 1))
        n2 = 0
        if HAS2:
            j = tl.arange(0, BLOCK2)
            e = tl.load(e_ptr + b * stride_e + j, mask=j < K2, other=-1)
            v = e >= 0
            n2 = tl.sum(v.to(tl.int32), axis=0)
            dst = tl.cumsum(v.to(tl.int32), axis=0) - 1
            tl.store(tab_ptr + b * stride_t + W + j, 0, mask=(j >= n2) & (j < K2))
            val = (b * K2 + j).to(tl.int32) if REMAP else e
            tl.store(tab_ptr + b * stride_t + W + dst, val, mask=v)
        tl.store(lens_ptr + b, W + n2)

    # Selected-entry FP8-page unpack into contiguous bf16 scratch [B * K, 1, D].
    # Every step- or layer-varying argument (`pages_ptr` for 584-byte single-row HCA
    # pages whose odd layers are 8-byte aligned, `ids_ptr`, `out_ptr`, `B`, `K`,
    # `N_ENT`, `stride_p`, `stride_ib`) is unspecialised so served steps compile zero
    # new variants.
    @triton.jit(do_not_specialize=["pages_ptr", "ids_ptr", "out_ptr", "B", "K", "N_ENT",
                                   "stride_p", "stride_ib"])
    def _unpack_fp8_page_selected_kernel(
        pages_ptr, ids_ptr, out_ptr,
        B, K, N_ENT, stride_p, stride_ib,
        P: tl.constexpr, D: tl.constexpr, RD: tl.constexpr, SB: tl.constexpr,
        ROWB: tl.constexpr, SROW: tl.constexpr,
        ROWS: tl.constexpr = 4, PDL: tl.constexpr = False,
    ):
        """``ROWS`` selected entries per program (``rr = pid * ROWS + [0..ROWS)``):
        dequantise row ``idx % P`` of page ``idx // P`` into ``out_ptr[rr, :]`` in
        bf16, matching `tnd.kv_storage.fp8_page_unpack_rows` bit for bit (including
        -0.0 sign and subnormal E8M0 scale byte 0). Invalid ids (``< 0`` or
        ``>= N_ENT``) write a zero row.

        Loads one scale byte per ``SB``-lane group (8 bytes/row at D=512, SB=64)
        and broadcasts in registers rather than per-lane ``offs // SB`` loads,
        cutting B300 SM103 unpack latency at B=128, K=512 from 45.4 us (2.32 TB/s)
        to 18.5 us (5.70 TB/s) with ``ROWS=4, num_warps=2``."""
        if PDL:
            gdc_wait()
        pid = tl.program_id(0).to(tl.int64)
        total = B * K
        rr = pid * ROWS + tl.arange(0, ROWS)
        in_rng = rr < total
        b = rr // K
        k = rr % K
        src = tl.load(ids_ptr + b * stride_ib + k, mask=in_rng, other=-1).to(tl.int64)
        ok = in_rng & (src >= 0) & (src < N_ENT)
        safe = tl.where(ok, src, 0)
        pbase = pages_ptr + (safe // P) * stride_p
        r = safe % P
        prow = pbase + r * ROWB
        offs = tl.arange(0, D)
        is_pay = offs < (D - RD)
        pv = tl.load(prow[:, None] + offs[None, :],
                     mask=ok[:, None] & is_pay[None, :], other=0)
        pv = pv.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        if (SB & (SB - 1)) == 0 and D % SB == 0:
            g = tl.arange(0, D // SB)
            se = tl.load(pbase[:, None] + P * ROWB + r[:, None] * SROW + g[None, :],
                         mask=ok[:, None] & (g < (D - RD) // SB)[None, :], other=127)
            se_i = se.to(tl.int32)
            sc = tl.where(se_i == 0, 1 << 22, se_i << 23).to(tl.float32, bitcast=True)
            sc = tl.reshape(tl.broadcast_to(sc[:, :, None], (ROWS, D // SB, SB)), (ROWS, D))
        else:
            se = tl.load(pbase[:, None] + P * ROWB + r[:, None] * SROW + (offs // SB)[None, :],
                         mask=ok[:, None] & is_pay[None, :], other=127)
            se_i = se.to(tl.int32)
            sc = tl.where(se_i == 0, 1 << 22, se_i << 23).to(tl.float32, bitcast=True)
        pay_v = (pv * sc).to(tl.bfloat16)
        rpp = (prow + (D - RD)).to(tl.pointer_type(tl.bfloat16))
        rv = tl.load(rpp[:, None] + (offs - (D - RD))[None, :],
                     mask=ok[:, None] & (offs >= (D - RD))[None, :], other=0.0)
        v = tl.where(ok[:, None], tl.where(is_pay[None, :], pay_v, rv), 0.0)
        tl.store(out_ptr + rr[:, None] * D + offs[None, :],
                 v.to(tl.bfloat16), mask=in_rng[:, None])


def _unpack_fp8_page_selected_torch(pages: torch.Tensor, ids: torch.Tensor, P: int,
                                    D: int = 512, rope: int = 64,
                                    out: torch.Tensor | None = None) -> torch.Tensor:
    """CPU / torch twin of `unpack_fp8_page_selected`: unpacks ONLY the ``B * K``
    selected rows of ``pages [num_pages, page_bytes]`` into ``[B * K, 1, D]`` bf16
    (using ``out`` in place when provided). Invalid ids (``< 0`` or out of range)
    write exact zeros; valid payloads preserve -0.0 sign."""
    from tnd.kv_storage import fp8_page_row_bytes, fp8_page_unpack_rows
    B, K = int(ids.shape[0]), int(ids.shape[1])
    total = B * K
    dev = pages.device
    if out is None:
        buf = torch.empty((total, 1, int(D)), dtype=torch.bfloat16, device=dev)
    else:
        if out.shape[0] < total or out.shape[-1] != int(D) or out.dtype != torch.bfloat16:
            raise ValueError(
                f"unpack_fp8_page_selected: scratch {tuple(out.shape)} {out.dtype} "
                f"cannot hold ({total}, 1, {D}) bfloat16")
        buf = out[:total].view(total, 1, int(D))
    if total == 0:
        return buf
    rowb, srow = fp8_page_row_bytes(int(D), int(rope))
    flat = ids.reshape(-1).long()
    n_ent = int(pages.shape[0]) * int(P)
    ok = (flat >= 0) & (flat < n_ent)
    safe = torch.where(ok, flat, torch.zeros_like(flat))
    b, r = safe // int(P), safe % int(P)
    data = pages[b.unsqueeze(1), (r * rowb).unsqueeze(1) + torch.arange(rowb, device=dev)]
    sc = pages[b.unsqueeze(1),
               (int(P) * rowb + r * srow).unsqueeze(1) + torch.arange(srow, device=dev)]
    rows = fp8_page_unpack_rows(data, sc, int(D), int(rope), torch.bfloat16)
    rows = torch.where(ok.unsqueeze(-1), rows, torch.zeros_like(rows))
    buf.view(total, int(D)).copy_(rows)
    return buf


def unpack_fp8_page_selected(pages: torch.Tensor, ids: torch.Tensor, P: int,
                             D: int = 512, rope: int = 64,
                             out: torch.Tensor | None = None) -> torch.Tensor:
    """Unpack ONLY the ``B * K`` entries named by ``ids [B, K]`` from FP8 ``pages
    [num_pages, page_bytes]`` uint8 into contiguous ``[B * K, 1, D]`` bf16 (writing
    into pre-allocated ``out`` when given: zero allocation inside CUDA-graph capture,
    zero host sync). Invalid ids (``-1`` or out of range) become zero rows."""
    B, K = int(ids.shape[0]), int(ids.shape[1])
    total = B * K
    interp = os.environ.get("TRITON_INTERPRET") == "1"
    if not (_HAS_TRITON and (pages.is_cuda or interp)) or (int(D) & (int(D) - 1)):
        return _unpack_fp8_page_selected_torch(pages, ids, P, D=D, rope=rope, out=out)
    if out is None:
        buf = torch.empty((total, 1, int(D)), dtype=torch.bfloat16, device=pages.device)
    else:
        if out.shape[0] < total or out.shape[-1] != int(D) or out.dtype != torch.bfloat16:
            raise ValueError(
                f"unpack_fp8_page_selected: scratch {tuple(out.shape)} {out.dtype} "
                f"cannot hold ({total}, 1, {D}) bfloat16")
        buf = out[:total].view(total, 1, int(D))
    if total == 0:
        return buf
    from tnd.kv_spec import fp8_page_row_bytes
    rowb, srow = fp8_page_row_bytes(int(D), int(rope))
    pay = int(D) - int(rope)
    sb = pay if pay < 64 else 64
    p_c = pages if pages.stride(-1) == 1 else pages.contiguous()
    i_c = (ids if (ids.dtype == torch.int32 and ids.stride(-1) == 1)
           else ids.to(torch.int32).contiguous())
    pdl_kw = _pdl.kw(pages.device) if pages.is_cuda else {"PDL": False}
    rows_per_cta = 4
    _unpack_fp8_page_selected_kernel[(triton.cdiv(total, rows_per_cta),)](
        p_c, i_c, buf, B, K, int(p_c.shape[0]) * int(P),
        p_c.stride(0), i_c.stride(0),
        P=int(P), D=int(D), RD=int(rope), SB=sb, ROWB=rowb, SROW=srow,
        ROWS=rows_per_cta, num_warps=2, **pdl_kw)
    return buf


def _index_table_torch(widx: torch.Tensor, eidx: torch.Tensor | None,
                       remap: bool = False):
    """CPU / torch twin of `index_table` (zero host sync, exact left-packing)."""
    B = int(widx.shape[0])
    K2 = int(eidx.shape[-1]) if eidx is not None else 0
    K4 = -(-K2 // 4) * 4
    dev = widx.device
    tab = torch.zeros((B, WINDOW + K4), dtype=torch.int32, device=dev)
    lens = torch.empty(B, dtype=torch.int32, device=dev)
    sl = torch.empty(B, dtype=torch.int32, device=dev)
    if B == 0:
        return tab, lens, sl
    w = widx.to(torch.int32)
    tab[:, :WINDOW] = w.clamp(min=0)
    sl.copy_((w >= 0).sum(dim=-1).clamp(min=1).to(torch.int32))
    if K2 > 0:
        e = eidx.to(torch.int32)
        v = e >= 0
        n2 = v.sum(dim=-1).to(torch.int32)
        vals = (torch.arange(B * K2, dtype=torch.int32, device=dev).view(B, K2)
                if remap else e)
        dst = torch.where(v, v.long().cumsum(dim=-1) - 1,
                          torch.full_like(e, K2, dtype=torch.long))
        tmp = torch.zeros((B, K2 + 1), dtype=torch.int32, device=dev)
        tmp.scatter_(1, dst, torch.where(v, vals, torch.zeros_like(vals)))
        tab[:, WINDOW:WINDOW + K2] = tmp[:, :K2]
        lens.copy_(WINDOW + n2)
    else:
        lens.fill_(WINDOW)
    return tab, lens, sl


def index_table(widx: torch.Tensor, eidx: torch.Tensor | None, *, remap: bool = False):
    """``widx [B, 128]`` (left-packed window slots, -1 tail) and ``eidx [B, K]``
    (entry flat ids, -1 anywhere) -> ``(table [B, 128 + K4], lens [B], seq_lens [B])``
    int32 in the kernel's ABI (module docstring). ``K4`` is ``K`` rounded up to 4:
    the kernel loads ids 16 bytes at a time.

    ``remap=True``: replace each valid entry id at ``(b, k)`` with compact scratch row
    ``b * K + k`` matching `unpack_fp8_page_selected`, left-packed with ``-1`` skipped."""
    interp = os.environ.get("TRITON_INTERPRET") == "1"
    if not (_HAS_TRITON and (widx.is_cuda or interp)):
        return _index_table_torch(widx, eidx, remap=remap)
    B = widx.shape[0]
    K2 = eidx.shape[-1] if eidx is not None else 0
    K4 = -(-K2 // 4) * 4
    dev = widx.device
    tab = torch.empty(B, WINDOW + K4, dtype=torch.int32, device=dev)
    lens = torch.empty(B, dtype=torch.int32, device=dev)
    sl = torch.empty(B, dtype=torch.int32, device=dev)
    if B == 0:
        return tab, lens, sl
    if K4 > K2:
        tab[:, WINDOW + K2:] = 0
    w = widx if widx.dtype == torch.int32 and widx.stride(-1) == 1 else widx.to(torch.int32).contiguous()
    e = (eidx if eidx.dtype == torch.int32 and eidx.stride(-1) == 1
         else eidx.to(torch.int32).contiguous()) if K2 else w
    pdl_kw = _pdl.kw(dev) if widx.is_cuda else {"PDL": False}
    _table_kernel[(B,)](w, e, tab, lens, sl, K2, w.stride(0), e.stride(0), tab.stride(0),
                        W=WINDOW, HAS2=K2 > 0, BLOCK2=table_block(K2), REMAP=bool(remap),
                        **pdl_kw)
    return tab, lens, sl


def decode(q: torch.Tensor, win: torch.Tensor, tab2: torch.Tensor | None,
           table, sink: torch.Tensor, scale: float) -> torch.Tensor:
    """``q [B, 1, H, 512]`` over the window arena ``win [rows, 512]`` and the entry
    arena ``tab2 [rows, 512]`` (None: window only) through `index_table`'s
    ``table``. Returns ``[B, 1, H, 512]`` bf16."""
    tab, lens, sl = table
    B, _, H, D = q.shape
    ws, cnt, sms = _buffers(q.device, B, H)
    out = torch.empty(B, 1, H, D, dtype=torch.bfloat16, device=q.device)
    swa = win.view(-1, 1, 1, D)
    cmp_ = swa if tab2 is None else tab2.view(-1, 1, 1, D)
    s = sink if sink.dtype == torch.float32 else sink.float()
    _op()(out.view(B, H, D), q.reshape(B, H, D), cmp_, swa, ws, cnt, tab, sl, lens,
          float(scale), 1.0, B, 1, sms, True, ws.numel(), s, None)
    return out


def decode_fp8_page(q: torch.Tensor, win: torch.Tensor, pages: torch.Tensor,
                    widx: torch.Tensor, eidx: torch.Tensor | None, P: int, rope: int,
                    sink: torch.Tensor, scale: float, *,
                    table=None, scratch: torch.Tensor | None = None) -> torch.Tensor:
    """Decode attention over bf16 ``win [rows, 512]`` and FP8-page entries
    ``pages [num_pages, page_bytes]`` uint8 through FlashInfer: unpack ONLY the
    ``B * K`` selected entries named by ``eidx [B, K]`` into a pre-allocated bf16
    scratch buffer (owned per ``(device, graph_family)`` alongside `_buffers`),
    build compact remapped indices ``[0 .. B * K - 1]`` (or reuse ``table``), and
    run `decode`. Zero host sync; CUDA-graph capturable."""
    B, _, H, D = q.shape
    if B == 0:
        return torch.empty((0, 1, H, D), dtype=torch.bfloat16, device=q.device)
    K = 0 if eidx is None else int(eidx.shape[-1])
    if table is None:
        table = index_table(widx, eidx, remap=(K > 0))
    if K == 0:
        return decode(q, win, None, table, sink, scale)
    if scratch is None:
        scratch = _page_scratch_buf(q.device, B * K, D=D)
    ent_buf = unpack_fp8_page_selected(pages, eidx, P, D=D, rope=rope, out=scratch)
    return decode(q, win, ent_buf, table, sink, scale)


def _time_us(fn, reps: int = 20) -> float:
    """Device us per call: ``reps`` calls captured in one CUDA graph, replayed."""
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            fn()
    g.replay()
    torch.cuda.synchronize()
    # five replays behind a pre-roll that outlasts the host's enqueue (`tnd.gpu_timing`)
    from tnd.gpu_timing import gpu_ms
    return gpu_ms(g.replay, 5, warm=False).ms * 1e3 / reps


def calibrate(H: int, device, rows=CALIBRATE_ROWS, topk: int = 512, *,
              fp8_page: bool = False, P: int = 32, rope: int = 64) -> dict:
    """Time one CSA-shaped decode attention (128 window rows + ``topk`` entries per
    row, synthetic arenas that do not fit in L2) with FlashInfer (table build
    included) and with `sparse_attn_2src`, at each of ``rows``, and set
    `_FI_MAX_ROWS[H]` (or `_FI_PAGE_MAX_ROWS[H]` when ``fp8_page=True``): the
    largest measured size up to which FlashInfer won at every measured size. Larger
    batches keep `sparse_attn_2src`: FlashInfer is neither timed nor checked there.
    Allocates the captured calls' buffers. Returns ``{rows: (tri_us, fi_us)}``.

    Kept in the startup cache (`tnd.startup_cache`): a hit sets the threshold from
    the entry and allocates the captured calls' buffers, as the measurement did."""
    if fp8_page:
        return calibrate_fp8_page(H, device, rows=rows, topk=topk, P=P, rope=rope)
    from tnd import startup_cache as sc
    if _op() is None:
        raise RuntimeError("flashinfer has no trtllm_paged_attention_decode_sparse_mla_dsv4")

    def decode(js):
        _FI_MAX_ROWS[H] = int(js["upto"])
        return {int(b): (float(v[0]), float(v[1])) for b, v in js["out"].items()}
    return sc.measured(
        "v4_fi_sparse_decode", {"H": int(H), "rows": [int(b) for b in rows], "topk": int(topk),
                                "window": WINDOW},
        lambda: _measure(H, device, rows, topk),
        code=(__file__, "tnd.kernels.v4_sparse_attn_split", "tnd.kernels.pdl"),
        encode=lambda out: {"out": {str(b): [float(v[0]), float(v[1])] for b, v in out.items()},
                            "upto": _FI_MAX_ROWS.get(H, 0)},
        decode=decode, on_hit=lambda _: _buffers(device, max(rows), H, graph=True),
        device=device, describe=f"H={H}")


def calibrate_fp8_page(H: int, device, rows=CALIBRATE_ROWS, topk: int = 512,
                       P: int = 32, rope: int = 64) -> dict:
    """Benchmark `decode_fp8_page` (selected-entry unpack into pre-allocated bf16
    scratch + FlashInfer) against smem-tuned `sparse_attn_2src(t2_page=P)` at each
    of ``rows``, setting `_FI_PAGE_MAX_ROWS[H]` to the largest measured size up to
    which FlashInfer wins. Reserves the captured scratch buffer for the winning size."""
    from tnd import startup_cache as sc
    if _op() is None:
        raise RuntimeError("flashinfer has no trtllm_paged_attention_decode_sparse_mla_dsv4")

    def decode_cached(js):
        _FI_PAGE_MAX_ROWS[H] = int(js["upto"])
        _FI_PAGE_TOPK[H] = int(topk)
        return {int(b): (float(v[0]), float(v[1])) for b, v in js["out"].items()}

    def on_hit(_):
        _buffers(device, max(rows), H, graph=True)
        upto = _FI_PAGE_MAX_ROWS.get(H, 0)
        if upto > 0:
            _page_scratch_buf(device, upto * int(topk), 512, graph=True)

    return sc.measured(
        "v4_fi_sparse_decode_fp8_page",
        {"H": int(H), "rows": [int(b) for b in rows], "topk": int(topk),
         "window": WINDOW, "P": int(P), "rope": int(rope)},
        lambda: _measure_fp8_page(H, device, rows, topk, P, rope),
        code=(__file__, "tnd.kernels.v4_sparse_attn_split", "tnd.kernels.pdl", "tnd.kv_storage"),
        encode=lambda out: {"out": {str(b): [float(v[0]), float(v[1])] for b, v in out.items()},
                            "upto": _FI_PAGE_MAX_ROWS.get(H, 0)},
        decode=decode_cached, on_hit=on_hit, device=device, describe=f"H={H},fp8_page")


def _measure(H: int, device, rows=CALIBRATE_ROWS, topk: int = 512) -> dict:
    """`calibrate`'s measurement."""
    from tnd.kernels.v4_sparse_attn_split import sparse_attn_2src
    if _op() is None:
        raise RuntimeError("flashinfer has no trtllm_paged_attention_decode_sparse_mla_dsv4")
    D = 512
    g = torch.Generator(device=device).manual_seed(0)
    n_win, n_ent = 1 << 17, 1 << 16          # 128 MB + 64 MB: past a B300's L2
    win = (torch.randn(n_win, D, device=device, generator=g) * 0.5).bfloat16()
    ent = (torch.randn(n_ent, D, device=device, generator=g) * 0.5).bfloat16()
    sink = torch.randn(H, device=device, generator=g)
    out, frm = {}, 0
    for B in rows:
        _buffers(device, B, H, graph=True)
        q = torch.randn(B, 1, H, D, device=device, generator=g).bfloat16()
        base = torch.randint(0, n_win - WINDOW, (B, 1), device=device, generator=g)
        widx = (base + torch.arange(WINDOW, device=device)).int()
        eidx = torch.randint(0, n_ent, (B, topk), device=device, generator=g).int()
        tri = _time_us(lambda: sparse_attn_2src(q[:, 0], win, widx, ent, eidx, sink, D ** -0.5))
        fi = _time_us(lambda: decode(q, win, ent, index_table(widx, eidx), sink, D ** -0.5))
        out[B] = (tri, fi)
    for B in sorted(out):
        if out[B][1] >= out[B][0]:
            break
        frm = B
    _FI_MAX_ROWS[H] = frm
    del win, ent
    return out


def _measure_fp8_page(H: int, device, rows=CALIBRATE_ROWS, topk: int = 512,
                      P: int = 32, rope: int = 64) -> dict:
    """`calibrate_fp8_page`'s measurement."""
    from tnd.kernels.v4_sparse_attn_split import sparse_attn_2src
    from tnd.kv_spec import fp8_page_bytes
    if _op() is None:
        raise RuntimeError("flashinfer has no trtllm_paged_attention_decode_sparse_mla_dsv4")
    D = 512
    g = torch.Generator(device=device).manual_seed(0)
    n_win, n_ent = 1 << 17, 1 << 16
    n_pages = max(1, n_ent // int(P))
    n_ent = n_pages * int(P)
    win = (torch.randn(n_win, D, device=device, generator=g) * 0.5).bfloat16()
    pages = torch.zeros(n_pages, fp8_page_bytes(int(P), D, int(rope)),
                        dtype=torch.uint8, device=device)
    sink = torch.randn(H, device=device, generator=g)
    out, frm = {}, 0
    for B in rows:
        _buffers(device, B, H, graph=True)
        # Local per-size scratch inside the timing loop so larger calibration sizes
        # (up to 2,048 rows) never bloat `_page_scratch` or pin obsolete buffers in `_retired`.
        scratch = torch.empty((B * int(topk), 1, D), dtype=torch.bfloat16, device=device)
        q = torch.randn(B, 1, H, D, device=device, generator=g).bfloat16()
        base = torch.randint(0, n_win - WINDOW, (B, 1), device=device, generator=g)
        widx = (base + torch.arange(WINDOW, device=device)).int()
        eidx = torch.randint(0, n_ent, (B, int(topk)), device=device, generator=g).int()
        tri = _time_us(lambda: sparse_attn_2src(q[:, 0], win, widx, pages, eidx, sink, D ** -0.5,
                                                t2_page=int(P), page_rope=int(rope)))
        fi = _time_us(lambda: decode_fp8_page(q, win, pages, widx, eidx, int(P), int(rope),
                                              sink, D ** -0.5, scratch=scratch))
        del scratch
        out[B] = (tri, fi)
    for B in sorted(out):
        if out[B][1] >= out[B][0]:
            break
        frm = B
    _FI_PAGE_MAX_ROWS[H] = frm
    _FI_PAGE_TOPK[H] = int(topk)
    if frm > 0:
        _page_scratch_buf(device, frm * int(topk), D=D, graph=True)
    del win, pages
    return out


# ---- in-place/selected-entry reader registration (tnd.kv_spec) ----------------

def _fi_page_reader_reason(device) -> str:
    """Why the FlashInfer FP8-page decode reader (`decode_fp8_page`) does not run on
    ``device``; "" when it does."""
    if not _HAS_TRITON:
        return "Triton is not importable"
    if device is None or device.type != "cuda":
        return f"device {device} is not CUDA"
    cc = torch.cuda.get_device_capability(device)
    if cc not in ((10, 0), (10, 3)):
        return f"sm_{cc[0]}{cc[1]}: requires SM100/SM103"
    if _op() is None:
        return "FlashInfer sparse MLA decode op is not available"
    return ""


def _register_readers() -> None:
    from tnd.kv_spec import FP8_PAGE, register_lane_reader
    register_lane_reader("fi_sparse_decode", FP8_PAGE, _fi_page_reader_reason)


_register_readers()
