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

import torch

from tnd.kernels import pdl as _pdl

logger = logging.getLogger(__name__)

__all__ = ["supported", "index_table", "decode", "calibrate", "use_fi",
           "capture_family", "PREFILL_SIDE"]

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
CALIBRATE_ROWS = (1, 16, 64, 128, 256, 512, 1024, 2048)
_ws: dict = {}                  # (device, stream key) -> (workspace, counter); see `_buffers`
_retired: list = []             # outgrown counters: a captured graph may still hold one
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
    heads = [h for h, n in _FI_MAX_ROWS.items() if n > 0]
    if not heads or not torch.cuda.is_available():
        return
    dev = torch.device("cuda", torch.cuda.current_device()) if device is None else torch.device(device)
    fresh = _set_key(dev, True, family) not in _ws
    prev = _FAMILY[0]
    _FAMILY[0] = family
    try:
        for h in heads:
            _buffers(dev, max(CALIBRATE_ROWS), h, graph=True)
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
                      W: tl.constexpr, HAS2: tl.constexpr, BLOCK2: tl.constexpr, PDL: tl.constexpr = False):
        """One program per row: the window list (left-packed, -1 tail) to columns
        0..W-1 with -1 replaced by row 0, its count to ``seq_lens`` (at least 1:
        the kernel needs one window row); the compressed ids left-packed after it,
        the tail filled with row 0, and ``W + count`` to ``lens``."""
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
            tl.store(tab_ptr + b * stride_t + W + dst, e, mask=v)
        tl.store(lens_ptr + b, W + n2)


def index_table(widx: torch.Tensor, eidx: torch.Tensor | None):
    """``widx [B, 128]`` (left-packed window slots, -1 tail) and ``eidx [B, K]``
    (entry flat ids, -1 anywhere) -> ``(table [B, 128 + K4], lens [B], seq_lens [B])``
    int32 in the kernel's ABI (module docstring). ``K4`` is ``K`` rounded up to 4:
    the kernel loads ids 16 bytes at a time."""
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
    _table_kernel[(B,)](w, e, tab, lens, sl, K2, w.stride(0), e.stride(0), tab.stride(0),
                        W=WINDOW, HAS2=K2 > 0, BLOCK2=table_block(K2),
                        **_pdl.kw(dev))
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


def calibrate(H: int, device, rows=CALIBRATE_ROWS, topk: int = 512) -> dict:
    """Time one CSA-shaped decode attention (128 window rows + ``topk`` entries per
    row, synthetic arenas that do not fit in L2) with FlashInfer (table build
    included) and with `sparse_attn_2src`, at each of ``rows``, and set
    `_FI_MAX_ROWS[H]`: the largest measured size up to which FlashInfer won at every
    measured size. Larger batches keep `sparse_attn_2src`: FlashInfer is neither
    timed nor checked there. Allocates the captured calls' buffers. Returns
    ``{rows: (tri_us, fi_us)}``.

    Kept in the startup cache (`tnd.startup_cache`): a hit sets
    `_FI_MAX_ROWS[H]` from the entry and allocates the captured calls' buffers at the largest
    row count, as the measurement did."""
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
