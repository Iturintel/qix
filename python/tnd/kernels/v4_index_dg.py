"""The selecting decode step's indexer score on DeepGEMM's `fp8_fp4_paged_mqa_logits`,
over MXFP4 copies of the indexer keys.

WHAT IS STORED. The indexer lane (`V4PagedCompressor`, one row per CSA layer) keeps
its bf16 keys ``[L, nb, EPB, 128]``; every prompt road reads those. Beside them, when
this route is on, the KV cache owns ``index_mx4_pool`` ``[L, nb, EPB * 68]`` uint8,
bound to the lane as ``lane.mx4``. One block of one layer is DeepGEMM's fused paged
page (`deep_gemm` ``csrc/apis/attention.hpp``, `fp8_fp4_paged_mqa_logits`):

  * bytes ``[0, EPB * 64)``: entry ``j`` at ``j * 64``, two e2m1 codes a byte, dim
    ``2i`` in the low nibble of byte ``i``;
  * bytes ``[EPB * 64, EPB * 68)``: entry ``j`` at ``EPB * 64 + j * 4``, one UE8M0
    byte per 32 dims (byte ``k`` scales dims ``32k .. 32k + 31``), read by DeepGEMM
    as one little-endian int32.

EPB = block_size / 4 entries a block: 32 at TND's 128-token blocks, which is
DeepGEMM's ``block_kv`` (it takes 32, 64 or 128). A page is 2,176 B, a multiple of
16, so TMA needs no padding. The lane's bf16 keys are already e2m1 codes times a
power of two per 32 (`V4Indexer.finish_entry`: ``fp4_act_quant(rotate_activation())``),
so the copy is exact: `_mx4_codes` recovers the scale from the block maximum with
integer arithmetic, and every code times it is the stored bf16 value.

WHO WRITES IT. Nothing reads the copy but the decode score, and every write of the
bf16 lane is followed by its pack before that score runs:
  * the decode feed: `v4_decode_fused.compressor_step` stores the closed entry's
    codes in the same launch as its bf16 (``MX4``); the torch feed
    (`V4PagedCompressor.write_planned`) packs its rows after the write;
  * every other forward (fresh prompt, chunk, context rows, ragged): the layer loops
    of `V4LayerStack` pack the entries their real tokens closed, all CSA layers in
    one launch, after the last layer (`V4PagedCompressor.pack_mx4_tokens`).

WHAT RUNS PER STEP. Once per step (memoized on the lane plan, shared by the 21 CSA
layers): ``context_lens [B, 1]`` int32 (the closed entries, clamped to the lane
width), ``indices = arange(B)`` int32 (one request per row; DeepGEMM's sm_100 path
needs it), the int32 block table, and DeepGEMM's schedule
(`get_paged_mqa_logits_metadata`, one-CTA kernel, no host read). Per CSA layer: the
query in MXFP4 (`index_query_rows(mx4=True)`, the same launch as the bf16 query), the
logits, and the top-k (`v4_index_score.topk_flat_from_scores`), which writes the
split attention kernel's int32 flat ids with ties to the lower entry. All static
shapes, no host read: the selecting step's CUDA graph replays it.

WHAT CHANGES IN THE NUMBERS. DeepGEMM 5081f851 on sm_100 takes bf16 head weights,
rounds each relu(q . k) to bf16 and sums the 64 heads in bf16 (two chains of
``__hfma2``), and returns bf16 logits (`sm100_mqa_logits.cuh`, `store_token`). TND's
other decode scores sum in fp32. The keys and the queries are the same values; the
score near the 512th entry is not, so the selected set can differ there. The head
weights are bf16 values already (``weights_proj`` in bf16 times a scalar), so their
cast is exact. tests/test_v4_index_dg_gpu.py counts the differing ids and checks
that each one sits within the bf16 error of the 512th fp32 score.

`route_reason` decides at load: sm_100 family, DeepGEMM importable with the two
functions, H % 8 == 0 and H <= 128, D = 128, EPB in {32, 64, 128}, and a probe that
packs a small arena, runs DeepGEMM and compares with a torch reference (it also
compiles DeepGEMM's kernels, which must not happen inside a capture).

WHEN IT RUNS (plan-2026-11-17 S2). There is no flag (``TND_V4_INDEX_DG`` is gone).
The route reads the lane's MXFP4 pages, and the pages exist when the model's cache
stores its indexer keys in MXFP4 (``TND_KV_STORAGE=model``, `tnd.kv_spec`): then
they are the ONLY copy of the keys, so the route costs no memory, and the
load-time timing table (`calibrate`) picks between two readers of one copy. With
``TND_KV_STORAGE=native`` (the default in this branch) the keys are bf16, no pages
exist and the route stays off. The pages beside bf16 keys (``index_mx4_pool`` with
``index_mx4=True``) remain buildable for the tests of this module. It has never run
on a served GPU ( are not measured).
"""
from __future__ import annotations

import functools
import logging
import os

import torch
from tnd.fp_bits import e8m0_to_float32, pow2_from_exponent  # 2**e without NVRTC (torch.exp2 is run-time compiled)

try:
    import triton
    import triton.language as tl
    from tnd.kernels.v4_decode_fused import _mx4_codes
    _HAS_TRITON = True
except Exception:  # pragma: no cover - no Triton
    _HAS_TRITON = False

logger = logging.getLogger(__name__)

MX4_GROUP = 32                    # values per UE8M0 scale byte
_PROBE_DIFF = 1e-3                # DeepGEMM's own test bound is 3e-5 against its emulation


def entry_bytes(head_dim: int) -> int:
    """One MXFP4 key: ``head_dim / 2`` code bytes + ``head_dim / 32`` scale bytes (68)."""
    return head_dim // 2 + head_dim // MX4_GROUP


@functools.cache
def _dg():
    """``(deep_gemm, "")`` or ``(None, reason)``; one import attempt."""
    try:
        import deep_gemm
    except Exception as e:  # noqa: BLE001 -- any import failure is a reason
        return None, f"import deep_gemm failed ({type(e).__name__}: {e})"
    for name in ("fp8_fp4_paged_mqa_logits", "get_paged_mqa_logits_metadata", "get_num_sms"):
        if not hasattr(deep_gemm, name):
            return None, f"deep_gemm has no {name}"
    return deep_gemm, ""


def route_reason(device_index: int, n_heads: int, head_dim: int, entries_per_block: int) -> str:
    """``""`` when the decode score can run on DeepGEMM here, else why not."""
    return _reason(int(device_index), int(n_heads), int(head_dim), int(entries_per_block))


def route_possible(head_dim: int) -> bool:
    """The model-free half of `route_reason` (no probe, no calibration): what the
    serve auto-config, which sizes the pool before the model exists, can know. True
    may over-price the pool by the MXFP4 copies (0.7-3.5 % a block on V4-Flash),
    the safe direction."""
    if not _HAS_TRITON:
        return False
    if int(head_dim) != 128 or not torch.cuda.is_available():
        return False
    if torch.cuda.get_device_capability()[0] != 10:
        return False
    # the model-free gates `V4ForCausalLM.index_mx4_on` applies before calibrating
    from tnd.config import tp_dp_attention, tp_world_size
    from tnd.models.deepseek_v4_attention import dg_index_static_ok
    if tp_world_size() > 1 and not tp_dp_attention():
        return False
    if not dg_index_static_ok(torch.empty(0, device="cuda", dtype=torch.bfloat16)):
        return False
    return _dg()[0] is not None


@functools.cache
def _reason(index: int, H: int, D: int, epb: int) -> str:
    if not _HAS_TRITON:
        return "no Triton"
    if not torch.cuda.is_available():
        return "no CUDA device"
    major, minor = torch.cuda.get_device_capability(index)
    if major != 10:
        return f"DeepGEMM's MXFP4 paged logits run on the sm_100 family; this GPU is sm_{major}{minor}"
    if D != 128:
        return f"index head_dim {D} (the route packs 128)"
    if H % 8 or H > 128:
        return f"{H} index heads (DeepGEMM takes H <= 128; bf16 weight rows need H % 8 == 0)"
    if epb not in (32, 64, 128):
        return f"{epb} entries a block (DeepGEMM's block_kv is 32, 64 or 128)"
    dg, err = _dg()
    if dg is None:
        return err
    reason = _probe(index, H, D, epb)
    if reason:
        logger.warning("V4 indexer: DeepGEMM decode score off: %s", reason)
    else:
        logger.info("V4 indexer: decode score on DeepGEMM fp8_fp4_paged_mqa_logits "
                    "(MXFP4 keys, %d heads, block_kv %d)", H, epb)
    return reason


def _fp4_grid(shape, gen, device) -> torch.Tensor:
    """bf16 values on the e2m1 grid times a power of two per 32: what V4 stores.
    Built 64k rows at a time in bf16, so the peak is the result plus one chunk
    (the calibration's largest cell is 1.07 GB of keys)."""
    grid = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                         -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0, 0.0],
                        device=device, dtype=torch.bfloat16)
    D = shape[-1]
    out = torch.empty(shape, device=device, dtype=torch.bfloat16)
    rows = out.view(-1, D // MX4_GROUP, MX4_GROUP)
    for r0 in range(0, rows.shape[0], 1 << 16):
        n = min(1 << 16, rows.shape[0] - r0)
        v = grid[torch.randint(0, 16, (n, D // MX4_GROUP, MX4_GROUP), device=device,
                               generator=gen, dtype=torch.int32)]
        sc = pow2_from_exponent(torch.randint(-4, 1, (n, D // MX4_GROUP, 1), device=device,
                                              generator=gen, dtype=torch.int32)).to(torch.bfloat16)
        rows[r0:r0 + n] = v * sc                      # powers of two: exact in bf16
    return out


def logits_ref(q: torch.Tensor, keys: torch.Tensor, hw: torch.Tensor, block_table: torch.Tensor,
               n_vis: torch.Tensor, Kc: int) -> torch.Tensor:
    """fp32 ``sum_h relu(q[b, h] . k[b, j]) * hw[b, h]`` for ``j < n_vis[b]``, -inf after.
    ``q`` ``[B, H, D]``, ``keys`` ``[nb, EPB, D]`` (one layer of the lane), entry ``j``
    of row ``b`` at ``keys[block_table[b, j // EPB], j % EPB]``."""
    epb = keys.shape[1]
    j = torch.arange(Kc, device=q.device)
    blk = block_table.long()[:, (j // epb).clamp(max=block_table.shape[1] - 1)]       # [B, Kc]
    k = keys[blk, (j % epb)[None, :]].float()                                        # [B, Kc, D]
    s = torch.einsum("bhd,bkd->bhk", q.float(), k).relu()
    out = (s * hw.float()[:, :, None]).sum(1)
    return out.masked_fill(j[None, :] >= n_vis.view(-1, 1), float("-inf"))


def _calc_diff(x: torch.Tensor, y: torch.Tensor) -> float:
    """DeepGEMM's test measure: ``1 - 2 sum(xy) / sum(x^2 + y^2)``."""
    x, y = x.double(), y.double()
    den = (x * x + y * y).sum()
    return float(1 - 2 * (x * y).sum() / den) if den > 0 else 0.0


def _probe(index: int, H: int, D: int, epb: int) -> str:
    """Pack a 4-block arena, score 3 rows with DeepGEMM, compare with `logits_ref`.
    Also compiles the logits kernel and the three metadata kernels DeepGEMM picks by
    row count (<= 512, <= 2,048, more), so no compile happens inside a capture."""
    dev = torch.device("cuda", index)
    try:
        with torch.cuda.device(index):
            return _probe_on(dev, H, D, epb)
    except Exception as e:  # noqa: BLE001 -- a probe failure is a reason, not a crash
        return f"probe raised {type(e).__name__}: {e}"


def _probe_on(dev, H: int, D: int, epb: int) -> str:
    g = torch.Generator(device=dev).manual_seed(0)
    nb, B = 4, 4
    keys = _fp4_grid((1, nb, epb, D), g, dev)
    mx = torch.zeros(1, nb, epb * entry_bytes(D), dtype=torch.uint8, device=dev)
    n = nb * epb
    pack_tokens(keys, mx, torch.arange(nb, device=dev, dtype=torch.int32).view(1, nb),
                torch.zeros(n, dtype=torch.long, device=dev),
                torch.arange(n, device=dev) * 4 + 3, 4)
    if not torch.equal(dequant_pages(mx[0], epb, D), keys[0].float()):
        return "the MXFP4 pages do not hold the bf16 keys"
    q = _fp4_grid((B, H, D), g, dev)
    qc, qs = pack_rows(q)
    hw = (torch.randn(B, H, device=dev, generator=g) * 0.05).to(torch.bfloat16)
    bt = torch.stack([torch.randperm(nb, device=dev, generator=g) for _ in range(B)]).to(torch.int32)
    nv = torch.tensor([1, 0, epb + 3, n], device=dev)     # row 1: a padded graph row (no entries)
    meta = step_meta(nv, bt, n, epb)
    lg = paged_logits(qc.view(B, 1, H, D // 2), qs.view(torch.int32).view(B, 1, H),
                      mx4_page_view(mx[0], epb, D), hw, meta)
    got = lg.float()
    from tnd.kernels.v4_index_score import topk_flat_from_scores
    sel = topk_flat_from_scores(lg, meta["ctx"].view(-1), 8, bt, 4, epb * 4, epb)
    if not bool((sel[1] == -1).all()):
        return "a row with no entries selected ids on DeepGEMM's logits"
    ref = logits_ref(q, keys[0], hw, bt, nv, n)
    torch.cuda.synchronize(dev)
    vis = torch.isfinite(ref)
    diff = _calc_diff(got[vis], ref[vis])
    if not diff < _PROBE_DIFF:
        return f"DeepGEMM's logits differ from the torch reference: diff {diff:.2e} >= {_PROBE_DIFF:g}"
    for rows in (513, 2049):
        ctx = torch.ones(rows, dtype=torch.long, device=dev)
        step_meta(ctx, torch.zeros(rows, 1, dtype=torch.int32, device=dev), 1, epb)
    torch.cuda.synchronize(dev)
    return ""


# THE ROUTE TABLE, MEASURED AT LOAD, PER KEY FORMAT. With keys stored in MXFP4 the
# other route is the gathered score reading the pages in place (`keys_format="mxfp4"`,
#); before that plan every MXFP4 step was forced onto
# DeepGEMM, because the other route unpacked B x Kc keys. DeepGEMM's score wins at many rows and long
# contexts and loses at one row and at short contexts with few rows (B300, 21 CSA
# layers, ms per step, today's route -> DeepGEMM: 1 row x 200k 0.74 -> 1.05; 16 x 200k
# 2.38 -> 1.47; 64 x 13.4k 0.46 -> 0.39; 16 x 13.4k 0.31 -> 0.34). So `calibrate`
# times both routes over a grid of (rows, context tokens), as one CUDA graph each,
# and `dg_wins` reads the cell at or below a step's (rows, lane width). A captured
# selecting graph is one (rows bucket, context bucket): it records one route.
CAL_ROWS = (1, 4, 16, 64, 256)
CAL_CTX = (4096, 16384, 65536, 262144)
_CAL_MAX_TOKENS = 64 * 262144     # rows x tokens of the largest measured cell (1.1 GB bf16 keys)
_CAL_MARGIN = 0.97                # DeepGEMM must be 3 % faster: near-ties keep today's route, so a
                                  # restart does not flip the route (the routes differ near the 512th id)
_TABLE: dict[tuple, dict[tuple[int, int], bool]] = {}
_TIMES: dict[tuple, dict[tuple[int, int], tuple[float, float]]] = {}


def _graph_ms(fn, reps: int = 10) -> float:
    """GPU ms of one replay of ``fn`` captured as a CUDA graph (two eager warm-ups)."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    g.replay()
    torch.cuda.synchronize()
    # the replays behind a pre-roll that outlasts the host's enqueue (`tnd.gpu_timing`)
    from tnd.gpu_timing import gpu_ms
    return gpu_ms(g.replay, reps, warm=False).ms


def measure_cell(B: int, ctx: int, H: int, D: int, epb: int, topk: int, dev,
                 layers: int, ratio: int = 4, keys_format: str = "native") -> tuple[float, float]:
    """``(today_ms, deepgemm_ms)`` for ``layers`` CSA layers' score + top-k at ``B``
    rows of ``ctx`` tokens: today's route (`select_blocks_decode_gathered` with
    ``flat_of`` and ``n_vis``: tcgen05 score + `topk_flat_from_keys`) against this
    module's (schedule once, then `paged_logits` + `topk_flat_from_scores` per layer).
    Past 16,384 entries both routes take the same top-k, chosen by
    ``TND_V4_WIDE_TOPK`` (`tnd.dsa_index.wide_topk_on`, default on): FlashInfer's
    top_k where it runs, torch topk + sort with ``0``. The env is read here, at load,
    as the served step reads it, so the table compares the scores alone.
    The query and the head weights are outside both.

    ``keys_format``: the format the lane STORES its keys in. ``"native"``: today's
    route reads a bf16 table. ``"mxfp4"``: the
    keys exist only as MXFP4 pages, so today's route is the gathered score reading
    those pages in place (`v4_index_score.Mx4Pages`); a bf16 table does not exist
    to be read."""
    from tnd.dsa_index import select_blocks_decode_gathered
    from tnd.dsa_index import wide_topk_on
    from tnd.kernels.v4_index_score import topk_flat_from_scores, wide_topk_available
    g = torch.Generator(device=dev).manual_seed(0)
    bs = epb * ratio
    cols = -(-ctx // bs)
    nb = B * cols + 1
    bt = torch.randperm(nb - 1, device=dev, generator=g)[:B * cols].view(B, cols).to(torch.int32)
    # Each served CSA layer reads its own keys. With one shared arena, a cell whose
    # keys fit in L2 (16 rows x 13.4k = 13.7 MB of bf16 on a 126 MiB L2) would time
    # cache hits. So the timed layers cycle over enough copies that one step's
    # MXFP4 reads alone exceed twice the L2.
    l2 = int(getattr(torch.cuda.get_device_properties(dev), "L2_cache_size", 0) or (128 << 20))
    per_mx = nb * epb * entry_bytes(D)
    ncopy = max(1, min(int(layers), -(-2 * l2 // per_mx)))
    keys = _fp4_grid((ncopy, nb, epb, D), g, dev)
    mx = torch.zeros(ncopy, nb, epb * entry_bytes(D), dtype=torch.uint8, device=dev)
    n = nb * epb
    pack_tokens(keys, mx, torch.arange(nb, device=dev, dtype=torch.int32).view(1, nb),
                torch.zeros(n, dtype=torch.long, device=dev),
                torch.arange(n, device=dev) * ratio + ratio - 1, ratio)
    q = _fp4_grid((B, H, D), g, dev)
    hw = (torch.randn(B, H, device=dev, generator=g) * 0.05).to(torch.bfloat16)
    Kc = ctx // ratio
    nv = torch.full((B,), Kc, device=dev)
    j = torch.arange(Kc, device=dev)
    ids = bt.long()[:, j // epb] * epb + j % epb
    valid = j[None, :] < nv[:, None]
    hwf = hw.float().view(B, 1, H)
    q4 = q.view(B, 1, H, D)
    if keys_format == "mxfp4":
        from tnd.kernels.v4_index_score import Mx4Pages
        ent = [Mx4Pages(mx[i], epb, D) for i in range(ncopy)]
    elif keys_format == "native":
        ent = [keys[i].reshape(-1, D) for i in range(ncopy)]
    else:
        raise ValueError(f"no decode score route table for keys stored as {keys_format!r}")
    if wide_topk_on():
        wide_topk_available()                     # decided before any capture
    qc, qs = pack_rows(q)
    qc, qs = qc.view(B, 1, H, D // 2), qs.view(torch.int32).view(B, 1, H)
    kv = [mx4_page_view(mx[i], epb, D) for i in range(ncopy)]
    flat_of = (bt, ratio, bs, epb)

    def today():
        for li in range(layers):
            select_blocks_decode_gathered(q4, ent[li % ncopy], ids, valid, hwf, topk,
                                          flat_of=flat_of, n_vis=nv)

    def deepgemm():
        meta = step_meta(nv, bt, Kc, epb)
        for li in range(layers):
            topk_flat_from_scores(paged_logits(qc, qs, kv[li % ncopy], hw, meta),
                                  meta["ctx"].view(-1), topk, *flat_of)

    # the best of three graph timings per route: one slow sample must not decide
    return (min(_graph_ms(today) for _ in range(3)), min(_graph_ms(deepgemm) for _ in range(3)))


#: Format version of the on-disk route table (`route_table_cache_path`).
_TABLE_FILE_VERSION = 1


def _route_sources_digest() -> str:
    """A digest of the source of both timed routes: a table measured by other
    kernels is not reused (this module, the gathered score, the decode selector)."""
    import hashlib
    h = hashlib.sha256()
    for mod in ("tnd.kernels.v4_index_dg", "tnd.kernels.v4_index_score", "tnd.dsa_index"):
        try:
            import importlib
            path = importlib.import_module(mod).__file__
            with open(path, "rb") as fh:
                h.update(fh.read())
        except Exception:  # noqa: BLE001 -- an unreadable source: a digest no file matches
            h.update(mod.encode() + b"?")
    return h.hexdigest()[:16]


def route_table_cache_path(env, gpu: str, key: tuple) -> str | None:
    """Where the measured route table of ``key`` (`calibrate`'s memo key without the
    device index) lives between starts, or None when off
    (``TND_V4_INDEX_DG_TABLE_CACHE=0``).

    ``TND_V4_INDEX_DG_TABLE_CACHE`` set to a directory puts it there. Otherwise the
    directory the trtllm MoE tactics use
    (`tnd.models.deepseek_v4_stacked_experts.trtllm_tune_cache_path`):
    `tune_cache_root`: ``$FLASHINFER_WORKSPACE_BASE/tnd_autotune/``, else the
    Hugging Face cache's disk, else ``${XDG_CACHE_HOME:-~/.cache}/tnd/autotune/``. The name carries the GPU model,
    the shape, the key format, the torch / Triton / DeepGEMM versions and a digest
    of both routes' source, so a table is reused only where it was measured."""
    import re
    raw = (env.get("TND_V4_INDEX_DG_TABLE_CACHE") or "").strip()
    if raw == "0":
        return None
    if raw and raw != "1":
        root = raw
    else:
        # The same directory as the trtllm MoE tactics: the FlashInfer workspace,
        # else the Hugging Face cache's disk, else ~/.cache (tune_cache_root).
        from tnd.models.deepseek_v4_stacked_experts import tune_cache_root
        root = tune_cache_root(env)
    try:
        import deep_gemm
        dg = getattr(deep_gemm, "__version__", "unknown")
    except Exception:  # noqa: BLE001
        dg = "none"
    try:
        tr = triton.__version__ if _HAS_TRITON else "none"
    except Exception:  # noqa: BLE001
        tr = "unknown"
    H, D, epb, topk, layers, fmt, *rest = key
    # the wide top-k switch decides what both routes run past 16,384 entries
    # (`measure_cell`), so a table timed under one setting does not serve the other
    wide = f"-wide{int(bool(rest[0]))}" if rest else ""
    name = (f"v4_index_dg-H{H}-D{D}-epb{epb}-k{topk}-L{layers}-{fmt}{wide}-{gpu}"
            f"-torch{torch.__version__}-triton{tr}-dg{dg}-src{_route_sources_digest()}")
    return os.path.join(root, re.sub(r"[^A-Za-z0-9._-]+", "_", name) + ".json")


def _read_table(path: str):
    import json
    try:
        with open(path) as fh:
            d = json.load(fh)
        if d.get("version") != _TABLE_FILE_VERSION:
            return None
        table = {(int(b), int(c)): bool(w) for b, c, w in d["table"]}
        times = {(int(b), int(c)): (float(t0), float(t1)) for b, c, t0, t1 in d["times"]}
        if set(table) != {(b, c) for c in CAL_CTX for b in CAL_ROWS}:
            return None                 # another grid
        return table, times
    except Exception:  # noqa: BLE001 -- a missing or damaged file: measure again
        return None


def _write_table(path: str, table: dict, times: dict) -> None:
    import json
    import tempfile
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path) or ".", suffix=".tmp")
        with os.fdopen(fd, "w") as fh:
            json.dump({"version": _TABLE_FILE_VERSION,
                       "table": [[b, c, w] for (b, c), w in sorted(table.items())],
                       "times": [[b, c, t0, t1] for (b, c), (t0, t1) in sorted(times.items())]},
                      fh)
        os.replace(tmp, path)           # atomic: GPUs of one node may race
    except Exception as e:  # noqa: BLE001 -- a read-only disk costs a measurement next start
        logger.info("V4 indexer route table not saved to %s: %s", path, e)


def calibrate(index: int, H: int, D: int, epb: int, topk: int,
              layers: int, keys_format: str = "native") -> dict[tuple[int, int], bool]:
    """Measure (once per GPU, shape and key format) which route wins on each
    `CAL_ROWS` x `CAL_CTX` cell, ``layers`` CSA layers a step (DeepGEMM's schedule
    is paid once a step); ``{(rows, ctx_tokens): deepgemm_wins}``. Cells past
    `_CAL_MAX_TOKENS` are not measured: they take the cell with the most rows
    measured at that context (DeepGEMM's lead grows with rows). Must not run
    inside a CUDA-graph capture; the route must be on (`route_reason`).
    ``keys_format`` names what the other route reads (`measure_cell`): a table
    timed on bf16 keys does not hold for keys stored in MXFP4."""
    from tnd.dsa_index import wide_topk_on
    key = (int(index), int(H), int(D), int(epb), int(topk), int(layers), str(keys_format),
           bool(wide_topk_on()))
    if key in _TABLE:
        return _TABLE[key]
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("the V4 indexer route table must be measured before a CUDA-graph capture")
    # the table measured on an earlier start of this GPU model, shape and format
    # (2026-11-17, 1x B200: measuring it took about 55 s of the 570 s start)
    path = None
    try:
        path = route_table_cache_path(os.environ, torch.cuda.get_device_name(int(index)), key[1:])
    except Exception:  # noqa: BLE001 -- no device name: no cache
        path = None
    got = _read_table(path) if path else None
    if got is not None:
        _TABLE[key], _TIMES[key] = got
        logger.info("V4 indexer decode score (%s keys): route table read from %s (%d cells; "
                    "TND_V4_INDEX_DG_TABLE_CACHE=0 measures it again)", keys_format, path,
                    len(got[0]))
        return got[0]
    dev = torch.device("cuda", int(index))
    table, times = {}, {}
    from tnd import gpu_timing
    with gpu_timing.watch() as watch, torch.cuda.device(dev), torch.inference_mode():
        for ctx in CAL_CTX:
            last = None
            for B in CAL_ROWS:
                if B * ctx > _CAL_MAX_TOKENS:
                    table[(B, ctx)] = last if last is not None else False
                    continue
                try:
                    t0, t1 = measure_cell(B, ctx, H, D, epb, topk, dev, layers,
                                          keys_format=keys_format)
                except Exception as e:  # noqa: BLE001 -- a cell that cannot run keeps today's route
                    logger.warning("V4 indexer calibration: %d rows x %d tokens failed (%s: %s); "
                                   "today's route there", B, ctx, type(e).__name__, e)
                    torch.cuda.empty_cache()
                    table[(B, ctx)] = last = False
                    continue
                times[(B, ctx)] = (t0, t1)
                table[(B, ctx)] = last = t1 < _CAL_MARGIN * t0
        torch.cuda.empty_cache()
    _TABLE[key], _TIMES[key] = table, times
    # a table with a failed cell is not kept on disk: the next start measures again; nor is
    # one with a timing the host may have set, or taken while the CPU quota throttled the
    # process (`tnd.gpu_timing.Watch` §7)
    if path and not watch.clean:
        logger.warning("V4 indexer route table not saved to %s: %s", path, watch.why())
    elif path and len(times) == sum(1 for c in CAL_CTX for b in CAL_ROWS
                                    if b * c <= _CAL_MAX_TOKENS):
        _write_table(path, table, times)
    logger.info("V4 indexer decode score (%s keys), ms per %d layers today/deepgemm by "
                "(rows, ctx): %s", keys_format, layers, ", ".join(f"{b}x{c}:{a:.3f}/{d:.3f}" for (b, c), (a, d) in sorted(times.items())))
    return table


def snapshot() -> list[dict]:
    """Every measured decode-score route table as JSON rows: the memo key's fields, then
    ``cells`` ``[rows, ctx_tokens, deepgemm_wins, today_ms, deepgemm_ms]`` (the times
    null where the cell took its neighbour's choice unmeasured)."""
    names = ("device", "heads", "head_dim", "entries_per_block", "topk", "layers",
             "keys_format", "wide_topk")
    out = []
    for key, table in sorted(_TABLE.items(), key=lambda kv: str(kv[0])):
        times = _TIMES.get(key, {})
        cells = []
        for (b, c), win in sorted(table.items()):
            t = times.get((b, c))
            cells.append([int(b), int(c), bool(win),
                          None if t is None else round(float(t[0]), 4),
                          None if t is None else round(float(t[1]), 4)])
        out.append({**{n: (v if isinstance(v, (bool, str)) else int(v))
                       for n, v in zip(names, key)}, "cells": cells})
    return out


def forced_table(wins: bool = True) -> dict[tuple[int, int], bool]:
    """A route table with every `CAL_ROWS` x `CAL_CTX` cell set to ``wins``: what a
    profile installs on each CSA layer (``index_dg_table``) to time DeepGEMM's decode
    score where the measured table keeps today's route. Has an effect only where the
    lane's keys are stored in MXFP4 (``icomp.mx4`` bound)."""
    return {(b, c): bool(wins) for c in CAL_CTX for b in CAL_ROWS}


def dg_wins(table: dict, rows: int, Kc: int, ratio: int = 4) -> bool:
    """The measured choice for ``rows`` decode rows over a lane of ``Kc`` entries:
    the table cell at the largest grid rows <= ``rows`` and grid context <=
    ``Kc * ratio`` (below the smallest grid context: never DeepGEMM)."""
    ctx = int(Kc) * ratio
    r = max((b for b in CAL_ROWS if b <= rows), default=None)
    c = max((x for x in CAL_CTX if x <= ctx), default=None)
    return bool(table) and r is not None and c is not None and table.get((r, c), False)


_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def dequant_pages(pages: torch.Tensor, epb: int, head_dim: int) -> torch.Tensor:
    """``[nb, EPB * 68]`` MXFP4 pages -> ``[nb, EPB, head_dim]`` fp32, in torch: the
    reading of the bytes DeepGEMM does (low nibble = even dim; sign bit 3; UE8M0)."""
    nb, D = pages.shape[0], head_dim
    codes = pages[:, :epb * D // 2].reshape(nb, epb, D // 2)
    sc = pages[:, epb * D // 2:epb * entry_bytes(D)].reshape(nb, epb, D // MX4_GROUP)
    c = torch.stack([codes & 0xF, codes >> 4], -1).reshape(nb, epb, D).long()
    mag = torch.tensor(_E2M1, device=pages.device)[c & 7]
    val = torch.where((c & 8) != 0, -mag, mag)
    return val * e8m0_to_float32(sc).repeat_interleave(MX4_GROUP, -1)


def mx4_page_view(mx_layer: torch.Tensor, epb: int, head_dim: int) -> torch.Tensor:
    """One layer's pages ``[nb, EPB * 68]`` uint8 as DeepGEMM's fused cache view
    ``[nb, EPB, 1, 68]`` (strides page bytes, 68, 68, 1). A view, no copy."""
    w = entry_bytes(head_dim)
    return mx_layer.as_strided((mx_layer.shape[0], epb, 1, w), (mx_layer.stride(0), w, w, 1))


def step_meta(n_comp: torch.Tensor, block_table: torch.Tensor, Kc: int, epb: int) -> dict:
    """The step's DeepGEMM inputs every CSA layer shares. ``n_comp`` ``[B]`` closed
    entries per row (clamped to the lane width ``Kc``: DeepGEMM writes logits up to
    the context length and the row holds ``Kc``)."""
    dg = _dg()[0]
    B = n_comp.shape[0]
    # the widest select-graph bucket can be wider than the block table (measure()
    # replays it at bucket - 1): never let DeepGEMM walk columns that do not exist
    ctx = n_comp.clamp(max=min(int(Kc), block_table.shape[1] * int(epb))).to(torch.int32).view(B, 1)
    idx = torch.arange(B, device=n_comp.device, dtype=torch.int32)
    bt = (block_table if block_table.dtype == torch.int32 and block_table.stride(-1) == 1
          else block_table.to(torch.int32).contiguous())
    sched = dg.get_paged_mqa_logits_metadata(ctx, int(epb), dg.get_num_sms(), idx)
    return {"ctx": ctx, "idx": idx, "bt": bt, "sched": sched, "Kc": int(Kc)}


def paged_logits(q_codes: torch.Tensor, q_sf: torch.Tensor, kv: torch.Tensor, hw: torch.Tensor,
                 meta: dict) -> torch.Tensor:
    """bf16 ``[B, Kc]`` logits (row stride aligned to 1,536); columns at or past
    ``meta["ctx"][b]`` are unwritten. ``q_codes`` ``[B, 1, H, D/2]`` uint8, ``q_sf``
    ``[B, 1, H]`` int32, ``kv`` `mx4_page_view`, ``hw`` ``[B, H]`` bf16."""
    dg = _dg()[0]
    return dg.fp8_fp4_paged_mqa_logits((q_codes.view(torch.int8), q_sf), kv, hw, meta["ctx"],
                                       meta["bt"], meta["sched"], meta["Kc"], meta["idx"])


def select_decode(q_codes, q_sf, hw, lane, layer_row: int, iplan: dict, block_table, L: slice,
                  k: int, flat_of: tuple) -> torch.Tensor:
    """The selecting decode step's ids on this route: int32 ``[B_L, min(k, Kc)]`` flat
    ids into the attention arena (``flat_of`` = its block table and geometry), ``-1``
    = none -- what `select_blocks_decode_gathered(flat_of=...)` returns."""
    from tnd.kernels.v4_index_score import topk_flat_from_scores
    meta = iplan.get("_dg")
    if meta is None:
        meta = iplan["_dg"] = step_meta(iplan["n_comp"][L], block_table[L], iplan["Kc"],
                                        lane.entries_per_block)
    logits = paged_logits(q_codes, q_sf, lane.mx4_view(layer_row), hw, meta)
    return topk_flat_from_scores(logits, meta["ctx"].view(-1), k, *flat_of)


if _HAS_TRITON:

    @triton.jit
    def _mx4_store_kernel(ent_ptr, mx_ptr, bt_ptr, row_ptr, pos_ptr, T, n_blk, n_cols, n_layers,
                          stride_el, stride_eb, stride_xl, stride_xb, stride_br, stride_bc,
                          RATIO: tl.constexpr, BS: tl.constexpr, EPB: tl.constexpr,
                          D: tl.constexpr, BT: tl.constexpr):
        """Tokens ``BT`` at a time: a token whose position closes an entry (``pos + 1``
        a multiple of RATIO; ``pos < 0`` = skip) packs that entry of every layer from
        the bf16 lane into its MXFP4 page. Block ``bt[row, j * RATIO // BS]``, slot
        ``j % EPB``, ``j = pos // RATIO``. Block ids outside ``[0, n_blk)`` and columns
        past the block table's ``n_cols`` are skipped."""
        t = tl.program_id(0) * BT + tl.arange(0, BT)
        ok = t < T
        pos = tl.load(pos_ptr + t, mask=ok, other=-1).to(tl.int64)
        ok = ok & (pos >= 0) & ((pos + 1) % RATIO == 0)
        r = tl.load(row_ptr + t, mask=ok, other=0).to(tl.int64)
        j = pos // RATIO
        ok = ok & ((j * RATIO) // BS < n_cols)
        blk = tl.load(bt_ptr + r * stride_br + ((j * RATIO) // BS) * stride_bc,
                      mask=ok, other=-1).to(tl.int64)
        ok = ok & (blk >= 0) & (blk < n_blk)
        off = j % EPB
        d = tl.arange(0, D)
        c2 = tl.arange(0, D // 2)
        c32 = tl.arange(0, D // 32)
        e_row = blk * stride_eb + off * D
        x_row = blk * stride_xb
        for li in range(n_layers):
            lo = li.to(tl.int64)
            x = tl.load(ent_ptr + lo * stride_el + e_row[:, None] + d[None, :],
                        mask=ok[:, None], other=0.0).to(tl.float32)
            codes, sc = _mx4_codes(x, BT, D)
            xo = mx_ptr + lo * stride_xl + x_row
            tl.store(xo[:, None] + off[:, None] * (D // 2) + c2[None, :], codes, mask=ok[:, None])
            tl.store(xo[:, None] + EPB * (D // 2) + off[:, None] * (D // 32) + c32[None, :], sc,
                     mask=ok[:, None])


if _HAS_TRITON:

    @triton.jit
    def _mx4_rows_kernel(x_ptr, c_ptr, s_ptr, R, D: tl.constexpr, BR: tl.constexpr):
        r = tl.program_id(0) * BR + tl.arange(0, BR)
        ok = r < R
        r64 = r.to(tl.int64)
        x = tl.load(x_ptr + r64[:, None] * D + tl.arange(0, D)[None, :],
                    mask=ok[:, None], other=0.0).to(tl.float32)
        codes, sc = _mx4_codes(x, BR, D)
        tl.store(c_ptr + r64[:, None] * (D // 2) + tl.arange(0, D // 2)[None, :], codes,
                 mask=ok[:, None])
        tl.store(s_ptr + r64[:, None] * (D // 32) + tl.arange(0, D // 32)[None, :], sc,
                 mask=ok[:, None])


def pack_rows(x: torch.Tensor):
    """``x [..., D]`` bf16 rows on the fp4 grid -> ``(codes [R, D/2], scales [R, D/32])``
    uint8 with `_mx4_codes`'s exact scale (the probe's and the tests' query packer; the
    serving query comes packed from `index_query_rows(mx4=True)`)."""
    D = x.shape[-1]
    x2 = x.reshape(-1, D).contiguous()
    R = x2.shape[0]
    codes = torch.empty((R, D // 2), device=x.device, dtype=torch.uint8)
    sc = torch.empty((R, D // MX4_GROUP), device=x.device, dtype=torch.uint8)
    if R:
        _mx4_rows_kernel[(triton.cdiv(R, 32),)](x2, codes, sc, R, D=D, BR=32, num_warps=4)
    return codes, sc


def pack_tokens(entries: torch.Tensor, mx: torch.Tensor, block_table: torch.Tensor,
                row: torch.Tensor, pos: torch.Tensor, ratio: int, layer_lo: int = 0,
                n_layers: int | None = None) -> None:
    """MXFP4 copies, in ``mx`` ``[L, nb, EPB * 68]``, of the entries of ``entries``
    ``[L, nb, EPB, D]`` bf16 that the tokens ``pos`` ``[T]`` close (``pos < 0``: none),
    for layers ``layer_lo .. layer_lo + n_layers - 1``. Token ``t`` reads block-table
    row ``row[t]`` of ``block_table`` ``[R, cols]`` (any strides). One launch, static
    shapes, no host read."""
    T = pos.numel()
    if T == 0:
        return
    L, nb, epb, D = entries.shape
    n = L - layer_lo if n_layers is None else int(n_layers)
    if entries.stride(3) != 1 or entries.stride(2) != D or mx.stride(2) != 1:
        raise ValueError("pack_tokens needs [L, nb, EPB, D] entries and [L, nb, EPB*68] pages, "
                         "contiguous on their last dims")
    if tuple(mx.shape[:2]) != (L, nb) or mx.shape[2] != epb * entry_bytes(D):
        raise ValueError(f"pages {tuple(mx.shape)} do not match entries {tuple(entries.shape)}")
    pos = pos.reshape(-1)
    row = row.reshape(-1)
    BT = 16
    _mx4_store_kernel[(triton.cdiv(T, BT),)](
        entries[layer_lo], mx[layer_lo], block_table, row, pos, T, nb, block_table.shape[1], n,
        entries.stride(0), entries.stride(1), mx.stride(0), mx.stride(1),
        block_table.stride(0), block_table.stride(1),
        RATIO=int(ratio), BS=epb * int(ratio), EPB=epb, D=D, BT=BT, num_warps=4)
