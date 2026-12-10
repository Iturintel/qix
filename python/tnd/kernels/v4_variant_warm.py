"""tnd.kernels.v4_variant_warm -- the DeepSeek-V4 Triton variants a served step can launch
that no load-time step reaches, compiled once before the server is ready.

WHY. 4x B300, DeepSeek-V4-Flash, EP4, tree 099c3bd64 (2026-11-24,
``results/2026-11-24_b300_tuned_sglang/p2/tnd_ep4_099c``): after the EP serve warm
(`tnd._ep_warm`, 28 lockstep steps) the measured cells still compiled 82 Triton variants
inside served steps, 3.44 s in all. Under EP a compile on one rank stalls every rank of the
group: each forward exchanges with every peer at each MoE layer. The variants had two causes.

1. An argument that moves with the step was specialised: an int's ``== 1`` / ``% 16`` class,
   a pointer's 16-byte alignment. Fixed in the kernels (``do_not_specialize``), where the
   class widens no access.
2. A compile-time constant follows the step's shape or its route: a top-k's lanes per
   program (`topk_block`), the decode index table's width (`table_block`), the argmax part
   width (`argmax_rows.chunk_for`), the warp count of a wide top-k, the score of a ragged
   step's selecting decode row (``KEY`` and ``MASK`` off). The warm's steps reach a few of
   these: their decode rows sit at position 2, their prompt chunks hold 16,384 rows and
   4,096 entries a step. This module launches each one once, on small tensors, through the
   launcher the served step calls, so the compile key is the served one: same dtypes, same
   constexprs, same warps; every argument that differs between the two is unspecialised.

WHAT (`plan`), launcher by launcher, from the model's `Geometry`:

- `topk_flat_from_keys` (a decode row's top-k, eager): ``BLOCK`` 32 .. `topk_block` of the
  widest lane, at each warp count the decode rows can give.
- `index_table` (FlashInfer's decode index table): no entry ids, and ``BLOCK2`` 1 ..
  `table_block` of the widest entry list.
- `argmax_rows` (greedy sampling): every part width that rows 1 .. ``max_rows`` give, for
  bf16 and fp32 logits.
- `topk_entries` (a prompt row's top-k): ``BLOCK`` past ``topk`` .. 16,384, with and without
  arena rows, for each score dtype the prompt route may serve, at each warp count.
- `combine_indices` and `gather_workspace` (the FlashMLA chunk road): no entry list, and
  ``B2`` 1 .. the widest entry list; the gather on native bf16 tables.
- `index_score_decode_tc`: the key form and the masked-score form.
- `index_score_gathered`: the plain score (``KEY`` and ``MASK`` off), which only a ragged
  step's selecting decode rows launch.
- `index_score_prompt`: the visible-count form (``VIS`` 1).
- `heads_rope_fp8_dg` (the o path's de-rotation into DeepGEMM's FP8, Triton route): every heads
  per program (``HPP``) `rope_fp8_tile_heads` picks over the step's rows, 1 being the
  per-(row, head) kernel, each with ``INVERSE`` on and off.
- `hc_step` (the mHC step between sublayers), forced onto the Triton row pair and, where the
  tiled pair can run (`use_tiled`), onto it: the three forms a forward launches (pre only at
  the first layer, post + pre between sublayers, post only after the last), with the model's
  own mHC parameters, so the Sinkhorn count and the epsilons (constexprs) are the served ones.
  The small-row pair, DeepGEMM's and the CUDA step are other routes with no Triton kernel here.

NOT COVERED (no served step of the 099c3bd64 run took them): `topk_entries` without visible
counts (`index_select_prefill`'s first chunk) or with a ``valid`` mask (tensor parallelism),
its two-pass route past 16,384 entries without the CUDA prompt top-k, the first chunk's
causal score (``VIS`` 2, MXFP4 queries), FP8 window or entry pages in `gather_workspace`.

Cost: on a start whose Triton cache holds them, each variant loads in milliseconds; on a
cold cache each compiles once (about 0.1-0.5 s each, a few dozen variants), on every rank in
parallel. ``TND_KERNEL_VARIANT_WARM=0`` skips the warm, for an A/B only.

`plan` is pure; the tests read it on a CPU. `run` needs CUDA and Triton.
"""
from __future__ import annotations

import dataclasses
import logging
import time
from dataclasses import dataclass
from typing import NamedTuple

logger = logging.getLogger(__name__)

__all__ = ["Geometry", "Launch", "plan", "run", "argmax_widths", "combine_blocks",
           "rope_fp8_tiles", "row_classes", "table_blocks", "topk_entries_blocks",
           "topk_flat_blocks"]


@dataclass(frozen=True)
class Geometry:
    """What the variants depend on, read from the model and the runner."""
    heads: int = 64            # indexer heads
    dim: int = 128             # indexer head dim
    topk: int = 512            # index_topk
    ratio: int = 4             # the indexed (CSA) layers' compression ratio
    max_ratio: int = 128       # the largest ratio: an HCA layer attends ctx / it entries
    block_size: int = 128      # KV block size, tokens
    max_ctx: int = 272128      # max_blocks_per_seq x block_size
    window: int = 128          # sliding window: the window ids a row
    attn_heads: int = 64       # attention heads (the o path's de-rotation)
    head_dim: int = 512        # attention head dim
    rope_dim: int = 64         # its RoPE tail
    hc_dim: int = 4096         # the mHC stream's hidden size (the model dim)
    hc_tiled: bool = True      # the tiled mHC pair can run (`use_tiled`'s switch and split width)
    vocab: int = 129280
    max_rows: int = 128        # rows a decode step / sampled rows a step can hold
    max_tokens: int = 16512    # rows a prompt step can hold (a prompt top-k's tile rows)
    sms: int = 148             # streaming multiprocessors (`argmax_rows.parts_for`)


class Launch(NamedTuple):
    """One warm launch: the launcher, the bucket it compiles, and the sizes it is called at."""
    launcher: str
    bucket: tuple
    sizes: dict


def row_classes(block: int, max_rows: int) -> dict:
    """``{warps: rows}``: one row count, the smallest, per warp count
    `v4_index_score._topk_flat_warps` gives ``block`` over rows 1 .. ``max_rows``."""
    from tnd.kernels.v4_index_score import _topk_flat_warps
    out: dict = {}
    cands = sorted({min(1 << i, int(max_rows)) for i in range(int(max_rows).bit_length() + 1)}
                   | {int(max_rows)})
    for r in cands:
        if r >= 1:
            out.setdefault(_topk_flat_warps(int(block), r), r)
    return out


def _max_lane(g: Geometry) -> int:
    """The widest indexer lane a decode row reads: every entry of the longest context."""
    return -(-int(g.max_ctx) // max(int(g.ratio), 1))


def topk_flat_blocks(g: Geometry) -> list:
    """Every ``BLOCK`` `topk_flat_from_keys` takes: lanes of 1 entry up to the widest lane,
    or `TOPK_FLAT_MAX_KC` (wider lanes take another route)."""
    from tnd.kernels.v4_index_score import TOPK_FLAT_MAX_KC, topk_block
    hi = topk_block(min(_max_lane(g), TOPK_FLAT_MAX_KC))
    return [b for b in (1 << i for i in range(hi.bit_length())) if topk_block(1) <= b <= hi]


def _max_entry_list(g: Geometry) -> int:
    """The widest entry list a decode or chunk row attends: ``topk`` selected, or every
    entry of an HCA layer at the longest context."""
    return max(int(g.topk), -(-int(g.max_ctx) // max(int(g.max_ratio), 1)))


def table_blocks(g: Geometry) -> list:
    """Every ``BLOCK2`` `index_table` takes with entry ids (``HAS2``): 1 .. the widest list."""
    from tnd.kernels.v4_fi_sparse_decode import table_block
    hi = table_block(_max_entry_list(g))
    return [1 << i for i in range(hi.bit_length())]


def combine_blocks(g: Geometry) -> list:
    """Every ``B2`` `combine_indices` takes with entry ids (``HAS2``): 1 .. the widest list."""
    from tnd.kernels.v4_flashmla_prefill import combine_block
    hi = combine_block(_max_entry_list(g))
    return [1 << i for i in range(hi.bit_length())]


def topk_entries_blocks(g: Geometry) -> list:
    """Every ``BLOCK`` the narrow `topk_entries` takes on a prompt selection: a selection
    runs only on rows with more than ``topk`` visible entries; past `TOPK_FLAT_MAX_KC` the
    row takes the CUDA prompt top-k or the two-pass route."""
    from tnd.kernels.v4_index_score import TOPK_FLAT_MAX_KC, topk_block
    lo = topk_block(int(g.topk) + 1)
    hi = topk_block(min(_max_lane(g), TOPK_FLAT_MAX_KC))
    return [b for b in (1 << i for i in range(hi.bit_length())) if lo <= b <= hi]


def argmax_widths(g: Geometry) -> dict:
    """``{part width: rows}``: one row count, the smallest, per part width `argmax_rows`
    picks over rows 1 .. ``max_rows`` (the width is a constexpr; the part count follows it)."""
    from tnd.kernels.argmax_rows import chunk_for, parts_for
    out: dict = {}
    for r in range(1, max(int(g.max_rows), 1) + 1):
        out.setdefault(chunk_for(int(g.vocab), parts_for(r, int(g.vocab), int(g.sms))), r)
    return out


def rope_fp8_tiles(g: Geometry) -> list:
    """Every heads-per-program `heads_rope_fp8_dg` picks (`rope_fp8_tile_heads`) over rows
    1 .. ``max_tokens``: the o path de-rotates every row of a step. 1 is the per-(row, head)
    kernel."""
    from tnd.kernels.v4_decode_fused import rope_fp8_tile_heads
    rows = sorted({min(1 << i, int(g.max_tokens)) for i in range(int(g.max_tokens).bit_length() + 1)}
                  | {int(g.max_tokens)})
    return sorted({rope_fp8_tile_heads(r, int(g.attn_heads)) for r in rows if r >= 1})


def _bucket_kc(block: int, topk: int) -> int:
    """The entries a warm `topk_entries` call scores for bucket ``block``: the bucket's
    narrowest row past ``topk``, so the call takes Triton wherever a row of the bucket can
    (the CUDA prompt top-k takes the widest rows, `PROMPT_TOPK_MIN_KC`)."""
    return max(block // 2 + 1, int(topk) + 1)


def plan(g: Geometry, *, dg_in=None) -> list:
    """The warm's launches, in order. ``dg_in(lo, hi)``: whether the prompt score route may
    serve DeepGEMM's bf16 scores for a key set of ``lo`` .. ``hi`` entries
    (`tnd.dsa_index.prompt_dg_in`); None: fp32 only."""
    import torch
    out: list = []
    for blk in topk_flat_blocks(g):
        for warps, rows in sorted(row_classes(blk, g.max_rows).items()):
            out.append(Launch("topk_flat_from_keys", ("BLOCK", blk, "warps", warps),
                              {"rows": rows, "Kc": blk}))
    out.append(Launch("index_table", ("HAS2", False), {"K2": 0}))
    for blk in table_blocks(g):
        out.append(Launch("index_table", ("HAS2", True, "BLOCK2", blk), {"K2": blk}))
        out.append(Launch("index_table", ("HAS2", True, "BLOCK2", blk, "REMAP", True),
                          {"K2": blk, "remap": True}))
    if g.head_dim > g.rope_dim and not (g.head_dim & (g.head_dim - 1)):
        for epb in sorted({max(1, g.block_size // max(g.ratio, 1)),
                           max(1, g.block_size // max(g.max_ratio, 1))}):
            out.append(Launch("unpack_fp8_page_selected",
                              ("P", epb, "D", g.head_dim, "RD", g.rope_dim), {"P": epb}))
    for dt in (torch.bfloat16, torch.float32):
        for ch, rows in sorted(argmax_widths(g).items()):
            out.append(Launch("argmax_rows", ("CH", ch, str(dt)), {"rows": rows, "dtype": dt}))
    for blk in topk_entries_blocks(g):
        kc = _bucket_kc(blk, g.topk)
        dts = [torch.float32]
        if dg_in is not None and dg_in(kc, blk):
            dts.append(torch.bfloat16)
        for dt in dts:
            for warps, rows in sorted(row_classes(blk, g.max_tokens).items()):
                for has_flat in (False, True):
                    out.append(Launch("topk_entries",
                                      ("BLOCK", blk, "HAS_FLAT", has_flat, "LOW",
                                       16 if dt == torch.bfloat16 else 0, "warps", warps),
                                      {"rows": rows, "Kc": kc, "dtype": dt, "flat": has_flat}))
    out.append(Launch("combine_indices", ("HAS2", False), {"K2": 0}))
    for blk in combine_blocks(g):
        out.append(Launch("combine_indices", ("HAS2", True, "B2", blk), {"K2": blk}))
    for has2 in (False, True):
        out.append(Launch("gather_workspace", ("HAS2", has2), {"rows": 64}))
    for key in (True, False):
        out.append(Launch("index_score_decode_tc", ("KEY", key), {"Kc": 256}))
    out.append(Launch("index_score_gathered", ("KEY", False, "MASK", False), {"Kc": 64}))
    out.append(Launch("index_score_prompt", ("VIS", 1), {"rows": 2, "Kc": 256}))
    for hpp in rope_fp8_tiles(g):
        for inverse in (True, False):
            out.append(Launch("heads_rope_fp8_dg", ("HPP", hpp, "INVERSE", inverse), {"rows": 1}))
    for tiled in ((False, True) if g.hc_tiled else (False,)):
        for post, pre in ((False, True), (True, True), (True, False)):
            out.append(Launch("hc_step", ("TILED", tiled, "POST", post, "PRE", pre), {"rows": 1}))
    return out


def _launch(l: Launch, g: Geometry, dev, bt_dtype, hc=None) -> None:
    """One warm launch through the served launcher; the result is dropped. ``hc``: the model's
    mHC parameters (`run`)."""
    import torch
    s = l.sizes
    if l.launcher == "topk_flat_from_keys":
        from tnd.kernels.v4_index_score import topk_flat_from_keys
        cols = max(1, -(-s["Kc"] * g.ratio // g.block_size))
        topk_flat_from_keys(torch.zeros(s["rows"], s["Kc"], dtype=torch.int64, device=dev),
                            g.topk, torch.zeros(s["rows"], cols, dtype=bt_dtype, device=dev),
                            g.ratio, g.block_size, g.block_size // g.ratio)
    elif l.launcher == "index_table":
        from tnd.kernels.v4_fi_sparse_decode import WINDOW, index_table
        w = torch.full((1, WINDOW), -1, dtype=torch.int32, device=dev)
        e = (torch.full((1, s["K2"]), -1, dtype=torch.int32, device=dev) if s["K2"] else None)
        index_table(w, e, remap=bool(s.get("remap", False)))
    elif l.launcher == "unpack_fp8_page_selected":
        from tnd.kernels.v4_fi_sparse_decode import unpack_fp8_page_selected
        from tnd.kv_spec import fp8_page_bytes
        P = int(s["P"])
        pages = torch.zeros(1, fp8_page_bytes(P, g.head_dim, g.rope_dim),
                            dtype=torch.uint8, device=dev)
        ids = torch.full((1, 1), -1, dtype=torch.int32, device=dev)
        unpack_fp8_page_selected(pages, ids, P, D=g.head_dim, rope=g.rope_dim)
    elif l.launcher == "argmax_rows":
        from tnd.kernels.argmax_rows import argmax_rows
        argmax_rows(torch.zeros(s["rows"], g.vocab, dtype=s["dtype"], device=dev))
    elif l.launcher == "topk_entries":
        from tnd.kernels.v4_index_score import topk_entries
        rows, kc = s["rows"], s["Kc"]
        nv = torch.full((rows,), kc, dtype=torch.int64, device=dev)
        flat = torch.zeros(kc, dtype=torch.int64, device=dev) if s["flat"] else None
        topk_entries(torch.zeros(rows, kc, dtype=s["dtype"], device=dev), g.topk, flat=flat,
                     n_vis=nv)
    elif l.launcher == "combine_indices":
        from tnd.kernels.v4_flashmla_prefill import combine_indices
        i1 = torch.full((1, g.window), -1, dtype=torch.int64, device=dev)
        i2 = torch.full((1, s["K2"]), -1, dtype=torch.int64, device=dev) if s["K2"] else None
        combine_indices(i1, i2, g.window)
    elif l.launcher == "gather_workspace":
        from tnd.kernels.v4_flashmla_prefill import HEAD_DIM, gather_workspace
        n = s["rows"]
        tab = torch.zeros(n, HEAD_DIM, dtype=torch.bfloat16, device=dev)
        rows = torch.zeros(n, dtype=torch.int64, device=dev)
        has2 = bool(l.bucket[1])
        gather_workspace(tab, rows, tab if has2 else None, rows if has2 else None,
                         dtype=torch.bfloat16)
    elif l.launcher == "index_score_decode_tc":
        from tnd.kernels.v4_index_score_tc import decode_tc_ok, index_score_decode_tc
        q = torch.zeros(1, g.heads, g.dim, dtype=torch.bfloat16, device=dev)
        ent = torch.zeros(s["Kc"], g.dim, dtype=torch.bfloat16, device=dev)
        if not decode_tc_ok(q, ent):
            return
        ids = torch.zeros(1, s["Kc"], dtype=torch.int64, device=dev)
        nv = torch.full((1,), s["Kc"], dtype=torch.int64, device=dev)
        hw = torch.zeros(1, g.heads, dtype=torch.float32, device=dev)
        index_score_decode_tc(q, ent, ids, nv, hw, as_key=bool(l.bucket[1]))
    elif l.launcher == "index_score_gathered":
        from tnd.kernels.v4_index_score import index_score_gathered
        q = torch.zeros(1, g.heads, g.dim, dtype=torch.bfloat16, device=dev)
        ent = torch.zeros(s["Kc"], g.dim, dtype=torch.bfloat16, device=dev)
        ids = torch.zeros(1, s["Kc"], dtype=torch.int64, device=dev)
        index_score_gathered(q, ent, ids, torch.zeros(1, g.heads, dtype=torch.float32, device=dev))
    elif l.launcher == "index_score_prompt":
        from tnd.kernels.v4_index_score import index_score_prompt
        rows, kc = s["rows"], s["Kc"]
        index_score_prompt(torch.zeros(rows, g.heads, g.dim, dtype=torch.bfloat16, device=dev),
                           torch.zeros(kc, g.dim, dtype=torch.bfloat16, device=dev),
                           torch.zeros(rows, g.heads, dtype=torch.float32, device=dev),
                           n_vis=torch.full((rows,), kc, dtype=torch.int64, device=dev))
    elif l.launcher == "heads_rope_fp8_dg":
        from tnd.kernels.v4_decode_fused import heads_rope_fp8_dg
        hpp, rows = int(l.bucket[1]), s["rows"]
        # ``tile_heads`` given: the Triton route at that tile, whatever the CUDA route table says
        heads_rope_fp8_dg(
            torch.zeros(rows, g.attn_heads, g.head_dim, dtype=torch.bfloat16, device=dev),
            torch.zeros(1, g.rope_dim // 2, dtype=torch.complex64, device=dev),
            torch.zeros(rows, dtype=torch.int64, device=dev), g.rope_dim,
            inverse=bool(l.bucket[3]), tile_heads=hpp, tiled=hpp > 1)
    elif l.launcher == "hc_step":
        from tnd.kernels.v4_mhc_fused import hc_step
        if hc is None:
            raise ValueError("no mHC parameters from the model")
        _, tiled, _, post, _, pre = l.bucket
        rows, D, HC = s["rows"], g.hc_dim, int(hc["hc_mult"])
        bf = dict(dtype=torch.bfloat16, device=dev)
        f32 = dict(dtype=torch.float32, device=dev)
        x = torch.zeros(rows, D, **bf) if post else None
        p = torch.zeros(rows, HC, **f32) if post else None
        c = torch.zeros(rows, HC, HC, **f32) if post else None
        if pre:
            hc_step(x, torch.zeros(rows, HC, D, **bf), p, c, hc["fn"], hc["scale"], hc["base"],
                    HC, hc["iters"], hc["norm_eps"], hc["hc_eps"], hc["norm_weight"],
                    tiled=bool(tiled))
        else:                       # the stack's last call: no pre, no norm
            hc_step(x, torch.zeros(rows, HC, D, **bf), p, c, None, None, None, HC, 0,
                    hc["norm_eps"], hc["hc_eps"], None, tiled=bool(tiled))
    else:
        raise ValueError(f"unknown warm launcher {l.launcher}")


def run(g: Geometry, device, bt_dtype=None, hc=None) -> str:
    """Launch every `plan` entry once on ``device``; returns the one-line summary. A launch
    that raises is skipped and named in the summary: its variant would compile in a served
    step instead, which is what happens without this warm. ``hc``: the model's mHC parameters
    for `hc_step` (``fn``, ``scale``, ``base``, ``norm_weight``, ``hc_mult``, ``iters``,
    ``norm_eps``, ``hc_eps``)."""
    import torch
    from tnd import compile_log
    from tnd.dsa_index import prompt_dg_in
    dev = torch.device(device)
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    g = dataclasses.replace(g, sms=int(sms))
    launches = plan(g, dg_in=prompt_dg_in)
    log = compile_log.LOG
    hooked = bool(log._installed)  # noqa: SLF001 -- no hook: the compiles are not counted
    with log._lock:  # noqa: SLF001 -- a count, read under the log's lock
        before = len(log.before)
    failed: list = []
    t0 = time.perf_counter()
    with torch.cuda.device(dev), torch.inference_mode():
        for l in launches:
            try:
                _launch(l, g, dev, bt_dtype or torch.int64, hc)
            except Exception as e:  # noqa: BLE001 -- the variant compiles when served instead
                failed.append(f"{l.launcher} {l.bucket}: {type(e).__name__}: {str(e)[:120]}")
        torch.cuda.synchronize(dev)
    with log._lock:  # noqa: SLF001
        compiled = log.before[before:]
    secs = time.perf_counter() - t0
    names = sorted({r.name for r in compiled})
    done = (f"{len(compiled)} compile(s) or cache load(s)"
            f"{' (' + ', '.join(names) + ')' if names else ''}" if hooked
            else "compiles not counted (compile log not installed)")
    line = (f"kernel variant warm: {len(launches)} launches in {secs:.1f} s, {done}; "
            f"indexer {g.heads}x{g.dim}, top-k {g.topk}, lanes to {_max_lane(g)} entries, "
            f"entry lists to {_max_entry_list(g)}, {g.max_rows} rows")
    if failed:
        line += f"; {len(failed)} skipped: " + "; ".join(failed[:4])
    return line
