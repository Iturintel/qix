"""2f: the DeepSeek-V4 attention layer.

SHAPE OF THE LAYER, and what is unusual about each part.

    qr = q_norm(wq_a(x))                    # low-rank Q, [b, s, q_lora_rank]
    q  = wq_b(qr) -> [b, s, n_heads, head_dim]
    q *= rsqrt(mean(q^2) + eps)             # UNWEIGHTED per-head RMS, inline
    rope(q[..., -rd:])

    kv = kv_norm(wkv(x))                    # [b, s, head_dim] -- ONE KV head
    rope(kv[..., -rd:])

    idxs = window_idxs (+ compressed idxs, if this layer compresses)
    o    = sparse_attn(q, kv_all, attn_sink, idxs)
    rope(o[..., -rd:], inverse=True)         # DE-rotate the output

    o = einsum("bsgd,grd->bsgr", o.view(b,s,n_groups,-1), wo_a)
    x = wo_b(o.flatten(2))

Five things here are not the usual MLA:

  * **One KV head.** ``wkv`` maps ``dim -> head_dim`` with no head axis at all.
    Every query head attends the same latent (MQA), which is what makes the
    per-token KV cost 1152 B instead of ``n_heads * 1152``.

  * **The Q normalisation after ``wq_b`` is unweighted.** It is
    ``q *= rsqrt(q.square().mean(-1) + eps)`` written inline, not an
    ``RMSNorm`` module -- there is no learned scale on it. Substituting a
    learned RMSNorm adds parameters the checkpoint does not have.

  * **The output is DE-rotated.** ``apply_rotary_emb(o, freqs_cis, inverse=True)``
    conjugates the frequencies. This is required because the value and the key
    are the SAME latent, so the attended output still carries the key's rotation
    and it has to come back off. Skipping it leaves a position-dependent twist in
    every layer's output; applying it forward instead doubles the rotation.

  * **The output projection is grouped and low-rank.** ``wo_a`` is viewed as
    ``[n_groups, o_lora_rank, -1]`` and contracted per group, then ``wo_b`` mixes
    the groups back to ``dim``. A single dense ``o_proj`` is the wrong shape and
    the wrong parameter count.

  * **The cache index space differs between prefill and decode**, and this is the
    subtlety most likely to produce silent nonsense:

        prefill: attention runs over ``cat([kv, kv_compressed])``, so window ids
                 are raw token positions ``[0, seqlen)`` and compressed ids start
                 at ``offset = seqlen``.
        decode:  attention runs over the persistent buffer, so window ids are
                 ring slots ``[0, window_size)`` and compressed ids start at
                 ``offset = window_size``.

    The same compressed block therefore has different ids in the two phases. Using
    the decode offset during prefill reads window KV as if it were compressed.

  * **Layers with ratio 0 are pure sliding-window** -- no compressor, no indexer,
    and the reference disables YaRN for them (``original_seq_len=0`` and the base
    ``rope_theta`` rather than ``compress_rope_theta``). So the RoPE tables differ
    per layer, which means they cannot be shared across the stack.

WHAT IS NOT HERE. mHC residual wiring (the ``[.., hc, d]`` stream), and the fp8/
fp4 activation quantisation the reference applies for QAT. Both change numbers;
neither changes the structure above.
"""
from __future__ import annotations

import math
import os
from typing import NamedTuple

import torch
import torch.nn as nn

from tnd.dsa_index import (compress_slot_idxs, window_slot_idxs,
                           window_slot_idxs_batched)
from tnd.kernels.v4_flashmla_prefill import EntryPrefix
from tnd.kernels.v4_sparse_attn import sparse_attn as _sparse_attn_torch


def sparse_attn(q, kv, sink, idxs, scale=None, check: bool = True):
    """Fused one-pass attention on CUDA; the torch version otherwise.

    The torch path does gather -> einsum -> mask -> softmax -> einsum,
    materialising a [k, 512] gather per layer. It measured 34.0 ms of a 143 ms
    decode step -- the largest single item in attention.
    """
    import os

    # OFF BY DEFAULT: MEASURED SLOWER at batch-1 decode. 1.433 ms/call fused
    # against 0.456 torch -- a 3.1x REGRESSION, with correctness fine
    # (worst relative error 7.03e-03, and an all-`-1` query returns exactly 0).
    #
    # The cause is occupancy, not arithmetic. At m=1 the grid is
    # (1, ceil(64/16)) = 4 programs on a 148-SM B300 -- 2.7% of the device --
    # and the whole computation is 4.5M MACs. torch issues full-device cuBLAS
    # kernels for the two einsums; a hand-written tile schedule serialises the
    # same work onto four blocks.
    #
    # The fusion argument that won for the MoE does not apply here. There, 774
    # launches were collapsed to 86. Here the torch path is already ~8 launches,
    # so there is no launch overhead to recover -- only parallelism to lose.
    #
    # Kept and gated because the balance should invert with batch and with a
    # longer index list, where there are enough programs to fill the device.
    # TND_V4_FUSED_ATTN=1 to measure that; do not enable it for batch-1 decode.
    if os.environ.get("TND_V4_FUSED_ATTN") == "1":
        from tnd.kernels.v4_sparse_attn_fused import (
            HAVE_TRITON, sparse_attn_fused,
        )
        if HAVE_TRITON and q.is_cuda:
            return sparse_attn_fused(q, kv, sink, idxs, scale)
    # `check` reaches the torch path only: the fused kernel does its own bounds
    # handling and never asks the host.
    return _sparse_attn_torch(q, kv, sink, idxs, scale, check=check)

__all__ = ["apply_rotary_emb", "rms_normalize", "precompute_freqs_cis",
           "RaggedDecodeRegion", "RaggedStep", "V4Attention", "use_split_kernel"]


def _check_keep(keep, comp, rows) -> None:
    """`decode_step_paged`'s ``keep`` is for a window-only layer (the MTP block):
    its verify rows (M1b) and a later chunk's rows (``chunk_start``, phase A of
    the MTP prefill graphs). A compressor or a DPA row range beside
    it would read per-row state the gather below does not narrow: the indexer's
    selection and the compressor's entry ids are built for every row.

    ``chunk_start`` is allowed. On a layer with no compressor it changes two
    things only: the side-stream branches are off, and the chunk's segments
    (`chunk_segments`) are built, which only the compressor feed and the
    indexer's selection read. The window write still runs on every row before
    the attention, so a kept row reads the same window a full run reads."""
    if keep is None:
        return
    if comp is not None or rows is not None:
        raise ValueError("keep= is for a window-only layer: no compressor, no rows= (DPA)")


def _attend_rows(keep, *per_row):
    """The per-row inputs of the attention narrowed to the rows ``keep`` names (a
    device index; a gather, so fixed shape and no host read). None passes."""
    return tuple(None if t is None else t.index_select(0, keep) for t in per_row)


def _row_groups(plan: dict, kv: torch.Tensor, sc: torch.Tensor, groups: int, spec):
    """The compressor feed's row groups: ``(plan rows, kv rows, score rows,
    shadow-or-None)`` per group, group 0 carrying ``spec``. With ``groups == 1``
    and no ``spec`` this yields the inputs untouched -- the plain decode step."""
    if groups <= 1:
        yield plan, kv, sc, spec
        return
    from tnd.models.deepseek_v4_paged_compressor import plan_rows
    B = kv.shape[0]
    if B % groups:
        raise ValueError(f"{B} rows do not split into {groups} equal groups")
    Bg = B // groups
    for g in range(groups):
        lo, hi = g * Bg, (g + 1) * Bg
        yield plan_rows(plan, lo, hi), kv[lo:hi], sc[lo:hi], (spec if g == 0 else None)


def dg_index_static_ok(x: torch.Tensor) -> bool:
    """The host-static gates of the DeepGEMM decode score (`tnd.kernels.v4_index_dg`)
    besides the per-step facts: the index kernel, the split attention kernel, the
    key-emitting decode selection and the fused prefill indexer (bf16 on CUDA).
    `V4ForCausalLM.index_mx4_on` asks the same function, so the MXFP4 pool and its
    writes exist only where a selecting step can take the route."""
    from tnd.dsa_index import _index_kernel_on, select_key_decode_on
    from tnd.models.deepseek_v4_compressor import _fused_prefill_index_ok
    return (_index_kernel_on() and use_split_kernel(x) and select_key_decode_on()
            and _fused_prefill_index_ok(x))


def use_split_kernel(t: torch.Tensor) -> bool:
    """Route attention through `v4_sparse_attn_split` (the two-table split-K
    kernel that reads the arenas in place) instead of gather -> `sparse_attn`.

    TND_V4_ATTN_KERNEL=split turns it on, =torch keeps the eager chain. The
    default is set by measurement (docs/PERFORMANCE.md, the split-K row); the
    kernel is only used on CUDA with Triton -- elsewhere the switch is inert.
    """
    import os
    mode = os.environ.get("TND_V4_ATTN_KERNEL", _DEFAULT_ATTN_KERNEL)
    if mode != "split" or not t.is_cuda:
        return False
    from tnd.kernels.v4_sparse_attn_split import HAVE_TRITON
    return HAVE_TRITON


# "split" since 2026-09-09 (docs/PERFORMANCE.md v81): the kernel computes the
# same function as DeepSeek's `sparse_attn` (rel 2e-3 at decode shapes, 4e-5 at
# 8,192 queries), is 7.3-8.1x faster than the torch chain at every shape and
# 2.8x faster than the reference kernel at batch 1, and removes three gathers
# and a concatenation per layer. At the server it is worth ~2% (attention was
# ~15 ms of a 190-340 ms step); coverage c1/16/32 steady, stacked MoE.
# TND_V4_ATTN_KERNEL=torch restores the eager chain.
_DEFAULT_ATTN_KERNEL = "split"

# The `Fp8BlockLinear` GEMMs under which `wq_a | wkv` run as ONE fp8 layer
# (`_in_proj`). Both read the joint layer's concatenated bytes and scales; the
# Triton route keeps the separate modules.
_JOINT_FP8_GEMMS = ("mx", "deepgemm", "auto")


def joint_head_weights_on() -> bool:
    """``TND_V4_JOINT_HEAD_WEIGHTS=1``: the indexer's ``weights_proj`` joins the joint input
    projection's bf16 tail (`V4Attention._in_proj`), so the selecting decode step reads the
    head weights from that GEMM's columns: 2 launches (a bf16 GEMM and its split-K reduce) a
    CSA layer, 42 a step, fewer (V4 decode-step gap row M1). Off until that
    row's gate. Read when a layer builds its joint weight."""
    return os.environ.get("TND_V4_JOINT_HEAD_WEIGHTS", "0") == "1"


def qr_mx_fold_on() -> bool:
    """``TND_V4_QR_MX`` (default OFF since 2026-11-22; ``1`` on): the decode q path's RMS norm also writes the
    FP8 operand of ``qr`` (`tnd.kernels.v4_decode_fused.rms_weighted_mx`) in the scale layout
    each reader needs (MXFP8 or DeepGEMM), and ``wq_b`` and the indexer's ``wq_b`` read it
    instead of each launching its own quantiser: 64 launches a step fewer at V4-Flash
    (43 layers + 21 CSA layers), the same bits (V4 decode-step gap row M3).
    Off because it did not help: 1x B200, census B=4, with every other change on, back-to-back
    step 8.392 ms off against 8.391 / 8.419 ms on (two processes), graph span 8.394 against
    8.456 / 8.510 ms -- the tcgen05 score beside the earlier wq_b ran 0.344 -> 0.531 ms. Read
    per call."""
    return os.environ.get("TND_V4_QR_MX", "0") == "1"


def operand_kind(rows: int, device, mod) -> str | None:
    """The FP8 operand layout ``mod`` reads at ``rows`` rows: ``"mx"``, ``"dg"`` or None
    (not an `Fp8BlockLinear`, or a route that quantises its own way;
    `Fp8BlockLinear.operand_kind`)."""
    from tnd.models.deepseek_v4_fp8_linear import Fp8BlockLinear
    if mod is None or not isinstance(mod, Fp8BlockLinear):
        return None
    return mod.operand_kind(rows, device)


def precompute_freqs_cis(dim: int, seqlen: int, original_seq_len: int, base: float,
                         factor: float = 1.0, beta_fast: float = 32.0,
                         beta_slow: float = 1.0) -> torch.Tensor:
    """Rotary frequencies, with YaRN interpolation when ``original_seq_len > 0``.

    ``original_seq_len == 0`` DISABLES YaRN entirely, and that is not a
    convenience: V4 uses it per layer. Compressed layers get
    ``(original_max_position_embeddings, compress_rope_theta)`` -- 65536 and
    160000 on both variants -- while ratio-0 sliding-window layers get
    ``(0, rope_theta)`` = no YaRN and base 10000. A single shared table would be
    wrong for one class of layer whichever way it were built.

    Transcribed from the reference's ``precompute_freqs_cis``.
    """
    def find_correction_dim(num_rotations, d, b, max_seq_len):
        return d * math.log(max_seq_len / (num_rotations * 2 * math.pi)) / (2 * math.log(b))

    def find_correction_range(low_rot, high_rot, d, b, max_seq_len):
        low = math.floor(find_correction_dim(low_rot, d, b, max_seq_len))
        high = math.ceil(find_correction_dim(high_rot, d, b, max_seq_len))
        return max(low, 0), min(high, d - 1)

    def linear_ramp_factor(lo, hi, d):
        if lo == hi:
            hi += 0.001
        return torch.clamp((torch.arange(d, dtype=torch.float32) - lo) / (hi - lo), 0, 1)

    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if original_seq_len > 0:
        low, high = find_correction_range(beta_fast, beta_slow, dim, base, original_seq_len)
        smooth = 1 - linear_ramp_factor(low, high, dim // 2)
        freqs = freqs / factor * (1 - smooth) + freqs * smooth
    f = torch.outer(torch.arange(seqlen), freqs)
    return torch.polar(torch.ones_like(f), f)


def apply_rotary_emb(x: torch.Tensor, freqs_cis: torch.Tensor,
                     inverse: bool = False) -> torch.Tensor:
    """Rotary embedding over the last dim, treating it as interleaved pairs.

    Returns a new tensor (the reference mutates in place; callers here assign the
    result, which is equivalent and easier to reason about).

    ``inverse=True`` conjugates the frequencies, i.e. de-rotates. That is not an
    optional nicety in V4: the attended output carries the key's rotation because
    value and key are the same latent.
    """
    d = x.shape[-1]
    if d % 2:
        raise ValueError(f"rotary dim must be even, got {d}")
    xc = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
    f = freqs_cis.conj() if inverse else freqs_cis

    # ONE POSITION PER SEQUENCE, OR ONE SHARED BY ALL.
    #
    # `[s, d/2]` broadcasts across the batch: every sequence is at the same
    # position. That holds for prefill and for a batch of one, and it is FALSE
    # for batched decode -- 32 concurrent sequences sit at 32 different
    # positions. Broadcasting there is the worst kind of bug: every shape is
    # right, every number is wrong, and the output stays fluent.
    #
    # `[b, s, d/2]` gives each sequence its own. Keyed on ndim, so the two
    # cannot be confused by a coincidence of b == s.
    per_seq = f.ndim == 3
    if per_seq:
        if f.shape[0] != xc.shape[0] or f.shape[1] != xc.shape[1]:
            raise ValueError(
                f"per-sequence freqs_cis is {tuple(f.shape)} but x is "
                f"{tuple(xc.shape)}; expected [b={xc.shape[0]}, "
                f"s={xc.shape[1]}, {xc.shape[-1]}]")
        f = f if xc.ndim == 3 else f.unsqueeze(2)
    elif xc.ndim == 3:                    # [b, s, d/2], shared positions
        f = f.view(1, xc.shape[1], xc.shape[-1])
    else:                                 # [b, s, h, d/2], shared positions
        f = f.view(1, xc.shape[1], 1, xc.shape[-1])
    return torch.view_as_real(xc * f).flatten(-2).to(x.dtype)


def _fused_on(name: str = "qkvo") -> bool:
    from tnd.kernels.v4_decode_fused import part_on
    return part_on("qkvo") or part_on(name)


def _fused_ok(compressor, comp=None) -> bool:
    """The fused compressor step covers the bf16 arena, the rotating (indexer)
    arena in bf16 or MXFP4, and the fp8-rounded arena (`TND_V4_KV_FP8=1`, or an
    entry lane in FP8 pages: the kernel rounds and stores the page itself,
    `v4_decode_fused.entry_store_args`) where its geometry has an fp8 tile."""
    from tnd.kernels.v4_compress_prefill import _fused_store_ok
    from tnd.kernels.v4_decode_fused import fp8_group, part_on
    if not (part_on("comp") and compressor.wkv.weight.is_cuda):
        return False
    if comp is not None:
        return _fused_store_ok(comp, compressor)
    return (not getattr(compressor, "kv_fp8", False)
            or fp8_group(compressor.head_dim, compressor.rope_head_dim) is not None)


def context_pooled_on() -> bool:
    """Feed a mid-sequence chunk's compressor in one pass
    (`V4PagedCompressor.feed_chunk_pooled`) instead of entry by entry
    (`feed_chunk`), and let the chunk use the joint input GEMM and the fused
    compressor prefill kernel. ``TND_V4_CONTEXT_POOLED=1``; OFF by default
    until the benchmark matrix decides."""
    return os.environ.get("TND_V4_CONTEXT_POOLED", "0") == "1"


def chunk_road() -> str:
    """Which road chunk 2+ of a chunked prefill takes: ``"prefill"`` (default,
    V4 long-prompt lever 3) runs the chunk through
    the prefill kernels against the arenas the earlier chunks wrote;
    ``"decode"`` is the previous route, `decode_step_paged(chunk_start=p)` one
    row per token -- the reference the prefill road is tested against.
    ``TND_V4_CHUNK_ROAD=decode`` selects it."""
    v = os.environ.get("TND_V4_CHUNK_ROAD", "prefill").strip().lower()
    return "decode" if v in ("decode", "0", "off", "old") else "prefill"


def _row_positions(paged: dict | None, start_pos: int, b: int, s: int, device) -> torch.Tensor:
    """The positions of a paged prefill's ``b * s`` flattened rows, ``[b * s]``.

    A ragged forward carries one per row (``paged["ragged"].pos``). The fused
    layer loop builds ``paged["pos_flat"]`` once per call with the start in it
    (`V4LayerStack._prefill_layers_fused`: ``arange(S) + p0``), so every layer
    reads that tensor, chunk 2+ included. Rebuilding it per layer was 3 launches
    per layer (row 7 of the 2026-10-14 V4 chunk copy census).
    A paged dict without it (the torch layer loop) gets it built here. A captured
    chunk builds it from the device start ``p_dev``: ``start_pos`` is then only
    a representative start."""
    if paged is not None:
        rg = paged.get("ragged")
        if rg is not None:
            return rg.pos
        pos = paged.get("pos_flat")
        if pos is not None:
            return pos
        p_dev = paged.get("p_dev")
        if p_dev is not None:
            return (torch.arange(s, device=device) + p_dev).repeat(b)
    return (torch.arange(s, device=device) + start_pos).repeat(b)


def chunk_segments(chunk_start, B: int):
    """``chunk_start`` as a list of ``(row_lo, row_hi, start_pos)`` segments.

    An int is the single-sequence form: all ``B`` rows are one sequence that
    starts there. A list names several sequences in one call, each a run of
    consecutive rows (`V4LayerStack.prefill_context_paged`). None stays None.
    """
    if chunk_start is None:
        return None
    if isinstance(chunk_start, int):
        return [(0, B, int(chunk_start))]
    segs = [(int(lo), int(hi), int(p)) for lo, hi, p in chunk_start]
    covered = 0
    for lo, hi, p in segs:
        if lo != covered or hi <= lo or p <= 0:
            raise ValueError(
                f"chunk segments must tile rows 0..{B} in order, each starting "
                f"past position 0 (a row at 0 is a fresh prompt); got {segs}")
        covered = hi
    if covered != B:
        raise ValueError(f"chunk segments cover {covered} rows of {B}: {segs}")
    return segs


#: KEY-COVERAGE REFUSALS READ WHEN THE STEP IS COLLECTED. `RaggedStep.lane_plan` and the chunk
#: road's `_chunk_lists` read a miss count on the host in the middle of a prompt step's launch
#: (`int(miss.sum())`, `bool(keyed.all())`): a device sync that drains the GPU's queue and
#: leaves the host with no lead for the rest of the step (V4 prompt-launch analysis,
#: syncs 2 and 3), and that stops a prompt step launched beside the step in flight
#: (`ServeLoop::collect_early`) at its first CSA layer. The count never differs from 0 on
#: served histories; it is copied to pinned host memory behind the step's own kernels and read
#: once that work is done (`check_deferred_refusals`, at the step's collect). A refusal then
#: fails the step from its collect instead of its launch. ``TND_V4_DEFER_REFUSALS=0``: the
#: host read at the launch, as before.
_DEFERRED_REFUSALS: list = []


def defer_refusals_on(env=None) -> bool:
    env = os.environ if env is None else env
    return str(env.get("TND_V4_DEFER_REFUSALS", "1")).strip() != "0"


def _on_device(t) -> bool:
    return bool(getattr(t, "is_cuda", False))


def _pinned_copy(t: torch.Tensor) -> torch.Tensor:
    """``t`` copied into pinned host memory behind the stream's queued work (no wait)."""
    host = torch.empty((), dtype=t.dtype, pin_memory=True)
    host.copy_(t, non_blocking=True)
    return host


def refuse_later(count: torch.Tensor, message) -> None:
    """Raise ``NotImplementedError(message(n))`` if the device count ``count`` is not 0:
    now on a CPU tensor or with the switch off, else when the step is collected."""
    if not _on_device(count) or not defer_refusals_on():
        n = int(count)
        if n:
            raise NotImplementedError(message(n))
        return
    check_deferred_refusals()               # bound the list: earlier steps' counts first
    host = _pinned_copy(count)
    ev = torch.cuda.Event()
    ev.record()
    _DEFERRED_REFUSALS.append((host, ev, message))


def check_deferred_refusals(wait: bool = False) -> None:
    """Raise the first deferred refusal whose count is not 0, among the counts the GPU has
    written (an event query, no wait); ``wait`` waits for every one. Counts still in flight
    stay for a later call."""
    keep, err = [], None
    for host, ev, message in _DEFERRED_REFUSALS:
        if wait:
            ev.synchronize()
        elif not ev.query():
            keep.append((host, ev, message))
            continue
        n = int(host)
        if n and err is None:
            err = message(n)
    _DEFERRED_REFUSALS[:] = keep
    if err is not None:
        raise NotImplementedError(err)


def _to_device(host: torch.Tensor, dev: torch.device) -> torch.Tensor:
    """A small host tensor on ``dev``. On CUDA it goes through pinned memory as a
    non-blocking copy: a pageable copy waits for the stream to drain first."""
    if dev.type == "cuda":
        return host.pin_memory().to(dev, non_blocking=True)
    return host.to(dev)


def _chunk_every(cc: dict, r: int, js, nv, flat, s: int, n_ent: int, dev):
    """The built form of a chunk's `EntryPrefix` at ratio ``r``: ``(every, ent_all)``,
    ``every[t, j] = j`` for ``j < nv[t]`` and ``-1`` after (``[s, n_ent]`` int64),
    ``ent_all`` the entry arena's row of each. Cached in the chunk's ``cc`` under the
    keys the chunk road always used, so every layer of the ratio shares one build."""
    if ("every", r) not in cc:
        cc[("every", r)] = torch.where(
            js.view(1, -1) < nv.view(s, 1), js.view(1, -1).expand(s, -1),
            torch.full((s, n_ent), -1, dtype=torch.long, device=dev))
    every = cc[("every", r)]
    if ("ent_all", r) not in cc:
        cc[("ent_all", r)] = torch.where(every >= 0, flat[every.clamp(min=0)],
                                         torch.full_like(every, -1))
    return every, cc[("ent_all", r)]


#: ``TND_V4_COMPACT_DECODE_ENTRIES=0`` keeps every decode row's whole context in the ragged
#: road's entry table (`compact_decode_entries`): an override for an A/B, not a default.
COMPACT_DECODE_ENTRIES = os.environ.get("TND_V4_COMPACT_DECODE_ENTRIES", "1") != "0"


def compact_decode_entries(segs, off, flat: torch.Tensor, sel: torch.Tensor,
                           ent_flat: torch.Tensor, dec_rows, dec_segs=None) -> tuple:
    """``(flat, sel)`` of a selecting ragged layer with the decode rows' entries cut to the
    ones they selected.

    ``flat`` holds every compressed entry of every segment (`RaggedStep.entries`), and FlashMLA
    gathers all of ``flat`` into its workspace (`kernels.v4_flashmla_prefill.gather_workspace`,
    1 KB a bf16 entry). A decode row reads at most ``index_topk`` of its entries, yet its whole
    context went into the workspace: 4x B300, V4-Flash, 28 decode rows at 213k tokens beside a
    16,384-row chunk added a 1,422 MiB workspace (1.49 M entries) and the step ran out of memory
    (mixed-step probe analysis). Here the multi-row segments keep their entries; each
    decode row's part becomes its ``index_topk`` selected entries (``ent_flat``, the flat ids
    `RaggedStep.rebase` returned), so ``sel`` points into a table of
    ``prompt entries + decode rows x index_topk``. Every reader takes ``(flat, sel)`` as a pair
    (FlashMLA's workspace, the packed lane's unpack); ``ent_flat`` is unchanged. The rows attend
    the same entries in the same order.

    A DECODE-REGION segment is a 1-token row or an MTP verify row (two rows: the emitted
    token and its draft). Each of its rows keeps its own ``index_topk`` span, so a verify row
    takes two spans. Every other segment (a prompt, a later chunk, of any length) keeps all its
    entries.

    Unchanged when there is no decode row, when a decode-region segment sits after another
    segment (the C++ BatchAssembler puts the decode region first), or when the decode rows'
    entries are no more than their selections. ``segs``: host ``(lo, hi, start)`` per segment;
    ``off``: host offset of each segment's entries in ``flat``; ``dec_rows``: device rows of
    the decode-region segments, every row of each, in segment order; ``dec_segs``: host
    indices of those segments (None: the 1-row segments)."""
    if dec_segs is None:
        dec = [i for i, (lo, hi, _p) in enumerate(segs) if hi - lo == 1]
    else:
        dec = sorted(int(i) for i in dec_segs)
    dset = set(dec)
    multi = [i for i in range(len(segs)) if i not in dset]
    if not COMPACT_DECODE_ENTRIES or not dec or dec_rows is None:
        return flat, sel
    first = multi[0] if multi else len(segs)
    if dec[-1] > first:
        return flat, sel
    d_ent = int(off[first]) if multi else int(flat.numel())
    nd, k = int(dec_rows.numel()), int(sel.shape[1])
    if d_ent <= nd * k:
        return flat, sel
    n_rest = int(flat.numel()) - d_ent
    dsel = ent_flat[dec_rows]                                            # [nd, k] flat ids
    flat2 = torch.cat([flat[d_ent:], dsel.reshape(-1).clamp(min=0).to(flat.dtype)])
    sel2 = torch.where(sel >= 0, sel - d_ent, sel)
    at = n_rest + torch.arange(nd * k, device=sel.device, dtype=sel.dtype).view(nd, k)
    sel2[dec_rows] = torch.where(dsel >= 0, at, torch.full_like(at, -1))
    return flat2, sel2


def _resolve_entries(sel, ent_flat):
    """``(sel, ent_flat)`` as tensors: an `EntryPrefix` is built (`EntryPrefix.lists`),
    anything else comes back as it is."""
    if isinstance(sel, EntryPrefix):
        return sel.lists()
    return sel, ent_flat


#: int64 elements per 16 bytes: `RaggedStep` starts each list of its segment table here.
SEG_ALIGN = 2


class RaggedStep:
    """The addressing of ONE ragged forward (`V4LayerStack.prefill_ragged`), built
    once per forward and read by every layer.

    A SEGMENT is ``s`` consecutive tokens ``p .. p + s - 1`` of one sequence whose
    arenas hold every position before ``p``: a fresh prompt (``p == 0``), a context
    chunk (``p > 0``: chunk 2+, a prefix-cache suffix, a preempt replay), a decode
    row (``s == 1``) or an MTP verify row (``s == 2``). One exception: an MTP verify
    row of an async step may start at ``p - 1`` on the device (`first`); ``p`` is
    then an upper bound for every host size. ``segs`` lists the segments as host
    ints ``(lo, hi, p)``: segment i owns flat rows ``lo .. hi - 1``, block-table row
    i, and the segments tile the rows in order. Two segments of one sequence are not allowed: the compressor
    feed would read a ring the other segment writes in the same launch.

    The host ints fix every shape; the device tensors carry the same numbers to the
    kernels (one non-blocking copy). The per-window and per-ratio lists are built
    by the first layer that needs them and cached here (`window_lists`, `entries`,
    `lane_plan`), as `chunk_cache` does for one chunk.

    ``trash_block``: a block nothing reads. A segment whose first slot is ``-1`` (a
    dummy row) has its block-table row replaced by it, so its compressor writes
    cannot land in a live block -- what `_decode_paged` does for the decode rows.

    ``spec``: a `RaggedDecodeRegion` when the model speculates (MTP), else None.
    It names the decode-region segments, whose compressor feed keeps the shadow
    rule (`V4Attention._feed_ragged`).

    ``decode_segs``: host indices of the DECODE-REGION segments: each one a 1-token row
    or an MTP verify row (two rows). None: the 1-row segments. Their rows (``dec_rows``,
    every row of each, in segment order) take the decode step's per-row indexer selection
    and entry compaction (`lane_plan`, `compact_decode_entries`); ``is_dec`` flags them
    per segment on the device.
    """

    spec = None

    def __init__(self, segs, positions: torch.Tensor, block_rows: torch.Tensor,
                 slots: torch.Tensor | None = None, trash_block: int | None = None,
                 decode_segs=None):
        segs = [(int(lo), int(hi), int(p)) for lo, hi, p in segs]
        T = int(positions.numel())
        covered = 0
        for lo, hi, p in segs:
            if lo != covered or hi <= lo or p < 0:
                raise ValueError(
                    f"ragged segments must tile rows 0..{T} in order, each with at least "
                    f"one row and a start >= 0; got {segs}")
            covered = hi
        if not segs or covered != T:
            raise ValueError(f"ragged segments cover {covered} rows of {T}: {segs}")
        bt = block_rows if block_rows.dim() == 2 else block_rows.reshape(1, -1)
        if bt.shape[0] != len(segs):
            raise ValueError(f"{len(segs)} segments but {bt.shape[0]} block-table rows")
        self.segs = segs
        self.T, self.N = T, len(segs)
        self.max_end = max(p + hi - lo for lo, hi, p in segs)
        dev = positions.device
        self.pos = positions.reshape(-1).long()
        if decode_segs is None:
            self.dec_segs = [i for i, (lo, hi, _) in enumerate(segs) if hi - lo == 1]
        else:
            self.dec_segs = sorted(int(i) for i in decode_segs)
        dset = set(self.dec_segs)
        dec = [r for i in self.dec_segs for r in range(segs[i][0], segs[i][1])]
        # One copy for the five lists, each starting on a 16-byte boundary (`SEG_ALIGN`
        # int64): Triton keys a compile on whether a pointer is 16-byte aligned. Packed end
        # to end, ``len`` and ``dec_rows`` sat at 8 * N bytes and were aligned only for an
        # even N; a step with an odd segment count compiled three new
        # `_compressor_feed_kernel` variants (21 s) inside a served step on 3 of 4 EP ranks
        # (a 4x B300 EP4 benchmark run on 2026-11-24, step 3193).
        N = self.N
        Np = -(-N // SEG_ALIGN) * SEG_ALIGN
        pad = [0] * (Np - N)
        host = torch.tensor([lo for lo, _, _ in segs] + pad + [hi - lo for lo, hi, _ in segs]
                            + pad + [p for _, _, p in segs] + pad
                            + [int(i in dset) for i in range(N)] + pad + dec, dtype=torch.long)
        d = _to_device(host, dev)
        self.lo, self.len, self.start = d[:N], d[Np:Np + N], d[2 * Np:2 * Np + N]
        self.is_dec = d[3 * Np:3 * Np + N].bool()      # per segment: in the decode region
        # Each segment's TRUE first position, on the device. It equals ``start``
        # except for an MTP verify row of an async step that the device did not move
        # (`V4ForCausalLM._ragged_carry_in`): the host then passes the later start
        # ``p + 1`` as an upper bound, and the row starts at ``p``. Host sizes come
        # from ``start``; the values of the window and key lists come from ``first``.
        self.first = self.pos.index_select(0, self.lo)
        self.dec_rows = d[4 * Np:] if dec else None      # every row of the decode segments
        self.dec_rows_host = dec                         # the same, host ints
        self.n_dec = len(dec)
        if trash_block is not None and slots is not None:
            live = slots.reshape(-1)[self.lo] >= 0
            bt = torch.where(live.view(-1, 1), bt, torch.full_like(bt, int(trash_block)))
        self.bt = bt.long()
        ar = torch.arange(N, device=dev)
        self.seg_of_row = torch.repeat_interleave(ar, self.len, output_size=T)
        self.emit = self.lo + self.len - 1               # the row each segment samples
        self.cache: dict = {}

    def check_blocks(self, block_size: int) -> None:
        """Every position of every segment has a block in its row (host ints)."""
        key = ("bound", int(block_size))
        if key in self.cache:
            return
        cols = self.bt.shape[1]
        for lo, hi, p in self.segs:
            if (p + hi - lo - 1) // block_size >= cols:
                raise IndexError(
                    f"position {p + hi - lo - 1} needs block index "
                    f"{(p + hi - lo - 1) // block_size} but the block-table row has {cols}")
        self.cache[key] = True

    def window_lists(self, window, W: int):
        """``(slot_tab, idx1, idxs_win)`` for window width ``W``, as `_chunk_lists`
        builds them for one segment, over all segments: ``slot_tab`` is every
        segment's span of window slots (positions ``p - min(p, W - 1) .. p + s - 1``)
        end to end; ``idxs_win`` ``[T, W]`` are rows of ``slot_tab`` and ``idx1`` the
        slots themselves (``-1`` before position 0).

        The span sizes come from the host start ``p`` (``start``), so ``n1`` is exact
        against the host sum. The positions in a span come from the true first
        position ``f`` (``first``): ``f - min(f, W - 1) .. ``. When ``p = f + 1`` (an
        unmoved MTP verify row of an async step, `RaggedStep.first`) and ``p <= W - 1``
        the span has one element more than the row needs: position ``f + s``, one
        past the row, in a block the scheduler reserved. No row's window reaches it,
        so nothing reads it."""
        key = ("win", W)
        if key in self.cache:
            return self.cache[key]
        bs = window.block_size
        self.check_blocks(bs)
        n1 = sum(min(p, W - 1) + hi - lo for lo, hi, p in self.segs)
        dev = self.pos.device
        span = self.start.clamp(max=W - 1) + self.len                            # host-sized
        span_off = torch.cumsum(span, 0) - span
        n_prev = self.first.clamp(max=W - 1)                                     # true
        seg_sp = torch.repeat_interleave(torch.arange(self.N, device=dev), span, output_size=n1)
        k = torch.arange(n1, device=dev) - span_off[seg_sp]
        pos_sp = self.first[seg_sp] - n_prev[seg_sp] + k
        slot_tab = self.bt[seg_sp, pos_sp // bs] * bs + pos_sp % bs              # [n1]
        # window planes: the block's slot -> its plane's row (identity without)
        store = getattr(window, "store_slots", None)
        if store is not None:
            slot_tab = store(slot_tab)
        sr = self.seg_of_row
        t = torch.arange(self.T, device=dev) - self.lo[sr]                       # row within its segment
        rel = t.view(-1, 1) + torch.arange(W, device=dev).view(1, -1) - (W - 1)   # abs - start
        ok = (rel + self.first[sr].view(-1, 1)) >= 0
        tab = (rel + n_prev[sr].view(-1, 1)).clamp(min=0) + span_off[sr].view(-1, 1)
        neg = torch.full_like(tab, -1)
        out = (slot_tab, torch.where(ok, slot_tab[tab], neg), torch.where(ok, tab, neg))
        self.cache[key] = out
        return out

    def entries(self, comp, r: int):
        """The compressed entries of every segment at ratio ``r``, or None when no
        segment has one. Segment i's entries ``0 .. n_i - 1`` (``n_i = (p + s) // r``)
        sit end to end in ``flat`` (flat ids into ``comp.entries_flat``) from offset
        ``off[i]``; ``nv`` ``[T]`` is how many of them each row sees,
        ``(position + 1) // r``, the rule `causal_block_mask` applies."""
        key = ("ent", r)
        if key in self.cache:
            return self.cache[key]
        n = [(p + hi - lo) // r for lo, hi, p in self.segs]
        kall = max(n)
        if kall == 0:
            self.cache[key] = None
            return None
        bs, cols = comp.block_size, self.bt.shape[1]
        top = max(((k - 1) * r) // bs for k in n if k)
        if top >= cols:
            raise IndexError(f"{max(n)} entries at ratio {r} need block index {top} "
                             f"but the block-table row has {cols}")
        off, acc = [], 0
        for k in n:
            off.append(acc)
            acc += k
        dev = self.pos.device
        n_dev = (self.start + self.len) // r
        off_dev = torch.cumsum(n_dev, 0) - n_dev
        seg_e = torch.repeat_interleave(torch.arange(self.N, device=dev), n_dev, output_size=acc)
        j = torch.arange(acc, device=dev) - off_dev[seg_e]
        blocks = self.bt[seg_e, (j * r) // bs]
        ent = {"r": r, "n": n, "off": off, "kall": kall, "n_dev": n_dev, "seg": seg_e,
               "j": j, "blocks": blocks,
               "flat": blocks * comp.entries_per_block + j % comp.entries_per_block,
               "nv": (self.pos + 1) // r, "off_row": off_dev[self.seg_of_row]}
        self.cache[key] = ent
        return ent

    def visible(self, ent: dict, width: int) -> torch.Tensor:
        """``[T, width]``: the entry numbers each row sees, ``-1`` after them. Exact
        for every row that sees at most ``width`` entries."""
        js = torch.arange(width, device=self.pos.device).view(1, -1)
        return torch.where(js < ent["nv"].view(-1, 1), js, torch.full_like(js, -1))

    def rebase(self, ent: dict, numbers: torch.Tensor):
        """Per-row entry numbers -> ``(ids into ent["flat"], flat entry ids)``,
        ``-1`` kept."""
        ok = numbers >= 0
        neg = torch.full_like(numbers, -1)
        ws = torch.where(ok, numbers + ent["off_row"].view(-1, 1), neg)
        return ws, torch.where(ok, ent["flat"][ws.clamp(min=0)], neg)

    def every(self, ent: dict):
        """`rebase` of every visible entry: the lists of a layer that does not select
        (HCA, or a CSA layer while no segment holds more than ``index_topk``)."""
        if "every" not in ent:
            ent["every"] = self.rebase(ent, self.visible(ent, ent["kall"]))
        return ent["every"]

    def lane_plan(self, ent: dict, icomp, topk: int) -> dict:
        """What the lightning indexer scores this step at ratio ``ent["r"]``, built
        once and shared by the ratio's CSA layers:

          * ``multi``: ``[(segment, n)]`` for the segments outside the decode region (prompts,
            later chunks) past ``topk``
            entries -- each scores ONE key table, its ``n`` entries
            (`select_blocks_shared_keys`, masked by each row's visible count; no
            ``[s, n]`` mask is built, V4 cold-TTFT work);
          * ``dec``: ``(rows, ids [Nd, Kd], valid)`` for the decode rows when any of
            them is past ``topk`` -- each row scores its own entries by flat id
            (`select_blocks_decode_gathered`), as the selecting decode step does. The
            decode rows are every row of the decode-region segments (``dec_segs``: a
            1-token row, or both rows of an MTP verify row); ``valid`` comes from each
            row's true position, so an entry that exists only in an async row's upper
            bound is never scored;
          * ``lane_flat``: the entries' flat ids in the indexer lane.

        KEY-COVERAGE REFUSAL, as on the chunk and decode roads: selection drops
        entries, so every block it scores must hold persisted indexer keys. Counted on
        the device and read when the step is collected (`refuse_later`)."""
        key = ("lane", ent["r"])
        if key in self.cache:
            return self.cache[key]
        n = ent["n"]
        dev = self.pos.device
        lane_flat = ent["blocks"] * icomp.entries_per_block + ent["j"] % icomp.entries_per_block
        dset = set(self.dec_segs)
        multi = [(i, int(n[i])) for i in range(self.N) if i not in dset and n[i] > topk]
        kd = max((n[i] for i in self.dec_segs), default=0)
        dec = None
        if kd > topk:
            rows = self.dec_rows
            js = torch.arange(kd, device=dev).view(1, -1)
            valid = js < ent["nv"][rows].view(-1, 1)
            at = (ent["off_row"][rows].view(-1, 1) + js).clamp(max=lane_flat.numel() - 1)
            dec = (rows, torch.where(valid, lane_flat[at], torch.full_like(at, -1)), valid)
        scored = ~self.is_dec & (ent["n_dev"] > topk)
        if dec is not None:
            scored = scored | self.is_dec
        # an entry that exists only in the host upper bound (an unmoved MTP verify
        # row, `RaggedStep.first`) is never visible, so its keys are not needed
        real = ent["j"] < ((self.first + self.len) // ent["r"])[ent["seg"]]
        miss = scored[ent["seg"]] & ~icomp.keyed(ent["blocks"]) & real
        # read when the step is collected, not here: no device sync in the launch
        refuse_later(miss.sum(), lambda n: (
            f"a ragged step scores compressed blocks past index_topk={topk}, but "
            f"{n} of its entries sit in blocks with no persisted indexer keys "
            f"(a history written without running the indexer write path)"))
        plan = {"multi": multi, "dec": dec, "lane_flat": lane_flat}
        self.cache[key] = plan
        return plan


class _Feed(NamedTuple):
    """One compressor arena's feed in one layer: the arena and the layer's row in
    it, the compressor module (its ``ape``, norm, rope width, rotation), its
    finisher, the RoPE table and the activation dtype."""
    arena: object
    row: int
    module: object
    finish: object
    freqs: torch.Tensor
    dtype: torch.dtype


class RaggedDecodeRegion:
    """The decode-region segments of a ragged step of a SPECULATING model (MTP;
    verify rows in the merged step, phase G), and what their
    compressor feed needs.

    A decode-region segment is a 1-token row or a verify row: one confirmed
    token, then ``spec_k`` drafts. The split step feeds such rows through the
    decode path (`_decode_paged`), whose feed keeps a per-request SHADOW of the
    open accumulators (`V4PagedCompressor.feed_planned(shadow=)`): a request whose
    previous draft was rejected starts from the shadow, and every request saves
    the shadow after its confirmed token, before any draft. The ragged feed has
    no shadow, so these segments are fed here the decode path's way -- one row
    group per token, group 0 with the shadow -- and every other segment (prompts,
    later chunks) through the ragged feed, unchanged (route (ii) of the plan).

    ``dec_segs``: host segment indices, in order. ``keys`` / ``reject``: ``[n]``
    device, each segment's shadow row and reject flag. Group g holds token g of
    every segment longer than g; the rows are group-major, as the verify step's.
    """

    def __init__(self, rg: "RaggedStep", dec_segs, keys: torch.Tensor,
                 reject: torch.Tensor):
        dev = rg.pos.device
        self.dec_segs = [int(i) for i in dec_segs]
        groups = _token_groups(rg.segs, self.dec_segs)
        self.sizes = [len(g) for g in groups]
        self.rows = _to_device(torch.tensor(sum(groups, []), dtype=torch.long), dev)
        self.shadow = (keys, reject)
        self.rest = _other_segments(rg, self.dec_segs)
        self.plans: dict = {}

    @classmethod
    def of(cls, rg: "RaggedStep", spec):
        """The region ``spec = (dec_segs, keys, reject)`` names, or None for no
        ``spec`` or no decode-region segment (the ragged feed then runs as without
        speculation)."""
        return cls(rg, *spec) if spec is not None and len(spec[0]) else None

    def plan(self, arena, rg: "RaggedStep") -> dict:
        """The decode plan of ``arena`` over the region's rows, once per arena per
        step (its ``mark_once`` marks the arena's key coverage once, as on the
        decode path). Graph-safe form: no host read; `RaggedStep.check_blocks` has
        bounded every position on the host."""
        key = id(arena)
        if key not in self.plans:
            bt = rg.bt.index_select(0, rg.seg_of_row.index_select(0, self.rows))
            self.plans[key] = arena.plan(bt, rg.pos.index_select(0, self.rows),
                                         graph_safe=True, need_entries=False)
        return self.plans[key]

    def feed(self, f: _Feed, rg: "RaggedStep", kv_raw: torch.Tensor,
             sc_raw: torch.Tensor) -> None:
        """Feed ``f.arena``: the region's rows group by group with the decode
        path's feed, then every other segment with the ragged feed."""
        from tnd.models.deepseek_v4_paged_compressor import plan_rows
        plan = self.plan(f.arena, rg)
        kv_d, sc_d = kv_raw.index_select(0, self.rows), sc_raw.index_select(0, self.rows)
        lo = 0
        for g, n in enumerate(self.sizes):
            _feed_decode_rows(f, plan_rows(plan, lo, lo + n), (kv_d[lo:lo + n], sc_d[lo:lo + n]),
                              self.shadow if g == 0 else None)
            lo += n
        if self.rest is not None:
            segs, flat = self.rest
            _feed_segments(f, (rg.bt.index_select(0, segs), rg.start.index_select(0, segs),
                               rg.len.index_select(0, segs)),
                           kv_raw.index_select(0, flat), sc_raw.index_select(0, flat))


def _token_groups(segs, dec_segs) -> list:
    """Group g: the flat row of token g of every segment in ``dec_segs`` longer
    than g, in ``dec_segs`` order (host ints). Group 0 is every segment's
    confirmed token; the later groups are the drafts."""
    lens = [hi - lo for lo, hi, _ in segs]
    groups = []
    while True:
        g = len(groups)
        rows = [segs[i][0] + g for i in dec_segs if lens[i] > g]
        if not rows:
            return groups
        groups.append(rows)


def _other_segments(rg: "RaggedStep", dec_segs):
    """``(segment ids, their flat rows)`` on the device for the segments NOT in
    ``dec_segs``, or None when every segment is in it."""
    dset = set(dec_segs)
    rest = [i for i in range(rg.N) if i not in dset]
    if not rest:
        return None
    flat = [r for i in rest for r in range(rg.segs[i][0], rg.segs[i][1])]
    dev = rg.pos.device
    return (_to_device(torch.tensor(rest, dtype=torch.long), dev),
            _to_device(torch.tensor(flat, dtype=torch.long), dev))


def _feed_decode_rows(f: _Feed, plan: dict, kv_sc, shadow) -> None:
    """One row group of decode rows (``kv_sc = (kv, score)``) into ``f.arena``, as
    `V4Attention.decode_step_paged` feeds it: the fused step (`compressor_step`)
    when `_fused_ok`, else `feed_planned` + the module's finisher +
    `write_planned`. ``shadow``: `feed_planned`'s ``(slot, reject)``, or None."""
    from tnd.models.deepseek_v4_compressor import FP4_BLOCK
    kv, sc = kv_sc
    m = f.module
    # As `decode_step_paged`: the main (non-rotating) arena is checked against
    # its own lane (FP8 pages, `_fused_store_ok`) and rounds through fp8 under
    # ``kv_fp8``; the indexer's rotating arena keeps the module-only check.
    rotate = bool(m.rotate)
    if _fused_ok(m) if rotate else _fused_ok(m, f.arena):
        from tnd.kernels.v4_decode_fused import compressor_step
        compressor_step(f.arena, f.row, plan, kv, sc, m.ape, m.norm.weight, m.norm.eps,
                        f.freqs, m.rope_head_dim, rotate=rotate, fp4_block=FP4_BLOCK,
                        shadow=shadow,
                        fp8_round=False if rotate else bool(getattr(m, "kv_fp8", False)))
        return
    ent = f.arena.feed_planned(f.row, plan, kv.float(), sc.float(), m.ape, shadow=shadow)
    e = f.finish(ent, f.freqs[plan["j"] * f.arena.ratio].unsqueeze(1), f.dtype)
    f.arena.write_planned(f.row, plan, e.reshape(kv.shape[0], -1))


def _feed_segments(f: _Feed, segs, kv: torch.Tensor, sc: torch.Tensor) -> None:
    """Segments ``segs = (block rows, starts, lens)`` laid end to end into
    ``f.arena``: ONE `compressor_feed` launch when it applies (`feed_fused_ok`),
    else its torch twin `compressor_feed_torch` with the module's finisher -- the
    same state machine, one segment at a time, with a host read of the segment table."""
    from tnd.kernels import v4_compress_prefill as _cp
    from tnd.models.deepseek_v4_compressor import FP4_BLOCK
    m = f.module
    args = (f.arena, f.row, *segs, kv, sc, m.ape, m.norm.weight, m.norm.eps, f.freqs,
            m.rope_head_dim, m.rotate, FP4_BLOCK)
    plane_of = getattr(f.arena, "plane_of", None)
    kw = {"ring_block_table": _cp.ring_table_for(f.arena, segs[0])} if plane_of is not None else {}
    if _cp.feed_fused_ok(f.arena, m, kv, f.dtype):
        _cp.compressor_feed(*args, fp8_round=bool(getattr(m, "kv_fp8", False)), **kw)
    else:
        _cp.compressor_feed_torch(*args, dtype=f.dtype, finish=f.finish, **kw)


def rms_normalize(x: torch.Tensor, eps: float) -> torch.Tensor:
    """Unweighted RMS normalisation over the last dim.

    This is the inline ``q *= rsqrt(q.square().mean(-1) + eps)`` from the
    reference -- deliberately NOT an ``RMSNorm`` module, because there is no
    learned scale for it in the checkpoint.
    """
    return x * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps).to(x.dtype)


_SIDE_STREAMS: dict = {}
#: tests set it False to get the one-stream order (the lists built inside
#: `_chunk_attend`) as the reference
SIDE_STREAM_LISTS = True
#: The chunk road forks its lists onto the side stream only for a step of at most this
#: many rows (`side_lists_on`; ``TND_V4_SIDE_LISTS_MAX_ROWS`` overrides, 0 = every step).
SIDE_LISTS_MAX_ROWS = 4096


def side_lists_max_rows(env=None) -> int:
    """The most rows a chunk-road step forks its lists onto the side stream for
    (`side_lists_on`): ``TND_V4_SIDE_LISTS_MAX_ROWS`` when set (0 = every step), else
    `SIDE_LISTS_MAX_ROWS`."""
    env = os.environ if env is None else env
    raw = str(env.get("TND_V4_SIDE_LISTS_MAX_ROWS", "")).strip()
    if not raw:
        return SIDE_LISTS_MAX_ROWS
    n = int(raw)
    return (1 << 62) if n <= 0 else n


_SIDE_LISTS_MAX = side_lists_max_rows()


def side_lists_on(rows: int) -> bool:
    """Whether a chunk-road step of ``rows`` rows builds its lists on the side stream.

    The caching allocator keeps one pool per stream. A step whose lists run on the side
    stream holds two pools at once, and when it runs short in the middle (a flush frees
    every free segment of both) each stream must rebuild its pool out of memory the
    other stream's pool took: every layer flushes again. 1x B200, V4-Flash, 16,384-row
    chunks at 100k-210k context: 41-43 flushes a step, +114 ms a step (step p50 569
    against 455 ms); 8,192-row chunks in `j8`: +107 ms (338 against 231 ms), and two
    out-of-memory stops. With the lists on the calling stream above 4,096 rows the
    quick set plus `j8` flushed 13 times in 13 steps (2,910 in 156 before), the probe's
    footprint fell 7.07 -> 6.00 GiB and the KV pool grew 978,688 -> 1,099,264 tokens
    (V4 B200 gap analysis). 4,096 rows is half the prompt budget's floor
    rung (8,192 rows, `kv_growth.budget_floor_rows`): a step that small fits the floor's
    margin with both pools."""
    return int(rows) <= _SIDE_LISTS_MAX
#: The DECODE step's indexer (its compressor feed, query, head weights, score and
#: top-k) on the side stream while this stream runs wq_b, the q RoPE, the kv write
#: and the attention compressor (`V4Attention.decode_step_paged`); tests set it
#: False for the one-stream order.
SIDE_STREAM_DECODE_INDEXER = True
#: The DECODE step's kv write and attention compressor on a second side stream,
#: forked after the joint projection, beside the q path; and, on a selecting step,
#: the indexer's head weights on this stream after the q path's RMSNorm, beside the
#: indexer's query. Tests set it False for the one-stream order.
SIDE_STREAM_DECODE_KV = True


def _on_stream(stream: "torch.cuda.Stream | None"):
    """``torch.cuda.stream(stream)``, or a no-op context when ``stream`` is None.

    ``torch.cuda.stream(None)`` is a no-op on CUDA and on Linux CPU builds, but on an
    Apple Silicon torch 2.8.0 it raises "module 'torch.mps' has no attribute
    'current_device'": StreamContext.__init__ asks the first available device module
    for its current device, and that is torch.mps."""
    import contextlib
    return contextlib.nullcontext() if stream is None else torch.cuda.stream(stream)


def _side_stream(dev: torch.device, k: int = 0) -> "torch.cuda.Stream":
    """The chunk road's side stream on ``dev`` for the CALLING stream: one set per
    (device, calling stream) for the process. The compressor feeds and the
    indexer's selection (`_chunk_lists` / `_ragged_lists`) run on it while the
    calling stream runs ``wq_b``, the q RoPE and the kv write; the attention waits
    for both. vLLM overlaps the same pieces (indexer on aux stream 0, the
    compressors on 1 and 2).

    Safe with the caching allocator without `record_stream`: every tensor the
    side stream reads (x, qr, the joint projection, the step's tables) lives
    until the layer returns, which is after the join; a block the side stream
    frees is reused only by the side stream, after its next fork waited on the
    calling stream. Inside a capture the fork and the join are graph edges.

    WHY ONE SET PER CALLING STREAM. The argument above needs every fork onto a
    side stream to come from the stream that later reads the side stream's
    blocks. The overlap split (`ModelRunner._forward_overlap`) runs two forwards
    at once on two calling streams. With one side stream per device, an eager
    decode half (the graph planner's explore or priced-eager step) frees its
    indexer top-k on side stream 0 before its attention has read it; the
    prefill half's chunk-road lists, forked from the other calling stream, can
    take that block on side stream 0 and overwrite it, and the decode attention
    then reads foreign ids. Found by reading the code; no served run showed it
    (V4 overlap and dynamic-budget work, phase 1).

    ``k`` names one of several side streams: 0 the chunk road's and the decode
    indexer's, 1 the decode kv write's, 2.. the stack's per-step plans
    (`V4LayerStack._decode_step_paged`). Work on two different ``k`` never queues
    behind each other."""
    key = (dev.index, k, torch.cuda.current_stream(dev).cuda_stream)
    st = _SIDE_STREAMS.get(key)
    if st is None:
        st = _SIDE_STREAMS[key] = torch.cuda.Stream(device=dev)
    return st


def _o_out(owner, y: torch.Tensor) -> torch.Tensor:
    """The attention's output after `wo_b`, complete on every TP rank.

    ``owner`` is the attention (or a test's stand-in for it). With no TP group
    attached (``_tp_all_reduce`` unset or None) ``y`` is returned as it is; under
    TP ``y`` is this rank's partial sum over its output groups and one all-reduce
    of ``[rows, dim]`` completes it. A function rather than a method so the o-path
    tests that drive `V4Attention._o_path` with a bare namespace keep working."""
    reduce = getattr(owner, "_tp_all_reduce", None)
    if reduce is None:
        return y
    shape = y.shape
    return reduce(owner._tp_group, y.reshape(-1, shape[-1]).contiguous()).reshape(shape)


class V4Attention(nn.Module):
    """One V4 attention layer. Ratio comes from ``compress_ratios[layer_id]``."""

    def __init__(self, layer_id: int, dim: int, n_heads: int, head_dim: int,
                 rope_head_dim: int, q_lora_rank: int, o_lora_rank: int,
                 o_groups: int, window_size: int, compress_ratio: int,
                 max_seq_len: int, eps: float = 1e-6,
                 index_n_heads: int | None = None,
                 index_head_dim: int | None = None,
                 index_topk: int | None = None,
                 dtype: torch.dtype = torch.float32,
                 dense_fp8: bool | None = None, kv_fp8: bool | None = None,
                 index_n_heads_global: int | None = None):
        super().__init__()
        from tnd.models.deepseek_v4_fp8_linear import (dense_fp8_enabled, kv_fp8_enabled,
                                                       make_linear)
        # THE REFERENCE'S FP8 POINTS, both off by default (see
        # deepseek_v4_fp8_linear): the dense projections as fp8 x fp8 with block
        # scales, and the KV latent / compressed entries rounded through fp8
        # (block 64) before they enter the cache.
        dense_fp8 = dense_fp8_enabled(dense_fp8, (dim, q_lora_rank, n_heads * head_dim, head_dim,
                                                  o_groups * o_lora_rank))
        self.kv_fp8 = kv_fp8_enabled(kv_fp8)
        if head_dim % o_groups:
            raise ValueError(
                f"head_dim*n_heads must split into o_groups: n_heads*head_dim="
                f"{n_heads*head_dim}, o_groups={o_groups}")
        self.layer_id = layer_id
        self.dim, self.n_heads, self.head_dim = dim, n_heads, head_dim
        self.rope_head_dim = rope_head_dim
        self.nope_head_dim = head_dim - rope_head_dim
        self.q_lora_rank, self.o_lora_rank = q_lora_rank, o_lora_rank
        self.n_groups = o_groups
        self.window_size = window_size
        self.compress_ratio = compress_ratio
        self.max_seq_len = max_seq_len
        self.eps = eps
        self.softmax_scale = head_dim ** -0.5

        self.wq_a = make_linear(dim, q_lora_rank, dtype, dense_fp8)
        self.q_norm_weight = nn.Parameter(torch.ones(q_lora_rank, dtype=torch.float32))
        self.wq_b = make_linear(q_lora_rank, n_heads * head_dim, dtype, dense_fp8)
        # ONE KV head: dim -> head_dim, no head axis.
        self.wkv = make_linear(dim, head_dim, dtype, dense_fp8)
        self.kv_norm_weight = nn.Parameter(torch.ones(head_dim, dtype=torch.float32))
        # wo_a: by default dense, as the reference dequantises it to bf16 at convert
        # time and runs it as an einsum. TND_V4_WO_A=deepgemm keeps the checkpoint's
        # FP8 bytes and E8M0 grid (the loader fills an `Fp8BlockLinear` as is) and runs
        # it as DeepGEMM's per-group `fp8_einsum` (`_o_proj_fp8`).
        from tnd.models.deepseek_v4_fp8_linear import Fp8BlockLinear, wo_a_backend
        # The DeepGEMM route needs o_lora_rank % 128, in_per_group % 512 and head_dim
        # % 128 (`_wo_a_dg_scale`). The auto default takes it only where they hold (every
        # V4 checkpoint); a small test model keeps bf16. TND_V4_WO_A=deepgemm still
        # refuses a shape that does not fit.
        fits = (o_lora_rank % 128 == 0 and (n_heads * head_dim // o_groups) % 512 == 0
                and head_dim % 128 == 0)
        self.wo_a_fp8 = wo_a_backend() == "deepgemm" and (
            fits or os.environ.get("TND_V4_WO_A") == "deepgemm")
        if self.wo_a_fp8:
            self.wo_a = Fp8BlockLinear(n_heads * head_dim // o_groups, o_groups * o_lora_rank,
                                       gemm="deepgemm")
        else:
            self.wo_a = nn.Linear(n_heads * head_dim // o_groups,
                                  o_groups * o_lora_rank, bias=False, dtype=dtype)
        self._wo_a_sw = None              # DeepGEMM's scale layout, built once (`_wo_a_dg_scale`)
        self._wo_a_sw_key = None
        self.wo_b = make_linear(o_groups * o_lora_rank, dim, dtype, dense_fp8)
        # One learned sink logit per head; fp32 in the reference.
        self.attn_sink = nn.Parameter(torch.zeros(n_heads, dtype=torch.float32))

        # A compressing layer owns its compressor; only a CSA (ratio-4) layer
        # owns an indexer. The checkpoint settles the counts: 41 compressor sets
        # and 21 indexer sets for Flash's 43 layers.
        self.compressor = None
        self.indexer = None
        if compress_ratio:
            from tnd.models.deepseek_v4_compressor import FP4_BLOCK, V4Compressor, V4Indexer
            self.compressor = V4Compressor(
                dim, head_dim, rope_head_dim, compress_ratio, rotate=False,
                eps=eps, dtype=dtype, kv_fp8=self.kv_fp8)
            if compress_ratio == 4:
                if index_n_heads is None or index_head_dim is None or index_topk is None:
                    raise ValueError(
                        "a ratio-4 (CSA) layer selects blocks with the lightning "
                        "indexer, so index_n_heads / index_head_dim / index_topk "
                        "are required. Omitting them would build a CSA layer that "
                        "attends every block -- i.e. an HCA layer wearing CSA's "
                        "compression.")
                self.indexer = V4Indexer(
                    dim, q_lora_rank, index_n_heads, index_head_dim,
                    rope_head_dim, index_topk, compress_ratio, eps=eps, dtype=dtype,
                    dense_fp8=dense_fp8, n_heads_global=index_n_heads_global)

    # ---- tensor parallelism ------------------------------------------------
    # Set by `V4ForCausalLM.attach_tp_group`. None == the single-GPU model,
    # byte-identical. Under TP this rank's heads produce a PARTIAL `wo_b`
    # output (its output groups' share of the sum over groups); the module
    # function `_o_out` completes it with one all-reduce, so every rank hands
    # `hc_post` the same tensor. Every wo_b call site returns through it.
    _tp_group = None
    _tp_all_reduce = None

    # ---- helpers ----------------------------------------------------------

    def _round_kv(self, kv: torch.Tensor) -> torch.Tensor:
        """The reference's `act_quant(kv[..., :-rd], 64, ue8m0, inplace=True)`:
        the non-rope dims of the latent through fp8 with a power-of-two scale
        per 64; the rope dims stay as they are ("for positional precision")."""
        from tnd.kernels.v4_fp8_linear import fp8_round_trip
        rd = self.rope_head_dim
        return torch.cat([fp8_round_trip(kv[..., :-rd], 64), kv[..., -rd:]], dim=-1)

    def _in_proj(self):
        """The joint GEMM for the projections of x, built on the first eager call
        (never inside a CUDA-graph capture). One of:

        * a bf16 weight (`concat_linears`, which re-points the modules' weights to
          slices of it) when every projection is a plain `nn.Linear`;
        * ``(fp8, tail)`` when `wq_a` and `wkv` are MX or DeepGEMM `Fp8BlockLinear`
          (``TND_V4_FP8_GEMM=mx|deepgemm``): ``fp8`` is `wq_a | wkv` as one fp8 layer
          (`concat_fp8_linears`), ``tail`` the compressors' bf16 projections as
          one weight (None on a layer without a compressor). The compressors'
          weights are bf16 in the checkpoint, so they cannot join the fp8 GEMM;
        * None otherwise (the Triton fp8 route) -- then every consumer calls its
          module.

        ``_in_proj_cols`` maps each projection to its columns of the joint output,
        in the order wq_a, wkv, then the compressors', then (`joint_head_weights_on`) the
        indexer's ``weights_proj`` as ``i_wproj``. A ``weights_proj`` that cannot join
        (not a plain `nn.Linear` of the tail's dtype) is left out, never the tail."""
        if hasattr(self, "_in_proj_weight"):
            return self._in_proj_weight
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("the joint projection weight must be built before graph capture "
                               "(run one eager decode step first)")
        from tnd.kernels.v4_decode_fused import concat_fp8_linears, concat_linears
        mods = [("wq_a", self.wq_a), ("wkv", self.wkv)]
        if self.compressor is not None:
            mods += [("c_wkv", self.compressor.wkv), ("c_wgate", self.compressor.wgate)]
        if self.indexer is not None:
            ic = self.indexer.compressor
            mods += [("i_wkv", ic.wkv), ("i_wgate", ic.wgate)]
        # with i_wproj first, then without: `concat_linears` changes nothing when it refuses
        tries = [mods]
        if (self.indexer is not None and joint_head_weights_on()
                and getattr(self.indexer, "weights_proj", None) is not None):
            tries.insert(0, mods + [("i_wproj", self.indexer.weights_proj)])
        w = None
        for cand in tries:
            w = concat_linears([m for _, m in cand])
            if w is not None:
                mods = cand
                break
        if w is None and all(getattr(m, "gemm", None) in _JOINT_FP8_GEMMS for _, m in mods[:2]):
            fp8 = concat_fp8_linears([m for _, m in mods[:2]])
            for cand in tries:
                tail = concat_linears([m for _, m in cand[2:]]) if len(cand) > 2 else None
                if tail is not None or len(cand) == 2:
                    mods = cand
                    break
            if fp8 is not None and (tail is not None or len(mods) == 2):
                w = (fp8, tail)
        cols, off = {}, 0
        if w is not None:
            for name, m in mods:
                n = m.weight.shape[0]
                cols[name] = (off, off + n)
                off += n
        self._in_proj_weight = w
        self._in_proj_cols = cols
        return w

    def _in_proj_mm(self, x2: torch.Tensor, tail_stream=None):
        """``x2`` ``[M, dim]`` through the joint GEMM (`_in_proj`): one ``[M, N_total]``
        tensor, a `SplitProjection` on the MX route (the fp8 `wq_a | wkv` output and
        the bf16 compressor output), or None when there is no joint GEMM. Every
        consumer reads its columns as ``proj[:, lo:hi]`` from ``_in_proj_cols``.

        ``tail_stream``: the bf16 compressor GEMM runs there, forked after the fp8
        GEMM; only the compressors (on that stream, or after an event of it) read its
        columns."""
        w = self._in_proj()
        if w is None:
            return None
        if isinstance(w, torch.Tensor):
            return torch.mm(x2, w.t())
        fp8, tail = w
        head = fp8(x2)
        if tail is None:
            return head
        from tnd.kernels.v4_decode_fused import SplitProjection
        if tail_stream is not None:
            tail_stream.wait_stream(torch.cuda.current_stream())
        with _on_stream(tail_stream):
            t = torch.mm(x2, tail.t())
        return SplitProjection(head, t, fp8.out_features)

    def _head_weights(self, x: torch.Tensor, proj) -> torch.Tensor:
        """`indexer.head_weights(x)` ``[B, 1, H]``: from the joint projection's ``i_wproj``
        columns when ``proj`` holds them (`joint_head_weights_on`), else its own GEMM. The
        columns may live on the tail's stream: read them only where that stream's work
        is already waited for (the selecting step reads them after ``ev_i``)."""
        if proj is not None and "i_wproj" in getattr(self, "_in_proj_cols", {}):
            lo, hi = self._in_proj_cols["i_wproj"]
            return (proj[:, lo:hi] * self.indexer.head_scale).reshape(x.shape[0], 1, hi - lo)
        return self.indexer.head_weights(x)

    def _norm(self, x, weight):
        h = x.float()
        h = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + self.eps)
        return (h * weight).to(x.dtype)

    def index_lists(self, seqlen: int, start_pos: int, kv_len: int,
                    compress_idxs: torch.Tensor | None = None,
                    include_compressed: bool | None = None,
                    device=None,
                    lengths: torch.Tensor | None = None) -> torch.Tensor:
        """Build the unified index list for this phase.

        ``kv_len`` is how many raw KV entries precede the compressed region: the
        sequence length during prefill, ``window_size`` during decode. Getting
        that wrong makes compressed ids point into window KV.

        ``lengths``: ``[b]`` per-sequence actual lengths for a BATCHED prefill.
        The window and the compressed ids come from the batched builders, both
        ``[b, seqlen, k]``; padding queries get all-``-1`` and rows past
        ``lengths[b] // ratio`` are masked, so a batched arm can feed the whole
        padded tensor to one sparse attention without pad rows addressing
        another sequence's (or a not-yet-formed) block.
        """
        if lengths is not None and start_pos == 0:
            win = window_slot_idxs_batched(self.window_size, seqlen, lengths,
                                           device=device)
        else:
            win = window_slot_idxs(self.window_size, seqlen, start_pos,
                                   device=device)
        if start_pos == 0:
            w = win                                     # [seqlen, window]
        else:
            w = win.unsqueeze(0)                        # [1, window]
        if include_compressed is None:
            include_compressed = bool(self.compress_ratio)
        if not (self.compress_ratio and include_compressed):
            return w
        if compress_idxs is None:
            compress_idxs = compress_slot_idxs(
                self.compress_ratio, seqlen, start_pos, kv_len, device=device,
                lengths=lengths if (lengths is not None and start_pos == 0)
                else None)
            if start_pos > 0:
                compress_idxs = compress_idxs.unsqueeze(0)
        # The two halves can arrive at different ranks. Window ids are per
        # position, [s, window]; the HCA path is the same rank, but the INDEXER
        # returns per-sequence ids, [b, s, k], because selection depends on the
        # queries. Concatenating without reconciling that is a rank error -- and
        # broadcasting the wrong way would silently give every sequence in the
        # batch the first sequence's selection.
        if compress_idxs.dim() == 3 and w.dim() == 2:
            w = w.unsqueeze(0).expand(compress_idxs.shape[0], -1, -1)
        elif compress_idxs.dim() == 2 and w.dim() == 3:
            compress_idxs = compress_idxs.unsqueeze(0).expand(w.shape[0], -1, -1)
        return torch.cat([w, compress_idxs], dim=-1)

    # ---- stateless decode (the serving path) --------------------------------

    def decode_step_paged(self, x, freqs_cis, window, block_table, positions,
                          slots, comp=None, comp_row: int = 0,
                          plan=None, win_plan=None, icomp=None, iplan=None,
                          select: bool | None = None,
                          chunk_start: int | None = None,
                          groups: int = 1, spec=None,
                          rows: tuple[int, int] | None = None,
                          keep: torch.Tensor | None = None):
        """One decode token per sequence, with NO Python-side state.

        ``keep`` (M1b, the MTP block's verify step; also a later chunk's MTP
        rows, with ``chunk_start``): a device index ``[n]`` of rows. The kv
        write runs on every row; the attention and the o path on the kept rows
        only, in ``keep`` order; returns ``[n, 1, dim]``. A window-only layer
        only (`_check_keep`). Fixed shape: a captured step replays it.

        ``rows`` (data-parallel attention, step A1 of the V4 TP work):
        this rank's ``[lo, hi)`` of the B rows. The kv write and the two
        compressor feeds run on every row; the indexer's selection, the
        attention and the o path on these rows only; returns ``[hi - lo, 1,
        dim]``. The split is host ints of B, so a captured step replays it.

        ``groups`` > 1: the B rows are ``groups`` consecutive tokens per
        sequence, group-major (`V4LayerStack.decode_step_paged`). Only the
        compressor feed is split by group -- one launch per group, in order --
        because two tokens of one sequence in one launch would each read the
        accumulator the other is updating. ``spec = (slot, reject_u8)`` goes to
        group 0's feed (`V4PagedCompressor.feed_planned`).

        ``chunk_start`` turns the call into a PREFILL THAT STARTS MID-SEQUENCE:
        the B rows are then the consecutive tokens ``chunk_start .. chunk_start
        + B - 1`` of ONE sequence (every block-table row identical), whose
        arenas already hold positions ``< chunk_start``. Everything per row --
        rotary, the window write, the window and entry reads, the indexer's
        query and selection -- is already right for that, because each row IS
        a query at its own position reading arenas that the rows before it in
        the same call have just written. What cannot be per-row is the
        compressor: B tokens of one sequence feed the SAME open accumulator in
        order, so `feed_planned` (one independent token per row) is replaced by
        `feed_chunk` (one pass per entry the chunk touches). Eager only; the
        row count changes per call.

        ``x`` is ``[B, 1, dim]``. Everything else comes from the call:
        ``slots[b]`` says where sequence b's KV goes, ``block_table[b]`` says
        where its history is, ``positions[b]`` says where it is. That is what
        makes it safe under a server that interleaves warmup calls at position 0
        with live decoding -- there is nothing to wipe.

        BATCHED, AND THAT IS THE POINT. The serial version ran one full-model
        forward per sequence per token: at 270 ms/step, 32 concurrent sequences
        cost 8.6 s per step and 3.7 tok/s in total. Nothing else about V4 matters
        until this dimension exists.

        Sequences sit at DIFFERENT positions, which is where a batched decode
        goes quietly wrong:
          * rotary needs one position per sequence, not one broadcast over all
            (`apply_rotary_emb` takes `[b, s, d/2]` for exactly this);
          * histories have different lengths, so the window and the compressed
            entries are read PADDED and the unused index slots are `-1`, which
            `sparse_attn` already treats as "attend nothing".

        THE ADDRESSING IS COMPUTED ONCE PER STEP, NOT PER LAYER. Which block a
        token sits in, which entry it feeds, and where the window rows are do
        not depend on the layer -- and rebuilding them here cost several
        device->host syncs each time (`.any()`, `nonzero()`, `.max()`), roughly
        400 pipeline drains per decode step across 41 layers. `plan` and
        `win_plan` are those results, built by the stack. Passing neither still
        works: they are rebuilt locally, which is correct and slow.

        Args:
            block_table: ``[B, n_blocks]`` -- or a single row, for B == 1.
            positions: ``[B]`` ints, or a python int.
            slots: ``[B]`` ints, or a python int.
            comp: the `V4PagedCompressor` for this layer's ratio, or None.
            comp_row: this layer's row within that ratio's arena.
            plan: this ratio's per-step plan from `V4PagedCompressor.plan`.
            win_plan: ``(slots, valid)`` from `V4PagedWindow.plan_window`.
            icomp: the INDEXER's arena (a ratio-4 `V4PagedCompressor` at
                ``index_head_dim``), CSA layers only. Its row is `comp_row` too:
                both arenas have one row per CSA layer. With it the lightning
                indexer runs here and the layer keeps decoding past
                ``index_topk`` entries; without it the layer refuses there.
            iplan: the indexer arena's own plan (`icomp.plan`). It differs from
                `plan` only in the entry gather: the attention arena pads to a
                STATIC `kmax_comp` (= index_topk) for CUDA graphs, while the
                indexer must see EVERY entry to choose among them.
        """
        dev = x.device
        B = x.shape[0]
        rd = self.rope_head_dim
        _check_keep(keep, comp, rows)
        # this rank's rows (DPA): `L` slices every per-row tensor the attention
        # reads after the shared feeds; `B` becomes their count there
        L = slice(*rows) if rows is not None else slice(0, B)
        empty = L.stop == L.start          # fewer rows than ranks: row 0 is run, none returned
        if empty:
            L = slice(0, 1)

        # Accept the scalar form so single-sequence callers stay unchanged.
        positions = torch.as_tensor(positions, device=dev).reshape(-1).long()
        slots = torch.as_tensor(slots, device=dev).reshape(-1).long()
        if block_table.dim() == 1:
            block_table = block_table.unsqueeze(0)
        if positions.numel() != B or slots.numel() != B:
            raise ValueError(
                f"x has batch {B} but got {positions.numel()} positions and "
                f"{slots.numel()} slots")
        if block_table.shape[0] != B:
            raise ValueError(
                f"block_table has {block_table.shape[0]} rows for batch {B}")

        from tnd.models.deepseek_v4_regions import region
        # Fused q/kv/o paths (plan-2026-09-11 step 3): the rotary table is read by
        # position inside the kernels, so `f_tok` is only gathered when the torch
        # path or the indexer's selection needs it.
        ok = x.is_cuda and x.dtype == torch.bfloat16 and not self.kv_fp8
        fused_q, fused_kv, fused_o = (ok and _fused_on("q"), ok and _fused_on("kv"),
                                      ok and _fused_on("o"))
        f_tok = (None if (fused_q and fused_kv and fused_o)
                 else freqs_cis[positions].unsqueeze(1))                      # [B, 1, rd/2]
        # ONE GEMM for every projection of x (plan-2026-09-11 step 7): wq_a | wkv |
        # the compressor's wkv | wgate | the indexer's wkv | wgate, whose weights
        # share one buffer (`_in_proj_weight`); each consumer reads its column
        # slice. Only on the fused path, whose kernels take a row stride. A
        # mid-sequence chunk (`chunk_start`) takes it too: its compressor feed
        # up-casts the slices (`.float()` makes them contiguous), so the six
        # GEMMs per layer it ran before were pure waste on a 2,048-row chunk.
        # A chunk's rows are one or more runs of consecutive tokens, each run
        # one sequence (`segs`); the one-pass feed (`context_pooled_on`) takes
        # the same slices.
        segs = chunk_segments(chunk_start, B)
        pooled_ctx = segs is not None and context_pooled_on()
        # THE DECODE BRANCHES (single-rank decode rows on the fused path):
        #   side_kv  -- the compressors' bf16 projection, the indexer's compressor
        #               feed (event `ev_i`), the kv write, the attention compressor;
        #   side_idx -- the indexer's query, then (after `ev_i`, and the head weights'
        #               event on this stream) its score and top-k;
        #   this     -- the fp8 projection, qr, the head weights, wq_b, the q RoPE.
        # The attention joins both. Same kernels, same inputs: bit-identical.
        # Allocator argument as `_side_stream`'s: everything read lives past the join.
        dec_branch = (fused_q and fused_kv and x.is_cuda and chunk_start is None
                      and rows is None and groups == 1)
        side_kv = side_idx = None
        if SIDE_STREAM_DECODE_KV and dec_branch:
            side_kv = _side_stream(dev, 1)
        if (SIDE_STREAM_DECODE_INDEXER and dec_branch and self.indexer is not None
                and comp is not None and icomp is not None):
            side_idx = _side_stream(dev)
        # THE DEEPGEMM DECODE SCORE (`tnd.kernels.v4_index_dg`): the lane holds MXFP4
        # copies of its keys (`icomp.mx4`, bound at load when the route is on) and
        # the selection feeds the split kernel's flat ids. Decided here, before the
        # head weights and the query are made, because it sets their formats (bf16
        # weights, MXFP4 query). Every condition is a host fact of this call.
        dg_idx = False
        if (segs is None and self.indexer is not None and icomp is not None and comp is not None
                and getattr(icomp, "mx4", None) is not None and iplan is not None
                and iplan.get("n_comp") is not None and iplan["Kc"]
                and self.indexer.reduce is None and select is not False):
            from tnd.kernels.v4_index_dg import dg_wins
            # The table was measured at load against the reader of the lane's OWN
            # format (`V4ForCausalLM.index_mx4_on` -> `calibrate(keys_format=)`): with
            # keys only in MXFP4 the other route is the gathered score reading the
            # pages in place (the packed-lane read), so each (rows,
            # context) cell takes whichever of the two was faster on this GPU.
            table = getattr(self, "index_dg_table", None) or {}
            dg_idx = (dg_index_static_ok(x)
                      and dg_wins(table, len(range(B)[L]), iplan["Kc"]))
        # the indexer's compressor feed moves to side_kv only on the fused feed with a
        # plan: then side_idx reads the compressors' columns after `ev_i` alone
        early_i = (side_kv is not None and side_idx is not None and iplan is not None
                   and _fused_ok(self.indexer.compressor))
        tail_side = side_kv is not None and (self.indexer is None or early_i)
        proj = None
        if ok and fused_q and fused_kv and _fused_on("comp") \
                and not torch.is_grad_enabled():
            proj = self._in_proj_mm(x.reshape(B, -1),                           # [B, N_total]
                                    tail_stream=side_kv if tail_side else None)

        def _proj(name, module):
            """The projection `name` of x: a slice of the joint GEMM, else the module."""
            if proj is not None and name in self._in_proj_cols:
                lo, hi = self._in_proj_cols[name]
                return proj[:, lo:hi]
            return module(x).reshape(B, -1)

        # THE INDEXER BESIDE THE Q PATH (it reads x, the projection and qr, never q
        # or the window) and THE KV WRITE AND THE COMPRESSORS BESIDE BOTH (they read
        # the projection and the step's plans, and write the window and the arenas,
        # which only the indexer's score and the attention read). B300, 128 rows:
        # the indexer is the CSA layer's longest branch (~50 us); the q path is
        # ~20 us; the compressors' projection + feeds + kv write ~10-20 us.
        if side_kv is not None:
            side_kv.wait_stream(torch.cuda.current_stream())        # fork: the projection exists
        ev_i = None
        if early_i:
            with _on_stream(side_kv), region("attn: indexer feed"):
                from tnd.kernels.v4_decode_fused import compressor_step
                from tnd.models.deepseek_v4_compressor import FP4_BLOCK
                ic = self.indexer.compressor
                for plan_g, kv_g, sc_g, sh in _row_groups(iplan, _proj("i_wkv", ic.wkv),
                                                          _proj("i_wgate", ic.wgate), groups, spec):
                    compressor_step(icomp, comp_row, plan_g, kv_g, sc_g, ic.ape,
                                    ic.norm.weight, ic.norm.eps, freqs_cis, rd, rotate=True,
                                    fp4_block=FP4_BLOCK, shadow=sh)
                ev_i = torch.cuda.Event()
                ev_i.record()
        hw_pre = ev_hw = None
        # The head weights' scale and fp32 cast ride in the indexer query's launch (`decode_query`
        # with ``hw_raw``, V4 decode fusion row 2): on the bf16 score route, when
        # the weights come from the indexer's own GEMM (the joint projection's columns may live on
        # side_kv and keep their own flow).
        hw_fold = (not dg_idx and not (proj is not None
                                       and "i_wproj" in getattr(self, "_in_proj_cols", {})))
        qr_mx = idx_qr_mx = None       # the MXFP8 operand of qr (M3, `qr_mx_fold_on`)
        with region("attn: q path"):
            if fused_q:
                from tnd.kernels.v4_decode_fused import heads_rope, rms_weighted, rms_weighted_mx
                qr_in = _proj("wq_a", self.wq_a)
                # M3: one launch writes qr and its MXFP8 operand for every wq_b GEMM that runs
                # on the MXFP8 route at these rows (`wq_b`, the indexer's `wq_b`, or both: with
                # PDL on, `wq_b` may take DeepGEMM at decode sizes, `v4_dense_select.pick`)
                idx_wqb = (self.indexer.wq_b if select is not False and self.indexer is not None
                           and side_idx is not None else None)
                fold = qr_in.is_cuda and qr_mx_fold_on() and qr_in.shape[-1] % 128 == 0
                main_k = operand_kind(B, qr_in.device, self.wq_b) if fold else None
                idx_k = operand_kind(B, qr_in.device, idx_wqb) if fold else None
                kinds = {main_k, idx_k} - {None}
                if kinds:
                    qr, op = rms_weighted_mx(qr_in, self.q_norm_weight, self.eps,
                                             mx="mx" in kinds, dg="dg" in kinds)
                    qr_mx = op if main_k else None
                    idx_qr_mx = op if idx_k else None
                else:
                    qr = rms_weighted(qr_in, self.q_norm_weight, self.eps)
                hw_cols = proj is not None and "i_wproj" in self._in_proj_cols
                if side_idx is not None:
                    side_idx.wait_stream(torch.cuda.current_stream())   # the fork
                    if SIDE_STREAM_DECODE_KV and select is True and not hw_cols:
                        # The indexer's head weights (a GEMM + split-K reduce + scale,
                        # ~12 us at 128 rows) here, beside its query on the side
                        # stream: the indexer is the CSA layer's longer branch.
                        hw_pre = (self.indexer.weights_proj(x) if hw_fold          # [B, 1, H]
                                  else self.indexer.head_weights(x))
                        if not dg_idx and not hw_fold:    # DeepGEMM takes the bf16 weights
                            hw_pre = hw_pre.float()
                        ev_hw = torch.cuda.Event()
                        ev_hw.record()
                wq_b_out = self.wq_b(qr, xq=qr_mx) if qr_mx is not None else self.wq_b(qr)
                q = heads_rope(wq_b_out.reshape(B, self.n_heads, self.head_dim),
                               freqs_cis, positions, rd, self.eps, norm=True).unsqueeze(1)
            else:
                qr = self._norm(self.wq_a(x), self.q_norm_weight)
                q = self.wq_b(qr).unflatten(-1, (self.n_heads, self.head_dim))
                if os.environ.get("TND_V4_PERTURB") == "1":
                    # Same maths, one rounding instead of two: a bf16-ulp-sized
                    # perturbation of q, to size how far the logits move for a
                    # change that is pure rounding (bench_v4_fused_check.py).
                    qf = q.float()
                    q = (qf * torch.rsqrt(qf.square().mean(-1, keepdim=True) + self.eps)).to(q.dtype)
                else:
                    q = rms_normalize(q, self.eps)
                q = torch.cat([q[..., :-rd],
                               apply_rotary_emb(q[..., -rd:], f_tok)], dim=-1)

        _s_kv = _on_stream(side_kv); _s_kv.__enter__()
        with region("attn: kv path + window write"):
            if fused_kv:
                from tnd.kernels.v4_decode_fused import norm_rope_write
                norm_rope_write(_proj("wkv", self.wkv), self.kv_norm_weight, self.eps,
                                freqs_cis, positions, window, self.layer_id, slots, rd)
            else:
                kv = self._norm(self.wkv(x), self.kv_norm_weight)
                kv = torch.cat([kv[..., :-rd],
                                apply_rotary_emb(kv[..., -rd:], f_tok)], dim=-1)
                if self.kv_fp8:
                    kv = self._round_kv(kv)
                window.write(self.layer_id, slots, kv.reshape(B, -1))

        # Advance the compressor for the whole batch. Sequences close windows at
        # different steps, so `closed` is a mask rather than a branch.
        _r_comp = region("attn: compressor feed + entry write"); _r_comp.__enter__()
        if self.compressor is not None and comp is not None:
            if plan is None:
                plan = comp.plan(block_table, positions)
            kvc_raw = _proj("c_wkv", self.compressor.wkv)
            scc_raw = _proj("c_wgate", self.compressor.wgate)
            fused = chunk_start is None and _fused_ok(self.compressor, comp)
            if not fused:
                kvc, scc = kvc_raw.float(), scc_raw.float()
            if chunk_start is not None:
                # One sequence per segment, consecutive tokens: absorb them
                # into the accumulators the earlier tokens left, store
                # whatever closed (`_feed_context`).
                for lo, hi, p in segs:
                    self._feed_context(comp, comp_row, block_table[lo], p,
                                       kvc_raw[lo:hi], scc_raw[lo:hi],
                                       self.compressor, self.compressor.finish_entry,
                                       freqs_cis, x.dtype, pooled_ctx)
            elif fused:
                # ONE launch (per row group): carry + pool update + close + norm
                # + RoPE + masked write (plan step 1). The torch path below is
                # its reference.
                from tnd.kernels.v4_decode_fused import compressor_step
                for plan_g, kv_g, sc_g, sh in _row_groups(plan, kvc_raw, scc_raw, groups, spec):
                    compressor_step(comp, comp_row, plan_g, kv_g, sc_g,
                                    self.compressor.ape, self.compressor.norm.weight,
                                    self.compressor.norm.eps, freqs_cis, rd, rotate=False,
                                    shadow=sh, fp8_round=self.compressor.kv_fp8)
            else:
                for plan_g, kv_g, sc_g, sh in _row_groups(plan, kvc, scc, groups, spec):
                    ent = comp.feed_planned(comp_row, plan_g, kv_g, sc_g,
                                            self.compressor.ape, shadow=sh)
                    # Normalise, rotate and store for EVERY row, then let the
                    # write mask decide. Asking the host "did anyone close?"
                    # costs a sync to skip work that is a masked store either
                    # way. Entry j STANDS FOR token j*ratio, so that is the
                    # position its rotary comes from -- the same strided slice
                    # prefill takes. Using the closing position would rotate
                    # every entry to the moment it happened to close.
                    fe = freqs_cis[plan_g["j"] * self.compress_ratio].unsqueeze(1)
                    e = self.compressor.finish_entry(ent, fe, x.dtype)
                    comp.write_planned(comp_row, plan_g, e.reshape(kv_g.shape[0], -1))

        _s_kv.__exit__(None, None, None)
        # THE LIGHTNING INDEXER, in decode. The reference runs it on every CSA
        # layer at every position: its own compressor closes an entry on the
        # same window boundaries as the attention compressor, and the scores
        # are taken over every entry that exists so far, INCLUDING one closed
        # at this step (model.py:495 then :420, `end_pos // ratio`). Its state
        # is fed every step; the selection only changes the answer once there
        # are more entries than `index_topk`, so scoring waits for that.
        _r_comp.__exit__(None, None, None)
        _r_idx = region("attn: indexer feed + select"); _r_idx.__enter__()
        idx_sel = None
        sel_flat = False             # idx_sel holds the split kernel's int32 flat ids (R2)
        with _on_stream(side_idx):
            if icomp is None and self.indexer is not None and comp is not None:
                # No registered indexer arena (a standalone rig): the CSA
                # compressor's own lane, created on this first write. The runner
                # registers the cache-bound lane as `comps["index"]` up front.
                icomp = comp.require_indexer_lane(self.indexer.head_dim)
            if self.indexer is not None and icomp is not None and comp is not None:
                if iplan is None:
                    # The stack plans a registered lane once per step; a direct
                    # caller passing only `plan` gets the lane planned here, ONCE
                    # per step, memoized on the KV plan every CSA layer shares.
                    iplan = plan.get("_lane_plan")
                    if iplan is None:
                        iplan = icomp.plan(block_table, positions)
                        plan["_lane_plan"] = iplan
                ic = self.indexer.compressor
                if not early_i:
                    kvi_raw = _proj("i_wkv", ic.wkv)
                    sci_raw = _proj("i_wgate", ic.wgate)
                fused_i = chunk_start is None and _fused_ok(ic)
                if not fused_i:
                    kvi, sci = kvi_raw.float(), sci_raw.float()
                if early_i:
                    pass                                    # fed on side_kv (`ev_i`)
                elif chunk_start is not None:
                    for lo, hi, p in segs:
                        self._feed_context(icomp, comp_row, block_table[lo], p,
                                           kvi_raw[lo:hi], sci_raw[lo:hi],
                                           ic, self.indexer.finish_entry,
                                           freqs_cis, x.dtype, pooled_ctx)
                elif fused_i:
                    from tnd.kernels.v4_decode_fused import compressor_step
                    from tnd.models.deepseek_v4_compressor import FP4_BLOCK
                    for plan_g, kv_g, sc_g, sh in _row_groups(iplan, kvi_raw, sci_raw, groups, spec):
                        compressor_step(icomp, comp_row, plan_g, kv_g, sc_g, ic.ape,
                                        ic.norm.weight, ic.norm.eps, freqs_cis, rd, rotate=True,
                                        fp4_block=FP4_BLOCK, shadow=sh)
                else:
                    for plan_g, kv_g, sc_g, sh in _row_groups(iplan, kvi, sci, groups, spec):
                        ent_i = icomp.feed_planned(comp_row, plan_g, kv_g, sc_g, ic.ape, shadow=sh)
                        fe = freqs_cis[plan_g["j"] * self.compress_ratio].unsqueeze(1)
                        e_i = self.indexer.finish_entry(ent_i, fe, x.dtype)
                        icomp.write_planned(comp_row, plan_g, e_i.reshape(kv_g.shape[0], -1))
                # Score only when some sequence can hold more entries than
                # index_topk. `select` is the caller's host bool (from the runner's
                # max_seq_len, no device read); None falls back to the plan's
                # `n_real_max`, a host int the plan already paid for. `Kc` may be
                # the static pad width and says nothing.
                need = (select if select is not None
                        else (iplan["n_real_max"] is not None
                              and iplan["n_real_max"] > self.indexer.index_topk))
                if need:
                    from tnd.dsa_index import _index_kernel_on, select_blocks_decode_chunked
                    # one launch after wq_b on CUDA (`index_query_rows`, DEC-1 R1); the
                    # torch chain gathers its own f_tok from `positions`. First: it
                    # reads qr only, so it runs while side_kv feeds the lane.
                    hw = None
                    if hw_fold:
                        # [B, 1, H, di] and the head weights [B, 1, H] fp32 from one launch
                        hw_raw, hw_ev = ((hw_pre, ev_hw) if hw_pre is not None
                                         else (self.indexer.weights_proj(x), None))
                        q_i, hw = self.indexer.decode_query(qr.reshape(B, 1, -1), f_tok,
                                                            freqs_cis, positions, qr_mx=idx_qr_mx,
                                                            hw_raw=hw_raw, hw_event=hw_ev)
                    else:
                        q_i = self.indexer.decode_query(qr.reshape(B, 1, -1), f_tok,
                                                        freqs_cis, positions,
                                                        mx4=dg_idx,    # [B, 1, H, di]; MXFP4 pair on DeepGEMM
                                                        qr_mx=idx_qr_mx)
                    if ev_i is not None:
                        torch.cuda.current_stream().wait_event(ev_i)   # the lane holds this step's entry
                    # KEY-COVERAGE REFUSAL. Selection past index_topk DROPS
                    # entries, so every closed block it scores must hold persisted
                    # indexer keys. A block filled without the indexer write path
                    # (a prefix injected by another writer) has none -- scoring it
                    # would rank garbage silently, so refuse. Per BLOCK, on the
                    # lane's own coverage bits, memoized in the plan: once per
                    # step, not once per CSA layer. An eager step raises here from
                    # a host read. A graph-safe step (static lane width, no
                    # `n_real_max`) cannot read the host, so it counts the same
                    # blocks on the device and the runner raises one step later.
                    if iplan.get("n_real_max") is None:
                        if not plan.get("idx_faults_noted"):
                            icomp.note_select_faults(iplan)
                            plan["idx_faults_noted"] = True
                    else:
                        # memo on the KV plan: shared by every CSA layer of the step
                        n_missing = plan.get("idx_cov_missing")
                        if n_missing is None:
                            miss = iplan["ent_valid"] & ~icomp.keyed(iplan["ent_blocks"])
                            n_missing = int(miss.sum())
                            plan["idx_cov_missing"] = n_missing
                        if n_missing:
                            n_valid = int(iplan["ent_valid"].sum())    # paid only on the path that raises
                            raise NotImplementedError(
                                f"decode reached {iplan['n_real_max']} compressed "
                                f"blocks, past index_topk={self.indexer.index_topk}, "
                                f"but {n_missing} of {n_valid} closed blocks have no "
                                f"persisted indexer keys (this sequence's history was "
                                f"written without running the indexer write path)")
                    if hw is not None:
                        pass                                  # from the query's launch
                    elif hw_pre is not None:
                        torch.cuda.current_stream().wait_event(ev_hw)
                        hw = hw_pre
                    else:
                        # the joint GEMM's i_wproj columns (after `ev_i`: they may be on
                        # side_kv), else the indexer's own GEMM
                        hw = self._head_weights(x, proj)                  # [B, 1, H]
                        if not dg_idx:
                            hw = hw.float()
                    if segs is not None and iplan["Kc"]:
                        # Each segment is ONE sequence: its rows read the same entry
                        # order, so its keys are gathered once, [Kc, di], not once
                        # per row (Phase 3a of V4 long-prompt parity).
                        # A chunk may carry several sequences (`chunk_segments`), and
                        # their block tables differ, so each segment's keys come
                        # from its own first row -- never from row 0 for all.
                        parts = []
                        for lo, hi, _p in segs:
                            keys = icomp.entries[comp_row, iplan["ent_blocks"][lo],
                                                 iplan["ent_offs"][lo]]
                            parts.append(self.indexer.select_shared_keys(
                                q_i[lo:hi], keys, hw[lo:hi], iplan["ent_valid"][lo:hi]))
                        idx_sel = parts[0] if len(parts) == 1 else torch.cat(parts, 0)
                        if rows is not None:
                            idx_sel = idx_sel[L]
                    elif dg_idx:
                        # DECODE rows on DeepGEMM's paged logits over the lane's MXFP4
                        # pages: the kernel walks the block table itself (no flat-id
                        # list), and the top-k writes the split kernel's int32 flat ids
                        # (`tnd.kernels.v4_index_dg.select_decode`). Static shapes, no
                        # host read: the captured selecting step replays it.
                        from tnd.kernels.v4_index_dg import select_decode
                        sel_flat = True
                        qc, qs = q_i
                        idx_sel = select_decode(
                            qc[L], qs[L], hw.reshape(B, -1)[L], icomp, comp_row, iplan,
                            block_table, L, self.indexer.index_topk,
                            (block_table[L], comp.ratio, comp.block_size, comp.entries_per_block))
                    elif _index_kernel_on() and iplan["Kc"]:
                        # DECODE rows, each with its own entry list: score straight
                        # off the arena by flat id -- no [B, Kc, d] gather, no
                        # [B, H, Kc] temporary (V4 long-prompt
                        # lever 2). Static shapes, no host read: the
                        # captured selecting step replays it. The CPU runs the
                        # kernel's torch twin.
                        # Feeding the split kernel, the selection comes back as its
                        # int32 flat ids into THIS layer's attention arena (`comp`'s
                        # geometry, not the lane's): no `selected_flat_ids`, where or
                        # cast below (DEC-1 R2). Every other route keeps entry numbers.
                        # TND_V4_SELECT_FUSED=0 (#872's flag) turns it off
                        # (`select_key_decode_on`).
                        from tnd.dsa_index import select_blocks_decode_gathered, select_key_decode_on
                        flat_ids, _ = icomp.planned_flat_ids(iplan, masked=False)
                        sel_flat = use_split_kernel(q) and select_key_decode_on()
                        # a packed lane (MXFP4 keys): the score kernel reads the pages
                        # in place (`keys_for_ids`, the packed-lane read)
                        tab_i, ids_i = icomp.keys_for_ids(comp_row, flat_ids[L])
                        idx_sel = select_blocks_decode_gathered(
                            q_i[L], tab_i, ids_i, iplan["ent_valid"][L],
                            hw[L], self.indexer.index_topk,
                            flat_of=((block_table[L], comp.ratio, comp.block_size, comp.entries_per_block)
                                     if sel_flat else None),
                            reduce=self.indexer.reduce,
                            n_vis=iplan["n_comp"][L] if iplan.get("n_comp") is not None else None)
                    else:
                        ients = icomp.read_planned(comp_row, iplan)[L]    # [B, Kc_all, di]
                        # Chunked over B: this call used to bypass build_dsa_index's
                        # allocation cap and materialised ~24 GB of fp32 per CSA
                        # layer on a 2,048-row chunk at 60k context (Phase 1a).
                        idx_sel = select_blocks_decode_chunked(
                            q_i[L], ients, hw[L], iplan["ent_valid"][L], self.indexer.index_topk,
                            reduce=self.indexer.reduce)
        if side_idx is not None:
            torch.cuda.current_stream().wait_stream(side_idx)   # the join
        if side_kv is not None:
            torch.cuda.current_stream().wait_stream(side_kv)

        _r_idx.__exit__(None, None, None)
        _r_att = region("attn: ids + kernel"); _r_att.__enter__()
        # `positions.max()` is a sync, so only pay it on the path that refuses.
        if (self.compress_ratio and comp is None
                and int(positions.max()) >= self.window_size):
            raise NotImplementedError(
                f"position {int(positions.max())} exceeds window_size "
                f"{self.window_size} on a ratio-{self.compress_ratio} layer and "
                f"no compressor was passed. Up to the window the sliding window "
                f"IS the full history and this path is exact; beyond it the "
                f"layer must also attend its compressed blocks. Attending a "
                f"truncated context instead would quietly change the model.")

        if win_plan is None:
            win_plan = window.plan_window(block_table, positions,
                                          self.window_size)
        wslots, wvalid = win_plan[0], win_plan[1]
        # The stack may hand over the masked list (slots with -1 for padding)
        # built once per step; otherwise build it here.
        widx = win_plan[2] if len(win_plan) > 2 else None
        if rows is not None:
            # DPA: from here on, the rank's rows only
            wslots, wvalid = wslots[L], wvalid[L]
            widx = widx[L] if widx is not None else None
            positions, block_table, q = positions[L], block_table[L], q[L]
            f_tok = f_tok[L] if f_tok is not None else None
            B = L.stop - L.start
        if keep is not None:
            # M1b: every row's kv is written above; attend the kept rows only
            wslots, wvalid, widx, positions, block_table, q, f_tok = _attend_rows(
                keep, wslots, wvalid, widx, positions, block_table, q, f_tok)
            B = keep.shape[0]
        ent_ids = ent_valid = None
        idx2_ready = None
        from_plan = False            # idx2 is the plan's masked list (memo key below)
        if self.compress_ratio and comp is not None:
            # Attending EVERY compressed block is exactly what top-k returns
            # while the real entry count <= index_topk, so the indexer is a
            # no-op there and `idx_sel` stays None. Past that the indexer has
            # selected above, or -- with no indexer arena -- the layer would
            # attend a TRUNCATED history (the static pad keeps the first
            # `kmax_comp` entries and drops the rest), so it refuses. Both
            # counts are host ints the plan already paid for: no new sync.
            n_real = plan["n_real_max"]                # None on a graph-safe plan
            if (self.indexer is not None and idx_sel is None
                    and n_real is not None and n_real > self.indexer.index_topk):
                raise NotImplementedError(
                    f"decode reached {n_real} compressed blocks, past "
                    f"index_topk={self.indexer.index_topk}, and no indexer "
                    f"arena (`icomp`) was passed. Below that, attending every "
                    f"block IS the top-k answer; above it the lightning indexer "
                    f"has to select, and it needs its arena.")
            # Entry ids, FLAT into this layer's arena: the SELECTED entries past
            # index_topk ([B, index_topk]), else the planned (padded) ones --
            # the same static width, so the cache layout never changes.
            if sel_flat:
                ent_ids = idx2_ready = idx_sel
            elif idx_sel is not None:
                ent_ids, ent_valid = comp.selected_flat_ids(block_table, idx_sel)
            else:
                ent_ids, ent_valid = comp.planned_flat_ids(plan)
                idx2_ready = plan.get("flat_ids_masked")
                from_plan = idx2_ready is not None
                if rows is not None:
                    ent_ids, ent_valid = ent_ids[L], ent_valid[L]
                    idx2_ready = idx2_ready[L] if idx2_ready is not None else None

        split = use_split_kernel(q)
        if split:
            # ONE KERNEL, READING THE ARENAS IN PLACE: no window gather, no entry
            # gather, no concatenation, no second gather inside attention. The
            # window arena and the entry arena are the two tables; the planned
            # slots and the flat entry ids are the two index lists.
            from tnd.kernels import v4_fi_sparse_decode as fi_dec
            from tnd.kernels.v4_sparse_attn_split import sparse_attn_2src
            idx1 = (widx if widx is not None
                    else torch.where(wvalid, wslots, torch.full_like(wslots, -1)))
            tab2 = idx2 = None
            t1_page = t2_page = page_rope = 0
            from_plan_page = False
            if ent_ids is not None and ent_ids.shape[-1]:
                tab2 = comp.entries_flat(comp_row)
                idx2 = (idx2_ready if idx2_ready is not None
                        else torch.where(ent_valid, ent_ids, torch.full_like(ent_ids, -1)))
                if getattr(comp, "packed", None) is not None:
                    # entries in FP8 pages: read in place (`sparse_attn_2src`) or via the
                    # FlashInfer selected-entry unpack bridge (`decode_fp8_page`); any
                    # format without a page table is unpacked into a dense table
                    pt2 = comp.page_table(comp_row, dtype=q.dtype)
                    if pt2 is not None:
                        tab2, t2_page, page_rope = pt2
                        from_plan_page = from_plan
                    else:
                        tab2, idx2 = comp.keys_for_ids(comp_row, idx2)
                    from_plan = False
            # The window arena may be fp8 (payload + E8M0 scale + bf16 rotated
            # tail); the kernel dequantises each tile in-register. Table 2, the
            # compressed entries, is bf16 either way.
            wfp8 = bool(getattr(window, "fp8", False))
        win_page = getattr(window, "page", None) is not None
        if (split and (idx2 is None or getattr(comp, "packed", None) is None) and not win_page
                and fi_dec.supported(q, window, self.window_size)
                and fi_dec.use_fi(B, q.shape[-2])):
            # FlashInfer's TRT-LLM-gen sparse MLA decode on the same arenas, where
            # `fi_dec.calibrate` measured it faster at load. Its one index table
            # (window ids, then the left-packed entry ids) is the same for every
            # layer that attends the planned entries or the window alone, so it is
            # built once per step and kept with that step's plan.
            memo, key = None, None
            if idx2 is None and len(win_plan) > 3:
                memo, key = win_plan[3], "fi_table"
            elif idx2 is not None and from_plan:
                memo, key = plan, ("fi_table", self.window_size)
            table = memo.get(key) if memo is not None else None
            if table is None:
                table = fi_dec.index_table(idx1, idx2)
                if memo is not None:
                    memo[key] = table
            o = fi_dec.decode(q, window.pool[self.layer_id], tab2, table,
                              self._sink_f32(), self.softmax_scale)
        elif (split and t2_page > 0 and idx2 is not None and not win_page
              and fi_dec.supported(q, window, self.window_size)
              and fi_dec.use_fi_page(B, q.shape[-2], idx2.shape[-1], device=q.device)):
            # FlashInfer selected-entry FP8-page decode bridge: unpack only the B * K
            # selected entries into the family's pre-allocated bf16 scratch, remap
            # valid ids to [0..B*K-1], and launch TRT-LLM-gen sparse MLA decode.
            memo, key = None, None
            if from_plan_page:
                memo, key = plan, ("fi_table_remap", self.window_size)
            table = memo.get(key) if memo is not None else None
            if table is None:
                table = fi_dec.index_table(idx1, idx2, remap=True)
                if memo is not None:
                    memo[key] = table
            o = fi_dec.decode_fp8_page(q, window.pool[self.layer_id], tab2, idx1, idx2,
                                       t2_page, page_rope, self._sink_f32(),
                                       self.softmax_scale, table=table)
        elif split:
            # FP8 window pages: read in place (`page_table`,
            # the packed-lane read), else unpacked by `table_for`
            pt1 = window.page_table(self.layer_id, page_rope, dtype=q.dtype)
            if pt1 is not None:
                tab1, t1_page, page_rope = pt1
            else:
                tab1, idx1 = window.table_for(self.layer_id, idx1)
            o = sparse_attn_2src(
                q[:, 0], tab1, idx1, tab2, idx2,
                self.attn_sink, self.softmax_scale,
                t1_scale=window.scale[self.layer_id] if wfp8 else None,
                t1_rope=window.rope[self.layer_id] if wfp8 else None,
                t1_rope_dim=getattr(window, "rope_dim", 0),
                t1_scale_block=getattr(window, "scale_block", 64),
                t1_page=t1_page, t2_page=t2_page, page_rope=page_rope).unsqueeze(1)
        else:
            cache = window.read_planned(self.layer_id, wslots, wvalid)
            valid = wvalid
            if ent_ids is not None:
                # UNCONDITIONAL cat: with kmax_comp set the gather is padded to
                # a static shape (padding masked off); with Kc == 0 the cat is a
                # 0-wide no-op. A guard would reintroduce the per-step shape
                # change that CUDA-graph capture cannot replay.
                ent = comp.read_flat(comp_row, ent_ids, ent_valid)
                cache = torch.cat([cache, ent.to(cache.dtype)], dim=1)
                valid = torch.cat([valid, ent_valid], dim=1)
            K = cache.shape[1]
            cache = cache.to(q.dtype)
            ar = torch.arange(K, device=dev).view(1, K).expand(B, K)
            idxs = torch.where(valid, ar, torch.full_like(ar, -1)).unsqueeze(1)
            # check=False: `idxs` IS `arange(cache.shape[1])` masked to -1 three
            # lines up, so the bounds check can only confirm what was just built
            # -- at two device->host reads per layer.
            o = sparse_attn(q, cache, self.attn_sink, idxs.to(torch.int64),
                            self.softmax_scale, check=False)
        _r_att.__exit__(None, None, None)
        with region("attn: o path (derotate, wo_a einsum, wo_b)"):
            fp8 = getattr(self, "wo_a_fp8", False)
            if fp8 and o.is_cuda and o.dtype == torch.bfloat16:
                # TND_V4_WO_A=deepgemm (see `_o_proj_fp8`)
                y = self._o_proj_fp8(o.reshape(B, self.n_heads, self.head_dim), freqs_cis, positions)
                return self.wo_b(y.view(B, 1, -1))
            wo_a = (self.wo_a.dequantised(o.dtype if fused_o else torch.float32) if fp8
                    else self.wo_a.weight).view(self.n_groups, self.o_lora_rank, -1)
            if fused_o:
                from tnd.kernels.v4_decode_fused import heads_rope
                # De-rotate in one launch, then the group einsum in bf16 -- the
                # reference's own dtype (`torch.einsum("bsgd,grd->bsgr", o, wo_a)`
                # on bf16 tensors). The fp32 form below converted the 33.5 M
                # weights of `wo_a` to fp32 on every call: 10.5 ms of a batch-32 step.
                o = heads_rope(o.reshape(B, self.n_heads, self.head_dim), freqs_cis,
                               positions, rd, inverse=True)
                og = o.reshape(B, self.n_groups, -1).transpose(0, 1)          # [G, B, d]
                y = torch.bmm(og, wo_a.transpose(1, 2))                       # [G, B, r]
                out = _o_out(self, self.wo_b(y.transpose(0, 1).reshape(B, 1, -1)))
                return out[:0] if empty else out
            o = torch.cat([o[..., :-rd],
                           apply_rotary_emb(o[..., -rd:], f_tok, inverse=True)], dim=-1)
            o = o.reshape(B, 1, self.n_groups, -1)
            o = torch.einsum("bsgd,grd->bsgr", o.float(), wo_a.float()).to(x.dtype)
            out = _o_out(self, self.wo_b(o.flatten(2)))
            return out[:0] if empty else out
    def _sink_f32(self) -> torch.Tensor:
        """``attn_sink`` in fp32, as FlashInfer's decode kernel takes it: cast once and
        kept, keyed on the tensor's storage and version, instead of one cast launch per
        layer and step (43 a step, ~1.9 us each at 128 rows on B300, on the main
        stream). A cast made inside a CUDA-graph capture is not kept: its value exists
        only once the graph replays."""
        s = self.attn_sink
        if s.dtype == torch.float32:
            return s
        try:
            key = (s.data_ptr(), s._version)
        except RuntimeError:                 # an inference tensor keeps no version
            key = (s.data_ptr(), None)
        c = getattr(self, "_sink_f32_memo", None)
        if c is not None and c[0] == key:
            return c[1]
        f = s.float()
        if not (s.is_cuda and torch.cuda.is_current_stream_capturing()):
            self._sink_f32_memo = (key, f)
        return f

    def _feed_context(self, arena, comp_row: int, brow: torch.Tensor, p: int,
                      kv_raw: torch.Tensor, sc_raw: torch.Tensor, module, finish,
                      freqs_cis: torch.Tensor, dtype: torch.dtype,
                      pooled: bool, p_dev: torch.Tensor | None = None,
                      cache: dict | None = None, n_dev: torch.Tensor | None = None) -> None:
        """Feed ONE sequence's mid-sequence chunk (tokens ``p ..``) into one
        compressor arena, and store the entries it closes.

        ``module`` is the compressor that owns ``ape`` (the attention's, or the
        indexer's own) and ``finish`` its entry finisher. ``pooled`` False is
        `feed_chunk`, entry by entry -- the reference. ``pooled`` True is
        `feed_chunk_pooled`, the same arena state in one pass, or the fused
        prefill kernel when the chunk starts on a block boundary
        (`_feed_context_fused`). Entry j STANDS FOR token j*ratio, so its rotary
        comes from there (the same strided slice prefill takes).

        ``TND_V4_FEED_FUSED=1`` (off by default, the fused V4 feed)
        on bf16 CUDA tensors: ONE launch feeds, finishes and stores everything
        (`kernels/v4_compress_prefill.compressor_feed`), for any start, eager or
        captured (``p_dev``). It takes precedence over ``pooled``. ``cache``: the
        chunk's addressing dict (`_chunk_attend`), where the kernel's device
        start/length pair is built once per chunk instead of once per layer.
        ``n_dev``: a padded captured chunk's real row count (device); only the fused
        feed takes it -- it feeds rows ``0 .. n - 1`` and never the pads.
        """
        from tnd.kernels import v4_compress_prefill as _cp
        if (_cp.feed_fused_on()
                and _cp.feed_fused_ok(arena, module, kv_raw, dtype)):
            s = int(kv_raw.shape[0])
            if (p + s - 1) // arena.block_size >= brow.numel():
                raise IndexError(
                    f"position {p + s - 1} needs block index {(p + s - 1) // arena.block_size} "
                    f"but the block table row has {brow.numel()} entries")
            seg = cache.get(("feed_seg", s)) if cache is not None else None
            if seg is None:
                seg = _cp.feed_segments(p, s, brow, p_dev, n_dev)
                if cache is not None:
                    cache[("feed_seg", s)] = seg
            plane_of = getattr(arena, "plane_of", None)
            kw = {}
            if plane_of is not None:
                rkey = ("feed_rbt", id(brow), id(plane_of), int(arena.ring_trash))
                rbt = cache.get(rkey) if cache is not None else None
                if rbt is None:
                    rbt = _cp.ring_table_for(arena, brow)
                    if cache is not None:
                        cache[rkey] = rbt
                kw["ring_block_table"] = rbt
            from tnd.models.deepseek_v4_compressor import FP4_BLOCK
            _cp.compressor_feed(arena, comp_row, brow, seg[0], seg[1], kv_raw, sc_raw,
                                module.ape, module.norm.weight, module.norm.eps, freqs_cis,
                                module.rope_head_dim, module.rotate, FP4_BLOCK,
                                fp8_round=bool(getattr(module, "kv_fp8", False)), **kw)
            return
        if n_dev is not None:
            raise ValueError("a padded captured chunk needs the fused compressor feed "
                             "(`_ChunkGraphs.any_start`): the torch feeds would feed its pads")
        if p_dev is not None:
            # captured chunk (`_ChunkGraphs`): the batched feed, indices from p_dev
            js, ent = arena.feed_chunk(comp_row, brow, p, kv_raw.float(), sc_raw.float(),
                                       module.ape, p_dev=p_dev)
        else:
            if pooled and self._feed_context_fused(arena, comp_row, brow, p, kv_raw,
                                                   sc_raw, module, finish, freqs_cis,
                                                   dtype):
                return
            feed = arena.feed_chunk_pooled if pooled else arena.feed_chunk
            js, ent = feed(comp_row, brow, p, kv_raw.float(), sc_raw.float(), module.ape)
        if js.numel():
            fe = freqs_cis[js * self.compress_ratio].unsqueeze(1)
            e = finish(ent, fe, dtype)
            # every entry the chunk closes is < (p + s) // ratio: bound on host
            arena.write_entries_at(comp_row, brow, js, e.reshape(js.numel(), -1),
                                   max_entry=(p + int(kv_raw.shape[0])) // arena.ratio - 1)

    def _feed_context_fused(self, arena, comp_row: int, brow: torch.Tensor, p: int,
                            kv_raw: torch.Tensor, sc_raw: torch.Tensor, module,
                            finish, freqs_cis: torch.Tensor,
                            dtype: torch.dtype) -> bool:
        """The fused prefill kernel (`kernels/v4_compress_prefill`) on a chunk
        that starts on a BLOCK boundary. Returns False, having touched nothing,
        when it does not apply; the caller then runs the torch form.

        The kernel pools a sequence that starts at 0, so it is handed the
        chunk's own view of the world: the block table from the chunk's first
        block and the RoPE table from position ``p``. A block-aligned start
        makes every local index -- entry, block, slot in the block, `ape` slot
        -- equal to the absolute one minus a whole number of blocks.

        The one thing the kernel cannot see is the ratio-4 entry that straddles
        ``p``: it holds the previous window's first-half dims in the open
        accumulator. `close_straddling_entry` closes that accumulator first
        (it carries the ring into the chunk's first block, which the kernel's
        seeds then overwrite where they apply), and its finished entry
        replaces the one the kernel stored for local entry 0.
        """
        from tnd.models.deepseek_v4_compressor import _fused_prefill_comp_ok
        r, s = arena.ratio, int(kv_raw.shape[0])
        if (p % arena.block_size
                or (arena.overlap and s < r)
                or not _fused_prefill_comp_ok(kv_raw, arena, module)):
            return False
        raw0 = None
        if arena.overlap:
            raw0 = arena.close_straddling_entry(comp_row, brow, p, kv_raw[:r].float(),
                                                sc_raw[:r].float(), module.ape)
        module.prefill_into_arena(None, freqs_cis[p:], arena, comp_row,
                                  brow[p // arena.block_size:], None,
                                  kv=kv_raw.unsqueeze(0), score=sc_raw.unsqueeze(0))
        if raw0 is not None:
            j0 = torch.full((1,), p // r, dtype=torch.long, device=kv_raw.device)
            fe = freqs_cis[j0 * self.compress_ratio].unsqueeze(1)
            e0 = finish(raw0.view(1, -1), fe, dtype)
            arena.write_entries_at(comp_row, brow, j0, e0.reshape(1, -1))
        return True

    # ---- decode --------------------------------------------------------------

    def decode_step(self, x: torch.Tensor, freqs_cis: torch.Tensor,
                    lstate, pos: int, rows: tuple[int, int] | None = None) -> torch.Tensor:
        """One token. ``x`` is ``[b, 1, dim]``; returns ``[b, 1, dim]``.

        ``rows``: this rank's ``[lo, hi)`` of the b rows under data-parallel
        attention (as `decode_step_paged`); returns ``[hi - lo, 1, dim]``.

        Not `forward` with seqlen=1: the index space differs. Here window ids are
        RING SLOTS into a persistent buffer and compressed ids start at
        ``window_size``, whereas prefill's window ids are raw token positions and
        compressed ids start at ``seqlen``. Reusing the prefill offset reads
        window KV as if it were compressed -- finite, plausible, wrong.
        """
        from tnd.dsa_index import build_dsa_index, window_slot_idxs
        from tnd.kernels.v4_compress import compress_decode_step

        b = x.shape[0]
        rd = self.rope_head_dim
        f_tok = freqs_cis[pos:pos + 1]

        qr = self._norm(self.wq_a(x), self.q_norm_weight)
        q = self.wq_b(qr).unflatten(-1, (self.n_heads, self.head_dim))
        q = rms_normalize(q, self.eps)
        q = torch.cat([q[..., :-rd],
                       apply_rotary_emb(q[..., -rd:], f_tok)], dim=-1)

        kv = self._norm(self.wkv(x), self.kv_norm_weight)
        kv = torch.cat([kv[..., :-rd],
                        apply_rotary_emb(kv[..., -rd:], f_tok)], dim=-1)
        if self.kv_fp8:
            kv = self._round_kv(kv)
        lstate.write_window(pos, kv.squeeze(1))

        # Advance the compressor. It emits an entry only on a window boundary --
        # most steps return None, which is normal, not a failure.
        if self.compressor is not None:
            kvc = self.compressor.wkv(x).float()
            scc = self.compressor.wgate(x).float()
            entry = compress_decode_step(lstate.comp_state, kvc, scc,
                                         self.compressor.ape, pos)
            if entry is not None:
                e = self.compressor.norm(entry.to(x.dtype))
                fe = freqs_cis[pos + 1 - self.compress_ratio].unsqueeze(0)
                e = torch.cat([e[..., :-rd],
                               apply_rotary_emb(e[..., -rd:], fe)], dim=-1)
                if self.compressor.kv_fp8:
                    # the rounding `finish_entry` and the prefill (`_pool`) apply
                    e = self.compressor._round_entry(e)
                lstate.append_compressed(e)

        cache = lstate.cache()
        win = window_slot_idxs(self.window_size, 1, pos, device=x.device)
        win = win.view(1, 1, -1).expand(b, 1, -1).clone()
        if pos < self.window_size - 1:
            # The ring has not wrapped, so slots past `pos` hold nothing yet.
            # They must stay -1: attending them would read zeros as real KV.
            win = torch.where(win > pos, torch.full_like(win, -1), win)
        idxs = win

        if self.compress_ratio and lstate.n_compressed > 0:
            nb = lstate.n_compressed
            # Compressed ids sit AFTER the window in the decode buffer.
            # Attending EVERY compressed block is exactly what top-k returns while
            # nb <= index_topk, so the indexer is a no-op here and skipping it costs
            # nothing. Beyond that it is NOT a no-op: the indexer would drop blocks
            # and this keeps them, so CSA would attend more context than the model
            # was trained on. Refuse rather than degrade silently.
            if self.indexer is not None and nb > self.indexer.index_topk:
                raise NotImplementedError(
                    f'decode reached {nb} compressed blocks, past index_topk='
                    f'{self.indexer.index_topk}. Below that, attending every block IS '
                    f'the top-k answer; above it the lightning indexer has to run, and '
                    f'wiring it into the decode path is not done.')
            comp = (torch.arange(nb, device=x.device) + self.window_size)
            comp = comp.view(1, 1, nb).expand(b, 1, nb)
            idxs = torch.cat([idxs, comp], dim=-1)

        empty = False
        if rows is not None:
            lo, hi = rows
            empty = hi == lo
            if empty:
                lo, hi = 0, 1
            q, cache, idxs = q[lo:hi], cache[lo:hi], idxs[lo:hi]
            b = hi - lo
        o = sparse_attn(q, cache, self.attn_sink, idxs.to(torch.int64),
                        self.softmax_scale)
        o = torch.cat([o[..., :-rd],
                       apply_rotary_emb(o[..., -rd:], f_tok, inverse=True)], dim=-1)
        o = o.reshape(b, 1, self.n_groups, -1)
        wo_a = self._wo_a_grouped(torch.float32)
        o = torch.einsum("bsgd,grd->bsgr", o.float(), wo_a.float()).to(x.dtype)
        out = _o_out(self, self.wo_b(o.flatten(2)))
        return out[:0] if empty else out
    # ---- forward ----------------------------------------------------------

    def forward(self, x: torch.Tensor, freqs_cis: torch.Tensor,
                kv_compressed: torch.Tensor | None = None,
                compress_idxs: torch.Tensor | None = None,
                start_pos: int = 0, paged: dict | None = None,
                rows: tuple[int, int] | None = None) -> torch.Tensor:
        """Prefill-shaped forward (``start_pos == 0``).

        ``rows`` (data-parallel attention, step A1 of the V4 TP work):
        this rank's ``[lo, hi)`` of the ``b * s`` flat rows. The kv path, the
        window write, the compressor feeds and the indexer's keys run on EVERY
        row (each rank's arenas hold the whole batch); the query, the index
        lists, the attention launch and the o path run on these rows only, and
        the layer returns ``[1, hi - lo, dim]`` (``[1, 0, dim]`` for an empty
        span). None: every row, ``[b, s, dim]`` out.

        Args:
            x: ``[b, s, dim]``
            freqs_cis: ``[s, rope_head_dim/2]`` complex, for THIS layer's RoPE
                table (ratio-0 layers use a different one -- see the module
                docstring).
            kv_compressed: ``[b, n_blocks, head_dim]`` already-compressed entries
                for this layer, or None on a ratio-0 layer.
            compress_idxs: pre-built compressed index list (from the 2e indexer on
                a CSA layer). None means "every block", the HCA path.
            start_pos: absolute position of ``x[:, 0]``.

        Returns:
            ``[b, s, dim]``
        """
        b, s, _ = x.shape
        rd = self.rope_head_dim
        # this rank's rows (DPA) -- the query-side work below is [1, n_rows, ...].
        # An EMPTY span (fewer rows than ranks) computes row 0 and returns none
        # of it: every kernel below is then launched at a shape it accepts.
        lo, hi = rows if rows is not None else (0, b * s)
        empty = hi == lo
        if empty:
            lo, hi = 0, 1
        n_rows = hi - lo
        bq, sq = (1, n_rows) if rows is not None else (b, s)
        # `freqs_cis` is the FULL per-layer table, not a pre-sliced window. Its
        # consumers need different slices of it: q/kv/o take the contiguous token
        # range [start_pos, start_pos+s), while a compressed entry takes the
        # STRIDED [:cutoff:ratio] -- entry i stands for token i*ratio. Passing a
        # pre-sliced table serves the first and silently breaks the second.
        from tnd.models.deepseek_v4_regions import region as _rg
        _r = _rg("prefill attn: q path"); _r.__enter__()
        # A captured chunk 2+ (`_ChunkGraphs`) carries its start as a device
        # tensor in `paged["p_dev"]`; `start_pos` is then only a representative
        # value for the Python-side shapes, never a position.
        p_dev = paged.get("p_dev") if paged is not None else None
        # A RAGGED forward (`V4LayerStack.prefill_ragged`): ``x`` is ``[1, T, dim]``,
        # the step's segments end to end (`RaggedStep`), one position per row.
        rg = paged.get("ragged") if paged is not None else None
        if rg is not None:
            f_tok = freqs_cis[rg.pos]
        elif p_dev is not None:
            f_tok = freqs_cis[p_dev + torch.arange(s, device=x.device)]
        else:
            f_tok = freqs_cis[start_pos:start_pos + s]
        # the rank's rows' frequencies ([n_rows, rd/2], one per row): the query's
        # RoPE and the o path's de-rotation under DPA
        f_tok_q = f_tok
        if rows is not None:
            if rg is not None:
                f_tok_q = f_tok[lo:hi]
            elif p_dev is not None:
                f_tok_q = freqs_cis[p_dev + torch.arange(lo, hi, device=x.device)]
            else:
                f_tok_q = freqs_cis[start_pos + torch.arange(lo, hi, device=x.device) % s]
        # Fused q/kv/o paths for the PAGED prefill (TND_V4_FUSED_PREFILL=1): the
        # decode kernels over the b*s prompt tokens, positions start_pos + t.
        from tnd.kernels.v4_decode_fused import prefill_fused_on
        fused_pf = (paged is not None and x.is_cuda and x.dtype == torch.bfloat16
                    and not self.kv_fp8 and prefill_fused_on())
        # chunk 2+ / a ragged step: `_chunk_attend` below
        on_chunk_road = paged is not None and (start_pos > 0 or p_dev is not None or rg is not None)
        side = side_lists = None
        if fused_pf:
            from tnd.kernels.v4_decode_fused import heads_rope, norm_rope_write, rms_weighted
            pos_flat = _row_positions(paged, start_pos, b, s, x.device)               # [b*s]

        # ONE GEMM for the projections that read x (wq_a, wkv, the compressors'
        # wkv/wgate), as the decode step does (v91): the modules' weights are row
        # slices of `_in_proj_weight`, each consumer reads its column slice.
        proj = None
        if (fused_pf and os.environ.get("TND_V4_FUSED_PREFILL_JOINT", "1") == "1"
                and not torch.is_grad_enabled()):
            proj = self._in_proj_mm(x.reshape(b * s, -1))                       # [b*s, N_total]

        def _pp(name):
            if proj is not None and name in self._in_proj_cols:
                lo, hi = self._in_proj_cols[name]
                return proj[:, lo:hi]
            return None
        if fused_pf:
            _wq_a = _pp("wq_a")
            qr = rms_weighted(_wq_a if _wq_a is not None else self.wq_a(x).reshape(b * s, -1),
                              self.q_norm_weight, self.eps).reshape(b, s, -1)   # [b, s, r]: the indexer reads it
            if (SIDE_STREAM_LISTS and on_chunk_road and rows is None
                    and self._tp_group is None and not torch.is_grad_enabled()
                    and side_lists_on(b * s)):
                # The chunk road's lists (compressor feeds, indexer selection) need
                # x, qr and the joint projection only: build them on the side
                # stream while this stream runs wq_b, the q RoPE and the kv write.
                # Joined before the attention, below. Single GPU and EP ranks
                # only; the TP and DPA roads keep their order. A step above
                # `side_lists_on`'s rows builds them on this stream (two allocator
                # pools in a large step flush once per layer when memory runs short).
                side = _side_stream(x.device)
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    side_lists = self._road_lists(x, qr, freqs_cis, f_tok, start_pos,
                                                  paged, _pp)
            # DPA: `wq_b`, the largest GEMM of the q path, on the rank's rows only
            q_in = qr.reshape(b * s, -1)[lo:hi] if rows is not None else qr.reshape(b * s, -1)
            pos_q = pos_flat[lo:hi] if rows is not None else pos_flat
            q_raw = self.wq_b(q_in).reshape(n_rows, self.n_heads, self.head_dim)
            q_out = None
            _sc = paged.get("scratch") if paged is not None else None
            if _sc is not None and self.n_heads < 64:
                # TP: FlashMLA takes 64 heads. Rotate straight into the padded
                # buffer's first H heads (P6 of plan-2026-10-26): `pad_heads`
                # then finds the query there and copies nothing.
                from tnd.kernels import v4_flashmla_prefill as _fmla
                if _fmla.decide(q_raw)[0]:
                    q_out = _fmla.padded_query(q_raw, _sc)[:, :self.n_heads]
            q = heads_rope(q_raw, freqs_cis, pos_q, rd, self.eps, norm=True,
                           out=q_out).reshape(bq, sq, self.n_heads, self.head_dim)
            # `wq_b`'s output is dead once rotated: 1 GiB at 16,384 rows that stayed live to the
            # end of the layer, the o path included (mixed-step probe analysis)
            q_raw = None
        else:
            pos_q = None
            qr = self._norm(self.wq_a(x), self.q_norm_weight)
            q = self.wq_b(qr).unflatten(-1, (self.n_heads, self.head_dim))
        # unweighted per-head RMS, inline -- no learned scale
        if not fused_pf:
            q = rms_normalize(q, self.eps)
            q = torch.cat([q[..., :-rd],
                           apply_rotary_emb(q[..., -rd:], f_tok)], dim=-1)
            if rows is not None:
                # the torch reference computes every row's query, then keeps the
                # rank's (the GPU road slices before `wq_b` above)
                q = q.reshape(b * s, self.n_heads, self.head_dim)[lo:hi].reshape(
                    bq, sq, self.n_heads, self.head_dim)
        _r.__exit__(None, None, None); _r = _rg("prefill attn: kv path + window write"); _r.__enter__()
        if fused_pf:
            # norm + RoPE + window write in one launch; kv comes back as the table
            _wkv = _pp("wkv")
            kv = norm_rope_write(_wkv if _wkv is not None else self.wkv(x).reshape(b * s, -1),
                                 self.kv_norm_weight, self.eps,
                                 freqs_cis, pos_flat, paged["window"], self.layer_id,
                                 paged["slots"].reshape(-1), rd, return_kv=True).reshape(b, s, -1)
        else:
            kv = self._norm(self.wkv(x), self.kv_norm_weight)
            kv = torch.cat([kv[..., :-rd],
                            apply_rotary_emb(kv[..., -rd:], f_tok)], dim=-1)
            if self.kv_fp8:
                kv = self._round_kv(kv)
            # An fp8 window: prefill attends `kv` as its table and writes the
            # same values below, so round-trip them here or the prompt is
            # attended in bf16 and re-attended in fp8 from the next step on.
            _pw = paged.get("window") if paged is not None else None
            if _pw is not None and getattr(_pw, "holds_fp8", getattr(_pw, "fp8", False)):
                kv = _pw.round_trip(kv)

        # PAGED PREFILL: leave the arenas exactly where a token-by-token run
        # would. One scatter for all s window latents instead of s scatters --
        # this is the whole point of batching the prefill.
        if paged is not None and not fused_pf:
            # `slots` is [s] for one sequence and [b, s] for a batched call.
            # Flattening matches `kv`'s row-major reshape; the batched arm has
            # already set pad positions to -1, which write() routes to the
            # arena's trash bin instead of a live slot.
            paged["window"].write(self.layer_id, paged["slots"].reshape(-1),
                                  kv.reshape(-1, kv.shape[-1]))

        # Prefill index space: window ids are raw token positions, compressed ids
        # start at seqlen.
        #
        # The compressed index region is emitted ONLY when compressed KV is
        # actually present. Emitting it regardless is an out-of-bounds gather:
        # the ids are offset past the raw KV, so with no compressed region behind
        # them they address nothing. The reference is consistent by construction
        # -- its compressor returns entries exactly when `seqlen >= ratio`, which
        # is also when `seqlen // ratio > 0` columns are generated -- but a
        # caller that has not run the compressor yet must attend the window only,
        # not index off the end.
        # Drive our own compressor when the caller did not pre-supply entries.
        # This is what makes the layer self-contained: the compressed region is
        # PRODUCED here from x, not handed in.
        if paged is not None and rows is not None and not empty:
            # F1: the list builders select for the rank's rows only (no id gather)
            paged["rows"] = (lo, hi)
        if on_chunk_road:
            # CHUNK 2+ ON THE PREFILL ROAD: the arenas already hold positions
            # < start_pos (and, since the kv path above, this chunk's window
            # rows). Attention reads them as tables; the compressor and the
            # indexer are fed the chunk as one run (`_feed_context`), exactly
            # as the decode road feeds them; selection scores one key table.
            # A ragged forward takes the same road with every segment of the
            # step at once (`_ragged_lists`).
            _r.__exit__(None, None, None); _r = _rg("prefill attn: chunk road"); _r.__enter__()
            if side is not None:
                torch.cuda.current_stream().wait_stream(side)
            o = self._chunk_attend(x, qr, q, freqs_cis, f_tok, start_pos, paged, _pp,
                                   rows=rows, lists=side_lists,
                                   o_pos=pos_q if fused_pf else None)
            q = None            # read by the attention only: free before the o path
            _r.__exit__(None, None, None); _r = _rg("prefill attn: o path"); _r.__enter__()
            out = self._o_path(o, bq, sq, fused_pf, freqs_cis,
                               pos_q if fused_pf else None, f_tok_q, x.dtype)
            _r.__exit__(None, None, None)
            return out[:, :0] if empty else out
        _r.__exit__(None, None, None); _r = _rg("prefill attn: compressor prefill"); _r.__enter__()
        if self.compress_ratio and kv_compressed is None and self.compressor is not None:
            from tnd.models.deepseek_v4_compressor import _fused_prefill_comp_ok
            if (paged is not None and paged["comp"] is not None
                    and _fused_prefill_comp_ok(x, paged["comp"], self.compressor)):
                # ONE launch per layer: pool + finish + store the entries and seed
                # the open window's accumulators (`kernels/v4_compress_prefill`).
                # The torch chain in the next branch is its reference.
                _ckv, _csc = _pp("c_wkv"), _pp("c_wgate")
                kv_compressed = self.compressor.prefill_into_arena(
                    x, freqs_cis, paged["comp"], paged["comp_row"],
                    paged.get("bt_i32", paged["block_row"]),
                    paged.get("lens_i32", paged.get("lengths")),
                    kv=_ckv.view(b, s, -1) if _ckv is not None else None,
                    score=_csc.view(b, s, -1) if _csc is not None else None)
            elif paged is not None:
                # Same pooling, but keep `kv`/`score`: the still-open windows'
                # accumulators are seeded from them, and without that the first
                # decode step after this prefill pools a partial window.
                kv_compressed, _ckv, _csc = self.compressor.prefill_parts(
                    x, freqs_cis)
                comp, row, brow = (paged["comp"], paged["comp_row"],
                                   paged["block_row"])
                if comp is not None:
                    if paged.get("lengths") is None:
                        if kv_compressed is not None:
                            comp.write_entries_prefill(
                                row, brow, kv_compressed[0].to(comp.entries.dtype))
                        comp.seed_prefill(row, brow, _ckv[0], _csc[0],
                                          self.compressor.ape, x.shape[1])
                    else:
                        # BATCHED: sequences end at different positions, so the
                        # entries stored and the open-window accumulators seeded
                        # are PER sequence, from that sequence's valid tokens
                        # only. The pooled tensor covers the PADDED sequence,
                        # but pooling is block-local -- entry j reads only
                        # tokens [j*ratio, (j+1)*ratio) -- so the first
                        # `lengths[b] // ratio` entries of row b are exactly
                        # what a serial prefill of that prompt would pool. The
                        # half-formed blocks past that boundary are never
                        # stored (sliced away here) and never indexed (masked
                        # by `lengths` in index_lists), so pad tokens cannot
                        # poison the pools.
                        bt = brow if brow.dim() == 2 else brow.unsqueeze(0)
                        L = paged["lengths"]
                        if comp.trash_block is not None:
                            # One pass for the whole batch, no host reads. The
                            # per-sequence loop below cost 2 syncs and ~15 launches
                            # per sequence per layer per arena (a 23-prompt wave:
                            # ~3,800 pipeline drains).
                            Lt = torch.as_tensor(L, device=x.device).long()
                            if kv_compressed is not None:
                                comp.write_entries_prefill_batched(
                                    row, bt, kv_compressed, Lt // self.compress_ratio)
                            comp.seed_prefill_batched(row, bt, _ckv, _csc,
                                                      self.compressor.ape, Lt)
                        else:
                            for bi in range(x.shape[0]):
                                lb = int(L[bi])
                                if kv_compressed is not None and lb:
                                    comp.write_entries_prefill(
                                        row, bt[bi],
                                        kv_compressed[bi, :lb // self.compress_ratio]
                                        .to(comp.entries.dtype))
                                comp.seed_prefill(row, bt[bi], _ckv[bi, :lb],
                                                  _csc[bi, :lb],
                                                  self.compressor.ape, lb)
            else:
                kv_compressed = self.compressor(x, freqs_cis)
            if kv_compressed is not None and self.indexer is not None \
                    and compress_idxs is None:
                # A CSA layer selects. `offset` places compressed ids after the
                # raw KV during prefill and after the window during decode.
                offset = kv.shape[1] if start_pos == 0 else self.window_size
                ipaged = None
                if paged is not None and paged.get("icomp") is None \
                        and paged.get("comp") is not None:
                    # No registered indexer arena (a standalone rig): the CSA
                    # compressor's own lane, created on this first write.
                    paged["icomp"] = paged["comp"].require_indexer_lane(
                        self.indexer.head_dim)
                if paged is not None and paged.get("icomp") is not None:
                    # Leave the indexer's arena where decode expects it.
                    ipaged = {"comp": paged["icomp"], "comp_row": paged["comp_row"],
                              "block_row": paged["block_row"],
                              "bt_i32": paged.get("bt_i32"), "lens_i32": paged.get("lens_i32")}
                    _ikv, _isc = _pp("i_wkv"), _pp("i_wgate")
                    if _ikv is not None:
                        ipaged["kv_proj"] = _ikv.reshape(b, s, -1)
                        ipaged["score_proj"] = _isc.reshape(b, s, -1)
                # The indexer opens its OWN census regions (`indexer: ...`), so
                # close this one first: a nested `record_function` charges the
                # same kernel to both and the shares stop adding up. Run
                # 40192562902 could not say how much of this region's 42.2 ms
                # the compressor owns and how much the indexer does, which is
                # the number that decides what T3/T4 shard.
                _r.__exit__(None, None, None)
                compress_idxs, _ = self.indexer(
                    x, qr, freqs_cis, offset=offset, start_pos=start_pos,
                    lengths=paged.get("lengths") if paged is not None else None,
                    paged=ipaged)
                _r = _rg("prefill attn: compressor prefill"); _r.__enter__()

        _r.__exit__(None, None, None); _r = _rg("prefill attn: index lists + kernel"); _r.__enter__()
        kv_all = kv
        have_compressed = self.compress_ratio and kv_compressed is not None \
            and kv_compressed.shape[1] > 0
        if have_compressed:
            kv_all = torch.cat([kv, kv_compressed], dim=1)
        _lists_fused = (use_split_kernel(q) and start_pos == 0 and fused_pf
                        and os.environ.get("TND_V4_FUSED_PREFILL_LISTS", "1") == "1")
        if _lists_fused:
            # ONE launch writes both flat lists for `sparse_attn_2src`
            # (`kernels/v4_index_lists.py`); `index_lists` + the where/arange
            # glue in the other branch is the reference.
            from tnd.kernels.v4_index_lists import prefill_index_lists
            kw = min(s, self.window_size)
            n_raw = kv.shape[1]
            n_c = kv_compressed.shape[1] if have_compressed else 0
            i1, i2 = prefill_index_lists(
                b, s, self.window_size, n_raw, n_c, self.compress_ratio or 1,
                (paged.get("lens_i32") if paged.get("lens_i32") is not None else paged.get("lengths"))
                if paged is not None else None,
                compress_idxs if (have_compressed and compress_idxs is not None) else None,
                n_raw, x.device)
            tab1 = kv.reshape(b * n_raw, -1)
            tab2 = kv_compressed.reshape(b * n_c, -1).to(kv.dtype) if (have_compressed and i2 is not None) else None
            if tab2 is None:
                i2 = None
            if rows is not None:
                i1 = i1[lo:hi]
                i2 = i2[lo:hi] if i2 is not None else None
        else:
            idxs = self.index_lists(s, start_pos, kv.shape[1],
                                    compress_idxs=compress_idxs,
                                    include_compressed=bool(have_compressed),
                                    device=x.device,
                                    lengths=(paged.get("lengths")
                                             if paged is not None else None))
            if idxs.dim() == 2:
                idxs = idxs.unsqueeze(0).expand(b, -1, -1)
            idxs = idxs.to(torch.int64)

        if use_split_kernel(q):
            # The same two-table kernel prefill-shaped: table 1 is the prompt's
            # raw KV, table 2 its compressed entries; the combined index list
            # splits at the window width, and the compressed ids drop the
            # `kv.shape[1]` offset that placed them after the raw KV. A batch is
            # flattened into the row axis with per-sequence table offsets.
            from tnd.kernels.v4_sparse_attn_split import sparse_attn_2src
            if not _lists_fused:
                kw = min(s, self.window_size)
                n_raw = kv.shape[1]
                arangeb = torch.arange(b, device=x.device).view(b, 1, 1)
                i1 = idxs[..., :kw]
                i1 = torch.where(i1 >= 0, i1 + arangeb * n_raw, i1).reshape(b * s, kw)
                tab1 = kv.reshape(b * n_raw, -1)
                tab2 = i2 = None
                if have_compressed and idxs.shape[-1] > kw:
                    n_c = kv_compressed.shape[1]
                    i2 = idxs[..., kw:] - n_raw
                    i2 = torch.where(i2 >= 0, i2 + arangeb * n_c, torch.full_like(i2, -1))
                    i2 = i2.reshape(b * s, -1)
                    tab2 = kv_compressed.reshape(b * n_c, -1).to(kv.dtype)
                if rows is not None:
                    i1 = i1[lo:hi]
                    i2 = i2[lo:hi] if i2 is not None else None
            # TND_V4_FLASHMLA_PREFILL=1 on a Blackwell build that carries the op:
            # FlashMLA's sparse prefill over the same tables and lists, stacked
            # into one workspace (`kernels/v4_flashmla_prefill`). Otherwise, and
            # by default, the Triton kernel.
            from tnd.kernels import v4_flashmla_prefill as _fmla
            q2 = q.reshape(bq * sq, self.n_heads, self.head_dim)
            # The workspace this road would build is the two tables stacked;
            # both row counts are shapes, so the decision is graph-safe.
            _ws_rows = tab1.shape[0] + (tab2.shape[0] if tab2 is not None else 0)
            if _fmla.enabled(q2, _ws_rows):
                # `scratch`: the step's dict (P6): the padded query is zeroed
                # once per step, not once per layer
                o = _fmla.attend_tables(q2, tab1, i1, tab2, i2, self.attn_sink, self.softmax_scale,
                                        scratch=paged.get("scratch") if paged is not None else None,
                                        rope_fp8=self._o_fp8_rope(q2, freqs_cis,
                                                                  pos_q if fused_pf else None))
                if not isinstance(o, tuple):        # else wo_a's FP8 input (`_o_fp8_rope`)
                    o = o.reshape(bq, sq, self.n_heads, self.head_dim)
            else:
                o = sparse_attn_2src(q2, tab1, i1, tab2, i2, self.attn_sink, self.softmax_scale
                                     ).reshape(bq, sq, self.n_heads, self.head_dim)
        elif rows is not None:
            # DPA on the torch road: the rank's rows may cross sequences, so the
            # batch's tables are laid end to end (raw KV of every sequence, then
            # the compressed entries) and the ids rebased onto that one table --
            # the split kernel's layout, in torch.
            n_raw = kv.shape[1]
            n_c = kv_all.shape[1] - n_raw
            arangeb = torch.arange(b, device=x.device).view(b, 1, 1)
            win = idxs < n_raw
            fl = torch.where(win, idxs + arangeb * n_raw,
                             idxs - n_raw + b * n_raw + arangeb * n_c)
            fl = torch.where(idxs >= 0, fl, torch.full_like(idxs, -1))
            fl = fl.reshape(b * s, -1)[lo:hi]
            tab = kv.reshape(b * n_raw, -1)
            if n_c:
                tab = torch.cat([tab, kv_compressed.reshape(b * n_c, -1).to(kv.dtype)], 0)
            o = sparse_attn(q, tab.unsqueeze(0), self.attn_sink, fl.unsqueeze(0),
                            self.softmax_scale)
        else:
            o = sparse_attn(q, kv_all, self.attn_sink, idxs, self.softmax_scale)
        # de-rotate: value and key are the same latent, so the output still
        # carries the key's rotation.
        q = q2 = None           # read by the attention only: free before the o path
        _r.__exit__(None, None, None); _r = _rg("prefill attn: o path"); _r.__enter__()
        _out = self._o_path(o, bq, sq, fused_pf, freqs_cis,
                            pos_q if fused_pf else None, f_tok_q, x.dtype)
        _r.__exit__(None, None, None)
        return _out[:, :0] if empty else _out

    # ---- wo_a: bf16 (default) or FP8 through DeepGEMM (TND_V4_WO_A=deepgemm) ----

    def _wo_a_grouped(self, dtype=torch.float32) -> torch.Tensor:
        """`wo_a` as ``[n_groups, o_lora_rank, in_per_group]`` for the einsum / bmm
        paths. Under ``TND_V4_WO_A=deepgemm`` the FP8 weight dequantised (exact: e4m3
        times a power of two fits bf16), so every path that does not take
        `_o_proj_fp8` -- the CPU, a non-bf16 dtype, the reference decode step --
        computes with the same weight values."""
        w = self.wo_a.dequantised(dtype) if self.wo_a_fp8 else self.wo_a.weight
        return w.view(self.n_groups, self.o_lora_rank, -1)

    def _wo_a_fp8_ok(self, o: torch.Tensor) -> bool:
        """Whether this call takes `_o_proj_fp8`: the flag, a CUDA tensor, bf16."""
        return self.wo_a_fp8 and o.is_cuda and o.dtype == torch.bfloat16

    def _o_fp8_rope(self, q2: torch.Tensor, freqs_cis, pos):
        """``(freqs_cis, pos)`` when FlashMLA's prefill should write `wo_a`'s FP8 input
        itself (``sparse_prefill(rope_fp8=)``): ``TND_V4_FLASHMLA_FP8_OUT=1``, an op built
        with the fp8 epilogue, the DeepGEMM `wo_a` route, all 64 heads on the rank and
        the rows' positions known. Else None, and `_o_proj_fp8` runs `heads_rope_fp8_dg`."""
        from tnd.kernels import v4_flashmla_prefill as _fmla
        if (pos is None or q2.shape[1] != _fmla.HEADS or not getattr(self, "wo_a_fp8", False)
                or q2.dtype != torch.bfloat16
                or os.environ.get(_fmla.ENV_FP8_OUT, "0") != "1" or not _fmla.fp8_out_built()):
            return None
        return freqs_cis, pos

    def _wo_a_dg_scale(self) -> torch.Tensor:
        """`wo_a`'s E8M0 grid in the layout ``fp8_einsum`` reads with
        ``recipe=(1, 1, 128)``: one packed UE8M0 scale per weight row and 128 inputs,
        ``[n_groups, o_lora_rank, in_per_group / 512]`` int32. Built once, eagerly,
        keyed on the grid's storage, like `Fp8BlockLinear.dg_scale`. Given the fp32
        block grid instead, ``fp8_einsum`` rebuilds this layout on every call with
        four extra kernels (~13 us on a B200; the 2026-10-26 benchmark, section 4)."""
        s = self.wo_a.scale
        key = (s.data_ptr(), s.device)
        if self._wo_a_sw_key != key:
            from tnd.kernels import deepgemm_ops as dgo
            if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                raise RuntimeError("V4Attention: wo_a's DeepGEMM scales must be built before a "
                                   "CUDA-graph capture (the runner's `_warm_wo_a` does it)")
            G, r, d = self.n_groups, self.o_lora_rank, self.wo_a.in_features
            reason = dgo.unavailable_reason(s.device)
            if not reason and (r % 128 or d % 512 or self.head_dim % 128):
                reason = (f"o_lora_rank={r} must be a multiple of 128, in_per_group={d} of 512 "
                          f"and head_dim={self.head_dim} of 128")
            if reason:
                raise RuntimeError(f"TND_V4_WO_A=deepgemm: {reason}")
            sf = dgo.e8m0_to_fp32(s).view(G, r // 128, d // 128).contiguous()
            dg = dgo._module()[0]
            self._wo_a_sw = dg.transform_sf_into_required_layout(sf, r, d, (1, 128, 128), G,
                                                                 is_sfa=False)
            self._wo_a_sw_key = key
        return self._wo_a_sw

    def _o_proj_fp8(self, o: torch.Tensor, freqs_cis: torch.Tensor,
                    positions: torch.Tensor) -> torch.Tensor:
        """``o`` ``[N, n_heads, head_dim]`` bf16, NOT yet de-rotated -> ``wo_a``'s output
        ``[N, n_groups * o_lora_rank]`` bf16. Two kernels: `heads_rope_fp8_dg` (the
        de-rotation writing e4m3 + DeepGEMM's packed scales) and ``fp8_einsum
        ("bhr,hdr->bhd")`` on the FP8 weight. The caller applies `wo_b`."""
        from tnd.kernels import deepgemm_ops as dgo
        from tnd.kernels.v4_decode_fused import heads_rope_fp8_dg
        # ``o`` may already be the pair `heads_rope_fp8_dg` returns: FlashMLA's fp8
        # epilogue wrote it (`_o_fp8_rope`), so the first kernel is skipped
        t = o[0] if isinstance(o, tuple) else o
        N = t.shape[0]
        G, r, d = self.n_groups, self.o_lora_rank, self.wo_a.in_features
        if N == 0:
            return t.new_empty(0, G * r, dtype=torch.bfloat16)
        sw = self._wo_a_dg_scale()
        q, s = o if isinstance(o, tuple) else heads_rope_fp8_dg(
            o, freqs_cis, positions, self.rope_head_dim, inverse=True)
        ld = s.stride(1)
        sa = s.as_strided((N, G, d // 512), (1, (d // 512) * ld, ld))
        z = torch.empty(N, G, r, dtype=torch.bfloat16, device=t.device)
        dgo._module()[0].fp8_einsum("bhr,hdr->bhd", (q.view(N, G, d), sa),
                                    (self.wo_a.weight_fp8.view(G, r, d), sw), z,
                                    recipe=(1, 1, 128))
        return z.view(N, G * r)

    def _o_path(self, o, b: int, s: int, fused_pf: bool, freqs_cis, pos_flat, f_tok, dtype):
        """De-rotate the attention output and project it (``wo_a`` per group,
        then ``wo_b``); the fused form is the decode kernels over ``b*s`` rows."""
        rd = self.rope_head_dim
        fp8 = getattr(self, "wo_a_fp8", False)
        if isinstance(o, tuple):
            # FlashMLA's fp8 epilogue already de-rotated and quantised (`_o_fp8_rope`)
            return self.wo_b(self._o_proj_fp8(o, freqs_cis, pos_flat).view(b, s, -1))
        if fp8 and o.is_cuda and o.dtype == torch.bfloat16:
            # TND_V4_WO_A=deepgemm: de-rotation + FP8 quantisation in one kernel, then
            # DeepGEMM's grouped FP8 GEMM; writes [b*s, G*r] directly, no transpose copy.
            y = self._o_proj_fp8(o.reshape(b * s, self.n_heads, self.head_dim), freqs_cis, pos_flat)
            return self.wo_b(y.view(b, s, -1))
        # (`_wo_a_grouped`, inlined: a stand-in `self` in the tests has no methods)
        wo_a = (self.wo_a.dequantised(o.dtype if fused_pf else torch.float32) if fp8
                else self.wo_a.weight).view(self.n_groups, self.o_lora_rank, -1)
        if fused_pf:
            from tnd.kernels.v4_decode_fused import heads_rope, heads_rope_tail_
            o = o.reshape(b * s, self.n_heads, self.head_dim)
            if o.is_contiguous():
                # The attention output is read only here: de-rotate its last rd dims
                # in place (1/8 of the bytes at 64 of 512), same values as below.
                o = heads_rope_tail_(o, freqs_cis, pos_flat, rd, inverse=True)
            else:
                # TP: the first H heads of FlashMLA's 64-head output; the copy into
                # a contiguous o keeps the wo_a bmm's operand layout as it was
                o = heads_rope(o, freqs_cis, pos_flat, rd, inverse=True)
            og = o.reshape(b * s, self.n_groups, -1).transpose(0, 1)             # [G, b*s, d]
            if not torch.is_grad_enabled():
                # Row 4 of the 2026-10-14 V4 chunk copy census:
                # cuBLAS writes [b*s, G, r] through a transposed view, so wo_b reads it
                # without the transpose copy (268 MB per layer at 8,192 rows). Same bits
                # as bmm + copy (tests/test_v4_moe_glue_gpu.py, rows 1 .. 16,384), so no
                # switch (it was TND_V4_WO_DIRECT, off). bmm's out= form has no
                # autograd, so grad mode keeps the copy.
                y = torch.empty(b * s, self.n_groups, self.o_lora_rank, dtype=og.dtype,
                                device=og.device)
                torch.bmm(og, wo_a.transpose(1, 2), out=y.transpose(0, 1))
                return _o_out(self, self.wo_b(y.view(b, s, -1)))
            y = torch.bmm(og, wo_a.transpose(1, 2))                              # [G, b*s, r]
            return _o_out(self, self.wo_b(y.transpose(0, 1).reshape(b, s, -1)))
        o = torch.cat([o[..., :-rd],
                       apply_rotary_emb(o[..., -rd:], f_tok, inverse=True)], dim=-1)
        o = o.reshape(b, s, self.n_groups, -1)
        o = torch.einsum("bsgd,grd->bsgr", o.float(), wo_a.float()).to(dtype)
        return _o_out(self, self.wo_b(o.flatten(2)))
    def _road_lists(self, x, qr, freqs_cis, f_tok, start_pos: int, paged: dict, _pp):
        """`_ragged_lists` for a ragged step, else `_chunk_lists`."""
        if paged.get("ragged") is not None:
            return self._ragged_lists(x, qr, freqs_cis, f_tok, paged, _pp)
        return self._chunk_lists(x, qr, freqs_cis, f_tok, start_pos, paged, _pp)

    def _chunk_attend(self, x, qr, q, freqs_cis, f_tok, start_pos: int, paged: dict, _pp,
                      rows: tuple[int, int] | None = None, lists=None, o_pos=None):
        """Attention for chunk 2+ of ONE sequence on the prefill road, or for every
        row of a ragged step (``paged["ragged"]``, `V4LayerStack.prefill_ragged`).

        ``x`` ``[1, s, dim]`` are tokens ``start_pos .. start_pos + s - 1`` (ragged:
        the step's segments end to end); ``q`` ``[1, s, H, d]`` is already
        normalised and rotated at those positions, and the kv path has written the
        rows' window slots. Returns ``o`` ``[1, s, H, d]``.

        The lists come from `_chunk_lists` (one sequence) or `_ragged_lists` (N
        segments); both feed the compressor arenas on the way. Then ONE attention
        launch over every row:

          * FlashMLA (``TND_V4_FLASHMLA_PREFILL=1`` on a Blackwell build that
            carries the op): the window span ``slot_tab`` and the entries ``flat``
            gathered into one workspace, ``idxs_win`` / ``sel`` index it;
          * else the split kernel `sparse_attn_2src` on CUDA: the window arena and
            the entry arena read in place through ``idx1`` / ``ent_flat``;
          * else the torch form: the same workspace read once, then `sparse_attn`.
        """
        s = q.shape[1]              # the query's rows: every row, or the rank's (DPA)
        window = paged["window"]
        comp, row = paged.get("comp"), paged.get("comp_row", 0)
        if lists is None:           # else built on the side stream (`forward`)
            lists = self._road_lists(x, qr, freqs_cis, f_tok, start_pos, paged, _pp)
        slot_tab, idx1, idxs_win, flat, sel, ent_flat = lists
        # A layer that does not select hands its entries on as an `EntryPrefix`
        # (no [rows, entries] lists). FlashMLA reads it as it is; the DPA slice, the
        # torch form and the split kernel build the lists (`_resolve_entries`).
        prefix = isinstance(sel, EntryPrefix)
        if prefix and (rows is not None or not use_split_kernel(q)):
            sel, ent_flat = _resolve_entries(sel, ent_flat)
            prefix = False
        if rows is not None:
            # DPA: the lists are per row (built for every row, with the feeds);
            # the tables (`slot_tab`, `flat`, the arenas) are shared
            lo, hi = rows
            idx1, idxs_win = idx1[lo:hi], idxs_win[lo:hi]
            sel = sel[lo:hi] if sel is not None else None
            ent_flat = ent_flat[lo:hi] if ent_flat is not None else None

        # ---- attention
        if use_split_kernel(q):
            from tnd.kernels.v4_sparse_attn_split import sparse_attn_2src
            tab2 = comp.entries_flat(row) if (ent_flat is not None or prefix) else None
            packed_ent = tab2 is not None and getattr(comp, "packed", None) is not None
            t1_page = t2_page = page_rope = 0
            if packed_ent:
                # entries in FP8 pages: read in place (`page_table`,
                # the packed-lane read); else the chunk's DISTINCT
                # visible entries (`flat`) unpacked once and the rows' lists into
                # them (`sel`), never rows x top-k copies: at 2,048 rows x 512 that
                # copy held 10.8 GB of temporaries (RTX 5080, 2026-11-17)
                pt2 = comp.page_table(row, dtype=q.dtype)
                if pt2 is not None:
                    tab2, t2_page, page_rope = pt2
                else:
                    sel, ent_flat = _resolve_entries(sel, ent_flat)
                    prefix = False
                    if flat is not None and sel is not None:
                        tab2, ent_flat = comp.entries_flat(row)[flat], sel
                    else:
                        tab2, ent_flat = comp.keys_for_ids(row, ent_flat)
            wfp8 = bool(getattr(window, "fp8", False))
            from tnd.kernels import v4_flashmla_prefill as _fmla
            q2 = q.reshape(s, self.n_heads, self.head_dim)
            # `gather_workspace` copies the window span (`slot_tab`) and the
            # visible entries (`flat`) into one table; that row count is what
            # the ceiling is measured against.
            _ws_rows = slot_tab.shape[0] + (flat.shape[0] if tab2 is not None else 0)
            win_page = getattr(window, "page", None) is not None
            if ((not packed_ent or t2_page) and not win_page
                    and _fmla.enabled(q2, _ws_rows)):
                # FlashMLA reads ONE table: the window span (`slot_tab`) and the
                # visible entries (`flat`) are gathered into a workspace, and
                # `idxs_win`/`sel` -- the torch form's lists below -- index it.
                # Entries in FP8 pages are dequantised by that same gather
                # (``ent_page``), so the packed lane takes FlashMLA too.
                o = _fmla.attend_arenas(
                    q2, window.pool[self.layer_id], slot_tab, idxs_win,
                    tab2, flat if tab2 is not None else None,
                    sel if tab2 is not None else None,
                    self.attn_sink, self.softmax_scale,
                    win_scale=window.scale[self.layer_id] if wfp8 else None,
                    win_rope=window.rope[self.layer_id] if wfp8 else None,
                    win_scale_block=getattr(window, "scale_block", 64),
                    scratch=paged.get("scratch") if paged is not None else None,
                    rope_fp8=self._o_fp8_rope(q2, freqs_cis, o_pos),
                    ent_page=t2_page, page_rope=page_rope)
                # a pair is wo_a's FP8 input (`_o_fp8_rope`); `_o_path` takes either
                return o if isinstance(o, tuple) else o.reshape(1, s, self.n_heads, self.head_dim)
            if prefix:
                sel, ent_flat = _resolve_entries(sel, ent_flat)
            pt1 = window.page_table(self.layer_id, page_rope, dtype=q.dtype)
            if pt1 is not None:
                tab1, t1_page, page_rope = pt1
            else:
                tab1, idx1 = window.table_for(self.layer_id, idx1)
            return sparse_attn_2src(
                q2, tab1, idx1,
                tab2, ent_flat, self.attn_sink, self.softmax_scale,
                t1_scale=window.scale[self.layer_id] if wfp8 else None,
                t1_rope=window.rope[self.layer_id] if wfp8 else None,
                t1_rope_dim=getattr(window, "rope_dim", 0),
                t1_scale_block=getattr(window, "scale_block", 64),
                t1_page=t1_page, t2_page=t2_page,
                page_rope=page_rope).reshape(1, s, self.n_heads, self.head_dim)
        cache = window.read_slots(self.layer_id, slot_tab)                      # [n_prev + s, d]
        idxs = idxs_win
        if sel is not None:
            n_raw = cache.shape[0]
            ents = comp.entries_flat(row)[flat].to(cache.dtype)
            cache = torch.cat([cache, ents], dim=0)
            i2 = torch.where(sel >= 0, sel + n_raw, torch.full_like(sel, -1))
            idxs = torch.cat([idxs, i2], dim=-1)
        return sparse_attn(q, cache.unsqueeze(0).to(q.dtype), self.attn_sink,
                           idxs.unsqueeze(0).to(torch.int64), self.softmax_scale, check=False)

    def _chunk_lists(self, x, qr, freqs_cis, f_tok, start_pos: int, paged: dict, _pp):
        """`_chunk_attend`'s lists for chunk 2+ of ONE sequence:
        ``(slot_tab, idx1, idxs_win, flat, sel, ent_flat)``, the entry three None on
        a layer without entries. ``x`` ``[1, s, dim]`` are tokens
        ``start_pos .. start_pos + s - 1``; the arenas hold every position before
        the chunk.

        Tables and lists -- no per-row gather of the tables:
          * the window: the arena itself (split kernel) or the ``n_prev + s``
            rows for positions ``start_pos - n_prev .. start_pos + s - 1`` read
            once (torch form); query ``t`` lists the ``window_size`` positions
            ending at its own, ``-1`` before position 0;
          * the compressed entries: the chunk is fed into the arena as one run
            (`_feed_context`, the same call the decode road makes, so the
            arena state is identical by construction), then every entry
            ``0 .. (start_pos + s) // ratio - 1`` is one table; entry ``j`` is
            visible to query ``t`` when ``j < (start_pos + t + 1) // ratio``,
            the rule `causal_block_mask` applies to a whole-prompt prefill;
          * a CSA layer feeds its indexer lane the same way and, past
            ``index_topk`` entries, scores every query against that one key
            table (`select_blocks_shared_keys`); under it every visible entry is
            the top-k answer.
        """
        b, s = x.shape[0], x.shape[1]
        if b != 1:
            raise ValueError(
                f"the chunk road takes ONE sequence per call, got {b}")
        p, W, dev = int(start_pos), self.window_size, x.device
        window = paged["window"]
        brow = paged["block_row"]
        brow = brow.reshape(-1) if brow.dim() == 2 else brow
        comp, row = paged.get("comp"), paged.get("comp_row", 0)
        if (self.compress_ratio and self.compressor is not None and comp is None
                and p + s > W):
            raise NotImplementedError(
                f"chunk at {p} (+{s}) exceeds window_size {W} on a ratio-"
                f"{self.compress_ratio} layer and no compressor arena was passed")

        # The chunk's ADDRESSING -- window slots, which entries each query sees,
        # where each entry sits -- depends only on (start, length, ratio) and the
        # block table, so every layer of a ratio shares it. `chunk_cache` is one
        # dict per chunk (`V4LayerStack._prefill_layers_*`); building it once
        # instead of per layer saves ~20 launches per layer, and every bound is
        # checked on host ints: no device->host read in the layer loop.
        cc = paged.get("chunk_cache")
        if cc is None:
            cc = {}
        # CAPTURED (`_ChunkGraphs`): the start is the device tensor `p_dev`, and
        # every table is `ctx_bucket // ratio` wide whatever the start -- the
        # entries past the sequence's own are masked out by `vis`, which is
        # computed from `p_dev`. `p` stays a representative start for the
        # Python-side shapes (`>= window_size`, block-aligned).
        p_dev = paged.get("p_dev")
        ctx = paged.get("ctx_bucket")
        p_off = p_dev if p_dev is not None else p

        # ---- the window: positions start_pos - n_prev .. start_pos + s - 1
        if ("win", W) not in cc:
            n_prev = min(p, W - 1)
            pos_tab = (p_off - n_prev) + torch.arange(n_prev + s, device=dev)   # [n_prev + s]
            slot_tab = window.slots_for_positions(
                brow, pos_tab, max_pos=(ctx if p_dev is not None else p + s) - 1)
            t = torch.arange(s, device=dev).view(s, 1)
            jw = torch.arange(W, device=dev).view(1, W)
            rel = t + jw - (W - 1)                                             # abs - start_pos
            ok1 = (rel + p_off) >= 0                                           # position exists
            tab_idx = (rel + n_prev).clamp(min=0)                              # into pos_tab
            neg1 = torch.full_like(tab_idx, -1)
            cc[("win", W)] = (slot_tab, torch.where(ok1, slot_tab[tab_idx], neg1),
                              torch.where(ok1, tab_idx, neg1))
        slot_tab, idx1, idxs_win = cc[("win", W)]

        # ---- the compressed entries
        sel = ent_flat = flat = None
        if self.compress_ratio and self.compressor is not None and comp is not None:
            r = self.compress_ratio
            kvc_raw = _pp("c_wkv")
            scc_raw = _pp("c_wgate")
            if kvc_raw is None:
                kvc_raw = self.compressor.wkv(x).reshape(s, -1)
                scc_raw = self.compressor.wgate(x).reshape(s, -1)
            self._feed_context(comp, row, brow, p, kvc_raw, scc_raw,
                               self.compressor, self.compressor.finish_entry,
                               freqs_cis, x.dtype, context_pooled_on(), p_dev=p_dev,
                               cache=cc, n_dev=paged.get("n_dev"))
            n_ent = (ctx if p_dev is not None else p + s) // r                  # table width
            if n_ent and ("ent", r) not in cc:
                if ((n_ent - 1) * r) // comp.block_size >= brow.numel():
                    raise IndexError(
                        f"{n_ent} entries at ratio {r} need block index "
                        f"{((n_ent - 1) * r) // comp.block_size} but the row has {brow.numel()}")
                js = torch.arange(n_ent, device=dev)
                nv = (torch.arange(s, device=dev) + p_off + 1) // r            # entries each row sees
                # The [s, n_ent] visibility mask is NOT built here: the one-GPU
                # selection masks by `nv` and never reads it, and at 16,384 rows
                # and 127k entries it is 2.0 GiB of prompt-step transient
                # (V4 cold-TTFT work). `every` and the TP rows path
                # build what they read.
                blocks = brow.long()[(js * r) // comp.block_size]
                flat = blocks * comp.entries_per_block + js % comp.entries_per_block
                cc[("ent", r)] = (js, nv, blocks, flat)
            if n_ent:
                js, nv, blocks, flat = cc[("ent", r)]
                if self.indexer is not None:
                    icomp = paged.get("icomp")
                    if icomp is None:
                        icomp = paged["icomp"] = comp.require_indexer_lane(self.indexer.head_dim)
                    ic = self.indexer.compressor
                    kvi_raw = _pp("i_wkv")
                    sci_raw = _pp("i_wgate")
                    if kvi_raw is None:
                        kvi_raw = ic.wkv(x).reshape(s, -1)
                        sci_raw = ic.wgate(x).reshape(s, -1)
                    self._feed_context(icomp, row, brow, p, kvi_raw, sci_raw, ic,
                                       self.indexer.finish_entry, freqs_cis, x.dtype,
                                       context_pooled_on(), p_dev=p_dev, cache=cc,
                                       n_dev=paged.get("n_dev"))
                    if n_ent > self.indexer.index_topk:
                        # Selection drops entries, so every scored block must
                        # hold persisted indexer keys (the decode road's
                        # refusal, on the same coverage bits). The lane's
                        # coverage is per block, not per layer: checked once
                        # per chunk, read at the step's collect (`refuse_later`).
                        if ("keyed", r) not in cc and p_dev is not None:
                            # captured: no host read here; `_ChunkGraphs.run`
                            # checks the sequence's coverage before the replay
                            cc[("keyed", r)] = (blocks * icomp.entries_per_block
                                                + js % icomp.entries_per_block)
                        if ("keyed", r) not in cc:
                            keyed = icomp.keyed(blocks)
                            _topk = self.indexer.index_topk
                            # read when the step is collected (`refuse_later`): no sync here
                            refuse_later((~keyed).sum(), lambda n, p=p, n_ent=n_ent, _topk=_topk: (
                                f"chunk at {p} scores {n_ent} compressed blocks, past "
                                f"index_topk={_topk}, but {n} of them have no persisted "
                                f"indexer keys (this sequence's history was written "
                                f"without running the indexer write path)"))
                            cc[("keyed", r)] = (blocks * icomp.entries_per_block
                                                + js % icomp.entries_per_block)
                        keys = icomp.entries_flat(row)[cc[("keyed", r)]]           # [n_ent, di]
                        # per-row DEVICE positions, never `p`: a captured chunk
                        # replays at every start `p_dev` holds (DEC-1 R1)
                        if "pos" not in cc:
                            cc["pos"] = p_off + torch.arange(s, device=dev)
                        rows_h = paged.get("rows") if self.indexer.row_local is not None else None
                        if rows_h is not None:
                            # F1: the rank's rows only, no gather (DPA); the other
                            # rows' lists are never read
                            rlo, rhi = rows_h
                            q_i = self.indexer.decode_query(
                                qr.reshape(s, 1, -1)[rlo:rhi], f_tok[rlo:rhi].unsqueeze(1),
                                freqs_cis, cc["pos"][rlo:rhi])                 # [n, 1, H, di]
                            hw = self.indexer.head_weights(x.reshape(s, -1)[rlo:rhi]).float() \
                                .reshape(rhi - rlo, 1, -1)
                            sel_l, ent_l = self.indexer.select_shared_keys(
                                q_i, keys, hw, js.view(1, -1) < nv[rlo:rhi].view(-1, 1),
                                flat=flat, rows_only=True)
                            k = sel_l.shape[1]
                            sel = torch.full((s, k), -1, dtype=sel_l.dtype, device=dev)
                            ent_flat = torch.full((s, k), -1, dtype=ent_l.dtype, device=dev)
                            sel[rlo:rhi], ent_flat[rlo:rhi] = sel_l, ent_l
                        else:
                            q_i = self.indexer.decode_query(qr.reshape(s, 1, -1), f_tok.unsqueeze(1),
                                                            freqs_cis, cc["pos"])     # [s, 1, H, di]
                            hw = self.indexer.head_weights(x).float().reshape(s, 1, -1)
                            # entry numbers and their arena rows in one call; under
                            # TND_V4_SELECT_FUSED=1 the key, the -1s and the row lookup
                            # are kernels (census 2026-10-14 §0 rows 2 and 5)
                            # rows over the TP group under the rows layout (P1 of
                            # plan-2026-10-26), the partial score all-reduced under the
                            # head layout (`V4Indexer.select_shared_keys`)
                            sel, ent_flat = self.indexer.select_shared_keys(
                                q_i, keys, hw, None, flat=flat, n_vis=nv)  # [s, k] x2
                if sel is None:
                    # No selection: every visible entry (the HCA layers, or a CSA layer
                    # still under index_topk), the same for every layer of the ratio.
                    # Row t sees entries 0 .. nv[t] - 1: a prefix, handed on as one
                    # (`EntryPrefix`). FlashMLA reads it as it is; any other reader
                    # builds `every` / `ent_all` ([s, n_ent] int64 each) through
                    # `_chunk_every`, once per chunk. A selecting CSA layer never
                    # needed them (row 8 of
                    # the 2026-10-14 V4 chunk copy census).
                    sel = EntryPrefix(nv, None, n_ent,
                                      lambda: _chunk_every(cc, r, js, nv, flat, s, n_ent, dev))
        return slot_tab, idx1, idxs_win, flat, sel, ent_flat

    def _ragged_lists(self, x, qr, freqs_cis, f_tok, paged: dict, _pp):
        """`_chunk_lists` for a RAGGED forward: every segment of the step
        (``paged["ragged"]``, a `RaggedStep`) at once, over all T rows.

        * the window: each segment's span of slots end to end (`window_lists`);
        * the compressor and the indexer lane: ONE feed per arena over every segment
          (`_feed_ragged`);
        * the entries: each segment's entries ``0 .. (p + s) // ratio - 1`` end to
          end in ``flat``; ``sel`` indexes that concatenation. A CSA layer whose
          segments all hold at most ``index_topk`` entries attends every visible
          one; past it a prompt or chunk segment scores its one key table
          (`select_blocks_shared_keys`, as `_chunk_lists`) and the decode rows score
          their own entries by flat id (`select_blocks_decode_gathered`, as the
          selecting decode step), in `_ragged_select`. The decode rows are every row
          of the decode-region segments (`RaggedStep.dec_segs`: a 1-token row, or an
          MTP verify row of two rows); `compact_decode_entries` then keeps only their
          selected entries.
        """
        rg = paged["ragged"]
        T, W = x.shape[1], self.window_size
        comp, row = paged.get("comp"), paged.get("comp_row", 0)
        if (self.compress_ratio and self.compressor is not None and comp is None
                and rg.max_end > W):
            raise NotImplementedError(
                f"a ragged step reaches position {rg.max_end - 1}, past window_size {W}, "
                f"on a ratio-{self.compress_ratio} layer and no compressor arena was passed")
        slot_tab, idx1, idxs_win = rg.window_lists(paged["window"], W)
        flat = sel = ent_flat = None
        if self.compress_ratio and self.compressor is not None and comp is not None:
            r = self.compress_ratio
            kvc_raw, scc_raw = _pp("c_wkv"), _pp("c_wgate")
            if kvc_raw is None:
                kvc_raw = self.compressor.wkv(x).reshape(T, -1)
                scc_raw = self.compressor.wgate(x).reshape(T, -1)
            self._feed_ragged(comp, row, rg, kvc_raw, scc_raw, self.compressor,
                              self.compressor.finish_entry, freqs_cis, x.dtype)
            ent = rg.entries(comp, r)
            numbers = None
            if self.indexer is not None:
                # The lane is fed even when no segment has a closed entry yet: its
                # open accumulators must hold these tokens, as the decode step's do.
                icomp = paged.get("icomp")
                if icomp is None:
                    icomp = paged["icomp"] = comp.require_indexer_lane(self.indexer.head_dim)
                ic = self.indexer.compressor
                kvi_raw, sci_raw = _pp("i_wkv"), _pp("i_wgate")
                if kvi_raw is None:
                    kvi_raw = ic.wkv(x).reshape(T, -1)
                    sci_raw = ic.wgate(x).reshape(T, -1)
                self._feed_ragged(icomp, row, rg, kvi_raw, sci_raw, ic,
                                  self.indexer.finish_entry, freqs_cis, x.dtype)
                if ent is not None and ent["kall"] > self.indexer.index_topk:
                    numbers = self._ragged_select(x, qr, freqs_cis, f_tok, rg, ent, icomp, row,
                                                  rows=paged.get("rows"))
            if ent is not None:
                flat = ent["flat"]
                if numbers is None:
                    # no selection: row t sees its segment's entries 0 .. nv[t] - 1,
                    # at ent["off_row"][t] + j in `flat` -- a prefix (`EntryPrefix`);
                    # a reader other than FlashMLA builds `rg.every(ent)` from it
                    sel = EntryPrefix(ent["nv"], ent["off_row"], ent["kall"],
                                      lambda: rg.every(ent))
                else:
                    sel, ent_flat = rg.rebase(ent, numbers)
                    flat, sel = compact_decode_entries(rg.segs, ent["off"], flat, sel, ent_flat,
                                                       rg.dec_rows, rg.dec_segs)
        return slot_tab, idx1, idxs_win, flat, sel, ent_flat

    def _ragged_select(self, x, qr, freqs_cis, f_tok, rg, ent: dict, icomp, row: int,
                       rows: tuple[int, int] | None = None) -> torch.Tensor:
        """The lightning indexer's choice for a ragged step on a CSA layer: entry
        numbers ``[T, index_topk]`` per row (``-1`` = nothing). Rows of a segment
        that does not select keep every visible entry. The query is the fused
        kernel's at ``rg.pos`` (`V4Indexer.decode_query` -> `index_query_rows`), as
        on the chunk road: a ragged step carries a context chunk in nearly every
        SWE-bench prefill step."""
        from tnd.dsa_index import select_blocks_decode_gathered
        topk = self.indexer.index_topk
        T = x.shape[1]
        plan = rg.lane_plan(ent, icomp, topk)
        numbers = rg.visible(ent, topk)
        keys = icomp.entries_flat(row)
        # F1 (finishing V4 TP): under data-parallel attention this
        # rank attends only its rows, so only their ids are built: the scoring
        # query and the head weights for the span's rows, each segment scored on
        # the piece of it inside the span, no gather. Rows outside the span keep
        # the visible-entries default and are never read.
        if rows is not None and self.indexer.row_local is not None:
            rlo, rhi = rows
            q_i = self.indexer.decode_query(qr.reshape(T, 1, -1)[rlo:rhi], f_tok[rlo:rhi].unsqueeze(1),
                                            freqs_cis, rg.pos[rlo:rhi])       # [n, 1, H, di]
            hw = self.indexer.head_weights(x.reshape(T, -1)[rlo:rhi]).float().reshape(rhi - rlo, 1, -1)
            for i, n_seg in plan["multi"]:
                lo, hi, _p = rg.segs[i]
                a, b = max(lo, rlo), min(hi, rhi)
                if b <= a:
                    continue
                o, n = ent["off"][i], ent["n"][i]
                vis = (torch.arange(n_seg, device=x.device).view(1, -1)
                       < ent["nv"][a:b].view(-1, 1))
                numbers[a:b] = self.indexer.select_shared_keys(
                    q_i[a - rlo:b - rlo], keys[plan["lane_flat"][o:o + n]], hw[a - rlo:b - rlo],
                    vis, rows_only=True)
            if plan["dec"] is not None:
                rows, ids, valid = plan["dec"]
                # which decode rows fall in the span: decided on the HOST from the
                # segment table (`rg.dec_rows_host`), no device read per CSA layer
                keep_h = [i for i, r in enumerate(rg.dec_rows_host) if rlo <= r < rhi]
                if keep_h:
                    keep = _to_device(torch.tensor(keep_h), rows.device)
                    rows_k = rows[keep]
                    tab, ids_k = icomp.keys_for_ids(row, ids[keep])
                    numbers[rows_k] = select_blocks_decode_gathered(
                        q_i[rows_k - rlo], tab, ids_k, valid[keep], hw[rows_k - rlo], topk,
                        reduce=self.indexer.reduce)
            return numbers
        q_i = self.indexer.decode_query(qr.reshape(T, 1, -1), f_tok.unsqueeze(1),
                                        freqs_cis, rg.pos)                   # [T, 1, H, di]
        hw = self.indexer.head_weights(x).float().reshape(T, 1, -1)
        for i, _n_seg in plan["multi"]:
            lo, hi, _p = rg.segs[i]
            o, n = ent["off"][i], ent["n"][i]
            numbers[lo:hi] = self.indexer.select_shared_keys(
                q_i[lo:hi], keys[plan["lane_flat"][o:o + n]], hw[lo:hi], None,
                n_vis=ent["nv"][lo:hi])
        if plan["dec"] is not None:
            rows, ids, valid = plan["dec"]
            tab, ids = icomp.keys_for_ids(row, ids)
            numbers[rows] = select_blocks_decode_gathered(q_i[rows], tab, ids, valid,
                                                          hw[rows], topk,
                                                          reduce=self.indexer.reduce)
        return numbers

    def _feed_ragged(self, arena, comp_row: int, rg, kv_raw: torch.Tensor,
                     sc_raw: torch.Tensor, module, finish, freqs_cis: torch.Tensor,
                     dtype: torch.dtype) -> None:
        """Feed every segment of a ragged step into one compressor arena
        (`_feed_segments`). A speculating model's step (``rg.spec``) feeds its
        decode-region segments the decode path's way, with the shadow
        (`RaggedDecodeRegion.feed`)."""
        rg.check_blocks(arena.block_size)
        f = _Feed(arena, comp_row, module, finish, freqs_cis, dtype)
        if rg.spec is not None:
            rg.spec.feed(f, rg, kv_raw, sc_raw)
            return
        _feed_segments(f, (rg.bt, rg.start, rg.len), kv_raw, sc_raw)
