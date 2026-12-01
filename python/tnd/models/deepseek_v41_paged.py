"""DeepSeek-V4.1 on TND's paged cache: every byte of history lives in block arenas.

``V41PagedRunner`` runs ``V41Model``'s weights with the server's calling contract
(``deepseek_v4_runner.V4ForCausalLM.forward``):
- a flat batch of tokens and their positions;
- ``slot_mapping``: where this call's tokens go;
- ``block_table``: where each sequence's earlier tokens are;
- ``query_start_loc``: where each sequence's rows start.

The model keeps no per-sequence state between calls. The server interleaves warmup
calls with live block ids (``deepseek_v4_paged_window`` explains why that rules
state out).

What is stored, and where. ``slot = block * block_size + offset`` for a token at
``offset`` in ``block``:

| What | Arena | Addressed by |
|---|---|---|
| each layer's window K/V | ``V41WindowStore`` (E4M3 + an E8M0 scale per 32; the values are FP8 already, so it is lossless) | token slot |
| each KV source's compressed entries | ``comp[src]`` ``[blocks, block_size / ratio, head_dim]`` | block, entry in block |
| each key owner's index keys | ``keys[owner]`` ``[blocks, block_size / ratio, index_head_dim]`` | block, entry in block |
| a ratio-r source's unfinished group | ``pend[src]`` fp32 ``[blocks, r - 1, head_dim]`` (kv, score) | block of the group |
| token ids, for Engram's look-back | ``tokens`` ``[slots]`` | token slot |

A group never straddles a block, because the ratio divides the block size. So the
rows of an unfinished group always sit with that group's block. A prefix-cache hit
on whole blocks finds only complete groups.

Rows with one new token (decode) run as one batch. A row with several (a prompt,
a prompt suffix after a cache hit, a chunk) runs alone. The per-layer arithmetic
is ``V41Model``'s.

One forward per step (``TND_V41_ONE_FORWARD=1``, default off; serving plan Phase D):
the step runs ONE layer loop over all its tokens. Engram, the mHC mixes, the norms
and the MoE act per token, so they run once over the whole step, packed. Only
attention is per sequence: inside the loop it runs for the 1-token rows as one
batch and for each multi-token row alone, exactly as the per-row path does. Under
the EP convoy every rank therefore makes one MoE dispatch per layer per step at
the convoy's padded token count, instead of one per multi-token row of the
busiest rank plus one. The window index lists keep the reference's order (valid
entries first in a prefill from position 0, last otherwise), so a row's results
equal the eager model's bit for bit.

The decode road (``TND_V41_DECODE_ROAD``, default ``fast``; ``reference`` restores the
road above). A pass of 1-token rows takes ``_attention_decode`` on every layer:
- attention reads only the selected compressed entries. On CUDA the arena is read
  in place through their flat ids: ``sparse_attn_2src``, or FlashInfer's sparse MLA
  decode on SM100/SM103 up to the row count its timing found faster, as V4's
  decode step does. On the CPU the selected rows are gathered and the reference
  ``sparse_attn`` runs, so the result equals the reference road bit for bit. The
  reference road copies every compressed entry of every row instead;
- the compressor and the index-key writes are batched, with no per-row loop. A
  write a row does not make lands in the trash block;
- one top-k over the padded width selects every row, with the reference's
  masking (entries past a row's end and candidate-masked entries score -inf). At
  the exact width it is the reference's call; at a bucket width only an exact tie
  among -inf entries can break differently;
- a pure-decode step (``num_prefills == 0``) reads nothing back from the GPU. Its
  widths come from the host ``max_seq_len``.

Part of the V4.1-Flash model port, Phase 6, and of running V4.1 on V4's
kernels, step A.
"""

from __future__ import annotations

import logging
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from tnd.models.deepseek_v41_graphs import V41DecodeGraphs  # noqa: F401  (the bank lives on the runner)
from tnd.models.deepseek_v41_layers import (V41Indexer, _index_score_budget_bytes,
                                             select_candidate_blocks)
from tnd.kernels.v4_index_score import TOPK_FLAT_MAX_KC, wide_topk_available
from tnd.kernels.v41_window_triton import window_read, window_read_fused
from tnd.models.deepseek_v41_model import V41Block, V41Model, index_fused, select_fusable
from tnd.models.deepseek_v41_window import V41WindowStore

__all__ = ["V41PagedRunner"]

logger = logging.getLogger(__name__)

_ONE_FORWARD_ENV = "TND_V41_ONE_FORWARD"


def _one_forward() -> bool:
    """``TND_V41_ONE_FORWARD=1``: one layer loop per step (module docstring). Default off."""
    return os.environ.get(_ONE_FORWARD_ENV, "0") == "1"


_DECODE_ROAD_ENV = "TND_V41_DECODE_ROAD"
_FI_DECODE_ENV = "TND_V41_FI_DECODE"


def _select_mode() -> str:
    """``TND_V41_SELECT_FUSED``: ``1`` (default, the KEY route), ``0`` (the torch chain),
    ``audit`` (both; the chain's ids are used and the differences counted)."""
    mode = os.environ.get("TND_V41_SELECT_FUSED", "1")
    if mode not in ("0", "1", "audit"):
        raise ValueError(f"TND_V41_SELECT_FUSED must be 0, 1 or audit, got {mode!r}")
    return mode


def select_fused(x: torch.Tensor) -> bool:
    """D2c: the decode selection's KEY route (`V41Indexer.select_gathered`:
    `index_score_gathered(valid=)` + `topk_flat_from_keys`, or `topk_flat_wide` past
    `TOPK_FLAT_MAX_KC`) on CUDA with Triton and the fused index score;
    `TND_V41_SELECT_FUSED=0` keeps the torch chain (mask, top-k, sort, addressing);
    ``audit`` runs both (`select_audit`)."""
    return _select_mode() != "0" and index_fused(x) and x.is_cuda


def select_audit() -> bool:
    """``TND_V41_SELECT_FUSED=audit``: every fused selection is run beside the chain and
    compared (`V41PagedRunner._audit_select`); the chain's ids go on. Eager only."""
    return _select_mode() == "audit"


def _torch_topk_multiblock(rows: int, width: int) -> bool:
    """Whether CUDA ``torch.topk`` over ``[rows, width]`` takes its multi-block path,
    where equal values go to the lower index; the single-block path leaves their
    order unspecified. ``should_use_multiblock``, aten/src/ATen/native/cuda/
    TensorTopK.cu (PyTorch 2.11)."""
    return ((rows <= 20 and width >= 20000) or (20 < rows <= 40 and width >= 10000)
            or (40 < rows <= 80 and width >= 8000) or (80 < rows < 200 and width >= 5000)
            or (200 <= rows < 800 and width >= 3000) or (800 <= rows <= 4000 and width >= 800)
            or (rows > 4000 and width >= 400))


def _select_audit_rows(s: torch.Tensor, ent: torch.Tensor, keep: torch.Tensor,
                       fused: torch.Tensor, flat_all: torch.Tensor, k: int):
    """The chain's picks (``ent``, ``keep`` ``[B, k]`` over the masked scores
    ``s [B, W]``) against the fused flat ids ``fused [B, k]``, through each entry's flat
    id ``flat_all [B, W]`` (-1 past the row's end; distinct within a row). Returns 0-dim
    tensors: rows whose entry sets differ; rows where a differing entry's score is not the
    k-th score; malformed fused rows, whose real ids are not ``min(k, finite scores)``
    distinct entries of the row (a duplicate, a foreign address, a missing pick).
    (perf/v41-select-fused df43d3e7.)"""
    B, W = s.shape
    sf = s.float()
    chain = torch.zeros(B, W, dtype=torch.bool, device=s.device).scatter_(1, ent, keep)
    srt = fused.long().sort(dim=-1).values
    at = torch.searchsorted(srt, flat_all.contiguous()).clamp(max=srt.shape[1] - 1)
    picked = (srt.gather(1, at) == flat_all) & (flat_all >= 0)
    differ = chain ^ picked
    kth = sf.topk(k, dim=-1).values[:, -1:]
    n_real = (fused >= 0).sum(-1)
    need = sf.isfinite().sum(-1).clamp(max=k)
    malformed = (picked.sum(-1) != n_real) | (n_real != need)
    return differ.any(-1).sum(), (differ & (sf != kth)).any(-1).sum(), malformed.sum()


def select_flat_twin(scores: torch.Tensor, valid: torch.Tensor, k: int, block_table: torch.Tensor,
                     ratio: int, block_size: int, trash_block: int) -> torch.Tensor:
    """The KEY route's arithmetic in torch (the CPU oracle of D2c): ``scores [B, width]``
    bf16 (V4.1's rounded index scores, -inf where no entry), ``valid [B, width]`` bool ->
    int32 ``[B, k]`` arena flat ids in entry order, -1 = none. The key orders the
    scores and breaks ties by the LOWER entry (`tnd.dsa_index.low_index_key`); the
    chain's ``topk`` breaks ties as it likes, so the two agree wherever no tie decides."""
    from tnd.dsa_index import KEY_HI_NEG_INF, KEY_HI_POS_INF, low_index_key
    s = scores.float().masked_fill(~valid, float("-inf"))
    s = torch.where(s == 0, torch.zeros_like(s), s)                 # the kernel's -0.0 fold
    k = min(int(k), s.shape[-1])
    top = low_index_key(s).topk(k, dim=-1).values
    hi = top >> 32
    j = (1 << 32) - 1 - (top & 0xFFFFFFFF)
    ok = (hi != KEY_HI_POS_INF) & (hi != KEY_HI_NEG_INF)
    j = torch.where(ok, j, torch.full_like(j, -1)).sort(dim=-1).values   # entry order; -1 first
    ok = j >= 0
    per = block_size // ratio
    col = (j.clamp(min=0) // per).clamp(max=block_table.shape[1] - 1)
    blk = torch.gather(block_table.long(), 1, col)
    blk = torch.where(ok & (blk >= 0), blk, torch.full_like(blk, trash_block))
    flat = blk * per + j.clamp(min=0) % per
    return torch.where(ok, flat, torch.full_like(flat, -1)).to(torch.int32)


def _decode_road() -> str:
    """``TND_V41_DECODE_ROAD``: ``fast`` (default) or ``reference`` (module docstring)."""
    v = os.environ.get(_DECODE_ROAD_ENV, "").strip() or "fast"
    if v not in ("fast", "reference"):
        raise ValueError(f"{_DECODE_ROAD_ENV}={v!r}; expected 'fast' or 'reference'")
    return v


def _fi_decode_allowed() -> bool:
    """``TND_V41_FI_DECODE=0`` keeps ``sparse_attn_2src`` on every decode row count."""
    return os.environ.get(_FI_DECODE_ENV, "1") != "0"


_FI_CALIBRATED: set = set()     # devices `calibrate_decode_attention` has run on


def calibrate_decode_attention(n_heads: int, head_dim: int, window: int, device) -> None:
    """Measure up to how many rows FlashInfer's sparse MLA decode beats
    ``sparse_attn_2src`` on this GPU (``v4_fi_sparse_decode.calibrate``), once per
    device. Call it before the KV pool is sized: it keeps FlashInfer's 128 MB
    workspace and briefly holds ~200 MB of timing buffers, which a pool sized to the
    last free byte would not have room for. No SM100/SM103, no such FlashInfer
    kernel, ``TND_V41_FI_DECODE=0`` or a failure: decode keeps ``sparse_attn_2src``."""
    from tnd.kernels import v4_fi_sparse_decode as fi
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        # "cuda" and "cuda:0" are two keys to FlashInfer's workspace dict and to
        # _FI_CALIBRATED; a tensor's device is always indexed. On 2026-10-21 the
        # load-time call (device "cuda") timed a capture whose buffers were keyed
        # "cuda:0", failed, and the first decode step calibrated again after the
        # KV pool was sized.
        dev = torch.device("cuda", torch.cuda.current_device())
    if dev in _FI_CALIBRATED:
        return
    _FI_CALIBRATED.add(dev)
    if dev.type != "cuda" or not _fi_decode_allowed():
        return
    q = torch.empty(1, 1, n_heads, head_dim, dtype=torch.bfloat16, device=dev)
    if not fi.supported(q, None, window):
        logger.info("DeepSeek-V4.1 decode attention: sparse_attn_2src (FlashInfer sparse MLA "
                    "decode does not take %d heads x %d on this GPU / build)", n_heads, head_dim)
        return
    try:
        t = fi.calibrate(n_heads, dev)
        logger.info("DeepSeek-V4.1 decode attention, us per call sparse_attn_2src/FlashInfer "
                    "by rows: %s", ", ".join(f"{b}:{x:.0f}/{y:.0f}" for b, (x, y) in sorted(t.items())))
    except Exception as e:  # noqa: BLE001 -- sparse_attn_2src stays
        logger.warning("DeepSeek-V4.1: FlashInfer sparse decode calibration failed (%s); "
                       "sparse_attn_2src on every row count", e)
    finally:
        torch.cuda.empty_cache()


_MHC_FUSED_ENV = "TND_V41_MHC_FUSED"


def _mhc_fused_mode(device) -> str:
    """How the layer loops run the mHC chain (V4.1 fused kernels,
    row 1): ``kernel`` = V4's two-launch `hc_step` (`kernels/v4_mhc_fused.py`) in
    V4.1's order; ``twin`` = those kernels' torch twin (the CPU oracle);
    ``chain`` = the reference's torch ops (`V41Block.hc_mixes` / `hc_pre` / `hc_post`
    and the two norms). ``TND_V41_MHC_FUSED``: unset or ``1`` = ``kernel`` on CUDA
    with Triton, ``chain`` elsewhere; ``twin``; ``0`` = ``chain`` everywhere."""
    raw = os.environ.get(_MHC_FUSED_ENV, "1").strip().lower()
    if raw == "twin":
        return "twin"
    if raw in ("0", "chain"):
        return "chain"
    if raw not in ("1", "", "kernel"):
        raise ValueError(f"{_MHC_FUSED_ENV}={raw!r}; expected 1, 0, kernel, twin or chain")
    from tnd.kernels.v4_mhc_fused import HAVE_TRITON
    dev = torch.device(device)
    return "kernel" if (HAVE_TRITON and dev.type == "cuda") else "chain"


class _MhcStep:
    """The mHC chain of one layer loop, as one of `_mhc_fused_mode`'s three modes.

    ``pend`` is ``(x, stream, post, comb)``: the previous sublayer's output ``x``
    [B, S, D] bf16 not yet expanded back into the stream (``x=None``: nothing
    pending, the stream is final). `collapse` expands it, computes the next
    sublayer's mixes from the result, collapses the result with ``pre_in`` and
    norms it; `expand` only expands (before an Engram layer and after the last
    layer, when the stream itself is needed)."""

    def __init__(self, mode: str):
        self.mode = mode

    @staticmethod
    def _chain_expand(pend):
        x, stream, post, comb = pend
        return stream if x is None else V41Block.hc_post(x, stream, post, comb)

    def expand(self, pend) -> torch.Tensor:
        if self.mode == "chain" or pend[0] is None:
            return self._chain_expand(pend)
        from tnd.kernels.v4_mhc_fused import hc_step, hc_step_tiled_torch
        x, stream, post, comb = pend
        step = hc_step if self.mode == "kernel" else hc_step_tiled_torch
        return step(x, stream, post, comb, None, None, None, stream.shape[-2], 0, 0.0, 0.0,
                    None)[0]

    def collapse(self, pend, blk: "V41Block", which: str, pre_in: torch.Tensor):
        """Returns ``(stream, x_normed, post, comb, pre_out)``: the expanded stream,
        the sublayer's normed input, and the coefficients the next sublayer uses."""
        fn, scale, base, norm = ((blk.hc_attn_fn, blk.hc_attn_scale, blk.hc_attn_base, blk.attn_norm)
                                 if which == "attn" else
                                 (blk.hc_ffn_fn, blk.hc_ffn_scale, blk.hc_ffn_base, blk.ffn_norm))
        if self.mode == "chain":
            stream = self._chain_expand(pend)
            pre, post, comb = blk.hc_mixes(stream, fn, scale, base)
            return stream, norm(V41Block.hc_pre(stream, pre_in)), post, comb, pre
        from tnd.kernels.v4_mhc_fused import hc_step_chained, hc_step_chained_torch
        step = hc_step_chained if self.mode == "kernel" else hc_step_chained_torch
        x, stream, post, comb = pend
        return step(x, stream, post, comb, fn, scale, base, blk.hc, blk.iters, blk.norm_eps,
                    blk.hc_eps, norm.weight, pre_in)


def calibrate_mhc(model: V41Model) -> None:
    """Measure where the tiled mHC pair beats the row kernels on this GPU
    (`v4_mhc_fused.calibrate_tiled`, V4's `_calibrate_mhc`) on one layer's real
    parameters, before any graph records the choice. Not on CUDA, the chain mode,
    or a failure: the fixed switch (`TILED_MIN_ROWS`) stays."""
    blk = model.layers[0]
    fn = blk.hc_ffn_fn
    if not fn.is_cuda or _mhc_fused_mode(fn.device) != "kernel":
        return
    from tnd.kernels import v4_mhc_fused as M
    if not M.mhc_tiled_on():
        return
    try:
        with torch.inference_mode():
            t = M.calibrate_tiled(fn, blk.hc_ffn_scale, blk.hc_ffn_base, blk.hc, blk.iters,
                                  blk.norm_eps, blk.hc_eps, blk.ffn_norm.weight)
    except Exception as e:  # noqa: BLE001 -- the fixed switch stays
        logger.warning("DeepSeek-V4.1 mHC: tiled-vs-row calibration failed (%s); tiled from "
                       "%d rows", e, M.TILED_MIN_ROWS)
        return
    D = fn.shape[1] // blk.hc
    frm = M._TILED_FROM.get(D)
    logger.info("DeepSeek-V4.1 mHC kernels, ms per step row/tiled by rows: %s -> tiled from %s rows",
                ", ".join(f"{b}:{r:.3f}/{q:.3f}" for b, (r, q) in sorted(t.items())),
                "never" if frm is None or frm >= (1 << 62) else frm)
    # The tile by measurement (V4.1 parity step C1; V4's F2): BLOCK_M, warps
    # and BLOCK_K of the post+pre kernel, BLOCK_R and BLOCK_DR of the reduce, per form.
    # Only when the tiled pair is in use and no env flag pins the tile.
    pinned = any(os.environ.get(k) for k in ("TND_V4_MHC_BLOCK_M", "TND_V4_MHC_WARPS",
                                              "TND_V4_MHC_BLOCK_K", "TND_V4_MHC_BLOCK_R",
                                              "TND_V4_MHC_BLOCK_DR"))
    if frm is None or frm >= (1 << 62) or pinned:
        return
    try:
        with torch.inference_mode():
            tiles = M.calibrate_tile(fn, blk.hc_ffn_scale, blk.hc_ffn_base, blk.hc, blk.iters,
                                     blk.norm_eps, blk.hc_eps, blk.ffn_norm.weight)
    except Exception as e:  # noqa: BLE001 -- the fixed tile stays
        logger.warning("DeepSeek-V4.1 mHC: tile calibration failed (%s); the fixed tile stays", e)
        return
    rows = "/".join(str(r) for r in M.TILE_CALIBRATE_ROWS)
    for form, res in tiles.items():
        if form == "reduce":
            best = M._REDUCE_CHOICE.get(D)
            if best is not None:
                logger.info("DeepSeek-V4.1 mHC reduce tile: BLOCK_R=%d BLOCK_DR=%d (%s ms at %s rows)",
                            best[0], best[1], "/".join(f"{v:.3f}" for v in res[best]), rows)
            continue
        best = M._TILE_CHOICE.get((D, form))
        if best is None:
            continue
        fixed = (M.BLOCK_M, M.TILED_WARPS, min(M.BLOCK_K, D // M.nsplit_for(D)))
        base = res.get(fixed)
        logger.info("DeepSeek-V4.1 mHC tile [%s]: BLOCK_M=%d warps=%d BLOCK_K=%d (%s ms at %s rows; "
                    "the fixed %dx%dx%d: %s)", form, best[0], best[1], best[2],
                    "/".join(f"{v:.3f}" for v in res[best]), rows, *fixed,
                    "/".join(f"{v:.3f}" for v in base) if base else "n/a")


class V41PagedRunner(nn.Module):
    """``V41Model``'s forward over block arenas. See the module docstring."""

    def __init__(self, model: V41Model, num_blocks: int, block_size: int, device=None,
                 window_planes: int = 0):
        super().__init__()
        cfg = model.cfg
        for r in model.roles:
            if r.ratio and block_size % r.ratio:
                raise ValueError(f"block_size {block_size} is not a multiple of layer "
                                 f"{r.layer}'s ratio {r.ratio}: a group would straddle blocks")
        self.model = model
        self.cfg = cfg
        self.block_size = block_size
        self.num_blocks = num_blocks
        dev = device or model.embed.weight.device
        nb = num_blocks + 1                       # the last block is the trash block
        self.trash_block = num_blocks
        # Window planes: with P > 0 the window
        # store holds P planes of block_size positions, addressed by the plane
        # table the engine sends, instead of one row per token slot.
        self.window_planes = int(window_planes)
        if self.window_planes and block_size != cfg.window_size:
            raise ValueError(f"window planes need block_size == window ({cfg.window_size}), "
                             f"got {block_size}")
        self.window = V41WindowStore(len(model.roles), self.window_planes or nb, block_size,
                                     cfg.head_dim, device=dev)
        self.comp, self.keys, self.pend = {}, {}, {}
        for r in model.roles:
            per = block_size // r.ratio if r.ratio else 0
            if r.kv_source:
                self.comp[r.layer] = torch.zeros(nb, per, cfg.head_dim, dtype=torch.bfloat16,
                                                 device=dev)
                if r.ratio > 1:
                    self.pend[r.layer] = (
                        torch.zeros(nb, r.ratio - 1, cfg.head_dim, device=dev),
                        torch.zeros(nb, r.ratio - 1, cfg.head_dim, device=dev))
            if r.index_source and r.index_keys_from == r.layer:
                self.keys[r.layer] = torch.zeros(nb, per, cfg.index_head_dim,
                                                 dtype=torch.bfloat16, device=dev)
        self.tokens = torch.zeros(nb * block_size, dtype=torch.int64, device=dev)
        self._ep_plan = None
        self._planes = None
        self._one_forward_logged = False
        # The step's host max_seq_len on a pure-decode step (forward); 0 otherwise.
        self._decode_max_len = 0
        # Decode CUDA graphs (deepseek_v41_graphs), set by V41ServeModel at load; None
        # = every decode step runs eagerly. `_bt_like`: (cols, dtype) of the first
        # block table seen, which the bank's static buffers copy.
        self.graphs = None
        self._bt_like = None
        self.graph_replays = 0
        self._graph_eager: dict = {}
        # Chunk graphs (deepseek_v41_graphs.V41ChunkGraphs) and the exchange's row
        # bound every rank uses on a prefill-bearing convoy step (the dispatcher's
        # max_tokens, set by V41ServeModel.attach_ep_dispatcher; 0 = T_group).
        self.chunk_graphs = None
        self._ep_bound = 0
        self.chunk_replays = 0
        self._chunk_eager: dict = {}
        self._step_max_len = 0
        # TND_V41_PROFILE=1: per-phase timers (deepseek_v41_profile). None when off.
        from tnd.models.deepseek_v41_profile import maybe_install
        self._prof = maybe_install(self)
        # Fused decode selection (`_select_decode`): the chain wherever candidate masks
        # could make the two differ (`select_fusable`); FlashInfer's wide top-k probed
        # here, before any decode graph capture. The `audit` mode's totals, keyed
        # (ratio, width, torch top-k path), and the layer that opens a step.
        self._select_fusable = select_fusable(cfg)
        if self._select_fusable and torch.device(dev).type == "cuda":
            wide_topk_available()
        self._select_audit: dict = {}
        self._select_audit_steps = 0
        self._select_audit_first = next((r.layer for r in model.roles
                                         if r.index_source and not r.candidate_source), None)

    # ---- EP convoy lockstep -------------------------------------------------------
    def set_ep_lockstep(self, plan) -> None:
        """The convoy's agreement for the next forward (``_ep_runner.EpLockstepPlan``),
        or None. Same contract as ``V4ForCausalLM.set_ep_lockstep``."""
        self._ep_plan = plan

    def _ep_moes(self) -> list:
        return [blk.ffn for blk in self.model.layers
                if getattr(blk.ffn, "_ep_dispatcher", None) is not None]

    def ep_exchange_plan(self, plan, batch: dict):
        """The exchanges of this convoy step for the exchange ledger
        (`tnd._ep_ledger`): ``(units, [(forwards, pad_rows)])``. ``units``: one
        pass's exchanges in layer order, each Engram lookup (`EngramExchange`)
        before its layer's MoE, as `_pass` and `_dummy_pass` run them. Passes:

        * ``TND_V41_ONE_FORWARD=1`` (`_forward_one`): one pass, bounded by the
          dispatcher's ``max_tokens`` when the group prefills, else by T_group;
        * otherwise ``multi_rows`` passes plus one for the 1-token rows when any
          rank has them, every exchange at T_group (`forward`'s lockstep). A
          decode-only step is that one pass, on whichever road (`_forward_decode`,
          its graph, or the lockstep) it takes."""
        m = self.model
        lookups = m.engram_lookup or {}
        units = []
        for blk in m.layers:
            if blk.engram is not None and lookups.get(blk.role.layer) is not None:
                units.append(lookups[blk.role.layer])
            ffn = blk.ffn
            ex = getattr(ffn, "ep_exchanges", None)
            if getattr(ffn, "_ep_dispatcher", None) is not None and callable(ex) and ex():
                units.append(ffn)
        T = int(plan.tokens)
        if _one_forward():
            bound = self._ep_bound if (plan.has_prefill and self._ep_bound) else T
            return units, [(1, bound)]
        return units, [(int(plan.multi_rows) + (1 if plan.has_single else 0), T)]

    def _dummy_pass(self) -> None:
        """A forward this rank has no tokens for: in layer order, each Engram
        layer's two exchanges and each MoE layer's dispatch + combine, nothing
        else. The same collectives, in the same order, as a real pass."""
        m = self.model
        for blk in m.layers:
            if blk.engram is not None:
                lk = (m.engram_lookup or {}).get(blk.role.layer)
                if lk is not None:
                    lk.dummy()
            blk.ffn.ep_dummy_dispatch()

    # ---- addressing -------------------------------------------------------------
    def _token_slots(self, bt: torch.Tensor, pos: torch.Tensor, safe: bool = False) -> torch.Tensor:
        """Flat token slots for positions ``pos`` ``[B, K]`` of rows ``bt``; -1 where
        ``pos < 0``. ``safe`` clamps instead of bounds-checking on the host (the
        decode road: a decode row's positions are inside its table)."""
        return self.window.slots_for_positions_batched(bt, pos, graph_safe=safe)

    def _steer_pads(self, bt: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
        """``bt`` with every row whose first slot is -1 pointed at the trash block.

        A convoy pad row (``batch_assembler.cpp fill_pad_row``) carries slot -1 and
        an all-zero block table; block 0 is a real block. Without this, the row's
        compressor, index-key and pending-group writes landed in block 0's arenas on
        every padded decode step (found 2026-10-25). V4 does the same steer
        (``deepseek_v4_runner._decode_paged``)."""
        pad = (slots[:, 0] < 0).view(-1, 1)
        return torch.where(pad, torch.full_like(bt, self.trash_block), bt)

    def _entry_addr(self, bt: torch.Tensor, ent: torch.Tensor, ratio: int):
        """(block, entry-in-block) of compressed entries ``ent`` ``[B, K]``; entries
        past a row's end get the trash block."""
        per = self.block_size // ratio
        valid = ent >= 0
        e = ent.clamp(min=0)
        col = (e // per).clamp(max=bt.shape[1] - 1)
        blk = torch.gather(bt.long(), 1, col)
        blk = torch.where(valid & (blk >= 0), blk, torch.full_like(blk, self.trash_block))
        return blk, e % per

    def _index_flat_ids(self, bt: torch.Tensor, n_ent: torch.Tensor, width: int, ratio: int,
                        per_block: int) -> torch.Tensor:
        """Flat ids ``[B, width]`` of entries ``0 .. n_ent[b] - 1`` of each row in an arena
        of ``per_block`` entries per block; -1 past a row's end."""
        B = n_ent.numel()
        e = torch.arange(width, device=bt.device).expand(B, width)
        e = torch.where(e < n_ent.view(B, 1), e, torch.full_like(e, -1))
        blk, off = self._entry_addr(bt, e, ratio)
        return torch.where(e >= 0, blk * per_block + off, torch.full_like(blk, -1))

    def _decode_flat_ids(self, ctx: dict, bt: torch.Tensor, n_ent: torch.Tensor, width: int,
                         ratio: int, per_block: int) -> torch.Tensor:
        """`_index_flat_ids` once per decode pass and ratio (D2a). Every selecting layer of
        a ratio in one pass reads the same block table, entry counts (``ctx["n_ent"]``)
        and width, so they share one list (V4.1-Flash: 2 builds per pass for 8 selecting
        layers). The list lives in the pass's ``ctx`` only, never across steps or groups;
        another block table or entry count within the pass raises (perf/v41-select-fused
        36ee230b)."""
        key = (ratio, width, per_block)
        cache = ctx.setdefault("flat_ids", {})
        hit = cache.get(key)
        if hit is None:
            hit = cache[key] = (bt, n_ent, self._index_flat_ids(bt, n_ent, width, ratio, per_block))
        elif hit[0] is not bt or hit[1] is not n_ent:
            raise RuntimeError(f"V4.1 address list at ratio {ratio}: another block table or entry "
                               "count in the same decode pass")
        return hit[2]

    def _gather_entries(self, arena: torch.Tensor, bt, n_ent: torch.Tensor, width: int,
                        ratio: int, ctx: dict | None = None) -> torch.Tensor:
        """Entries ``0 .. n_ent[b] - 1`` of each row, ``[B, width, D]``, zero-padded.
        The addressing depends on the batch and ``(ratio, width)`` only: a pass
        computes it once (``ctx``, C3a) and every layer gathers its own arena."""
        B = bt.shape[0]
        cache = ctx.setdefault("gather_addr", {}) if ctx is not None else {}
        addr = cache.get((ratio, width))
        if addr is None:
            e = torch.arange(width, device=bt.device).expand(B, width)
            e = torch.where(e < n_ent.view(B, 1), e, torch.full_like(e, -1))
            blk, off = self._entry_addr(bt, e, ratio)
            addr = cache[(ratio, width)] = (blk, off, (e >= 0).unsqueeze(-1))
        blk, off, keep = addr
        out = arena[blk, off]
        return out * keep.to(out.dtype)

    # ---- the server's contract ---------------------------------------------------
    @torch.inference_mode()
    def forward(self, token_ids: torch.Tensor, positions: torch.Tensor, kv_cache=None,
                slot_mapping=None, block_table=None, seq_lens=None, query_start_loc=None,
                num_decodes: int = 0, num_prefills: int = 0, max_seq_len: int = 0,
                window_plane_table=None, sample_indices=None):
        """Flat ``token_ids`` ``[T]`` -> logits ``[T, vocab]`` fp32. Each sequence's
        last row holds its logits; the other rows are zero.

        ``sample_indices`` (one flat row per request, the row the model runner
        samples): the result is ``[num_reqs, vocab]``, request i at row i. Every
        road already heads only each request's last row, so this only drops the
        zero rows: a 16,384-row chunk of V4-Flash (vocab 129,280) allocated
        8.47 GB of fp32 zeros for them."""
        if token_ids.dim() != 1 or slot_mapping is None or block_table is None:
            raise ValueError("V41PagedRunner needs a flat batch with slot_mapping and block_table")
        if self._prof is not None and not self._prof._active:
            from tnd.models.deepseek_v41_profile import batch_meta
            return self._prof.run_step(
                lambda: self.forward(token_ids, positions, kv_cache, slot_mapping, block_table,
                                     seq_lens, query_start_loc, num_decodes, num_prefills,
                                     max_seq_len, window_plane_table, sample_indices),
                batch_meta(token_ids, positions, query_start_loc, self._ep_plan,
                           slot_mapping))
        T = token_ids.shape[0]
        if self._bt_like is None:
            self._bt_like = (int(block_table.shape[1]), block_table.dtype)
        self._step_max_len = int(max_seq_len)       # the step's host bound on any row's length
        if (T and num_prefills == 0 and num_decodes == T and _decode_road() == "fast"
                and self._decode_only_convoy()):
            if sample_indices is not None and int(sample_indices.shape[0]) != T:
                raise ValueError(f"a decode step of {T} rows was asked for "
                                 f"{int(sample_indices.shape[0])} sampled rows")
            return self._forward_decode(token_ids, positions, slot_mapping, block_table,
                                        int(max_seq_len), window_plane_table)
        qsl = [0, T] if query_start_loc is None else [int(v) for v in query_start_loc.tolist()]
        if qsl[-1] != T or block_table.shape[0] != len(qsl) - 1:
            raise ValueError(f"query_start_loc {qsl} does not describe {T} tokens in "
                             f"{block_table.shape[0]} rows")
        # `compact`: request i's logits at row i ([n, vocab]), not at its last flat row
        compact = sample_indices is not None
        if compact and int(sample_indices.shape[0]) != len(qsl) - 1:
            raise ValueError(f"V41PagedRunner returns one row per request, {len(qsl) - 1}; "
                             f"the runner asked for {int(sample_indices.shape[0])}")
        if bool(self.window_planes) != (window_plane_table is not None):
            raise ValueError("window planes: the runner has %d planes but the batch %s a "
                             "plane table" % (self.window_planes,
                                              "carries" if window_plane_table is not None
                                              else "has no"))
        self._planes = window_plane_table
        sm = slot_mapping.long()
        self.tokens[torch.where(sm >= 0, sm, torch.full_like(sm, self.trash_block * self.block_size))] = token_ids
        n = len(qsl) - 1
        out = torch.zeros(n if compact else T, self.cfg.vocab_size, device=token_ids.device)
        lens = [qsl[i + 1] - qsl[i] for i in range(n)]
        moes = self._ep_moes() if self._ep_plan is not None else []
        if _one_forward():
            self._forward_one(qsl, lens, token_ids, positions, block_table, sm, out, moes,
                              compact_out=compact)
            return out
        if not moes:
            singles = [i for i in range(n) if lens[i] == 1]
            for i in (i for i in range(n) if lens[i] > 1):
                self._run_row(i, qsl, token_ids, positions, block_table, sm, out, compact)
            if singles:
                self._run_singles(singles, qsl, token_ids, positions, block_table, sm, out,
                                  compact)
            return out
        # Under the EP convoy: the group-agreed forwards, the same on every rank
        # (tnd._ep_runner.schedule; V4ForCausalLM._forward_paged_lockstep).
        from tnd._ep_runner import schedule
        plan = self._ep_plan
        if T != plan.tokens:
            raise RuntimeError(f"EP lockstep: the batch carries {T} tokens but the convoy "
                               f"padded this step to {plan.tokens}")
        first = [int(positions[qsl[i]]) for i in range(n)]
        sch = schedule(lens, first, plan, merge_context=False)
        for mo in moes:
            mo._ep_pad_rows = plan.tokens
        try:
            for i, _p in sch.multi:
                self._run_row(i, qsl, token_ids, positions, block_table, sm, out, compact)
            for _ in range(sch.dummy_multi + (sch.single_forward == "dummy")):
                self._dummy_pass()
            if sch.single_forward == "real":
                self._run_singles(sch.singles, qsl, token_ids, positions, block_table, sm, out,
                                  compact)
        finally:
            for mo in moes:
                mo._ep_pad_rows = None
        return out

    def _forward_decode(self, token_ids, positions, slot_mapping, block_table, max_seq_len: int,
                        window_plane_table) -> torch.Tensor:
        """A pure-decode step: every row holds one token, row i is token i. No value
        is read back from the GPU; ``max_seq_len`` (the server's host int, the
        longest row's length counting this token) sizes the indexer's width."""
        from tnd.graph_fit import GRAPH_HITS
        T = token_ids.shape[0]
        if block_table.shape[0] != T:
            raise ValueError(f"a decode step of {T} tokens carries {block_table.shape[0]} "
                             "block-table rows")
        if bool(self.window_planes) != (window_plane_table is not None):
            raise ValueError("window planes: the runner and the batch disagree")
        self._planes = window_plane_table
        g = self.graphs
        if g is not None and g.can_replay(token_ids):
            key, why = g.select(T, max_seq_len, block_table, self._ep_plan is not None)
            if key is not None:
                self.graph_replays += 1
                GRAPH_HITS.record("decode", True, T)
                return g.run(key, T, token_ids, positions, slot_mapping.long(), block_table)
            self._graph_eager[why] = self._graph_eager.get(why, 0) + 1
            GRAPH_HITS.record("decode", False, T, why)
        # The model runner's own capture passes max_seq_len=0: the step then takes
        # the smallest context bucket, which is that graph's `graph_ctx_limit`.
        if max_seq_len <= 0:
            from tnd.models.deepseek_v41_graphs import ctx_buckets
            max_seq_len = ctx_buckets()[0]
        return self._decode_at(token_ids, positions, slot_mapping.long(), block_table,
                               max_seq_len)

    def _decode_only_convoy(self) -> bool:
        """Is this step one single forward on every rank? True off EP, and under
        the convoy when no rank prefills: `tnd._ep_runner.schedule` then keeps the
        pads as 1-token rows and every rank runs exactly one forward over all its
        rows. That is the step a decode graph captures."""
        p = self._ep_plan
        return p is None or (not p.has_prefill and int(p.multi_rows) == 0)

    def _decode_at(self, token_ids, positions, sm, block_table, ctx_len: int) -> torch.Tensor:
        """The decode step itself, at the indexer widths of a context of ``ctx_len``
        tokens: the tokens-arena write, then one pass over the one-token rows. What a
        decode graph captures (`V41DecodeGraphs._run_static`); eager otherwise."""
        T = token_ids.shape[0]
        self.tokens[torch.where(sm >= 0, sm, torch.full_like(sm, self.trash_block * self.block_size))] = token_ids
        self._decode_max_len = int(ctx_len)
        try:
            return self._pass(token_ids.view(T, 1), positions, block_table, sm.view(T, 1),
                              self._planes)
        finally:
            self._decode_max_len = 0

    def _forward_one(self, qsl, lens, token_ids, positions, block_table, sm, out, moes,
                     compact_out: bool = False):
        """Every row of the step in one layer loop (``TND_V41_ONE_FORWARD=1``).

        Under the EP convoy the batch carries ``T == plan.tokens`` rows, and every
        rank's single dispatch per layer is bounded by that M (``V4MoE._ep_pad_rows``).
        The pad rows of a prefilling group are left out of the pass: the FlashInfer
        all-to-all sends only real tokens under that bound, the legacy dispatch pads
        inside the MoE (``ep_pad_dispatch_rows``), and the Engram exchange is fixed
        capacity. So a decode-only rank computes its own tokens, not a peer's
        prefill-sized pad. On a decode-only step the pads stay 1-token rows, as
        ``_ep_runner.schedule`` keeps them."""
        n, T = len(lens), token_ids.shape[0]
        if not self._one_forward_logged:
            # run_v41_dep_first.sh checks every rank for this line: ranks in different
            # modes make different numbers of MoE dispatches, and the convoy traps.
            logger.info("DeepSeek-V4.1 one forward per step: ON (TND_V41_ONE_FORWARD=1)")
            self._one_forward_logged = True
        skip = frozenset()
        if moes:
            plan = self._ep_plan
            if T != plan.tokens:
                raise RuntimeError(f"EP lockstep: the batch carries {T} tokens but the convoy "
                                   f"padded this step to {plan.tokens}")
            if plan.has_prefill:
                skip = plan.pad_rows
        singles = [i for i in range(n) if lens[i] == 1 and i not in skip]
        multi = [i for i in range(n) if lens[i] > 1 and i not in skip]
        groups = ([(singles, 1)] if singles else []) + [([i], lens[i]) for i in multi]
        # A prefilling convoy's exchanges are bounded by one value on every rank,
        # replay or eager, so a captured step (which bakes the bound in) agrees
        # with its peers' eager steps. A decode-only convoy keeps T_group.
        prefilling = bool(moes) and self._ep_plan.has_prefill
        bound = self._ep_bound if (prefilling and self._ep_bound) else T
        if prefilling and len(multi) == 1 and self.chunk_graphs is not None \
                and self.chunk_graphs.can_replay(token_ids):
            from tnd.graph_fit import GRAPH_HITS
            i, S = multi[0], lens[multi[0]]
            key, why = self.chunk_graphs.select(len(singles), S, self._step_max_len, block_table)
            if key is not None:
                dev = token_ids.device
                rows = torch.tensor(singles, dtype=torch.long, device=dev)
                starts = torch.tensor([qsl[j] for j in singles], dtype=torch.long, device=dev)
                lo, hi = qsl[i], qsl[i + 1]
                for mo in moes:
                    mo._ep_pad_rows = bound
                try:
                    lg_d, lg_c = self.chunk_graphs.run(
                        key, (token_ids[starts], positions[starts], sm[starts], block_table[rows]),
                        (token_ids[lo:hi], positions[lo:hi], sm[lo:hi], block_table[i:i + 1]))
                finally:
                    for mo in moes:
                        mo._ep_pad_rows = None
                if singles:
                    out[rows if compact_out else starts] = lg_d
                out[i if compact_out else hi - 1] = lg_c[0]
                self.chunk_replays += 1
                GRAPH_HITS.record("later_chunk", True, S)
                return
            self._chunk_eager[why] = self._chunk_eager.get(why, 0) + 1
            GRAPH_HITS.record("later_chunk", False, S, why)
        for mo in moes:
            mo._ep_pad_rows = bound
        try:
            logits = self._pass_packed(groups, qsl, token_ids, positions, block_table, sm,
                                       compact=bool(skip))
        finally:
            for mo in moes:
                mo._ep_pad_rows = None
        for (rows, S), lg in zip(groups, logits):
            out[torch.tensor([i if compact_out else qsl[i] + S - 1 for i in rows],
                             device=token_ids.device)] = lg

    def _run_row(self, i, qsl, token_ids, positions, block_table, sm, out,
                 compact: bool = False):
        lo, hi = qsl[i], qsl[i + 1]
        planes = None if self._planes is None else self._planes[i:i + 1]
        lg = self._pass(token_ids[lo:hi].unsqueeze(0), positions[lo:lo + 1],
                        block_table[i:i + 1], sm[lo:hi].unsqueeze(0), planes)
        out[i if compact else hi - 1] = lg[0]

    def _run_singles(self, singles, qsl, token_ids, positions, block_table, sm, out,
                     compact: bool = False):
        dev = token_ids.device
        rows = torch.tensor(singles, device=dev)
        starts = torch.tensor([qsl[i] for i in singles], device=dev)
        planes = None if self._planes is None else self._planes[rows]
        out[rows if compact else starts] = self._pass(
            token_ids[starts].unsqueeze(1), positions[starts], block_table[rows],
            sm[starts].unsqueeze(1), planes)

    # ---- one pass: B rows with S new tokens each ---------------------------------
    def _pass(self, toks: torch.Tensor, starts: torch.Tensor, bt: torch.Tensor,
              slots: torch.Tensor, planes=None) -> torch.Tensor:
        m, cfg = self.model, self.cfg
        B, S = toks.shape
        starts = starts.long()
        bt = self._steer_pads(bt, slots)
        pos = starts.view(B, 1) + torch.arange(S, device=toks.device)
        ctx = self._new_ctx(starts, S)
        attend = self._road(ctx)
        hashes = (self._hashes(toks, starts, bt, safe=ctx["decode"] or ctx["chunk"])
                  if m.hasher is not None else None)
        h = m.embed(toks).unsqueeze(2).repeat(1, 1, cfg.hc_mult, 1)
        pre = h.new_zeros(B, S, cfg.hc_mult, dtype=torch.float32)
        pre[..., 0] = 1.0
        mhc = self._mhc_step()
        pend = (None, h, None, None)
        for blk in m.layers:
            if blk.engram is not None:
                h = mhc.expand(pend)
                h = blk.engram(h, hashes[:, :, m._engram_index[blk.role.layer], :],
                               reduce=m.engram_reduce,
                               lookup=(m.engram_lookup or {}).get(blk.role.layer))
                pend = (None, h, None, None)
            h, x, post, comb, pre = mhc.collapse(pend, blk, "attn", pre)
            x = attend(blk, x, starts, pos, bt, slots, ctx, planes)
            h, xn, post, comb, pre = mhc.collapse((x, h, post, comb), blk, "ffn", pre)
            x = blk.ffn(xn)
            pend = (x, h, post, comb)
        h = V41Block.hc_pre(mhc.expand(pend), pre)
        return F.linear(m.norm(h)[:, -1].float(), m.head.weight)

    def _mhc_step(self) -> _MhcStep:
        """The layer loops' mHC chain in the mode `_mhc_fused_mode` picks for this
        runner's device (read once; a graph records the mode it was captured in)."""
        mode = getattr(self, "_mhc_mode", None)
        if mode is None:
            mode = self._mhc_mode = _mhc_fused_mode(self.model.embed.weight.device)
        return _MhcStep(mode)

    def _hashes(self, toks: torch.Tensor, starts: torch.Tensor, bt: torch.Tensor,
                safe: bool = False) -> torch.Tensor:
        """Engram hash ids of rows ``toks [B, S]`` starting at ``starts``; the look-back
        tokens before each row come from the token arena. ``safe``: see `_token_slots`."""
        hs = self.model.hasher
        K = hs.lookback
        back = starts.view(-1, 1) - K + torch.arange(K, device=toks.device)
        prev = self.tokens[self._token_slots(bt, back, safe).clamp(min=0)]
        comp = torch.cat([hs.compress(prev, check=not safe), hs.compress(toks, check=not safe)],
                         dim=1)
        return hs.hash_ids(comp, starts)

    # ---- one pass over the whole step (TND_V41_ONE_FORWARD) -----------------------
    def _pass_packed(self, groups, qsl, token_ids, positions, block_table, sm,
                     compact: bool = False) -> list:
        """One layer loop over the step's tokens, packed as ``[1, T]``.
        ``groups``: ``[(rows, S)]``, each a set of rows with S new tokens that attend
        together. Returns each group's last-token logits ``[B_g, vocab]``.

        ``compact=False``: every token of the batch is in the pass; a token in no
        group takes part in every per-token op and gets zero attention.
        ``compact=True``: only the groups' tokens are packed, in batch order
        (``_forward_one`` drops the convoy's pad rows this way)."""
        m, cfg = self.model, self.cfg
        T, dev = token_ids.shape[0], token_ids.device
        pmap = None
        if compact:
            keep = sorted(p for rows, S in groups for i in rows for p in range(qsl[i], qsl[i] + S))
            keep_t = torch.tensor(keep, dtype=torch.long, device=dev)
            pmap = torch.full((T,), -1, dtype=torch.long, device=dev)
            pmap[keep_t] = torch.arange(len(keep), device=dev)
            token_ids_packed = token_ids[keep_t]
        else:
            token_ids_packed = token_ids
        Tp = token_ids_packed.shape[0]
        G = []
        for rows, S in groups:
            r = torch.tensor(rows, device=dev)
            lo = torch.tensor([qsl[i] for i in rows], device=dev)
            idx = lo.view(-1, 1) + torch.arange(S, device=dev)          # [B, S] packed positions
            starts = positions[lo].long()
            G.append({"idx": idx, "pidx": idx if pmap is None else pmap[idx], "starts": starts,
                      "pos": starts.view(-1, 1) + torch.arange(S, device=dev),
                      "bt": self._steer_pads(block_table[r], sm[idx]), "slots": sm[idx],
                      "planes": None if self._planes is None else self._planes[r],
                      "ctx": self._new_ctx(starts, S)})
        return self._layers_packed(G, token_ids_packed, token_ids, block_table)

    def _chunk_at(self, ids, pos, sl, bt, D_b: int, S_b: int, n_real, ctx_len: int) -> tuple:
        """A prefill-bearing convoy step on the prompt-reading rank, at fixed shapes:
        ``D_b`` one-token rows (``ids[:D_b]``, block-table rows ``0..D_b-1``) and one
        chunk row of ``S_b`` tokens (``ids[D_b:]``, block-table row ``D_b``) of which
        ``n_real`` (a device scalar) are real, at the indexer widths of a context of
        ``ctx_len`` tokens. The tokens-arena write, then one packed layer loop.
        Returns ``(decode rows' logits [D_b, vocab], the chunk's [1, vocab])``. What a
        chunk graph captures (`V41ChunkGraphs._run_static`)."""
        dev = ids.device
        bt = self._steer_pads(bt, torch.cat([sl[:D_b].view(D_b, 1), sl[D_b:D_b + 1].view(1, 1)]))
        self.tokens[torch.where(sl >= 0, sl, torch.full_like(sl, self.trash_block * self.block_size))] = ids
        self._decode_max_len = int(ctx_len)
        # The exchange's row bound is baked into the recording: it must be the one
        # every rank uses on a prefilling convoy step (`_forward_one`: `_ep_bound`).
        # Without it the capture bounded the exchange by its own D_b + S_b rows and
        # the replaying rank deadlocked its peers (box 57666528, 2026-10-25).
        moes = self._ep_moes()
        for mo in moes:
            mo._ep_pad_rows = self._ep_bound or (D_b + S_b)
        try:
            G = []
            idx_d = torch.arange(D_b, device=dev).view(D_b, 1)
            starts_d = pos[:D_b].long()
            G.append({"idx": idx_d, "pidx": idx_d, "starts": starts_d, "pos": starts_d.view(D_b, 1),
                      "bt": bt[:D_b], "slots": sl[:D_b].view(D_b, 1), "planes": None,
                      "ctx": self._new_ctx(starts_d, 1)})
            idx_c = (D_b + torch.arange(S_b, device=dev)).view(1, S_b)
            start_c = pos[D_b:D_b + 1].long()
            ctx_c = self._new_ctx(start_c, S_b)
            ctx_c["n_real"] = n_real
            G.append({"idx": idx_c, "pidx": idx_c, "starts": start_c,
                      "pos": start_c.view(1, 1) + torch.arange(S_b, device=dev).view(1, S_b),
                      "bt": bt[D_b:D_b + 1], "slots": sl[D_b:].view(1, S_b), "planes": None,
                      "ctx": ctx_c})
            lg_d, lg_c = self._layers_packed(G, ids, ids, bt)
        finally:
            self._decode_max_len = 0
            for mo in moes:
                mo._ep_pad_rows = None
        return lg_d, lg_c

    def _layers_packed(self, G: list, token_ids_packed, token_ids, block_table) -> list:
        """The packed layer loop over ``G``'s groups (`_pass_packed`, `_chunk_at`).
        ``token_ids_packed`` is the pass's token row; ``token_ids`` the batch's, which
        the groups' ``idx`` index. Returns each group's last-token logits."""
        m, cfg = self.model, self.cfg
        Tp, dev = token_ids_packed.shape[0], token_ids_packed.device
        toks = token_ids_packed.view(1, Tp)
        hashes = None
        if m.hasher is not None:
            # Every token first gets the ids of the step hashed as one row from position
            # 0: valid ids of the right shape, so a token in no group (an uncompacted
            # EP pad) looks up a real row whose output is dropped. Each group's tokens
            # then get their own ids. A compacted pass may hold no token at all (a
            # rank with only pads); its lookup still makes the exchange's calls.
            if Tp == 0:
                lay = m.hasher.layout
                hashes = torch.zeros(1, 0, len(lay.layer_ids), lay.n_hash_cols,
                                     dtype=torch.long, device=dev)
            else:
                hashes = self._hashes(toks, torch.zeros(1, dtype=torch.long, device=dev),
                                      block_table[:1], safe=True)   # filler ids: no bounds check
            for g in G:
                hashes[0, g["pidx"]] = self._hashes(token_ids[g["idx"]], g["starts"], g["bt"],
                                                    safe=g["ctx"]["decode"] or g["ctx"]["chunk"])
        h = m.embed(toks).unsqueeze(2).repeat(1, 1, cfg.hc_mult, 1)
        pre = h.new_zeros(1, Tp, cfg.hc_mult, dtype=torch.float32)
        pre[..., 0] = 1.0
        mhc = self._mhc_step()
        pend = (None, h, None, None)
        for blk in m.layers:
            if blk.engram is not None:
                h = mhc.expand(pend)
                h = blk.engram(h, hashes[:, :, m._engram_index[blk.role.layer], :],
                               reduce=m.engram_reduce,
                               lookup=(m.engram_lookup or {}).get(blk.role.layer))
                pend = (None, h, None, None)
            h, x, post, comb, pre = mhc.collapse(pend, blk, "attn", pre)
            att = torch.zeros_like(x)
            for g in G:
                y = self._road(g["ctx"])(blk, x[0, g["pidx"]], g["starts"], g["pos"], g["bt"],
                                         g["slots"], g["ctx"], g["planes"])
                att[0, g["pidx"]] = y.to(att.dtype)
            h, xn, post, comb, pre = mhc.collapse((att, h, post, comb), blk, "ffn", pre)
            x = blk.ffn(xn)
            pend = (x, h, post, comb)
        hn = m.norm(V41Block.hc_pre(mhc.expand(pend), pre))[0]           # [Tp, dim]
        out = []
        for g in G:
            n = g["ctx"].get("n_real")
            last = g["pidx"][:, -1] if n is None else g["pidx"][:, 0] + n - 1
            out.append(F.linear(hn[last].float(), m.head.weight))
        return out

    def _window_lists(self, starts: torch.Tensor, S: int, win: int, from_zero: bool):
        """Per-query index lists into the window table, in the reference's order.

        The table holds positions ``start - win + 1 .. start + S - 1``; table
        index ``j`` is position ``start - win + 1 + j``. Query ``i`` attends
        positions ``max(0, p - win + 1) .. p`` (``p = start + i``), ascending.
        A prefill from position 0 lists the valid entries first and pads at the
        end, ``min(S, win)`` wide (reference ``get_window_topk_idxs``, prefill).
        Otherwise the list is ``win`` wide with the empty entries first, as the
        reference's ring is read at a decode step.
        """
        B, dev = starts.shape[0], starts.device
        i = torch.arange(S, device=dev).view(1, S, 1)
        if from_zero:
            k = torch.arange(min(S, win), device=dev).view(1, 1, -1)
            p = (i - win + 1).clamp(min=0) + k                     # positions
            idx = torch.where(p > i, -1, p + win - 1)              # table index of p
            return idx.expand(B, S, -1).int()
        j = torch.arange(win, device=dev).view(1, 1, win)
        posn = starts.view(B, 1, 1) + i - win + 1 + j              # the position listed
        idx = torch.where(posn < 0, -1, i + j)
        return idx.int()

    def _window_slots(self, bt, planes, pos, safe: bool = False):
        """Window-store slots of positions ``pos [B, K]``: token slots through the
        block table, or plane slots through the plane table. -1 for ``pos < 0`` and
        for a block with no plane."""
        if planes is None:
            return self._token_slots(bt, pos, safe)
        s = self.window.slots_for_positions_batched(planes, pos, graph_safe=safe)
        return torch.where(s >= 0, s, torch.full_like(s, -1))

    def _attention(self, blk: V41Block, x, starts, pos, bt, slots, ctx, planes=None):
        m, r, a, cfg = self.model, blk.role, blk.attn, self.cfg
        B, S = x.shape[:2]
        win = cfg.window_size
        freqs = m._freqs(r)
        f_tok = freqs[pos]                                          # [B, S, rd/2]
        rp = dict(positions=pos, table=freqs)                       # the fused rotations (row 2)
        q, qr = a.queries(x, f_tok, **rp)
        # This pass's rows are stored for the passes after it, and used here
        # straight from kv_new: the store returns exactly these values (it is
        # lossless), and a block in the middle of a long chunk has no plane.
        w_slots = slots if planes is None else torch.where(
            slots >= 0, self._window_slots(bt, planes, pos), torch.full_like(slots, -1))
        kv_new = a.window_kv_write(x, f_tok, self.window, r.layer, w_slots.reshape(-1), **rp)  # [B, S, D]
        prev_pos = starts.view(B, 1) - win + 1 + torch.arange(win - 1, device=x.device)
        prev_slots = self._window_slots(bt, planes, prev_pos)
        prev = self.window.read_planned(r.layer, prev_slots,
                                        (prev_pos >= 0) & (prev_slots >= 0))  # [B, win-1, D]
        tab = torch.cat([prev, kv_new.to(prev.dtype)], dim=1)       # [B, win-1+S, D]
        from_zero = bool((starts == 0).all())
        idxs = self._window_lists(starts, S, win, from_zero)
        kv = tab
        if r.ratio:
            ratio = r.ratio
            n_ent = (starts + S) // ratio                           # per row
            width = int(n_ent.max())
            new = self._compress(blk, x, starts, pos, bt) if r.kv_source else None
            if r.index_source:
                sel = self._select(blk, x, qr, new, starts, pos, bt, f_tok, n_ent, width,
                                   tab.shape[1], ctx, rp)
                ctx["picked"][r.layer] = sel
            else:
                sel = ctx["picked"][r.topk_from]
            if new is not None:
                self._write_entries(blk, new, bt)
            comp = self._gather_entries(self.comp[r.kv_from], bt, n_ent, width, ratio)
            kv = torch.cat([tab, comp], dim=1)
            idxs = torch.cat([idxs, sel], dim=-1)
        return a.project(a.attend(q, kv, idxs), f_tok, **rp)

    # ---- the decode road: a pass of 1-token rows (module docstring) ---------------
    def _new_ctx(self, starts: torch.Tensor, S: int) -> dict:
        """One pass's state across its layers: the reference road's selections
        (``picked``, entry numbers) or the decode road's (``flat``, arena flat ids),
        and layer 20's candidate blocks. ``decode``: a pass of 1-token rows takes
        `_attention_decode`; ``chunk``: one row of at least a window of tokens takes
        `_attention_chunk` (both are the no-host-read roads)."""
        fast = _decode_road() == "fast"
        return {"picked": {}, "flat": {}, "cand": None, "widths": {}, "n_ent": {}, "flat_ids": {},
                "decode": S == 1 and fast,
                "chunk": fast and S >= self.cfg.window_size and starts.shape[0] == 1,
                "starts": starts, "S": S}

    def _decode_width(self, ctx: dict, ratio: int) -> int:
        """The padded entry count of a pass at ``ratio``: the longest row's entries
        after this pass. A pure-decode step (and a captured pass) knows the length
        from the host (``_decode_max_len``); a group inside a mixed step reads its
        longest position once per pass (that step already reads
        ``query_start_loc``), so a long prompt in the same step does not widen the
        decode rows' indexer. With the exact length the width equals the row's
        entry count, and the padded top-k is the reference's."""
        w = ctx["widths"]
        if "len" not in w:
            w["len"] = (self._decode_max_len if self._decode_max_len > 0
                        else int(ctx["starts"].max()) + ctx["S"])
        if ratio not in w:
            w[ratio] = w["len"] // ratio
        return w[ratio]

    def _attention_decode(self, blk: V41Block, x, starts, pos, bt, slots, ctx, planes=None):
        """``_attention`` for ``x [B, 1, dim]``: the same arithmetic, reading only the
        selected compressed entries (module docstring)."""
        m, r, a, cfg = self.model, blk.role, blk.attn, self.cfg
        B = x.shape[0]
        win = cfg.window_size
        freqs = m._freqs(r)
        f_tok = freqs[pos]                                          # [B, 1, rd/2]
        rp = dict(positions=pos, table=freqs)                       # the fused rotations (row 2)
        q, qr = a.queries(x, f_tok, **rp)
        # The pass's addressing, computed once for every layer (plan-2026-11-01
        # C1/D2a; V4's `plan_window`): the window slots of the previous win-1
        # positions and their validity depend on the batch, not the layer.
        addr = ctx.setdefault("win_addr", None)
        if addr is None:
            prev_pos = starts.view(B, 1) - win + 1 + torch.arange(win - 1, device=x.device)
            prev_slots = self._window_slots(bt, planes, prev_pos, True)
            w_slots = slots if planes is None else torch.where(
                slots >= 0, self._window_slots(bt, planes, pos, True), torch.full_like(slots, -1))
            addr = ctx["win_addr"] = (prev_slots, (prev_pos >= 0) & (prev_slots >= 0),
                                      w_slots.reshape(-1))
        prev_slots, prev_valid, w_slots = addr
        kv_new = a.window_kv_write(x, f_tok, self.window, r.layer, w_slots, **rp)  # [B, 1, D]
        if window_read_fused(x):
            # D2b: the store read, the dequantisation, the validity and the cat in
            # one launch (`kernels/v41_window_triton.py`)
            tab = window_read(self.window.vals[r.layer], self.window.scales[r.layer],
                              prev_slots, prev_valid, kv_new)       # [B, win, D]
        else:
            prev = self.window.read_planned(r.layer, prev_slots, prev_valid)   # [B, win-1, D]
            tab = torch.cat([prev, kv_new.to(prev.dtype)], dim=1)   # [B, win, D]
        flat = None
        if r.ratio:
            n_ent = ctx["n_ent"].get(r.ratio)
            if n_ent is None:                                       # [B], one per pass and ratio
                n_ent = ctx["n_ent"][r.ratio] = (starts + 1) // r.ratio
            width = self._decode_width(ctx, r.ratio)
            new = self._compress_decode(blk, x, starts, bt, ctx) if r.kv_source else None
            if r.index_source:
                flat = self._select_decode(blk, x, qr, new, bt, f_tok, n_ent, width, ctx, rp)
                ctx["flat"][r.layer] = flat
            else:
                flat = ctx["flat"][r.topk_from]
            if new is not None:
                self._write_entries_decode(blk, new, bt, ctx)
        o = self._decode_attend(a, q, tab, starts, r, flat, ctx)     # [B, 1, H, D]
        return a.project(o, f_tok, **rp)

    def _compress_decode(self, blk: V41Block, x, starts, bt, ctx=None):
        """One token per row into a KV source: ``(latent [B, D], entry [B], closes [B])``.

        Ratio 1: every row makes entry ``p``. Ratio r: a row at ``p % r == r - 1``
        pools its group (the ``r - 1`` parked rows plus this one) into entry
        ``p // r``; any other row parks its ``(kv, score)`` in ``pend`` at the
        group's block. The write a row does not make goes to the trash block.
        The group addressing depends on the batch and the ratio only, so a pass
        computes it once per ratio (``ctx``)."""
        c, ratio, layer = blk.attn.compressor, blk.role.ratio, blk.role.layer
        B = x.shape[0]
        kv, score = c.project(x)                                    # [B, 1, D]
        if ratio == 1:
            return (c.pool(kv, None, x.dtype)[:, 0], starts,
                    torch.ones(B, dtype=torch.bool, device=x.device))
        pk, ps = self.pend[layer]
        cache = ctx.setdefault("comp_addr", {}) if ctx is not None else {}
        addr = cache.get(ratio)
        if addr is None:
            g = starts // ratio
            lead = starts % ratio
            closes = lead == ratio - 1
            gblk = self._entry_addr(bt, g.view(B, 1), ratio)[0].view(B)
            park = torch.where(closes, torch.full_like(gblk, self.trash_block), gblk)
            lead_w = torch.where(closes, torch.zeros_like(lead), lead)
            addr = cache[ratio] = (g, closes, gblk, park, lead_w)
        g, closes, gblk, park, lead_w = addr
        lat = c.pool(torch.cat([pk[gblk], kv], dim=1),
                     torch.cat([ps[gblk], score], dim=1), x.dtype)[:, 0]
        pk[park, lead_w] = kv[:, 0]
        ps[park, lead_w] = score[:, 0]
        return lat, g, closes

    def _decode_addr(self, bt, ent: torch.Tensor, keep: torch.Tensor, ratio: int, ctx=None):
        """(block, entry-in-block) of one entry per row, the trash block where
        ``keep`` is false. Once per ratio in a pass (``ctx``): ``ent`` and ``keep``
        come from the batch's positions, the same on every layer of that ratio."""
        cache = ctx.setdefault("ent_addr", {}) if ctx is not None else {}
        addr = cache.get(ratio)
        if addr is None:
            e = torch.where(keep, ent, torch.full_like(ent, -1)).view(-1, 1)
            eb, eo = self._entry_addr(bt, e, ratio)
            addr = cache[ratio] = (eb[:, 0], eo[:, 0])
        return addr

    def _write_entries_decode(self, blk: V41Block, new, bt, ctx=None):
        a, r = blk.attn, blk.role
        lat, ent, keep = new
        f = self.model.freqs_compressed[ent * r.ratio].unsqueeze(1)  # [B, 1, rd/2]
        eb, eo = self._decode_addr(bt, ent, keep, r.ratio, ctx)
        arena = self.comp[r.layer]
        rows = a.cache_entries(lat.unsqueeze(1), f, positions=ent * r.ratio,
                               table=self.model.freqs_compressed,
                               dst=eb * arena.shape[1] + eo, out=arena.view(-1, arena.shape[-1]))
        if rows is not None:                                        # the chain: write here
            arena[eb, eo] = rows[:, 0]

    def _select_decode(self, blk, x, qr, new, bt, f_tok, n_ent, width: int, ctx, rp=None):
        """The entries each row attends, as arena flat ids ``[B, k]`` int32 (-1 = none),
        ``k = min(index_topk, width)``; in position order."""
        r, ix, cfg = blk.role, blk.attn.indexer, self.cfg
        B, dev = x.shape[0], x.device
        if width == 0:
            return torch.full((B, 0), -1, dtype=torch.int32, device=dev)
        if r.index_keys_from == r.layer and new is not None:
            lat, ent, keep = new
            f = self.model.freqs_compressed[ent * r.ratio].unsqueeze(1)
            eb, eo = self._decode_addr(bt, ent, keep, r.ratio, ctx)
            karena = self.keys[r.layer]
            rows = ix.keys(lat.unsqueeze(1), f, positions=ent * r.ratio,
                           table=self.model.freqs_compressed,
                           dst=eb * karena.shape[1] + eo, out=karena.view(-1, karena.shape[-1]))
            if rows is not None:
                karena[eb, eo] = rows[:, 0]
        k = min(cfg.index_topk, width)
        # D2c: the kernel writes the selection KEY of each bf16 score (the mask inside)
        # and V4's top-k kernel turns the keys into flat ids in entry order: two launches
        # for the mask, top-k, sort and addressing chain (`_select_fused`). Layer 20 keeps
        # the chain: its candidate blocks need the bf16 scores. Past TOPK_FLAT_MAX_KC
        # entries (the padded width, e.g. the 32k graph bucket) the fused path needs
        # FlashInfer's top-k (`topk_flat_wide`); without it, its fallback is torch top-k +
        # sort over int64 keys, slower than the chain's over bf16 scores (B200: 207 vs
        # 182 us at 1 x 32,768; 0.85x at every batch), so the chain stays.
        wide_chain = width > TOPK_FLAT_MAX_KC and not wide_topk_available()
        fused = (select_fused(x) and not r.candidate_source and self._select_fusable
                 and not wide_chain)
        if fused and not select_audit():
            return self._select_fused(ix, x, qr, f_tok, bt, n_ent, width, k, r, ctx, rp)
        s = self._index_scores(ix, x, qr, f_tok, self.keys[r.index_keys_from], bt, n_ent,
                               width, r.ratio, rp, ctx)             # [B, 1, width]
        lens = n_ent.view(B, 1, 1)
        inside = torch.arange(width, device=dev) < lens
        s = s.masked_fill(~inside, float("-inf"))
        if r.candidate_source:
            ctx["cand"] = select_candidate_blocks(s, lens, cfg.candidate_topk_blocks,
                                                  cfg.candidate_block_size)
        elif r.uses_candidates:
            s = s.masked_fill(~ctx["cand"], float("-inf"))
        ent = self._topk_entries(s[:, 0], n_ent, k)                  # [B, k]
        keep = ent < n_ent.view(B, 1)
        eb, eo = self._entry_addr(bt, torch.where(keep, ent, torch.full_like(ent, -1)), r.ratio)
        flat = eb * (self.block_size // r.ratio) + eo
        out = torch.where(keep, flat, torch.full_like(flat, -1)).int()
        if fused:                                                    # audit: both, the chain's ids go on
            got = self._select_fused(ix, x, qr, f_tok, bt, n_ent, width, k, r, ctx, rp)
            self._audit_select(r, s[:, 0], ent, keep, got, bt, n_ent, width, k)
        return out

    def _select_fused(self, ix, x, qr, f_tok, bt, n_ent, width: int, k: int, r, ctx, rp=None):
        """`_select_decode`'s ids from `V41Indexer.select_gathered`: the score kernel's key
        form and one top-k launch in place of the masks, top-k, sort and addressing (or
        FlashInfer's top-k past `TOPK_FLAT_MAX_KC`). Equal scores at the k-th place go to
        the lower entry."""
        q, w = ix.queries(x, qr, f_tok, **(rp or {}))
        arena = self.keys[r.index_keys_from]
        ids = self._decode_flat_ids(ctx, bt, n_ent, width, r.ratio, arena.shape[1])
        valid = ids >= 0
        if r.uses_candidates:
            valid = valid & ctx["cand"][:, 0]
        return ix.select_gathered(q, w, arena.view(-1, arena.shape[-1]), ids, valid, k, bt,
                                  r.ratio, self.block_size)

    def _audit_select(self, r, s, ent, keep, fused, bt, n_ent, width: int, k: int):
        """``TND_V41_SELECT_FUSED=audit``: per call, the rows whose fused entry set differs
        from the chain's, the rows with a difference outside the entries tied at the k-th
        score, and malformed fused rows (`_select_audit_rows`). Every call is read on the
        host, so eager only. A call with an off-tie or malformed row is a WARNING at once;
        totals per (ratio, width, torch top-k path) are logged every 100 steps."""
        if s.is_cuda and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("TND_V41_SELECT_FUSED=audit runs eagerly: set TND_V41_DECODE_GRAPHS=0")
        flat_all = self._index_flat_ids(bt, n_ent, width, r.ratio, self.block_size // r.ratio)
        d, o, bad = torch.stack(_select_audit_rows(s, ent, keep, fused, flat_all, k)).tolist()
        B = s.shape[0]
        key = (r.ratio, width, "multi-block" if _torch_topk_multiblock(B, width) else "single-block")
        tot = self._select_audit.setdefault(key, [0, 0, 0, 0, 0])
        for i, v in enumerate((1, B, d, o, bad)):
            tot[i] += v
        if o or bad:
            logger.warning("[V41_SELECT_AUDIT] FAIL layer %d ratio %d width %d torch %s: %d of %d "
                           "rows differ, %d outside the k-th tie, %d malformed",
                           r.layer, *key, d, B, o, bad)
        if r.layer == self._select_audit_first:
            self._select_audit_steps += 1
            if self._select_audit_steps % 100 == 0:
                for key, (calls, rows, d, o, bad) in sorted(self._select_audit.items()):
                    logger.info("[V41_SELECT_AUDIT] step %d ratio %d width %d torch %s: %d calls, "
                                "%d rows, %d rows differ, %d outside the k-th tie, %d malformed",
                                self._select_audit_steps, *key, calls, rows, d, o, bad)

    @staticmethod
    def _inside(ctx, n_ent, width: int, dev) -> torch.Tensor:
        """``[B, width]`` bool: entry ``j`` exists in the row (``j < n_ent``). Once per
        (width) in a pass."""
        cache = ctx.setdefault("inside", {})
        m = cache.get(width)
        if m is None:
            m = cache[width] = torch.arange(width, device=dev) < n_ent.view(-1, 1)
        return m

    @staticmethod
    def _topk_entries(s: torch.Tensor, n_ent: torch.Tensor, k: int) -> torch.Tensor:
        """The ``k`` best entries of each row of ``s [B, width]``, in position order.
        One top-k over the padded width, no host read. Where scores tie exactly it may
        pick other entries than a top-k over each row's own ``n_ent`` entries would;
        the scores picked are the same (``test_deepseek_v41_decode_road``)."""
        return s.topk(k, dim=-1, sorted=False).indices.sort(dim=-1).values

    def _decode_attend(self, a, q, tab, starts, r, flat, ctx=None) -> torch.Tensor:
        """Attention of ``q [B, 1, H, D]`` over this pass's window table ``tab [B, win, D]``
        and, on a compressed layer, the entries at arena flat ids ``flat [B, k]``.
        Returns ``[B, 1, H, D]``."""
        B, win, D = tab.shape
        comp = self.comp[r.kv_from].view(-1, D) if r.ratio else None
        has_ent = comp is not None and flat is not None and flat.shape[-1] > 0
        if q.is_cuda:
            o = self._decode_attend_cuda(a, q, tab, starts, comp if has_ent else None,
                                         flat if has_ent else None, ctx)
            if o is not None:
                return o
        widx = self._window_lists(starts, 1, win, False)            # [B, 1, win]
        if not has_ent:
            return a.attend(q, tab, widx, check=False)
        # The selected rows only, then the reference kernel over [window | selected]:
        # the same rows in the same order as the reference road's full table.
        k = flat.shape[-1]
        sel = comp[flat.clamp(min=0).long()] * (flat >= 0).unsqueeze(-1).to(comp.dtype)
        kv = torch.cat([tab, sel.to(tab.dtype)], dim=1)
        cols = torch.arange(win, win + k, device=q.device).expand(B, k)
        eidx = torch.where(flat >= 0, cols, torch.full_like(cols, -1)).unsqueeze(1)
        return a.attend(q, kv, torch.cat([widx, eidx.to(widx.dtype)], dim=-1), check=False)

    def _decode_attend_cuda(self, a, q, tab, starts, comp, flat, ctx=None):
        """The arena read in place: FlashInfer's sparse MLA decode where calibrated,
        else ``sparse_attn_2src``. None when neither kernel takes this call."""
        from tnd.kernels import v4_fi_sparse_decode as fi
        from tnd.kernels.v4_sparse_attn_split import HAVE_TRITON, sparse_attn_2src
        B, win, D = tab.shape
        H = q.shape[2]
        if D & (D - 1) or not HAVE_TRITON:
            return None
        tab_flat = tab.reshape(B * win, D)
        if tab_flat.dtype != q.dtype:
            tab_flat = tab_flat.to(q.dtype)
        # Window rows of this pass, left-packed: row j of `tab` is position
        # start - win + 1 + j, valid from j = win - min(start + 1, win). The same
        # list on every layer of the pass: computed once (``ctx``).
        widx = ctx.get("widx") if ctx is not None else None
        if widx is None:
            n_win = (starts + 1).clamp(max=win).view(B, 1)
            j = torch.arange(win, device=q.device).view(1, win)
            base = (torch.arange(B, device=q.device) * win).view(B, 1)
            widx = torch.where(j < n_win, base + (win - n_win) + j, torch.full_like(j, -1)).int()
            if ctx is not None:
                ctx["widx"] = widx
        if _fi_decode_allowed() and self._fi_ready(q, win) and fi.use_fi(B, H):
            o = fi.decode(q, tab_flat, comp, fi.index_table(widx, flat), a.attn_sink,
                          a.softmax_scale)
            return o.to(q.dtype)
        o = sparse_attn_2src(q[:, 0], tab_flat, widx, comp, flat, a.attn_sink, a.softmax_scale)
        return o.unsqueeze(1)

    def _fi_ready(self, q, win: int) -> bool:
        """Whether FlashInfer's sparse MLA decode can take ``q`` here. Calibrated at
        load by ``calibrate_decode_attention``; a runner built some other way
        calibrates on its first eager decode (never inside a capture)."""
        from tnd.kernels import v4_fi_sparse_decode as fi
        if q.device not in _FI_CALIBRATED:
            if torch.cuda.is_current_stream_capturing():
                return False
            calibrate_decode_attention(q.shape[2], q.shape[-1], win, q.device)
        return fi.supported(q, None, win)

    def _road(self, ctx: dict):
        if ctx["decode"]:
            return self._attention_decode
        if ctx["chunk"]:
            return self._attention_chunk
        return self._attention

    # ---- the chunk road: one row of S >= window tokens, no host reads ------------
    def _attention_chunk(self, blk: V41Block, x, starts, pos, bt, slots, ctx, planes=None):
        """`_attention` for one row of ``S`` tokens (a prompt chunk, a prefix-cache
        suffix) with every host read moved to the device: the window list is chosen
        per row by a device flag, the indexer width comes from `_decode_width`, the
        compressor's partial group and the selection are batched over the row
        (`_compress_chunk`, `_select_chunk`). Same arithmetic as the reference road;
        with the exact width it is bit-equal (``tests/test_deepseek_v41_chunk_road.py``)."""
        m, r, a, cfg = self.model, blk.role, blk.attn, self.cfg
        B, S = x.shape[:2]
        win = cfg.window_size
        freqs = m._freqs(r)
        f_tok = freqs[pos]                                          # [1, S, rd/2]
        rp = dict(positions=pos, table=freqs)                       # the fused rotations (row 2)
        q, qr = a.queries(x, f_tok, **rp)
        # The pass's addressing once for every layer (C3a, as the decode road's D2a):
        # the previous win-1 positions' slots and validity, this chunk's write slots,
        # and the window index lists (both `win` wide at S >= win; the row's start
        # picks one) depend on the batch, not the layer.
        addr = ctx.get("win_addr")
        if addr is None:
            prev_pos = starts.view(B, 1) - win + 1 + torch.arange(win - 1, device=x.device)
            prev_slots = self._window_slots(bt, planes, prev_pos, True)
            w_slots = slots if planes is None else torch.where(
                slots >= 0, self._window_slots(bt, planes, pos, True), torch.full_like(slots, -1))
            from_zero = (starts == 0).view(B, 1, 1)
            idxs = torch.where(from_zero, self._window_lists(starts, S, win, True),
                               self._window_lists(starts, S, win, False))
            addr = ctx["win_addr"] = (prev_slots, (prev_pos >= 0) & (prev_slots >= 0),
                                      w_slots.reshape(-1), idxs)
        prev_slots, prev_valid, w_slots, idxs = addr
        kv_new = a.window_kv_write(x, f_tok, self.window, r.layer, w_slots, **rp)
        if window_read_fused(x):
            tab = window_read(self.window.vals[r.layer], self.window.scales[r.layer],
                              prev_slots, prev_valid, kv_new)       # [1, win-1+S, D] (C3b)
        else:
            prev = self.window.read_planned(r.layer, prev_slots, prev_valid)
            tab = torch.cat([prev, kv_new.to(prev.dtype)], dim=1)   # [1, win-1+S, D]
        kv = tab
        if r.ratio:
            ratio = r.ratio
            n_tok = ctx.get("n_real", S)                            # real tokens: a device scalar in a captured pass
            n_ent = (starts + n_tok) // ratio                       # [1]
            width = self._decode_width(ctx, ratio)
            new = self._compress_chunk(blk, x, starts, bt, n_tok) if r.kv_source else None
            if r.index_source:
                sel = self._select_chunk(blk, x, qr, new, pos, bt, f_tok, n_ent, width,
                                         tab.shape[1], ctx, rp)
                ctx["picked"][r.layer] = sel
            else:
                sel = ctx["picked"][r.topk_from]
            if new is not None:
                self._write_entries_chunk(blk, new, bt)
            comp = self._gather_entries(self.comp[r.kv_from], bt, n_ent, width, ratio, ctx)
            kv = torch.cat([tab, comp], dim=1)
            idxs = torch.cat([idxs, sel], dim=-1)
        return a.project(a.attend(q, kv, idxs, check=False), f_tok, **rp)   # ids built here: no bounds check

    def _compress_chunk(self, blk: V41Block, x, starts, bt, n_tok=None):
        """The row's new entries: ``(latent [G, D], first entry [1], keep [G])`` with
        ``G = (S + ratio - 1) // ratio`` candidate groups, of which the first
        ``(lead + n) // ratio`` are whole (``lead`` = the parked rows of the group
        the row starts in; ``n`` = the row's real tokens, ``S`` unless a captured
        pass says otherwise). The rows of the last, unfinished group go to ``pend``
        at that group's block; a group that does not exist writes to the trash."""
        c, ratio, layer = blk.attn.compressor, blk.role.ratio, blk.role.layer
        S, dev = x.shape[1], x.device
        n_tok = S if n_tok is None else n_tok
        kv, score = c.project(x)                                    # [1, S, D]
        g0 = (starts // ratio).view(1)
        if ratio == 1:
            keep = torch.arange(S, device=dev) < n_tok
            return c.pool(kv, None, x.dtype)[0], g0, keep
        pk, ps = self.pend[layer]
        lead = (starts % ratio).view(1)                             # parked rows, 0..ratio-1
        blk0 = self._entry_addr(bt, g0.view(1, 1), ratio)[0].view(1)
        # the logical row sequence: the group's `lead` parked rows, then the S new
        rk = torch.cat([pk[blk0][0], kv[0]], dim=0)                 # [ratio-1+S, D]
        rs = torch.cat([ps[blk0][0], score[0]], dim=0)
        shift = (ratio - 1) - lead                                  # physical index of logical 0
        G = (S + ratio - 1) // ratio
        n_whole = ((lead + n_tok) // ratio).view(1)                 # whole groups, device
        t = torch.arange(G * ratio, device=dev)                     # logical index per member
        phys = (t + shift).clamp(max=rk.shape[0] - 1)
        lat = c.pool(rk[phys], rs[phys], x.dtype)                   # [G, D]
        keep = torch.arange(G, device=dev) < n_whole
        # the tail: logical rows n_whole*ratio .. lead+S-1 park at the next group's block
        j = torch.arange(ratio - 1, device=dev)
        tail = (lead + n_tok) - n_whole * ratio                     # [1], 0..ratio-1
        g_tail = torch.where(j < tail, (g0 + n_whole).expand(ratio - 1), torch.full_like(j, -1))
        bt_tail = self._entry_addr(bt, g_tail.view(1, -1), ratio)[0].view(-1)  # trash where no tail
        src = (n_whole * ratio + j + shift).clamp(max=rk.shape[0] - 1)
        pk[bt_tail, j] = rk[src]
        ps[bt_tail, j] = rs[src]
        return lat, g0, keep

    def _chunk_addr(self, bt, first: torch.Tensor, keep: torch.Tensor, ratio: int):
        """(block, entry-in-block) of entries ``first + 0 .. G-1``; the trash block
        where ``keep`` is false."""
        G = keep.shape[0]
        ent = first.view(1, 1) + torch.arange(G, device=keep.device).view(1, G)
        ent = torch.where(keep.view(1, G), ent, torch.full_like(ent, -1))
        eb, eo = self._entry_addr(bt, ent, ratio)
        return eb[0], eo[0], ent[0]

    def _chunk_freqs(self, first: torch.Tensor, G: int, ratio: int) -> torch.Tensor:
        f = self.model.freqs_compressed
        return f[((first.view(1) + torch.arange(G, device=f.device)) * ratio).clamp(max=f.shape[0] - 1)]

    def _write_entries_chunk(self, blk: V41Block, new, bt):
        a, r = blk.attn, blk.role
        lat, first, keep = new
        eb, eo, _ = self._chunk_addr(bt, first, keep, r.ratio)
        arena = self.comp[r.layer]
        rows = a.cache_entries(lat.unsqueeze(0), self._chunk_freqs(first, lat.shape[0], r.ratio),
                               positions=self._chunk_positions(first, lat.shape[0], r.ratio),
                               table=self.model.freqs_compressed,
                               dst=eb * arena.shape[1] + eo, out=arena.view(-1, arena.shape[-1]))
        if rows is not None:
            arena[eb, eo] = rows[0]

    def _chunk_positions(self, first: torch.Tensor, G: int, ratio: int) -> torch.Tensor:
        """The RoPE positions `_chunk_freqs` gathers, as a device tensor ``[G]``."""
        f = self.model.freqs_compressed
        return ((first.view(1) + torch.arange(G, device=f.device)) * ratio).clamp(max=f.shape[0] - 1)

    def _select_chunk(self, blk, x, qr, new, pos, bt, f_tok, n_ent, width: int, offset, ctx,
                      rp=None):
        """`_select` for one row with no host read: keys written as a batch, then the
        padded top-k over ``width``, with the reference's masking (entries past the
        row's end and candidate-masked entries score -inf). At the exact width the
        call is the reference road's; at a bucket width a query with fewer finite
        candidates than ``index_topk`` may break the tie among -inf entries
        differently (on the real model that needs fewer than 512 entries, where no
        entry is candidate-masked, so the two agree)."""
        r, ix, cfg = blk.role, blk.attn.indexer, self.cfg
        B, S = x.shape[:2]
        if width == 0:
            return torch.empty(B, S, 0, dtype=torch.int32, device=x.device)
        if r.index_keys_from == r.layer and new is not None:
            lat, first, keep = new
            eb, eo, _ = self._chunk_addr(bt, first, keep, r.ratio)
            karena = self.keys[r.layer]
            rows = ix.keys(lat.unsqueeze(0), self._chunk_freqs(first, lat.shape[0], r.ratio),
                           positions=self._chunk_positions(first, lat.shape[0], r.ratio),
                           table=self.model.freqs_compressed,
                           dst=eb * karena.shape[1] + eo, out=karena.view(-1, karena.shape[-1]))
            if rows is not None:
                karena[eb, eo] = rows[0]
        s = self._index_scores(ix, x, qr, f_tok, self.keys[r.index_keys_from], bt, n_ent,
                               width, r.ratio, rp)                  # [1, S, width]
        lens = ((pos + 1) // r.ratio).unsqueeze(-1)                  # [1, S, 1]
        inside = torch.arange(width, device=x.device) < lens
        s = s.masked_fill(~inside, float("-inf"))
        if r.candidate_source:
            ctx["cand"] = select_candidate_blocks(s, lens, cfg.candidate_topk_blocks,
                                                  cfg.candidate_block_size)
        elif r.uses_candidates:
            s = s.masked_fill(~ctx["cand"], float("-inf"))
        return V41Indexer.select(s, lens, cfg.index_topk, width, offset)

    # ---- compressor: complete groups, unfinished rows kept per block -------------
    def _compress(self, blk: V41Block, x, starts, pos, bt):
        """This step's new entries per row: ``[(row, first entry, latent [n, D])]``,
        before RoPE. A ratio-r source pools a group once its r-th token arrives;
        rows of an unfinished group wait in ``pend`` at the group's block."""
        c, ratio, layer = blk.attn.compressor, blk.role.ratio, blk.role.layer
        B, S = x.shape[:2]
        kv, score = c.project(x)
        out = []
        for b in range(B):
            start = int(starts[b])
            if ratio == 1:
                out.append((b, start, c.pool(kv[b], None, x.dtype)))
                continue
            pk, ps = self.pend[layer]
            lead = start % ratio
            g0 = start // ratio
            blk0 = int(self._entry_addr(bt[b:b + 1], torch.tensor([[g0]], device=x.device),
                                        ratio)[0])
            rk = torch.cat([pk[blk0, :lead], kv[b]], dim=0)
            rs = torch.cat([ps[blk0, :lead], score[b]], dim=0)
            whole = (rk.shape[0] // ratio) * ratio
            tail = rk.shape[0] - whole
            if tail:
                g_tail = g0 + whole // ratio
                bt_tail = int(self._entry_addr(bt[b:b + 1],
                                               torch.tensor([[g_tail]], device=x.device),
                                               ratio)[0])
                pk[bt_tail, :tail] = rk[whole:]
                ps[bt_tail, :tail] = rs[whole:]
            if whole:
                out.append((b, g0, c.pool(rk[:whole], rs[:whole], x.dtype)))
        return out

    def _entry_freqs(self, ratio: int, first: int, n: int) -> torch.Tensor:
        """RoPE rows of entries ``first .. first + n - 1``: an entry takes the
        position of its group's first token."""
        f = self.model.freqs_compressed           # entries exist only on compressed layers
        return f[torch.arange(first, first + n, device=f.device) * ratio]

    def _write_entries(self, blk: V41Block, new, bt):
        a, r = blk.attn, blk.role
        arena = self.comp[r.layer]
        for b, first, lat in new:
            ent = torch.arange(first, first + lat.shape[0], device=lat.device).view(1, -1)
            eb, eo = self._entry_addr(bt[b:b + 1], ent, r.ratio)
            rows = a.cache_entries(lat.unsqueeze(0), self._entry_freqs(r.ratio, first, lat.shape[0]),
                                   positions=ent[0] * r.ratio, table=self.model.freqs_compressed,
                                   dst=eb[0] * arena.shape[1] + eo[0],
                                   out=arena.view(-1, arena.shape[-1]))
            if rows is not None:
                arena[eb[0], eo[0]] = rows[0]

    # ---- indexer ------------------------------------------------------------------
    def _index_scores(self, ix, x, qr, f_tok, arena, bt, n_ent, width: int, ratio: int, rp=None,
                      ctx=None, valid=None, as_key=True):
        """Index scores ``[B, S, width]``, gathered and scored in slices of rows when the
        gathered keys (and their masked copy) plus the score temporaries would pass
        ``TND_V41_INDEX_SCORE_MB``. A decode batch has one query per row, so the query slices
        in ``V41Indexer.scores`` cannot bound it: at 128 rows over 60k entries the gathered
        keys alone are 2 GB, twice over. A row reads only its own queries and keys, so the
        result is unchanged."""
        B, S = x.shape[:2]
        q, w = ix.queries(x, qr, f_tok, **(rp or {}))   # once over every row (see V41Indexer.queries)
        if index_fused(q):
            # V4's kernels (row 3): no [B, S, H, width] temporary, so no slicing. One
            # query per row (decode): the entries read by flat id inside the kernel,
            # no [B, width, D] copy; else (a chunk, the reference road) one row's
            # entries gathered once and scored against all its queries.
            if S == 1:
                flat = (self._index_flat_ids(bt, n_ent, width, ratio, arena.shape[1]) if ctx is None
                        else self._decode_flat_ids(ctx, bt, n_ent, width, ratio, arena.shape[1]))
                return ix.score_gathered(q, w, arena.view(-1, arena.shape[-1]), flat, valid=valid,
                                         as_key=as_key)
            return torch.cat([
                ix.score_fused(q[b:b + 1], w[b:b + 1],
                               self._gather_entries(arena, bt[b:b + 1], n_ent[b:b + 1], width, ratio)[0])
                for b in range(B)], dim=0)
        per_row = width * (2 * arena.shape[-1] * arena.element_size() + 3 * S * ix.n_heads * q.element_size())
        budget = _index_score_budget_bytes()
        rows = B if budget <= 0 or per_row * B <= budget else max(1, budget // per_row)
        if rows >= B:
            return ix.score(q, w, self._gather_entries(arena, bt, n_ent, width, ratio))
        return torch.cat([
            ix.score(q[i:i + rows], w[i:i + rows],
                     self._gather_entries(arena, bt[i:i + rows], n_ent[i:i + rows], width, ratio))
            for i in range(0, B, rows)], dim=0)

    def _select(self, blk, x, qr, new, starts, pos, bt, f_tok, n_ent, width, offset, ctx, rp=None):
        r, ix, cfg = blk.role, blk.attn.indexer, self.cfg
        B, S = x.shape[:2]
        if width == 0:
            return torch.empty(B, S, 0, dtype=torch.int32, device=x.device)
        if r.index_keys_from == r.layer and new:
            karena = self.keys[r.layer]
            for b, first, lat in new:
                ent = torch.arange(first, first + lat.shape[0], device=x.device).view(1, -1)
                eb, eo = self._entry_addr(bt[b:b + 1], ent, r.ratio)
                k = ix.keys(lat.unsqueeze(0), self._entry_freqs(r.ratio, first, lat.shape[0]),
                            positions=ent[0] * r.ratio, table=self.model.freqs_compressed,
                            dst=eb[0] * karena.shape[1] + eo[0], out=karena.view(-1, karena.shape[-1]))
                if k is not None:
                    karena[eb[0], eo[0]] = k[0]
        s = self._index_scores(ix, x, qr, f_tok, self.keys[r.index_keys_from], bt, n_ent,
                               width, r.ratio, rp)                  # [B, S, width]
        lens = ((pos + 1) // r.ratio).unsqueeze(-1)                  # [B, S, 1]
        s = s.masked_fill(torch.arange(width, device=x.device) >= lens, float("-inf"))
        if r.candidate_source:
            ctx["cand"] = select_candidate_blocks(s, lens, cfg.candidate_topk_blocks,
                                                  cfg.candidate_block_size)
        elif r.uses_candidates:
            s = s.masked_fill(~ctx["cand"], float("-inf"))
        if bool((n_ent == width).all()):
            return V41Indexer.select(s, lens, cfg.index_topk, width, offset)
        # Rows with fewer entries than the widest: select each over its own
        # entries. Top-k over a padded row would break ties among -inf scores
        # differently, and when a row has fewer finite scores than index_topk
        # those ties decide which entries it attends. The reference fills the
        # rest from the row's own (visible, -inf) entries.
        k = min(cfg.index_topk, width)
        out = torch.full((B, S, k), -1, dtype=torch.int32, device=x.device)
        for b in range(B):
            n = int(n_ent[b])
            if n:
                sel = V41Indexer.select(s[b:b + 1, :, :n], lens[b:b + 1], cfg.index_topk, n, offset)
                out[b:b + 1, :, :sel.shape[-1]] = sel
        return out
