"""2f: the heterogeneous DeepSeek-V4 layer stack.

WHY A STACK NEEDS ITS OWN MODULE. In every other TND model the layers are
identical and a loop suffices. V4's are not: ``compress_ratios`` gives each layer
one of three behaviours, and the differences reach outside the attention module.

    ratio 0   pure sliding-window attention. No compressor, no indexer, and --
              easy to miss -- **YaRN is disabled** and the base ``rope_theta``
              (10000) is used instead of ``compress_rope_theta`` (160000).
    ratio 4   CSA. Overlapping compression, and the lightning indexer SELECTS
              which compressed blocks to attend.
    ratio 128 HCA. Plain compression, and NO indexer -- every compressed block
              is attended.

So the stack owns three things a uniform loop would get wrong:

  1. **Two RoPE tables, not one and not N.** The table depends only on whether
     the layer compresses, so exactly two distinct tables exist however many
     layers there are. Building one per layer wastes 43x the memory (a 1M-position
     table at rope_head_dim 64 is ~268 MB); building one shared table applies the
     wrong frequencies to one class of layer. Both tables are built once here and
     shared by ratio class, and `assert_two_tables` pins that reasoning.

  2. **Which layers get an indexer.** Only ratio 4. Handing every compressed
     layer an indexer runs 2e over an already 128x-compressed history; handing
     none of them one leaves CSA attending unfiltered blocks.

  3. **Entering and leaving the mHC stream.** The embedding output is one tensor;
     ``hc_expand`` turns it into ``hc_mult`` real copies (a view would alias, and
     the first ``hc_post`` writes each copy differently), and
     ``hc_reduce_head`` collapses them again before the LM head. Every block in
     between speaks ``[b, s, hc, d]``.

HOW THIS STACK IS SERVED. V4 has been servable since 2026-09-09, and this stack is
the model that serves it. ``TndDeepseekV4ForCausalLM`` returns
``deepseek_v4_runner.V4ForCausalLM``, the paged adapter the model runner calls;
it builds this stack with ``deepseek_v4.py:build_v4_stack`` and holds it as
``self.stack``.
The paged compressors (``V4PagedCompressor``, one per ratio, owned by the
runner) are driven per layer through ``comps`` in ``decode_step_paged`` and
``prefill_paged``. ``deepseek_v4_weights.load_v4_weights`` loads the checkpoint
through the ``deepseek_v4_loader`` key map. The default ``ffn_factory`` builds
the V4 MoE (``V4MoE``); a test may inject another FFN. The capability gate in
``deepseek_v4.py`` refuses only a config that asks for a capability TND lacks.
(Corrected 2026-10-14: this paragraph said the stack did not make V4 servable.)
"""
from __future__ import annotations

import os
from collections import Counter

import torch
import torch.nn as nn

from tnd.kernels.mhc import hc_expand, hc_reduce_head
from tnd.models.deepseek_v4_attention import V4Attention, _to_device, precompute_freqs_cis
from tnd.models.deepseek_v4_block import V4Block
from tnd.models.deepseek_v4_mega import prompt_side
from tnd.kernels import v4_window_plan as _wplan

__all__ = ["RopeTables", "V4LayerStack"]

# Ratios that use the lightning indexer to SELECT blocks. Only CSA.
_INDEXED_RATIOS = (4,)
#: The arenas' per-step decode plans on side streams (`_decode_step_paged`); tests set
#: it False for the one-stream order.
PLAN_SIDE_STREAMS = True
#: A graph-safe step's window plan in one launch (`tnd.kernels.v4_window_plan`), not the
#: ~28-kernel torch chain. ``TND_V4_WINDOW_PLAN_FUSED=0`` keeps the chain (the A/B arm).
WINDOW_PLAN_FUSED = os.environ.get("TND_V4_WINDOW_PLAN_FUSED", "1") != "0"


def with_slot_memo(fn):
    """A prefill layer loop (``fn(self, stream, token_ids, window, ...)``) run with the
    window's `slot_memo` open, as `decode_step_paged` runs the decode layers: the step's
    slots are mapped to plane rows ONCE (`V4PagedWindow.store_slots`), not once per
    layer. Without it a 16,384-row prompt step launched the map's 12 small kernels in
    every layer's `norm_rope_write`: 528 of the step's ~2,600 kernels (B200,
    ). A window without planes (or without a memo)
    runs ``fn`` as it is."""
    import functools

    @functools.wraps(fn)
    def run(self, stream, token_ids, window, *args, **kwargs):
        memo = getattr(window, "slot_memo", None)
        if memo is None or not getattr(window, "planes", 0):
            return fn(self, stream, token_ids, window, *args, **kwargs)
        with memo():
            return fn(self, stream, token_ids, window, *args, **kwargs)
    return run


def tp_index_rows() -> bool:
    """T4: does a prefill indexer selection split its rows over the TP group?

    On by default under sequence parallelism. ``TND_V4_TP_INDEX_ROWS=0``
    restores the all-reduce-then-top-k-everywhere form, so the A/B is one
    environment variable.
    """
    return os.environ.get("TND_V4_TP_INDEX_ROWS", "1") == "1"


_MTP_CHUNK_ROWS = ("all", "needed")


def mtp_chunk_rows() -> str:
    """``TND_V4_MTP_CHUNK_ROWS``: which rows of a later prompt chunk the MTP block
    runs on (step 1; the default since
    , D4).

    ``needed`` (the default) runs it on the rows a later step can read
    (`mtp_needed_rows`), and only when the window lives in planes and the store's
    block size equals the MTP window (`_mtp_may_narrow`); otherwise every row runs,
    as under ``all``. ``all`` runs it on every row of the chunk and stays as the
    A/B switch. Any other value raises. Read once, when the model is built.

    Evidence for the default: replies equal and 80.49 % of drafts accepted under
    both values, 3,393.9 / 3,354.6 against 3,363.9 / 3,353.3 gen tok/s (1x RTX PRO
    6000, a V4-architecture checkpoint, async loop, 2026-11-26, one run each, ~470-row chunks). The
    2,048-row A/B on a B300 is UNMEASURED (D6)."""
    v = os.environ.get("TND_V4_MTP_CHUNK_ROWS", "needed")
    if v not in _MTP_CHUNK_ROWS:
        raise ValueError(f"TND_V4_MTP_CHUNK_ROWS={v!r}: the values are 'all' and 'needed'")
    return v


def mtp_needed_rows(c: int, e: int, w: int) -> tuple[int, int]:
    """``(head_end, tail_start)``: the positions of the prompt chunk ``[c, e)`` whose
    MTP window entry a later read can reach, with window planes on and the block
    size equal to the window ``w``. Position ``p`` is needed when ``p < head_end``
    or ``p >= tail_start``. Host ints in, host ints out.

    The tail is the blocks that overlap ``[e - w + 1, e - 1]``: the C++ block
    manager keeps their planes when the step ends
    (`BlockManager::sync_window_planes`). It also reaches back to ``e - w``, the
    first position the chunk's own last row reads.

    The head exists only when ``c`` is not on a block boundary. It is the rest of
    the block the previous chunk left part-written; that block holds a plane.

    When the two parts meet, every row is needed, and the result is
    ``(c, c)``."""
    tail = max(c, min(e - w, w * (max(0, e - w + 1) // w)))
    head = min(e, -(-c // w) * w) if c % w else c
    if head >= tail:
        return c, c
    return head, tail


class RopeTables:
    """The two RoPE tables a V4 stack needs, and the rule for choosing.

    ``compressed`` uses YaRN (``original_seq_len > 0``) with
    ``compress_rope_theta``; ``plain`` disables YaRN and uses ``rope_theta``.
    """

    def __init__(self, rope_head_dim: int, max_seq_len: int, rope_theta: float,
                 compress_rope_theta: float, original_seq_len: int,
                 factor: float, beta_fast: float, beta_slow: float):
        self.compressed = precompute_freqs_cis(
            rope_head_dim, max_seq_len, original_seq_len, compress_rope_theta,
            factor, beta_fast, beta_slow)
        # original_seq_len=0 => no YaRN, base theta. The reference comment is
        # explicit: "disable YaRN and use base rope_theta in pure sliding-window
        # attention".
        self.plain = precompute_freqs_cis(rope_head_dim, max_seq_len, 0, rope_theta)

    def for_ratio(self, ratio: int) -> torch.Tensor:
        return self.compressed if ratio else self.plain

    def assert_two_tables(self) -> None:
        """The tables must actually differ, or the per-layer choice is a no-op.

        If a config ever made them equal, sharing one would be fine and this
        module's central complication would be unnecessary -- so it is worth
        knowing rather than assuming.
        """
        if torch.allclose(self.compressed, self.plain):
            raise RuntimeError(
                "the compressed and plain RoPE tables are identical -- either "
                "rope_theta == compress_rope_theta and YaRN is off, or the YaRN "
                "parameters are inert. The per-layer table choice is then "
                "meaningless and should be removed rather than left as dead "
                "complexity.")


def _last_rows(token_ids: torch.Tensor, length_t):
    """``(rows [B], last [B])``: each prompt of a ``[B, S]`` batch and its last
    real position (``length_t - 1``, or ``S - 1`` without lengths). A row of
    length 0 (a prefill graph's dummy row) gets position 0, not -1: every
    index stays inside the row, and nothing reads that row's result."""
    B, S = token_ids.shape
    dev = token_ids.device
    last = ((length_t - 1).clamp(min=0) if length_t is not None
            else torch.full((B,), S - 1, device=dev))
    return torch.arange(B, device=dev), last


def _flat_rows(window, bt: torch.Tensor, shape: tuple, p0=None):
    """``(block table [B*S, cols], positions [B*S], window plan)`` for ``B``
    prompts of ``S`` columns laid out as ``B * S`` decode rows from position
    ``p0`` (0 by default; a 0-d device tensor for a captured later chunk): row
    ``b * S + t`` is prompt ``b``'s token ``t``. ``shape = (S, window size W)``.
    The plan is built graph-safe (a clamp in place of the bounds check's host
    read)."""
    S, W = shape
    B = bt.shape[0]
    pos = torch.arange(S, device=bt.device).repeat(B)
    if p0 is not None:
        pos = pos + p0.reshape(1).to(pos.dtype)
    return _planned_rows(window, bt.repeat_interleave(S, dim=0), pos, W)


def _planned_rows(window, bt_rows: torch.Tensor, pos: torch.Tensor, W: int):
    """``(bt_rows, pos, window plan)`` for decode rows already laid out: the plan
    of `_flat_rows`, built graph-safe."""
    ws, wv = window.plan_window(bt_rows, pos, W, graph_safe=True)
    return bt_rows, pos, (ws, wv, torch.where(wv, ws, torch.full_like(ws, -1)).to(torch.int32))


def mtp_needed_rows_dev(p: torch.Tensor, n: torch.Tensor, w: int):
    """`mtp_needed_rows` on device values, chunk-relative: ``(h, t)`` 0-d tensors
    for the chunk ``[p, p + n)``. Row ``r`` is needed when ``r < h`` or
    ``r >= t``; ``(0, 0)`` when every row is. No host read (a captured chunk
    calls it, `_mtp_candidates`)."""
    e = p + n
    tail = torch.maximum(p, torch.minimum(e - w, w * ((e - w + 1).clamp(min=0) // w)))
    head = torch.where(p % w != 0, torch.minimum(e, (p + w - 1) // w * w), p)
    whole = head >= tail
    zero = torch.zeros_like(p)
    return torch.where(whole, zero, head - p), torch.where(whole, zero, tail - p)


def _mtp_candidates(p: torch.Tensor, n: torch.Tensor, S: int, w: int):
    """``(idx [3w], live [3w])``: the fixed-size row gather of a captured later
    chunk (step 2). ``p`` and ``n`` are
    the chunk's start and real row count (0-d device), ``S`` the recorded rows.

    The candidates are ``w - 1`` rows from row 0 (the head can hold at most
    ``w - 1`` rows) and ``2w + 1`` rows ending at the last real row ``n - 1``
    (the tail holds at most ``2w - 2``). Every needed row is one live candidate:
    a needed row inside the last ``2w + 1`` rows is live there only, a needed
    row before them is a head row and live in the head part. A candidate that
    is not needed, lies before row 0, or repeats a row is not live; the caller
    gives it slot -1, so it writes the trash row only. The last candidate is
    always row ``n - 1``, the kept row. Indices are clamped into ``[0, S)``."""
    h, t = mtp_needed_rows_dev(p, n, w)
    dev = p.device
    k = 2 * w + 1
    rows = torch.cat([torch.arange(w - 1, device=dev), n - k + torch.arange(k, device=dev)])
    first = torch.cat([rows[:w - 1] < n - k, rows[w - 1:] >= 0])
    live = first & ((rows < h) | (rows >= t))
    return rows.clamp(0, S - 1), live


def _pick_rows(per_row: tuple, rows: tuple, start: int):
    """``(*per_row narrowed, positions)``: every tensor of ``per_row`` (dim 0 is
    the chunk's ``S`` rows) cut to rows ``0 .. h - 1`` and ``t .. S - 1``, with
    ``rows = (h, t)``, and those rows' positions from ``start``.

    With no head part (``h == 0``) the rows are one run: slices, no index
    tensor, no gather. Otherwise one index of ``h + S - t`` rows and a gather."""
    h, t = rows
    S = per_row[0].shape[0]
    dev = per_row[0].device
    if h == 0:
        return (*(x[t:] for x in per_row), torch.arange(start + t, start + S, device=dev))
    idx = torch.cat([torch.arange(h, device=dev), torch.arange(t, S, device=dev)])
    return (*(x.index_select(0, idx) for x in per_row), idx + start)


class V4LayerStack(nn.Module):
    """Embedding -> hc_expand -> N heterogeneous blocks -> hc_reduce_head."""

    def __init__(self, *, compress_ratios, num_layers: int, dim: int,
                 n_heads: int, head_dim: int, rope_head_dim: int,
                 q_lora_rank: int, o_lora_rank: int, o_groups: int,
                 window_size: int, max_seq_len: int, vocab_size: int,
                 rope_theta: float = 10000.0,
                 compress_rope_theta: float = 160000.0,
                 original_seq_len: int = 65536, rope_factor: float = 16.0,
                 beta_fast: float = 32.0, beta_slow: float = 1.0,
                 index_n_heads: int = 64, index_head_dim: int = 128,
                 index_topk: int = 512,
                 n_routed_experts: int = 256, n_activated_experts: int = 6,
                 moe_inter_dim: int = 2048, num_hash_layers: int = 3,
                 n_shared_experts: int = 1, score_func: str = "sqrtsoftplus",
                 route_scale: float = 1.5, swiglu_limit: float = 10.0,
                 # Keep routed-expert weights in the checkpoint's packed e2m1 form and
                 # unpack per call. 137 GiB instead of 554, which is what makes all 43
                 # layers fit one B300.
                 packed_experts: bool = False,
                 # DEFAULT OFF: the grouped path is a measured CORRECTNESS
                 # REGRESSION. Bisected on real weights, 43 layers, same
                 # process, same checkpoint:
                 #   grouped ON  -> ' the capital of the France? The capital'
                 #   grouped OFF -> ' Paris.",\n    "label": 0'
                 # It passed its own oracle (stacked vs per-expert, max diff
                 # 0.0000) because that test used random weights on tiny dims,
                 # which cannot see a mapping that is wrong CONSISTENTLY on both
                 # sides. Costs the 5.6x MoE speedup until the cause is found.
                 stacked_experts: bool = False,
                 hc_mult: int = 4, hc_sinkhorn_iters: int = 20,
                 norm_eps: float = 1e-6, hc_eps: float = 1e-6,
                 ffn_factory=None, dtype: torch.dtype = torch.float32,
                 dense_fp8: bool | None = None, kv_fp8: bool | None = None,
                 n_mtp_layers: int = 0, tp=None):
        super().__init__()
        # Tensor parallelism (`tnd.config.V4TpShard`): the attention is built
        # with this rank's heads and output groups, the MoE with its expert
        # index shard. None or world 1 is the unsharded model.
        self.tp = tp if (tp is not None and tp.world > 1) else None
        n_heads_l = tp.n_heads_local if self.tp is not None else n_heads
        o_groups_l = tp.o_groups_local if self.tp is not None else o_groups
        # The indexer's heads shard too (P4); a shard record from before P4
        # (index_heads_local 0) keeps the indexer whole.
        index_n_heads_l = (tp.index_heads_local
                           if self.tp is not None and getattr(tp, "index_heads_local", 0)
                           else index_n_heads)
        from tnd.models.deepseek_v4_fp8_linear import dense_fp8_enabled, kv_fp8_enabled
        # Resolved ONCE here (None = the environment) and handed down as bools,
        # so every layer of one stack agrees.
        self.dense_fp8 = dense_fp8_enabled(dense_fp8, (dim, q_lora_rank, n_heads * head_dim, head_dim,
                                                        o_groups * o_lora_rank, moe_inter_dim,
                                                        index_n_heads * index_head_dim))
        self.kv_fp8 = kv_fp8_enabled(kv_fp8)
        dense_fp8, kv_fp8 = self.dense_fp8, self.kv_fp8
        ratios = list(compress_ratios)
        # compress_ratios carries one entry MORE than num_hidden_layers -- the
        # trailing 0 is the MTP head. Counting it invents a phantom layer.
        if len(ratios) < num_layers:
            raise ValueError(
                f"compress_ratios has {len(ratios)} entries for {num_layers} "
                f"layers -- cannot decide a ratio for every layer")
        self.trailing_ratios = ratios[num_layers:]
        self.ratios = ratios[:num_layers]
        self.num_layers = num_layers
        self.dim = dim
        self.hc_mult = hc_mult
        self.norm_eps = norm_eps
        self.hc_eps = hc_eps
        self.ratio_counts = dict(sorted(Counter(self.ratios).items()))
        # layer -> its row within its ratio's arena. `V4PagedKVCache` computes
        # the same mapping for the entry pools; both MUST agree, because one
        # writes the row the other reads.
        self._comp_rows: list[int] = []
        _seen: dict[int, int] = {}
        for _r in self.ratios:
            self._comp_rows.append(_seen.get(_r, 0))
            _seen[_r] = _seen.get(_r, 0) + 1
        self.max_seq_len_for_decode = max_seq_len

        # Kept so the tables can be RECOMPUTED, not copied. Under
        # `torch.device("meta")` the RopeTables tensors are themselves meta, so
        # after `to_empty` there is no data to copy from -- only arguments to
        # rebuild from.
        self._rope_args = (rope_head_dim, max_seq_len, rope_theta,
                           compress_rope_theta, original_seq_len,
                           rope_factor, beta_fast, beta_slow)
        self.rope = RopeTables(*self._rope_args)
        # Register the tables as BUFFERS or `.cuda()` leaves them on the CPU and
        # the first attention call dies with "found at least two devices". They
        # are attributes of a plain class, and nn.Module only follows what it is
        # told about.
        #
        # persistent=False is not a detail: these are DERIVED from the config, not
        # loaded, so a persistent buffer would put two entries in state_dict with
        # no checkpoint key behind them -- breaking the "every model entry has a
        # source" guarantee the loader mapping rests on.
        self.register_buffer("_rope_compressed", self.rope.compressed,
                             persistent=False)
        self.register_buffer("_rope_plain", self.rope.plain, persistent=False)

        self.embed = nn.Embedding(vocab_size, dim, dtype=dtype)
        self.num_hash_layers = num_hash_layers
        if ffn_factory is None:
            # The real FFN. Injectable only so the mHC wiring can be tested
            # without 256 experts in the way.
            from tnd.models.deepseek_v4_moe import V4MoE

            def ffn_factory(layer_id):
                return V4MoE(
                    layer_id=layer_id, dim=dim, moe_inter_dim=moe_inter_dim,
                    n_routed_experts=n_routed_experts,
                    n_activated_experts=n_activated_experts,
                    vocab_size=vocab_size, num_hash_layers=num_hash_layers,
                    n_shared_experts=n_shared_experts, score_func=score_func,
                    route_scale=route_scale, swiglu_limit=swiglu_limit,
                    dtype=dtype, packed_experts=packed_experts,
                    stacked_experts=stacked_experts, dense_fp8=dense_fp8,
                    tp=self.tp)
        self.blocks = nn.ModuleList()
        self.indexed_layers: list[int] = []
        for li, ratio in enumerate(self.ratios):
            attn = V4Attention(
                layer_id=li, dim=dim, n_heads=n_heads_l, head_dim=head_dim,
                rope_head_dim=rope_head_dim, q_lora_rank=q_lora_rank,
                o_lora_rank=o_lora_rank, o_groups=o_groups_l,
                window_size=window_size, compress_ratio=ratio,
                max_seq_len=max_seq_len, eps=norm_eps,
                index_n_heads=index_n_heads_l, index_head_dim=index_head_dim,
                index_n_heads_global=index_n_heads,
                index_topk=index_topk, dtype=dtype, dense_fp8=dense_fp8, kv_fp8=kv_fp8)
            if ratio in _INDEXED_RATIOS:
                self.indexed_layers.append(li)
            self.blocks.append(V4Block(
                li, dim, attn, ffn_factory(li), hc_mult=hc_mult,
                hc_sinkhorn_iters=hc_sinkhorn_iters, norm_eps=norm_eps,
                hc_eps=hc_eps, dtype=dtype))

        self.final_norm_weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))
        # hc_reduce_head has no Sinkhorn: hc_fn is [hc, hc*d] so mixes IS pre.
        self.hc_head_fn = nn.Parameter(torch.zeros(hc_mult, hc_mult * dim, dtype=torch.float32))
        self.hc_head_base = nn.Parameter(torch.zeros(hc_mult, dtype=torch.float32))
        self.hc_head_scale = nn.Parameter(torch.ones(1, dtype=torch.float32))
        self.lm_head = nn.Linear(dim, vocab_size, bias=False, dtype=dtype)

        # THE MTP BLOCK (`deepseek_v4_mtp`): one more decoder block, window-only
        # attention (the trailing 0 of `compress_ratios`), its own FFN and head
        # reduction, sharing `embed` and `lm_head`. Built only when asked
        # (`TND_V4_MTP=1` / `--mtp-speculative`): 3.3 GiB of experts that a
        # server not drafting never reads. Its window row is `num_layers`.
        self.mtp = None
        self.n_mtp_layers = int(n_mtp_layers or 0)
        if self.n_mtp_layers:
            if self.n_mtp_layers != 1:
                raise NotImplementedError(
                    f"{self.n_mtp_layers} MTP blocks requested; the stack carries one "
                    f"(V4-Flash and V4-Pro ship one).")
            mtp_ratio = self.trailing_ratios[0] if self.trailing_ratios else 0
            if mtp_ratio:
                raise NotImplementedError(
                    f"the MTP block's compress ratio is {mtp_ratio}; only a window-only "
                    f"(ratio 0) MTP block is implemented -- it has no compressor "
                    f"arena, which is what makes its speculative rows free to roll back.")
            from tnd.models.deepseek_v4_mtp import V4MTPBlock
            # The flag is read once, here. A bad value fails at start-up and not
            # at the first later chunk a server runs. A chunk graph records the
            # form it was captured with, so a value read per call could differ
            # between the eager call and a replay inside one engine.
            self.mtp_chunk_rows_mode = mtp_chunk_rows()
            li = self.num_layers
            self.mtp = V4MTPBlock(
                li, dim,
                V4Attention(layer_id=li, dim=dim, n_heads=n_heads_l, head_dim=head_dim,
                            rope_head_dim=rope_head_dim, q_lora_rank=q_lora_rank,
                            o_lora_rank=o_lora_rank, o_groups=o_groups_l,
                            window_size=window_size, compress_ratio=0,
                            max_seq_len=max_seq_len, eps=norm_eps, dtype=dtype,
                            dense_fp8=dense_fp8, kv_fp8=kv_fp8),
                ffn_factory(li), hc_mult=hc_mult, hc_sinkhorn_iters=hc_sinkhorn_iters,
                norm_eps=norm_eps, hc_eps=hc_eps, dtype=dtype, dense_fp8=dense_fp8)

    # ---- introspection the loader and tests need ---------------------------

    def attach_tp_group(self, group, all_reduce, reduce_scatter_sum=None,
                        all_gather_rows=None, sequence_parallel: bool = False,
                        world: int | None = None, rank: int | None = None,
                        dp_attention: bool | None = None) -> None:
        """Bind the TP collectives. ``all_reduce(group, x)`` sums ``x`` across
        the group; it goes to every attention, MoE and indexer in the stack
        (and the MTP block). Called by `V4ForCausalLM.attach_tp_group` and the
        CPU parity rig.

        ``sequence_parallel`` (T2 of)
        the main blocks' attention and MoE emit their PARTIAL sums (no
        all-reduce), and the layer loops reduce-scatter them and all-gather
        the rows back around each sub-layer (`deepseek_v4_seqpar.ShardCtx`),
        so the mHC mixing and the norms run on this rank's rows only. The
        indexer's score all-reduce stays. The MTP block keeps the all-reduce
        form: it reads the full stream once per step.

        ``dp_attention`` (A1 of; default: the
        shard's `V4TpShard.dp_attention`): the attention is WHOLE on every rank
        and runs on the rank's rows (`ShardCtx.span`), so its output is
        complete and never all-reduced; only the experts stay sharded. Under
        sequence parallelism the loops pad its local rows into the stream
        (one all-gather around the attention instead of two collectives); in
        the all-reduce decode form the rows are all-gathered. With no
        sequence parallelism every rank runs every row (correct, replicated)."""
        from tnd.models.deepseek_v4_attention import V4Attention
        from tnd.models.deepseek_v4_compressor import V4Indexer
        from tnd.models.deepseek_v4_moe import V4MoE
        from tnd.models.deepseek_v4_seqpar import SeqPar
        tp = self.tp
        w = int(world if world is not None else (tp.world if tp is not None else 1))
        r = int(rank if rank is not None else (tp.rank if tp is not None else 0))
        dpa = bool(dp_attention if dp_attention is not None
                   else (tp.dp_attention if tp is not None else False))
        self._dp_attention = dpa
        # The indexer's rows collective (P1 of
        # decode-schedule): with every head on the rank, a selection scores
        # this rank's rows and all-gathers the ids. It needs only the row
        # gather, so it is bound with or without sequence parallelism.
        rows_sp = None
        if w > 1 and all_gather_rows is not None and reduce_scatter_sum is not None \
                and tp_index_rows():
            rows_sp = SeqPar(group, reduce_scatter_sum, all_gather_rows, w, r)
        for m in self.modules():
            if isinstance(m, V4Attention):
                m._tp_group = group
                # DPA: every head is here, the output is complete, nothing to sum
                m._tp_all_reduce = None if dpa else all_reduce
            elif isinstance(m, V4MoE):
                m._tp_group = group
                m._tp_all_reduce = all_reduce
            elif isinstance(m, V4Indexer):
                m._tp_group = group
                # A head-sharded indexer (TND_V4_TP_INDEX_HEADS=1) sums its
                # partial score; a whole-head one has nothing to sum and
                # splits its rows instead.
                m._tp_all_reduce = all_reduce if m.head_sharded else None
                m._sp_rows = None if m.head_sharded else rows_sp
        self._sp = None
        if not sequence_parallel:
            return
        if reduce_scatter_sum is None or all_gather_rows is None:
            raise ValueError("sequence_parallel needs reduce_scatter_sum and all_gather_rows")
        # `all_reduce` rides along for the decode loops' all-reduce form (D1).
        self._sp = SeqPar(group, reduce_scatter_sum, all_gather_rows, w, r,
                          all_reduce=all_reduce, dp_attention=dpa)
        for blk in self.blocks:
            blk.attn._tp_all_reduce = None          # partial out; the loop reduce-scatters
            blk.ffn._tp_all_reduce = None
            ix = getattr(blk.attn, "indexer", None)
            if ix is not None and ix.head_sharded:
                # The head layout: the all-reduce stays bound for the decode
                # routes and the torch reference. T4 replaces it on the PREFILL
                # route only: with `_sp_rows` set, the score is reduce-scattered,
                # the top-k runs on this rank's rows and the ids are all-gathered.
                ix._tp_all_reduce = all_reduce
                ix._sp_rows = self._sp if tp_index_rows() else None

    def _sp_ctx(self, stream, kind: str = "prefill"):
        """The step's shard context (`deepseek_v4_seqpar.ctx_for`): a
        `ShardCtx` under sequence parallelism, the all-reduce form for the
        decode loops (``kind="decode"``, D1 of plan-2026-10-26), else an
        identity."""
        from tnd.models.deepseek_v4_seqpar import ctx_for
        return ctx_for(getattr(self, "_sp", None), stream, kind=kind)

    def rebuild_derived_buffers(self) -> None:
        """Recompute buffers that are DERIVED, not loaded.

        The RoPE tables are registered non-persistent, deliberately: they come
        from the config, not the checkpoint, so putting them in `state_dict`
        would add entries no weight file can fill and break the loader's
        "every entry has a source" guarantee.

        That same property makes them silently WRONG after `to_empty()`, which
        is how `load_model` gives a meta-constructed model real storage:
        `to_empty` allocates uninitialised memory for every buffer, and nothing
        refills a derived one. The values stay FINITE, so no check fires -- every
        position simply gets a garbage rotation, and the model serves fluent
        nonsense. Measured: the server returned
        "following Computer Computer Nursery..." from correctly-loaded weights.

        Call this after any operation that reallocates buffers without copying.
        """
        dev = self.lm_head.weight.device
        # RECOMPUTE. Copying from `self.rope` fails when the model was built on
        # meta: those tensors have no data either.
        self.rope = RopeTables(*self._rope_args)
        self._rope_compressed = self.rope.compressed.to(dev)
        self._rope_plain = self.rope.plain.to(dev)

    def ratio_of(self, layer_idx: int) -> int:
        return self.ratios[layer_idx]

    def uses_indexer(self, layer_idx: int) -> bool:
        """Only CSA layers select; HCA attends every block."""
        return self.ratios[layer_idx] in _INDEXED_RATIOS

    def freqs_for(self, layer_idx: int) -> torch.Tensor:
        """Read the registered BUFFER, not RopeTables' own attribute -- only the
        buffer follows the module across devices and dtypes."""
        return (self._rope_compressed if self.ratios[layer_idx]
                else self._rope_plain)

    # ---- forward -----------------------------------------------------------

    def forward(self, input_ids: torch.Tensor, *,
                kv_compressed=None, compress_idxs=None,
                start_pos: int = 0) -> torch.Tensor:
        """``[b, s]`` token ids -> ``[b, s, vocab]`` logits.

        ``kv_compressed`` / ``compress_idxs`` are per-layer dicts keyed by layer
        index; a layer absent from them attends its window only. Driving the
        compressor to FILL those is not done here -- see the module docstring.
        """
        b, s = input_ids.shape
        h = self.embed(input_ids)
        # Enter the stream: hc_mult REAL copies. A view would alias and the first
        # hc_post writes each copy differently.
        stream = hc_expand(h, self.hc_mult)
        kv_compressed = kv_compressed or {}
        compress_idxs = compress_idxs or {}
        sp = self._sp_ctx(stream)
        stream = sp.local
        for li, blk in enumerate(self.blocks):
            stream = blk(stream, ffn_kwargs={"input_ids": input_ids},
                         attn_kwargs={
                # The FULL table: the attention slices the token range and its
                # compressor strides it. See V4Attention.forward.
                "freqs_cis": self.freqs_for(li),
                "kv_compressed": kv_compressed.get(li),
                "compress_idxs": compress_idxs.get(li),
                "start_pos": start_pos,
            }, sp=sp)
        stream = sp.gather_stream(stream)
        h = hc_reduce_head(stream, self.hc_head_fn, self.hc_head_scale,
                           self.hc_head_base, self.norm_eps, self.hc_eps)
        h = h.float()
        h = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + self.norm_eps)
        h = (h * self.final_norm_weight).to(self.lm_head.weight.dtype)
        return self.lm_head(h)


    @staticmethod
    def _icomp(comps, r):
        """The lightning indexer's arena for a ratio-``r`` layer, or None.

        ``comps["index"]`` when the runner registered one (the lane bound to the
        KV cache's indexer pool; the stack then plans it once per step); else
        the ratio-``r`` compressor's own lane, which the attention's write path
        creates on the first closed entry (`require_indexer_lane`) -- None
        until then. Both are the same kind of object, and in the runner the
        same object: `V4ForCausalLM._compressors` aliases them.
        """
        if not comps or r not in _INDEXED_RATIOS:
            return None
        ic = comps.get("index")
        if ic is None and comps.get(r) is not None:
            ic = comps[r].indexer_lane
        return ic

    def _comp_row(self, layer_idx: int) -> int:
        """This layer's row within its ratio's compressor arena."""
        return self._comp_rows[layer_idx]

    @staticmethod
    def _pack_lane(comps, bt, row, pos) -> None:
        """The MXFP4 copies (`tnd.kernels.v4_index_dg`) of the indexer keys a forward's
        tokens closed, every CSA layer in one launch, after the last layer
        (`V4PagedCompressor.pack_mx4_tokens`; ``pos < 0`` = a pad). The decode feed
        packs its own entry inside the feed kernel; this covers every other writer of
        the lane (fresh prompt, chunk, context rows, ragged step). No-op without the
        copies. Static shapes, no host read: the prefill and chunk graphs capture it."""
        lane = (comps or {}).get("index")
        if lane is not None and getattr(lane, "mx4", None) is not None:
            if row is None:                   # one token per block-table row
                row = torch.arange(bt.shape[0], device=bt.device)
            lane.pack_mx4_tokens(bt, row, pos)

    def _pack_lane_prompt(self, comps, token_ids, brow, length_t, start_pos, p_dev, n_dev,
                          ragged) -> None:
        """`_pack_lane` for the prefill layer loops' arguments. Pad tokens (past
        ``length_t``, or past ``n_dev`` in a captured chunk) are skipped: their
        block-table columns can name blocks that another stream writes."""
        lane = (comps or {}).get("index")
        if lane is None or getattr(lane, "mx4", None) is None:
            return
        if ragged is not None:
            self._pack_lane(comps, ragged.bt, ragged.seg_of_row, ragged.pos)
            return
        B, S = token_ids.shape
        dev = token_ids.device
        s = torch.arange(S, device=dev).view(1, S)
        p0 = p_dev if p_dev is not None else int(start_pos)
        pos = (s + p0).expand(B, S)
        live = torch.ones((B, S), dtype=torch.bool, device=dev)
        if length_t is not None:
            live = live & (s < length_t.view(B, 1))
        if n_dev is not None:
            live = live & (s < n_dev.view(1, 1))
        pos = torch.where(live, pos, torch.full_like(pos, -1)).reshape(-1)
        bt = brow if brow.dim() == 2 else brow.unsqueeze(0)
        self._pack_lane(comps, bt, torch.arange(B, device=dev).repeat_interleave(S), pos)

    def prefill_paged(self, token_ids, window, block_row, slots, comps=None,
                      lengths=None, start_pos: int = 0, with_mtp: bool = False,
                      last_only: bool = False, p_dev: torch.Tensor | None = None,
                      ctx_bucket: int | None = None, n_dev: torch.Tensor | None = None,
                      mtp_next: torch.Tensor | None = None):
        """A whole prompt -- or a BATCH of padded prompts -- in ONE forward,
        leaving the arenas ready for decode.

        ``last_only`` (batched form, and ``start_pos > 0``): return the logits
        of each prompt's LAST real position, ``[B, vocab]``, instead of
        ``[B, S, vocab]``. The head then runs on B rows rather than B*S, and the
        result is small enough to keep as a CUDA graph's static output (the
        prefill graphs, `V4ForCausalLM._PrefillGraphs`; a 4,096-token batch's
        full logits are 1.06 GB). The model runner samples one row per prompt,
        so a caller that needs no other row loses nothing. With ``start_pos >
        0`` it is ``[1, vocab]``, the chunk's last row, on either chunk road
        (P1b). With ``with_mtp`` it
        returns ``(logits [B, vocab], draft [B])`` in the batched form
        (`_prefill_last`; the prefill graphs capture that call under MTP) and
        ``(logits [1, vocab], draft [1])`` for a later chunk (`_chunk_out`,
        `_decode_road_out`):, phase B and
        part 2.

        ``p_dev`` (a CAPTURED later chunk, `V4ForCausalLM._ChunkGraphs`): see
        `_captured_chunk`. With ``with_mtp`` that form returns ``(logits [1, 1,
        vocab], draft [1])``; ``mtp_next`` (0-d device, used only then) is the
        token after the chunk's last real row when it is known (a piece of a row
        the graphs cut in several), -1 for the head's argmax.

        ``lengths`` as a DEVICE TENSOR is trusted (no host read: the graph
        path captures this call); a Python list is validated against ``S``.

        ``with_mtp``: also run the MTP block over the prompt (its window KV for
        every prompt position, fed the prompt shifted by one and, in the last
        real column, the argmax the head just produced) and return
        ``(logits, draft [B])`` -- the draft for the position after the first
        generated token. Requires ``self.mtp``.

        ``start_pos > 0`` PREFILLS FROM THE MIDDLE OF A SEQUENCE: ``token_ids``
        ``[1, s]`` are positions ``start_pos .. start_pos + s - 1`` and the
        arenas already hold everything before. That is the output replay after
        a preempt/resume (the scheduler re-prefills the prompt, then the tokens
        generated before the preemption as one row with kv_len > q_len) and
        chunk 2+ of a chunked prefill. One sequence per call. By default
        (``TND_V4_CHUNK_ROAD=prefill``) it runs the PREFILL layer loop over the
        chunk, attending the arenas the earlier chunks wrote
        (`V4Attention._chunk_attend`), with or without ``with_mtp`` (under MTP
        the MTP block then runs over the chunk's final stream, `_chunk_out`);
        with ``TND_V4_CHUNK_ROAD=decode``, or no ``comps``, it runs as one
        `decode_step_paged` call with s rows -- each row a query at its own position reading the
        arenas the rows before it have just written -- with the compressor fed
        sequentially. The two roads are proven equal in
        `tests/test_v4_chunk_prefill_road.py`; the decode road to the token
        loop in `tests/test_v4_prefill_paged.py`.

        Single-sequence form (unchanged): ``token_ids`` ``[1, s]``, ``slots``
        ``[s]``, ``block_row`` ``[n_blocks]``. Returns ``[1, s, vocab]``.

        BATCHED form: ``token_ids`` is ``[B, S]`` PADDED to the longest prompt,
        ``lengths`` ``[B]`` (list or tensor) gives each prompt's real length,
        ``slots`` is ``[B, S]`` (one flat slot per token, from each sequence's
        own block table) and ``block_row`` is ``[B, n_blocks]`` with disjoint
        rows per sequence. Returns ``[B, S, vocab]``; logits at valid positions
        equal the per-sequence serial runs, while pad rows are unspecified.

        HOW PADS STAY HARMLESS. The stack runs the whole padded tensor through
        every layer -- one embed, one FFN, one attention per layer -- but
        nothing a pad token feeds is allowed to land in a live arena location:

          * its window slot is masked to ``-1`` here, which
            ``V4PagedWindow.write`` routes to the arena's trash bin;
          * the compressed entries written and the open-window accumulators
            seeded are PER sequence, sliced to ``[:lengths[b]]`` and to the
            ``lengths[b] // ratio`` complete blocks (see
            ``V4Attention.forward``);
          * the batched index lists mask pad queries and not-yet-formed blocks
            (``lengths=-1`` sentinels), so sparse attention reads nothing a pad
            could have touched.

        WHY THIS EXISTS. Both existing paths run the prompt token by token --
        `generate` does it deliberately ("prefill and decode use different index
        spaces ... a prefill fast path is a separate optimisation that has to be
        PROVEN equal to this, not assumed") and `_forward_paged` inherited it.
        Measured on a B300, that costs 6.4 tok/s at every prompt length: 2048
        tokens take 319 s and a 50k prompt would take ~2.2 hours. It is the
        single thing that makes long inputs impossible.

        The batched machinery was already here -- `V4Attention.forward` drives
        its own compressor from `x` -- it just never wrote the paged arenas, so
        decode could not continue from it. That is what `paged` supplies.

        PROVEN EQUAL, not assumed: `tests/test_v4_prefill_paged.py` runs this
        (serial and BATCHED) and then decodes, against the same prompts run
        entirely token by token, and requires the logits AND every compressed
        entry to agree.
        """
        from tnd.kernels.mhc import hc_expand, hc_post, hc_pre, hc_reduce_head

        if token_ids.dim() != 2:
            raise ValueError(
                f"prefill_paged takes [B, s] token ids; got "
                f"{tuple(token_ids.shape)}")
        B, S = token_ids.shape
        if B == 0:
            raise ValueError(
                "prefill_paged requires at least one sequence (B >= 1); "
                f"got B=0 (shape {tuple(token_ids.shape)})")
        if p_dev is not None:
            # CAPTURED CHUNK 2+ (`V4ForCausalLM._ChunkGraphs`): the start is the
            # 0-d device tensor `p_dev`; `start_pos` is a representative start
            # (block-aligned, >= the window) that fixes the Python-side shapes;
            # every table is `ctx_bucket` wide. Only the last row's logits.
            # ``n_dev`` (0-d device): the chunk's REAL rows; the rows after it are
            # pads (slot -1, never fed to a compressor), and the logits come from
            # row n - 1 (graphs-match-work step 4).
            # With ``with_mtp`` it returns ``(logits, draft [1])`` (`_captured_chunk`).
            if (not start_pos or ctx_bucket is None or not comps
                    or B != 1 or lengths is not None):
                raise ValueError("a captured chunk needs start_pos > 0, ctx_bucket, "
                                 "arenas and ONE sequence")
            brow = block_row if block_row.dim() == 1 else block_row[0]
            return self._captured_chunk(token_ids, (window, brow, slots, comps),
                                        (int(start_pos), p_dev, int(ctx_bucket), n_dev),
                                        (with_mtp, mtp_next))
        if start_pos:
            if B != 1 or lengths is not None:
                raise ValueError(
                    f"prefill_paged from start_pos={start_pos} takes ONE "
                    f"sequence, [1, s] without lengths; got "
                    f"{tuple(token_ids.shape)}, lengths={lengths}")
            brow = block_row if block_row.dim() == 1 else block_row[0]
            dev = token_ids.device
            from tnd.models.deepseek_v4_attention import chunk_road
            where = (window, brow, slots, int(start_pos))
            if chunk_road() == "prefill" and comps:
                # THE PREFILL ROAD
                # lever 3), with or without MTP: the chunk runs the prefill layer
                # loop (`_chunk_prefill_road`), then the head and, under MTP, the
                # MTP block (`_chunk_out`). The decode road below
                # (`decode_step_paged(chunk_start=p)`, one row per token) is the
                # reference it is tested against (`tests/test_v4_chunk_prefill_road.py`;
                # under MTP `tests/test_v4_mtp_prefill_graphs.py`) and still runs
                # the no-arena case and TND_V4_CHUNK_ROAD=decode.
                stream = self._chunk_prefill_road(token_ids, where, comps)
                return self._chunk_out(stream, token_ids, last_only,
                                       where if with_mtp else None)
            positions = torch.arange(S, device=dev) + int(start_pos)
            bt_s = brow.view(1, -1).expand(S, -1)
            stream = self.decode_step_paged(
                token_ids.view(S, 1), window, bt_s,
                positions, slots.reshape(-1), comps=comps,
                chunk_start=int(start_pos), return_stream=True)
            return self._decode_road_out(stream, token_ids, last_only,
                                         where if with_mtp else None)
        if lengths is None:
            # The single-sequence contract, byte for byte. Without `lengths`
            # there is no pad boundary to respect, so a batch is meaningless.
            if B != 1:
                raise ValueError(
                    f"prefill_paged without lengths takes one sequence, "
                    f"[1, s]; got {tuple(token_ids.shape)}. Pass "
                    f"lengths=[...] to prefill a ragged batch.")
            brow = block_row if block_row.dim() == 1 else block_row[0]
            slots_v = slots
            length_t = None
        else:
            if torch.is_tensor(lengths):
                # A device tensor: no host read (a CUDA-graph capture forbids
                # one, and it is a pipeline drain on every eager call besides).
                length_t = lengths.reshape(-1).long()
                if length_t.device != token_ids.device:
                    length_t = length_t.to(token_ids.device)
            else:
                lengths = [int(v) for v in lengths]
                if any(v > S or v < 0 for v in lengths):
                    raise ValueError(
                        f"lengths must be in [0, {S}], got {lengths}")
                length_t = torch.as_tensor(lengths, device=token_ids.device,
                                           dtype=torch.long).reshape(-1)
            if length_t.numel() != B:
                raise ValueError(
                    f"prefill_paged got {B} sequences but {length_t.numel()} "
                    f"lengths")
            if slots.dim() == 1:
                if B != 1:
                    raise ValueError(
                        f"batched prefill with {B} sequences needs slots "
                        f"[{B}, {S}], got shape {tuple(slots.shape)}")
                slots_v = slots.unsqueeze(0)
            else:
                slots_v = slots
            if slots_v.shape != (B, S):
                raise ValueError(
                    f"batched prefill needs slots [{B}, {S}], got "
                    f"{tuple(slots_v.shape)}")
            brow = block_row if block_row.dim() == 2 else block_row.unsqueeze(0)
            if brow.shape[0] != B:
                raise ValueError(
                    f"batched prefill needs block_row [{B}, n_blocks], got "
                    f"{tuple(brow.shape)}")
            # Positions past a sequence's real length write NOTHING into the
            # arenas. Their slot is aliased to the trash bin; without this, a
            # pad token's embedding would land wherever the caller's padded
            # slot row happened to point, and a ragged batch would corrupt its
            # neighbours' KV.
            pad = (torch.arange(S, device=slots_v.device).unsqueeze(0)
                   >= length_t.unsqueeze(1))
            slots_v = torch.where(pad, torch.full_like(slots_v, -1), slots_v)

        from tnd.models.deepseek_v4_regions import region
        h = self.embed(token_ids)
        stream = hc_expand(h, self.hc_mult)
        from tnd.kernels.v4_decode_fused import prefill_fused_on
        if prefill_fused_on() and stream.is_cuda and stream.dtype == torch.bfloat16:
            stream = self._prefill_layers_fused(stream, token_ids, window, slots_v, brow,
                                                comps, length_t)
        else:
            stream = self._prefill_layers_torch(stream, token_ids, window, slots_v, brow,
                                                comps, length_t)
        if last_only:
            return self._prefill_last(stream, token_ids, length_t,
                                      (window, slots_v, brow, length_t) if with_mtp else None)
        with region("prefill: head"):
            logits = self._head(stream)
        if not with_mtp:
            return logits
        return logits, self._mtp_prefill(stream, token_ids, logits, window, slots_v,
                                         brow, length_t)

    def prefill_context_paged(self, token_ids, window, block_rows, slots, starts,
                              lens, comps=None, last_only: bool = False):
        """SEVERAL sequences' mid-sequence rows in ONE forward.

        `prefill_paged(start_pos=p)` takes one sequence per call, so a step
        with N context rows (prefix-cache suffixes, chunk 2+ of long prompts,
        preempt replays) made N forwards. This lays the N rows end to end and
        runs them as one `decode_step_paged` call: every row is a query at its
        own position reading the arenas through its own block-table row, which
        is already per row; only the compressor feed is split, one sequence
        at a time (``chunk_start`` as a list of segments, see
        `V4Attention.decode_step_paged`). The result equals the N separate
        calls (`tests/test_v4_context_prefill.py`).

        ``token_ids`` and ``slots``: ``[T]``, the rows concatenated in order.
        ``block_rows``: ``[N, n_blocks]``, one row per sequence.
        ``starts`` / ``lens``: ``N`` host ints -- each sequence's first
        position (> 0) and token count (> 0); ``sum(lens) == T``.
        Returns ``[T, vocab]``; with ``last_only``, ``[N, vocab]``: each sequence's
        last row, the one row the model runner samples. The head then runs on N rows
        instead of T (V4-Flash, vocab 129,280: a 16,384-row band is 3.95 GiB of bf16
        logits headed, 0.25 MiB per row kept).

        No MTP: the caller keeps the per-row `prefill_paged(with_mtp=True)`
        route when speculative decoding is active.
        """
        n = len(starts)
        if n == 0 or len(lens) != n or block_rows.dim() != 2 or block_rows.shape[0] != n:
            raise ValueError(
                f"prefill_context_paged takes N >= 1 sequences with one start, "
                f"one length and one block-table row each; got {n} starts, "
                f"{len(lens)} lengths, block rows {tuple(block_rows.shape)}")
        starts = [int(p) for p in starts]
        lens = [int(s) for s in lens]
        if any(p <= 0 for p in starts) or any(s <= 0 for s in lens):
            raise ValueError(
                f"every context row starts past 0 and has tokens; got starts "
                f"{starts}, lengths {lens}. A row at position 0 is a fresh "
                f"prompt: prefill_paged runs it.")
        T = sum(lens)
        if token_ids.numel() != T or slots.numel() != T:
            raise ValueError(
                f"{T} tokens in the rows but {token_ids.numel()} token ids and "
                f"{slots.numel()} slots")
        dev = token_ids.device
        segs, pos, bt, lo = [], [], [], 0
        for i, (p, s) in enumerate(zip(starts, lens)):
            segs.append((lo, lo + s, p))
            pos.append(torch.arange(p, p + s, device=dev))
            bt.append(block_rows[i:i + 1].expand(s, -1))
            lo += s
        if last_only:
            stream = self.decode_step_paged(
                token_ids.reshape(T, 1), window, torch.cat(bt), torch.cat(pos),
                slots.reshape(-1), comps=comps, chunk_start=segs, return_stream=True)
            # each row's last token, through pinned memory without stalling the host
            # (`_to_device`; a pageable `torch.tensor(..., device=)` waits for the stream
            # to drain, tests/test_v4_no_pageable_copies.py)
            ends = _to_device(torch.tensor([hi - 1 for _, hi, _ in segs], dtype=torch.long),
                              stream.device)
            return self._head(stream[ends, -1])                              # [N, V]
        logits = self.decode_step_paged(
            token_ids.reshape(T, 1), window, torch.cat(bt), torch.cat(pos),
            slots.reshape(-1), comps=comps, chunk_start=segs)
        return logits.reshape(T, -1)

    def mtp_freqs(self) -> torch.Tensor:
        """The MTP block's RoPE table: it is window-only, so the plain one."""
        return self._rope_plain

    def _mtp_chunk(self, stream, token_ids, n, where):
        """The MTP block over ONE sequence's rows from position ``start > 0`` (a
        later chunk, decode-road form): ``stream`` ``[S, 1, hc, d]``, ``token_ids``
        the chunk's ``S`` tokens, ``n`` the head's argmax at its last row,
        ``where = (window, block row, slots [S], start)``. Returns the draft ``[1]``
        for the position after the chunk's next token.

        Row t is fed the chunk's token t+1; the last row takes ``n`` (for the
        FINAL chunk that is the first generated token; for an earlier chunk it is
        a guess for the next chunk's first token, which only costs draft quality
        in the MTP's window at that one position -- the main model verifies).

        Only the last row's draft is used, so the block runs its attention, FFN
        and head on the last row only (``keep``, phase A of
        ). Which rows get a window K/V entry
        depends on `_mtp_rows_to_run`: the needed rows only (`mtp_needed_rows`) when
        the window is in planes (the default), every row of the chunk otherwise
        or with ``TND_V4_MTP_CHUNK_ROWS=all``."""
        window, brow, slots, start = where
        S = stream.shape[0]
        ids_shift = torch.cat([token_ids.view(-1)[1:], n.view(1)])
        rows = self._mtp_rows_to_run(window, int(start), S)
        if rows is not None:
            return self._mtp_chunk_rows(stream, ids_shift, rows, where)
        positions = torch.arange(S, device=stream.device) + int(start)
        return self._mtp_eager_draft(stream, ids_shift,
                                     (window, brow, slots.reshape(-1), positions),
                                     chunk_start=int(start))

    def _mtp_eager_draft(self, stream, ids, rows_where, chunk_start=None):
        """The MTP block's draft ``[1]`` over the ``k`` rows an eager later chunk
        hands it (`_mtp_chunk`, `_mtp_chunk_rows`); the last row is the kept row.
        ``rows_where = (window, block row, slots [k], positions [k])``.

        The window plan is built here graph-safe and passed as ``win_plan``.
        Left to the attention, the plan was built with the bounds check's host
        read (``int(blk.max())``), one device->host copy and one stream sync per
        call. The plan is the pair
        ``(slots, valid)`` and not the triple of `_planned_rows`: the attention
        builds the masked slot list itself after it has cut the plan to the kept
        row, so no ``[k, window]`` list is built for rows that never attend."""
        window, brow, slots, positions = rows_where
        k = positions.shape[0]
        bt_rows = brow.view(1, -1).expand(k, -1)
        plan = window.plan_window(bt_rows, positions, self.mtp.attn.window_size,
                                  graph_safe=True)
        keep = torch.full((1,), k - 1, dtype=torch.long, device=stream.device)
        with prompt_side(self.mtp.ffn):    # a later chunk: Mega MoE's prompt buffer P
            dl = self.mtp.decode_rows(stream, ids, embed=self.embed, lm_head=self.lm_head,
                                      freqs_cis=self.mtp_freqs(), window=window,
                                      block_table=bt_rows, positions=positions, slots=slots,
                                      win_plan=plan, chunk_start=chunk_start, keep=keep)
        return dl[-1].float().argmax(-1).view(1)

    def _mtp_may_narrow(self, window) -> bool:
        """May `_mtp_chunk` (and `_mtp_chunk_captured`, when the recording has more
        than ``3 * window`` rows) run the MTP block on a chunk's needed rows only? Yes
        when the flag was ``needed`` when the model was built
        (``mtp_chunk_rows_mode``), the window lives in planes
        (``window.planes > 0``) and the store's block size equals the MTP
        window: the needed set is defined for that case only."""
        if self.mtp_chunk_rows_mode != "needed" or not getattr(window, "planes", 0):
            return False
        return int(window.block_size) == int(self.mtp.attn.window_size)

    def _mtp_rows_to_run(self, window, start: int, S: int):
        """``(h, t)``: `_mtp_chunk` runs the MTP block on chunk rows ``0 .. h - 1``
        and ``t .. S - 1``, the needed set (`mtp_needed_rows`). None means every
        row, today's call: the gate is off (`_mtp_may_narrow`), or the needed set
        is the whole chunk. Host ints only, no device read."""
        if not self._mtp_may_narrow(window):
            return None
        head, tail = mtp_needed_rows(start, start + S, int(window.block_size))
        if head == tail:
            return None
        return head - start, tail - start

    def _mtp_chunk_rows(self, stream, ids_shift, rows, where):
        """`_mtp_chunk` on the chunk rows ``rows = (h, t)`` (`_mtp_rows_to_run`).
        The block takes per-row positions and no ``chunk_start``, as
        `_mtp_chunk_captured` calls it: two parts are not one consecutive run, and
        on this window-only layer ``chunk_start`` only switches off the side
        streams (`_check_keep`)."""
        window, brow, slots, start = where
        stream, ids, slots, positions = _pick_rows(
            (stream, ids_shift, slots.reshape(-1)), rows, int(start))
        return self._mtp_eager_draft(stream, ids, (window, brow, slots, positions))

    def _captured_chunk(self, token_ids, where, at, mtp=(False, None)):
        """A later chunk in the form `_ChunkGraphs` records: its start is the 0-d
        device tensor ``p_dev``, its real row count the 0-d ``n_dev`` (None: all
        ``S`` rows); the representative start only fixes the Python-side shapes,
        every table is ``ctx_bucket`` wide. ``where = (window, block row, slots
        [S], comps)``, ``at = (representative start, p_dev, ctx_bucket, n_dev)``.
        Returns the last real row's logits ``[1, 1, vocab]``; with ``mtp = (True,
        next)`` also the draft ``[1]`` (`_mtp_chunk_captured`), ``next`` a 0-d
        token for the last real row or -1 / None for the head's argmax. No host
        read, no data-dependent shape."""
        from tnd.kernels.mhc import hc_expand
        from tnd.kernels.v4_decode_fused import prefill_fused_on
        window, brow, slots, comps = where
        start, p_dev, ctx_bucket, n_dev = at
        stream = hc_expand(self.embed(token_ids), self.hc_mult)
        fused = prefill_fused_on() and stream.is_cuda and stream.dtype == torch.bfloat16
        layers = self._prefill_layers_fused if fused else self._prefill_layers_torch
        stream = layers(stream, token_ids, window, slots.reshape(1, -1), brow, comps, None,
                        start_pos=start, p_dev=p_dev, ctx_bucket=ctx_bucket, n_dev=n_dev)
        if n_dev is None:
            logits = self._head(stream[:, -1:])                               # [1, 1, V]
            last = torch.full((1,), token_ids.shape[1] - 1, dtype=torch.long,
                              device=token_ids.device)
        else:
            last = (n_dev.reshape(1) - 1).clamp(min=0)
            logits = self._head(stream.index_select(1, last))                 # [1, 1, V]
        with_mtp, nxt = mtp
        if not with_mtp:
            return logits
        n = logits.reshape(-1).float().argmax(-1).view(1)
        if nxt is not None:
            n = torch.where(nxt.reshape(1) >= 0, nxt.reshape(1).to(n.dtype), n)
        rows = stream.transpose(0, 1).contiguous()                            # [S, 1, hc, d]
        return logits, self._mtp_chunk_captured(rows, token_ids, n, (window, brow, slots,
                                                                    p_dev, last))

    def _mtp_chunk_captured(self, stream, token_ids, n, where):
        """`_mtp_chunk` for a captured later chunk: the start and the kept row are
        device values, so one recording serves any start and any real row count.
        ``where = (window, block row, slots [S], p_dev, last [1])``.

        Row t (position ``p_dev + t``) is fed the chunk's token t+1; the last REAL
        row ``last`` takes ``n``. The window K/V is written for every row (a pad
        row's slot is -1, the trash slot); the attention, FFN and head run on
        ``last`` only (``keep``). The window plan is built from the device
        positions with ``graph_safe=True`` (`_flat_rows`), and ``chunk_start`` is
        not passed: on this window-only layer it changes nothing but the side
        streams (`_check_keep`), as in `_mtp_prefill_from`, which lays a prompt's
        rows out the same way.

        When the block may narrow (`_mtp_may_narrow`, the default) and with more than
        ``3 * window`` recorded rows, the block runs on a fixed gather of
        ``3 * window`` rows instead (`_mtp_captured_rows`)."""
        window, brow, slots, p_dev, last = where
        S = stream.shape[0]
        ids_shift = torch.cat([token_ids.view(-1)[1:], token_ids.view(-1)[:1]]).clone()
        ids_shift[last] = n
        W = self.mtp.attn.window_size
        if self._mtp_may_narrow(window) and S > 3 * W:
            stream, ids_shift, (bt_rows, pos, plan), slots, last = self._mtp_captured_rows(
                (stream, ids_shift), where)
        else:
            bt_rows, pos, plan = _flat_rows(window, brow.view(1, -1), (S, W), p0=p_dev)
            slots = slots.reshape(-1)
        # a chunk graph records its Mega MoE buffer here, at capture: P, the prompt side's
        with prompt_side(self.mtp.ffn):
            dl = self.mtp.decode_rows(stream, ids_shift, embed=self.embed, lm_head=self.lm_head,
                                      freqs_cis=self.mtp_freqs(), window=window,
                                      block_table=bt_rows, positions=pos,
                                      slots=slots, win_plan=plan, keep=last)
        return dl[-1].float().argmax(-1).view(1)

    def _mtp_captured_rows(self, per_row: tuple, where):
        """`_mtp_chunk_captured` narrowed to the needed rows with fixed shapes:
        ``(stream, ids_shift)`` of ``per_row`` gathered to the ``3w`` candidates of
        `_mtp_candidates`, their ``(block table, positions, window plan)``, their
        slots (-1 for a candidate that is not live, so it writes only the trash
        row), and ``keep``, the last candidate, which is the last real row.

        The start and the real row count stay device values (``n = last + 1``),
        so one recording serves any start and any real row count. A candidate
        that is not live still computes a row; its result lands in the trash row
        and no kept row reads it."""
        window, brow, slots, p_dev, last = where
        stream, ids_shift = per_row
        w = int(window.block_size)
        p = p_dev.reshape(()).long()
        idx, live = _mtp_candidates(p, last.reshape(()).long() + 1, stream.shape[0], w)
        sl = slots.reshape(-1).index_select(0, idx)
        sl = torch.where(live, sl, torch.full_like(sl, -1))
        K = idx.shape[0]
        planned = _planned_rows(window, brow.view(1, -1).repeat(K, 1), idx + p,
                                self.mtp.attn.window_size)
        keep = torch.full((1,), K - 1, dtype=torch.long, device=stream.device)
        return (stream.index_select(0, idx), ids_shift.index_select(0, idx), planned, sl, keep)

    def _chunk_prefill_road(self, token_ids, where, comps):
        """A later chunk's main layers on the PREFILL road: the prefill layer loop
        over the chunk's ``S`` tokens from ``start``, the fused q/kv/o kernels and
        prefill attention over the arenas the earlier chunks wrote
        (`V4Attention._chunk_attend`), the compressor and indexer fed as one run.
        ``where = (window, block row, slots [S], start)``. Returns the stream
        ``[1, S, hc, d]``."""
        from tnd.kernels.mhc import hc_expand
        from tnd.kernels.v4_decode_fused import prefill_fused_on
        window, brow, slots, start = where
        stream = hc_expand(self.embed(token_ids), self.hc_mult)
        fused = prefill_fused_on() and stream.is_cuda and stream.dtype == torch.bfloat16
        layers = self._prefill_layers_fused if fused else self._prefill_layers_torch
        return layers(stream, token_ids, window, slots.reshape(1, -1), brow, comps, None,
                      start_pos=start)

    def _chunk_out(self, stream, token_ids, last_only: bool, mtp_where=None):
        """What `prefill_paged` returns for a later chunk on the prefill road, from
        its stream ``[1, S, hc, d]``: the logits of the last row ``[1, vocab]``
        (``last_only``) or of every row ``[1, S, vocab]``; under MTP
        (``mtp_where``, `_mtp_chunk`'s ``where``) ``(logits, draft [1])``, the
        head's argmax at the last row feeding the draft. `_mtp_chunk` reads the
        decode road's layout, ``[S, 1, hc, d]``, so the stream is transposed for
        it."""
        logits = self._head(stream[0, -1:] if last_only else stream)   # [1, V] / [1, S, V]
        if mtp_where is None:
            return logits
        n = logits.reshape(-1, logits.shape[-1])[-1].float().argmax(-1)
        rows = stream.transpose(0, 1).contiguous()                            # [S, 1, hc, d]
        return logits, self._mtp_chunk(rows, token_ids, n, mtp_where)

    def _decode_road_out(self, stream, token_ids, last_only: bool, mtp_where=None):
        """`_chunk_out` for the decode road's stream ``[S, 1, hc, d]``: the same
        shapes, ``[1, vocab]`` or ``[1, S, vocab]``, and the draft ``[1]`` under
        MTP."""
        S = stream.shape[0]
        logits = (self._head(stream[-1:, -1]) if last_only                    # [1, V]
                  else self._head(stream).view(1, S, -1))                     # [1, S, V]
        if mtp_where is None:
            return logits
        n = logits.reshape(-1, logits.shape[-1])[-1].float().argmax(-1)
        return logits, self._mtp_chunk(stream, token_ids, n, mtp_where)

    def _prefill_last(self, stream, token_ids, length_t, mtp_where=None):
        """`prefill_paged(last_only=True)` in the batched form, after the layers:
        the head on each prompt's last real row, ``[B, vocab]``. With
        ``mtp_where`` (``(window, slots, block rows, lengths)``, as
        `_mtp_prefill_from` takes it) the MTP block runs over the prompts too and
        the result is ``(logits [B, vocab], draft [B])``: the head's argmax at the
        last real row is the MTP block's "next token" there.

        Graph-safe: ``lengths`` is a device tensor, every index is a gather with
        a fixed shape, and nothing is read back to the host. A row of length 0
        (a graph's dummy row) reads and feeds position 0 (`_last_rows`); its
        slots are all -1, so its window writes land in the trash slot, and its
        logits and draft are never read."""
        from tnd.models.deepseek_v4_regions import region
        # Without `lengths` (one sequence) the last row is column S - 1
        # (`_last_rows`): the model runner's narrow head heads a lone eager
        # prompt this way.
        rows, last = _last_rows(token_ids, length_t)
        with region("prefill: head"):
            logits = self._head(stream[rows, last])                            # [B, vocab]
        if mtp_where is None:
            return logits
        n = logits.float().argmax(-1)                                          # [B]
        return logits, self._mtp_prefill_from(stream, token_ids, n, mtp_where)

    def _mtp_prefill(self, stream, token_ids, logits, window, slots_v, brow, length_t):
        """The MTP block over a (padded) prompt; returns the draft ``[B]`` for
        the position after the first generated token of every row."""
        rows, last = _last_rows(token_ids, length_t)
        # `n`: what the head predicts after each prompt -- the first generated
        # token under greedy sampling, and the MTP's "next token" for the
        # last real column. Under temperature sampling the sampled token may
        # differ; that only lowers the first draft's odds.
        # `logits`: [B, S, V], or [B, V] when the caller headed the last rows only
        n = (logits if logits.dim() == 2 else logits[rows, last]).float().argmax(-1)  # [B]
        return self._mtp_prefill_from(stream, token_ids, n, (window, slots_v, brow, length_t))

    def _mtp_prefill_from(self, stream, token_ids, n, where):
        """`_mtp_prefill` given ``n`` ``[B]``, the head's argmax at each prompt's
        last real position; ``where = (window, slots, block rows, lengths or
        None)`` as `_mtp_prefill` takes them. Returns the draft ``[B]``.

        Only the draft after each prompt's last real token is used, so the MTP
        block runs in its DECODE form over the ``B * S`` rows with ``keep`` = each
        prompt's last real row (phase A of did
        the same for a later chunk): the window K/V is written for every row (a
        pad row's slot is -1, the trash slot), then the attention, the FFN and the
        head run on ``B`` rows, each reading the window entries the call has just
        written. Graph-safe: fixed shapes, the window plan built with
        ``graph_safe=True``, no host read; a dummy row (length 0) keeps row 0 of
        its trash-block row."""
        window, slots_v, brow, length_t = where
        if self.mtp is None:
            raise RuntimeError("prefill_paged(with_mtp=True) on a stack built without "
                               "the MTP block (TND_V4_MTP=1 / n_mtp_layers=1)")
        from tnd.models.deepseek_v4_regions import region
        B, S = token_ids.shape
        rows, last = _last_rows(token_ids, length_t)
        # a prefill graph records its Mega MoE buffer here, at capture: P, the prompt side's
        with region("prefill: mtp"), prompt_side(self.mtp.ffn):
            ids_shift = torch.cat([token_ids[:, 1:], token_ids[:, :1]], dim=1).clone()
            ids_shift[rows, last] = n
            bt = brow if brow.dim() == 2 else brow.unsqueeze(0)
            flat = _flat_rows(window, bt, (S, self.mtp.attn.window_size))
            dl = self.mtp.decode_rows(
                stream.reshape(B * S, 1, *stream.shape[2:]), ids_shift.reshape(-1),
                embed=self.embed, lm_head=self.lm_head, freqs_cis=self.mtp_freqs(),
                window=window, block_table=flat[0], positions=flat[1],
                slots=slots_v.reshape(-1), win_plan=flat[2], keep=rows * S + last)
            return dl.float().argmax(-1)                                       # [B]

    def prefill_ragged(self, token_ids, positions, window, block_rows, slots, segs,
                       comps=None, trash_block: int | None = None, spec=None):
        """EVERY ROW OF A STEP IN ONE FORWARD: fresh prompts, context chunks and
        decode rows laid end to end (P6).

        A step that mixes kinds of rows used to run one forward per kind -- the
        prompts (`prefill_paged`, padded groups), one forward per context row
        (`prefill_paged(start_pos=p)`) and one for the decode rows
        (`decode_step_paged`) -- and every extra forward re-reads most of the MoE
        experts. Here each layer runs once over all T rows: one input projection,
        one compressor feed per arena covering every segment (`compressor_feed`,
        P4), the indexer, ONE attention launch (`V4Attention._chunk_attend`, which
        is the chunk road generalised to N segments), one MoE call. Pad rows: none.

        ``token_ids``, ``positions``, ``slots``: ``[T]``, the rows end to end.
        ``block_rows``: ``[N, cols]``, one row per segment. ``segs``: N host
        ``(lo, hi, start)`` triples tiling ``0 .. T`` in order; segment i is tokens
        ``start .. start + hi - lo - 1`` of one sequence whose arenas hold every
        position before ``start`` (a fresh prompt starts at 0, a decode row is one
        row). The rows of a segment MUST be consecutive positions from ``start``,
        and no two segments may belong to one sequence (`RaggedStep`). One
        exception: an MTP verify row of an async step that the device did not move
        starts at ``start - 1`` (`RaggedStep.first`).
        ``trash_block``: where a segment whose first slot is ``-1`` writes.

        Returns ``(logits [N, vocab], rows [N])``: the head runs only on each
        segment's LAST row -- the one row of a segment the model runner samples
        (``sample_indices[row] = end - 1``, `csrc/core/batch_assembler.cpp`) -- and
        ``rows`` (device) are their flat indices. Eager only; not graph-safe (the
        segment table's host ints size the lists).

        MTP (phase G): ``spec =
        (dec_segs, keys, reject)`` names the decode-region segments (1-token rows
        and verify rows, whose drafts the caller has already filled in) with each
        one's shadow row and reject flag (``dec_segs`` may be empty); their
        compressor feed keeps the decode path's shadow rule (`RaggedDecodeRegion`).
        With ``spec`` the call returns ``(stream [T, hc, d], the RaggedStep)``
        instead of logits, for the caller's heads and MTP block
        (`V4ForCausalLM._ragged_spec_rows`).
        """
        from tnd.kernels.mhc import hc_expand
        from tnd.kernels.v4_decode_fused import prefill_fused_on
        from tnd.models.deepseek_v4_attention import RaggedDecodeRegion, RaggedStep
        if not comps:
            raise ValueError("prefill_ragged attends the arenas the earlier steps wrote: "
                             "pass the compressors (comps)")
        ids = token_ids.reshape(1, -1)
        T = ids.shape[1]
        if positions.numel() != T or slots.numel() != T:
            raise ValueError(f"{T} token ids but {positions.numel()} positions and "
                             f"{slots.numel()} slots")
        # host-side phases of the ragged step (the step profile): the segment
        # table + embed, the layers (the first one builds every list and feeds
        # the arenas), the head. Wall time on the host, no sync.
        import time
        from tnd.step_profile import STEP_PROFILE
        _prof = STEP_PROFILE.enabled
        _t0 = time.perf_counter() if _prof else 0.0
        rg = RaggedStep(segs, positions, block_rows, slots=slots, trash_block=trash_block,
                        decode_segs=spec[0] if spec is not None else None)
        rg.spec = RaggedDecodeRegion.of(rg, spec)
        stream = hc_expand(self.embed(ids), self.hc_mult)
        layers = (self._prefill_layers_fused
                  if prefill_fused_on() and stream.is_cuda and stream.dtype == torch.bfloat16
                  else self._prefill_layers_torch)
        if _prof:
            STEP_PROFILE.record("v4_ragged_build", T, (time.perf_counter() - _t0) * 1e3)
            _t0 = time.perf_counter()
        stream = layers(stream, ids, window, slots.reshape(1, -1), rg.bt, comps, None,
                        ragged=rg)
        if _prof:
            STEP_PROFILE.record("v4_ragged_layers", T, (time.perf_counter() - _t0) * 1e3)
            _t0 = time.perf_counter()
        if spec is not None:
            return stream[0], rg
        out = self._head(stream[0, rg.emit]), rg.emit
        if _prof:
            STEP_PROFILE.record("v4_ragged_head", T, (time.perf_counter() - _t0) * 1e3)
        return out

    @with_slot_memo
    def _prefill_layers_torch(self, stream, token_ids, window, slots_v, brow, comps, length_t,
                              start_pos: int = 0, p_dev=None, ctx_bucket=None, ragged=None,
                              n_dev=None):
        """The prefill layer loop with the torch mHC functions (the reference the
        fused loop is tested against). ``start_pos > 0`` is chunk 2+ of one
        sequence on the prefill road (`V4Attention._chunk_attend`); ``ragged`` (a
        `RaggedStep`) is every row of a step (`prefill_ragged`)."""
        from tnd.kernels.mhc import hc_post, hc_pre
        from tnd.models.deepseek_v4_regions import region
        # chunk 2+: the chunk's addressing, built by the first layer of each
        # ratio and read by the rest (`V4Attention._chunk_attend`)
        chunk_cache = {}
        # the step's scratch (P6): buffers every layer reuses (the FlashMLA
        # padded query under TP), freed with the step
        scratch = {}
        sp = self._sp_ctx(stream)
        stream = sp.local
        from tnd import step_hooks as _sh
        _ec = _sh.early_collect_layer() if _sh.armed() else -1
        for li, blk in enumerate(self.blocks):
            if li == _ec:
                _sh.fire()          # early collect: layers 0 .. _ec - 1 are queued
            residual = stream
            with region("prefill: hc_pre+norm (attn)"):
                x, post, comb = hc_pre(stream, blk.hc_attn_fn, blk.hc_attn_scale,
                                       blk.hc_attn_base, blk.hc_mult,
                                       blk.hc_sinkhorn_iters, blk.norm_eps,
                                       blk.hc_eps)
                x = blk._rmsnorm(x, blk.attn_norm_weight)
            r = self.ratios[li]
            paged = {"window": window, "slots": slots_v,
                     "block_row": brow,
                     "comp": comps.get(r) if (comps and r) else None,
                     "icomp": self._icomp(comps, r),
                     "comp_row": self._comp_row(li), "scratch": scratch}
            if length_t is not None:
                paged["lengths"] = length_t
            if start_pos:
                paged["chunk_cache"] = chunk_cache
            if p_dev is not None:
                paged["p_dev"], paged["ctx_bucket"] = p_dev, ctx_bucket
            if n_dev is not None:
                paged["n_dev"] = n_dev
            if ragged is not None:
                paged["ragged"] = ragged
            x = sp.attn_y(blk.attn.forward(sp.gather_x(x), self.freqs_for(li),
                                           start_pos=start_pos, paged=paged,
                                           rows=sp.span()))
            with region("prefill: hc_post (attn)"):
                stream = hc_post(x, residual, post, comb)
            residual = stream
            with region("prefill: hc_pre+norm (ffn)"):
                x, post, comb = hc_pre(stream, blk.hc_ffn_fn, blk.hc_ffn_scale,
                                       blk.hc_ffn_base, blk.hc_mult,
                                       blk.hc_sinkhorn_iters, blk.norm_eps,
                                       blk.hc_eps)
                x = blk._rmsnorm(x, blk.ffn_norm_weight)
            with region("prefill: ffn"):
                x = sp.scatter_y(blk.ffn(sp.gather_x(x), token_ids))
            with region("prefill: hc_post (ffn)"):
                stream = hc_post(x, residual, post, comb)
        self._pack_lane_prompt(comps, token_ids, brow, length_t, start_pos, p_dev, n_dev, ragged)
        return sp.gather_stream(stream)

    @with_slot_memo
    def _prefill_layers_fused(self, stream, token_ids, window, slots_v, brow, comps, length_t,
                              start_pos: int = 0, p_dev=None, ctx_bucket=None, ragged=None,
                              n_dev=None):
        """The prefill layer loop with the fused mHC step (as `_decode_layers_fused`);
        `V4Attention.forward` fuses its own q/kv/o paths when `prefill_fused_on()`.
        ``start_pos > 0``: chunk 2+ of one sequence on the prefill road; ``ragged``:
        every row of a step (`prefill_ragged`), one position per row."""
        from tnd.kernels.v4_mhc_fused import hc_step
        from tnd.models.deepseek_v4_regions import region
        sp = self._sp_ctx(stream)
        stream = sp.local
        pend = (None, stream, None, None)
        # ONCE PER CALL, not once per layer: the tensors every layer's kernels read
        # (positions of the flattened rows, int32 lengths and block rows). Built per
        # layer they were ~10 launches per layer of arange/add/repeat/casts (v97 census).
        B, S = token_ids.shape
        dev = token_ids.device
        p0 = p_dev if p_dev is not None else int(start_pos)
        shared = {"pos_flat": (torch.arange(S, device=dev) + p0).repeat(B),
                  "bt_i32": (brow if brow.dim() == 2 else brow.unsqueeze(0)).to(torch.int32).contiguous()}
        if length_t is not None:
            shared["lengths"] = length_t
            shared["lens_i32"] = length_t.to(torch.int32).contiguous()
        else:
            shared["lens_i32"] = torch.full((B,), S, dtype=torch.int32, device=dev)
        shared["scratch"] = {}                 # the step's scratch (P6), see prefill_paged
        if start_pos:
            # chunk 2+: one addressing cache for the whole chunk, shared by every
            # layer's `paged` (the dict object itself, through **shared)
            shared["chunk_cache"] = {}
        if p_dev is not None:
            shared["p_dev"], shared["ctx_bucket"] = p_dev, ctx_bucket
        if n_dev is not None:
            shared["n_dev"] = n_dev
        if ragged is not None:
            shared["ragged"], shared["pos_flat"] = ragged, ragged.pos
        # the first layer of a ragged step builds the lists and feeds the arenas:
        # its host time is recorded apart (the step profile, `v4_ragged_layer0`)
        import time
        from tnd.step_profile import STEP_PROFILE
        _prof = STEP_PROFILE.enabled and ragged is not None
        _t0 = time.perf_counter() if _prof else 0.0
        from tnd import step_hooks as _sh
        _ec = _sh.early_collect_layer() if _sh.armed() else -1
        for li, blk in enumerate(self.blocks):
            if li == _ec:
                # EARLY COLLECT (tnd/step_hooks.py): layers 0 .. _ec - 1 of this
                # prompt step are queued behind the step in flight; the serve loop
                # collects that step now, while the GPU still runs it
                _sh.fire()
            if _prof and li == 1:
                STEP_PROFILE.record("v4_ragged_layer0", S, (time.perf_counter() - _t0) * 1e3)
            with region("prefill: hc_pre+norm (attn)"):
                stream, x, post, comb = hc_step(
                    *pend, blk.hc_attn_fn, blk.hc_attn_scale, blk.hc_attn_base,
                    blk.hc_mult, blk.hc_sinkhorn_iters, blk.norm_eps, blk.hc_eps,
                    blk.attn_norm_weight)
            r = self.ratios[li]
            paged = {"window": window, "slots": slots_v, "block_row": brow,
                     "comp": comps.get(r) if (comps and r) else None,
                     "icomp": self._icomp(comps, r),
                     "comp_row": self._comp_row(li), **shared}
            x = sp.attn_y(blk.attn.forward(sp.gather_x(x), self.freqs_for(li),
                                           start_pos=start_pos, paged=paged,
                                           rows=sp.span()))
            mega = getattr(blk.ffn, "_mega", None)
            if mega is not None:
                # TND_V4_FFN=mega: mHC step + gate + routed + shared in three kernels
                with region("prefill: mega ffn"):
                    stream, x, post, comb = mega.step(x, stream, post, comb, token_ids,
                                                      path="prefill")
                pend = (x, stream, post, comb)
                continue
            with region("prefill: hc_pre+norm (ffn)"):
                stream, xn, post, comb = hc_step(
                    x, stream, post, comb, blk.hc_ffn_fn, blk.hc_ffn_scale, blk.hc_ffn_base,
                    blk.hc_mult, blk.hc_sinkhorn_iters, blk.norm_eps, blk.hc_eps,
                    blk.ffn_norm_weight)
            with region("prefill: ffn"):
                x = sp.scatter_y(blk.ffn(sp.gather_x(xn), token_ids))
            pend = (x, stream, post, comb)
        with region("prefill: hc_post (ffn)"):
            stream = hc_step(*pend, None, None, None, self.hc_mult, 0, self.norm_eps,
                             self.hc_eps, None)[0]
        self._pack_lane_prompt(comps, token_ids, brow, length_t, start_pos, p_dev, n_dev, ragged)
        return sp.gather_stream(stream)

    def decode_step_paged(self, token_ids, window, block_table, positions, slots,
                          *args, **kwargs):
        """`_decode_step_paged` (its docstring has the arguments) with the window's
        `slot_memo` open, so the step's slots are mapped to plane rows once, not
        once per layer."""
        memo = getattr(window, "slot_memo", None)
        if memo is None:
            return self._decode_step_paged(token_ids, window, block_table, positions,
                                           slots, *args, **kwargs)
        with memo():
            return self._decode_step_paged(token_ids, window, block_table, positions,
                                           slots, *args, **kwargs)

    def _decode_step_paged(self, token_ids, window, block_table, positions,
                          slots, comps=None, select: bool | None = None,
                          graph_safe: bool = False,
                          chunk_start: int | None = None,
                          groups: int = 1, spec=None,
                          return_stream: bool = False,
                          select_kmax: int | None = None):
        """Stateless single-token step through every layer.

        ``select_kmax``: the indexer lane's static entry width for a
        GRAPH-SAFE SELECTING step (``graph_safe`` and ``select`` both True):
        the context bucket divided by the ratio. The lane then gathers a fixed
        number of entries and the whole step, top-k included, is capturable.
        Without ``graph_safe`` it is ignored and the lane stays dynamic.

        ``groups`` / ``spec``: the VERIFY step (`V4ForCausalLM._decode_pairs`).
        The B rows are ``groups`` consecutive tokens per sequence laid out
        group-major (``[G, B/G]``: rows ``g*B/G .. (g+1)*B/G - 1`` are group g),
        so each layer feeds its compressor one group at a time -- two tokens of
        one sequence in one launch would lose an update -- while everything
        per-row (projections, window write, attention, FFN) runs on all B rows
        at once. ``spec = (slot [B/G], reject_u8 [B/G])``: the per-sequence
        shadow slot and whether the previous verify step's second row was
        rejected, so group 0 restores the accumulators that row overwrote (see
        `V4PagedCompressor.feed_planned`). ``return_stream``: hand back the
        final stream ``[B, 1, hc, d]`` instead of the logits -- the MTP block
        reads it.

        ``chunk_start``: the B rows are consecutive tokens of ONE sequence
        starting there (see `V4Attention.decode_step_paged`); this is how
        `prefill_paged` starts mid-sequence. A list of ``(row_lo, row_hi,
        start_pos)`` segments names several such sequences in one call
        (`prefill_context_paged`). Not graph-safe.

        ONE FORWARD FOR THE WHOLE BATCH. ``token_ids`` is ``[B, 1]``;
        ``positions`` and ``slots`` are ``[B]`` and ``block_table`` is
        ``[B, n_blocks]``. Scalars are accepted for a single sequence.

        Args:
            comps: ``{ratio: V4PagedCompressor}``. Without it a compressing
                layer is exact only up to ``window_size``; see
                ``V4Attention.decode_step_paged``.
        """
        from tnd.kernels.mhc import hc_expand, hc_post, hc_pre

        h = self.embed(token_ids)

        # BUILD THE ADDRESSING ONCE. Which block each token sits in, which entry
        # it feeds and where its window rows are depend on the positions and the
        # block table -- not on the layer. Rebuilding them inside all 43 layers
        # cost several device->host syncs apiece; one plan per ratio, plus one
        # for the window, replaces roughly 400 pipeline drains per step.
        pos_t = torch.as_tensor(positions, device=h.device).reshape(-1).long()
        bt = block_table if block_table.dim() == 2 else block_table.unsqueeze(0)
        # One plan per arena. The indexer's arena (`comps["index"]`) is ratio 4
        # over the same positions, but its entry gather is DYNAMIC (every entry,
        # so the indexer can choose) where the attention arena's is padded to a
        # static width for CUDA graphs -- so it plans separately.
        # `select` (host bool, from the runner's max_seq_len): may any CSA layer
        # hold more than index_topk entries? Only then is the indexer arena
        # READ. `graph_safe`: no device->host read anywhere below. A graph-safe
        # step either does not select (the context is under the limit) or
        # selects over a lane gathered at the static width `select_kmax`.
        if chunk_start is not None and graph_safe:
            raise ValueError(
                "a mid-sequence prefill (chunk_start) changes its row count "
                "per call and feeds the compressor sequentially; it is never a "
                "graph-safe step")
        if graph_safe and select is None:
            raise ValueError(
                "a graph-safe step must be told whether it selects: select=None "
                "decides from a host read of the plan")
        if graph_safe and select and not select_kmax:
            raise ValueError(
                "a graph-safe selecting step needs the indexer lane's static "
                "width (select_kmax = context bucket // ratio)")
        lane_kmax = select_kmax if (graph_safe and select) else None
        from tnd.models.deepseek_v4_regions import region
        with region("plan"):
            # THE ARENAS' PLANS ON SIDE STREAMS, one each (~35 small kernels apiece,
            # ~1.5 us each: 270 us of the 128-row step ran them one after another).
            # Only the window plan is needed by the first layers (V4-Flash's layers 0
            # and 1 have ratio 0), so the arenas' plans run beside it and beside those
            # layers, and the step joins them before the first compressing layer
            # (`_decode_layers_fused`). Allocator argument as `_side_stream`'s: the
            # plans live until the step ends, after the join.
            from tnd.models.deepseek_v4_attention import _on_stream, _side_stream
            par = (PLAN_SIDE_STREAMS and h.is_cuda and chunk_start is None and bool(comps))
            plan_streams = []
            plans = {}
            for k, (r, c) in enumerate((comps or {}).items()):
                st = None
                if par:
                    st = _side_stream(h.device, 2 + k)
                    st.wait_stream(torch.cuda.current_stream())
                    plan_streams.append(st)
                with _on_stream(st):
                    plans[r] = c.plan(bt, pos_t, graph_safe=graph_safe,
                                      need_entries=(r != "index" or select is not False),
                                      kmax=(lane_kmax if r == "index" else None))
            if comps and "index" not in plans:
                # No registered indexer arena (a standalone rig): the CSA
                # compressor's own lane, once the write path has created it.
                # Plan it ONCE per step here, exactly as a registered
                # `comps["index"]` is, so its host read is per step -- planning
                # it inside every CSA layer would scale the reads with depth.
                for r in _INDEXED_RATIOS:
                    ic = self._icomp(comps, r)
                    if ic is not None:
                        plans["index"] = ic.plan(bt, pos_t, graph_safe=graph_safe,
                                                 need_entries=(select is not False),
                                                 kmax=lane_kmax)
                        break
            win_plans: dict[int, tuple] = {}
            fuse_win = graph_safe and WINDOW_PLAN_FUSED and _wplan.fused_ok(window, bt, pos_t)
            for li in range(len(self.blocks)):
                w = self.blocks[li].attn.window_size
                if w not in win_plans and fuse_win:
                    # one launch for the ~28 kernels below (`tnd.kernels.v4_window_plan`):
                    # they were the chain layer 0 waited on, 140 us into a 4-row graph
                    ws, wv, ws32 = _wplan.plan_window_fused(window, bt, pos_t, w)
                    win_plans[w] = (ws, wv, ws32, {})
                elif w not in win_plans:
                    ws, wv = window.plan_window(bt, pos_t, w, graph_safe=graph_safe)
                    # the attention kernel's window index list, once per step,
                    # in its int32 index type so no layer casts it; the dict keeps
                    # what the layers derive from it once per step (the FlashInfer
                    # window-only index table)
                    win_plans[w] = (ws, wv, torch.where(wv, ws, torch.full_like(ws, -1))
                                    .to(torch.int32), {})

        stream = hc_expand(h, self.hc_mult)
        from tnd.kernels.v4_decode_fused import part_on
        if part_on("hc") and stream.is_cuda and stream.dtype == torch.bfloat16:
            # Two launches per half-layer: `hc_post` of the previous half fused
            # with `hc_pre` + RMSNorm of the next (plan-2026-09-11 step 2). The
            # torch loop below is the reference it is tested against.
            stream = self._decode_layers_fused(stream, token_ids, window, bt, pos_t,
                                               slots, comps, plans, win_plans, select,
                                               chunk_start, groups, spec, joins=plan_streams)
            if chunk_start is not None:
                # a mid-sequence prefill fed the lane with `_feed_context`, not the
                # decode feed that packs its own entry; every row is a real token
                self._pack_lane(comps, bt, None, pos_t)
            return stream if return_stream else self._head(stream)
        for st in plan_streams:
            torch.cuda.current_stream().wait_stream(st)
        sp = self._sp_ctx(stream, kind="chunk" if chunk_start is not None else "decode")
        stream = sp.local
        for li, blk in enumerate(self.blocks):
            residual = stream
            with region("hc_pre+norm (attn)"):
                x, post, comb = hc_pre(stream, blk.hc_attn_fn, blk.hc_attn_scale,
                                       blk.hc_attn_base, blk.hc_mult,
                                       blk.hc_sinkhorn_iters, blk.norm_eps, blk.hc_eps)
                x = blk._rmsnorm(x, blk.attn_norm_weight)
            r = self.ratios[li]
            comp = comps.get(r) if (comps and r) else None
            x = sp.gather_x(x)
            x = blk.attn.decode_step_paged(x, self.freqs_for(li), window,
                                           bt, pos_t, slots,
                                           comp=comp,
                                           comp_row=self._comp_row(li),
                                           plan=plans.get(r),
                                           win_plan=win_plans[blk.attn.window_size],
                                           icomp=self._icomp(comps, r),
                                           iplan=plans.get("index"),
                                           select=select,
                                           chunk_start=chunk_start,
                                           groups=groups, spec=spec,
                                           rows=sp.span())
            x = sp.attn_y(x)
            with region("hc_post (attn)"):
                stream = hc_post(x, residual, post, comb)

            residual = stream
            with region("hc_pre+norm (ffn)"):
                x, post, comb = hc_pre(stream, blk.hc_ffn_fn, blk.hc_ffn_scale,
                                       blk.hc_ffn_base, blk.hc_mult,
                                       blk.hc_sinkhorn_iters, blk.norm_eps, blk.hc_eps)
                x = blk._rmsnorm(x, blk.ffn_norm_weight)
            x = sp.scatter_y(blk.ffn(sp.gather_x(x), input_ids=token_ids))
            with region("hc_post (ffn)"):
                stream = hc_post(x, residual, post, comb)

        stream = sp.gather_stream(stream)
        if chunk_start is not None:
            self._pack_lane(comps, bt, None, pos_t)
        return stream if return_stream else self._head(stream)

    def _head(self, stream):
        from tnd.models.deepseek_v4_regions import region
        with region("head"):
            from tnd.kernels.v4_mhc_fused import hc_head_norm, hc_head_norm_ok
            if hc_head_norm_ok(stream, self.hc_head_fn):
                # the reduction and the final norm in one launch (was ~25, 145 us at
                # 128 rows on B300); the torch lines below are its reference
                return self.lm_head(hc_head_norm(
                    stream, self.hc_head_fn, self.hc_head_scale, self.hc_head_base,
                    self.norm_eps, self.hc_eps, self.final_norm_weight,
                    self.lm_head.weight.dtype))
            h = hc_reduce_head(stream, self.hc_head_fn, self.hc_head_scale,
                               self.hc_head_base, self.norm_eps, self.hc_eps)
            h = h.float()
            h = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + self.norm_eps)
            h = (h * self.final_norm_weight).to(self.lm_head.weight.dtype)
            return self.lm_head(h)

    def _attn_kwargs(self, li, comps, plans, win_plans, select, chunk_start,
                     groups=1, spec=None):
        blk = self.blocks[li]
        r = self.ratios[li]
        return dict(comp=comps.get(r) if (comps and r) else None,
                    comp_row=self._comp_row(li),
                    plan=plans.get(r),
                    win_plan=win_plans[blk.attn.window_size],
                    icomp=self._icomp(comps, r),
                    iplan=plans.get("index"),
                    select=select,
                    chunk_start=chunk_start,
                    groups=groups, spec=spec)

    def _decode_layers_fused(self, stream, token_ids, window, bt, pos_t, slots,
                             comps, plans, win_plans, select, chunk_start,
                             groups=1, spec=None, joins=()):
        """The layer loop with the fused mHC step. `pend` carries the half that
        still owes its `hc_post`: (layer output, stream it entered, post, comb).
        ``joins``: the side streams the arenas' plans run on; this stream waits for
        them before the first layer that compresses."""
        from tnd.kernels.v4_mhc_fused import hc_step
        from tnd.models.deepseek_v4_regions import region
        sp = self._sp_ctx(stream, kind="chunk" if chunk_start is not None else "decode")
        stream = sp.local
        pend = (None, stream, None, None)
        joins = list(joins)
        for li, blk in enumerate(self.blocks):
            if joins and self.ratios[li]:
                for st in joins:
                    torch.cuda.current_stream().wait_stream(st)
                joins = []
            with region("hc_pre+norm (attn)"):
                stream, x, post, comb = hc_step(
                    *pend, blk.hc_attn_fn, blk.hc_attn_scale, blk.hc_attn_base,
                    blk.hc_mult, blk.hc_sinkhorn_iters, blk.norm_eps, blk.hc_eps,
                    blk.attn_norm_weight)
            x = sp.gather_x(x)
            x = blk.attn.decode_step_paged(x, self.freqs_for(li), window, bt, pos_t, slots,
                                           rows=sp.span(),
                                           **self._attn_kwargs(li, comps, plans, win_plans,
                                                               select, chunk_start,
                                                               groups, spec))
            x = sp.attn_y(x)
            mega = getattr(blk.ffn, "_mega", None)
            if mega is not None:
                # TND_V4_FFN=mega: mHC step + gate + routed + shared in three kernels
                with region("mega ffn"):
                    stream, x, post, comb = mega.step(x, stream, post, comb, token_ids,
                                                      path="decode")
                pend = (x, stream, post, comb)
                continue
            with region("hc_pre+norm (ffn)"):
                stream, xn, post, comb = hc_step(
                    x, stream, post, comb, blk.hc_ffn_fn, blk.hc_ffn_scale, blk.hc_ffn_base,
                    blk.hc_mult, blk.hc_sinkhorn_iters, blk.norm_eps, blk.hc_eps,
                    blk.ffn_norm_weight)
            x = sp.scatter_y(blk.ffn(sp.gather_x(xn), input_ids=token_ids))
            pend = (x, stream, post, comb)
        for st in joins:                    # no layer compressed: join before the head
            torch.cuda.current_stream().wait_stream(st)
        with region("hc_post (ffn)"):
            stream = hc_step(*pend, None, None, None, self.hc_mult, 0, self.norm_eps,
                             self.hc_eps, None)[0]
        return sp.gather_stream(stream)

    # ---- decode -------------------------------------------------------------

    def decode_step(self, token_ids: torch.Tensor, state, pos: int) -> torch.Tensor:
        """One token through every layer. ``token_ids`` is ``[b, 1]``.

        The mHC stream is entered and left per step exactly as in prefill: the
        embedding is one tensor, the blocks speak ``[b, 1, hc, d]``.
        """
        from tnd.kernels.mhc import hc_expand, hc_post, hc_pre

        h = self.embed(token_ids)
        stream = hc_expand(h, self.hc_mult)
        sp = self._sp_ctx(stream, kind="decode")
        stream = sp.local
        for li, blk in enumerate(self.blocks):
            residual = stream
            x, post, comb = hc_pre(stream, blk.hc_attn_fn, blk.hc_attn_scale,
                                   blk.hc_attn_base, blk.hc_mult,
                                   blk.hc_sinkhorn_iters, blk.norm_eps, blk.hc_eps)
            x = blk._rmsnorm(x, blk.attn_norm_weight)
            x = sp.attn_y(blk.attn.decode_step(sp.gather_x(x), self.freqs_for(li),
                                               state.layers[li], pos, rows=sp.span()))
            stream = hc_post(x, residual, post, comb)

            residual = stream
            x, post, comb = hc_pre(stream, blk.hc_ffn_fn, blk.hc_ffn_scale,
                                   blk.hc_ffn_base, blk.hc_mult,
                                   blk.hc_sinkhorn_iters, blk.norm_eps, blk.hc_eps)
            x = blk._rmsnorm(x, blk.ffn_norm_weight)
            x = sp.scatter_y(blk.ffn(sp.gather_x(x), input_ids=token_ids))
            stream = hc_post(x, residual, post, comb)

        stream = sp.gather_stream(stream)
        h = hc_reduce_head(stream, self.hc_head_fn, self.hc_head_scale,
                           self.hc_head_base, self.norm_eps, self.hc_eps)
        h = h.float()
        h = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + self.norm_eps)
        h = (h * self.final_norm_weight).to(self.lm_head.weight.dtype)
        return self.lm_head(h)

    @torch.no_grad()
    def generate(self, prompt_ids: torch.Tensor, max_new_tokens: int = 16,
                 state=None):
        """Greedy decode, one token at a time.

        Deliberately decodes the PROMPT token by token rather than prefilling.
        Prefill and decode use different index spaces, and the compressor's
        rolling state has to be carried across the boundary; running the prompt
        through the decode path keeps one code path responsible for both and is
        what makes the two agree. A prefill fast path is a separate optimisation
        that has to be proven equal to this, not assumed.
        """
        from tnd.models.deepseek_v4_decode import V4DecodeState
        b = prompt_ids.shape[0]
        if state is None:
            state = V4DecodeState(self, b, self.max_seq_len_for_decode,
                                  device=prompt_ids.device,
                                  dtype=self.lm_head.weight.dtype)
        out_ids = []
        logits = None
        for p in range(prompt_ids.shape[1]):
            logits = self.decode_step(prompt_ids[:, p:p + 1], state, p)
        pos = prompt_ids.shape[1]
        for _ in range(max_new_tokens):
            nxt = logits[:, -1].argmax(dim=-1, keepdim=True)
            out_ids.append(nxt)
            logits = self.decode_step(nxt, state, pos)
            pos += 1
        return torch.cat(out_ids, dim=1) if out_ids else prompt_ids[:, :0]


class _IdentityFfn(nn.Module):
    """Placeholder so the mHC wiring can be tested without 256 experts."""

    def forward(self, x, **kw):
        return x
