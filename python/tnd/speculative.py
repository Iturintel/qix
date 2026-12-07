"""Speculative decoding — increment S1: the draft proposer.

This module is the FIRST, self-contained increment of TND's two-model
speculative-decoding stack. It implements ONLY the draft proposer plus a
free-standing greedy-acceptance helper. It does **not** touch the C++
scheduler, the target model runner, the worker, or any default code path —
nothing here runs unless a caller explicitly constructs a
``SpeculativeProposer``.

Design lineage (from the S1 spec / vLLM V1 two-model draft path):

  * TND already owns two independent ``GenerationModelRunner`` instances
    with **separate** paged KV caches (``LLM.runner`` for the target and
    ``LLM.draft_runner`` for the draft). This matches vLLM V1's
    separate-KV-cache-group two-model topology — NOT EAGLE/Medusa's
    single-model-multi-head topology (TND has no auxiliary heads on the
    target).

  * Drafting is **linear** (non-tree): K greedy tokens produced by driving
    the draft model autoregressively, one cached decode step at a time.
    Tree drafting (SGLang) would need a custom tree attention mask the TND
    kernels do not implement.

  * The proposer owns **no GPU/KV state of its own** beyond a tiny
    python-side bookkeeping dict. It DRIVES ``draft_runner`` and manages the
    draft model's paged KV via a python free-list over
    ``draft_runner.kv_cache``. The C++ engine (which manages the *target*
    KV) is untouched by S1. (Phase 6 can unify draft KV under a second C++
    ``BlockManager``; out of scope here.)

The ``propose`` mechanics mirror vLLM's ``llm_base_proposer.py`` sequential
loop (run the model, argmax, feed back, advance positions/slot_mapping),
specialised to TND's ``model(...)`` signature and paged-KV layout.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:  # pragma: no cover - typing only
    from tnd.model_runner import GenerationModelRunner

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Greedy acceptance rule (free-standing — used by the verify step in S5).
# ---------------------------------------------------------------------------
def verify_greedy(
    target_per_position_argmax: list[np.ndarray],
    draft_tokens: np.ndarray,
    eos_ids: int | list[int] | None = None,
) -> tuple[np.ndarray, list[list[int]], np.ndarray]:
    """Greedy speculative acceptance (vLLM ``rejection_sampler.py`` rule).

    For one request, given K draft token ids ``d[0..K-1]`` and the target
    model's per-position argmax ``t[0..K]`` over the K+1 verify positions
    (``t[j]`` = argmax of target logits at query position ``j``, where
    position ``j`` conditions on prompt + ``d[0..j-1]``):

        accepted = 0
        for j in 0..K-1:
            if d[j] == t[j]:   accepted += 1
            else:              break          # first-mismatch early-exit
        if accepted == K:  out = d[0..K-1] + [t[K]]            # bonus token
        else:              out = d[0..accepted-1] + [t[accepted]]  # recovered

    Invariants (matching vLLM exactly):
      * the recovered token on first mismatch is the TARGET argmax
        ``t[accepted]`` (NOT the draft token);
      * every step emits at least one real token (``accepted+1 >= 1``), so
        progress is guaranteed even with 0 accepts (degrades to plain greedy
        decode: emit ``t[0]``);
      * the bonus token ``t[K]`` is emitted only when ``accepted == K``;
      * ``num_emitted == accepted + 1`` always — this is the value packed
        into ``accepted_counts[i]`` for the C++ engine.

    EOS handling: if any emitted token equals an eos id, the emitted list is
    truncated at and including the first EOS and ``finished[i]`` is set True.
    The truncation is applied to the emitted list BEFORE computing
    ``accepted_counts[i]`` (so ``accepted_counts[i] == len(emitted[i])`` and
    no token is ever appended after a stop).

    Args:
        target_per_position_argmax: list of length ``num_reqs``; each is an
            int array of length ``K+1`` (``t[0..K]``).
        draft_tokens: int array ``[num_reqs, K]`` (``d[0..K-1]`` per request).
        eos_ids: optional eos id or list of ids.

    Returns:
        ``(accepted_counts, emitted_token_ids, finished)`` where
        ``accepted_counts`` is int32 ``[num_reqs]`` (= ``len(emitted[i])``),
        ``emitted_token_ids`` is a ``list[list[int]]`` of the NEW real tokens
        per request, and ``finished`` is bool ``[num_reqs]``.
    """
    draft_tokens = np.asarray(draft_tokens)
    if draft_tokens.ndim != 2:
        raise ValueError(
            f"draft_tokens must be [num_reqs, K], got shape {draft_tokens.shape}"
        )
    num_reqs, K = draft_tokens.shape
    if len(target_per_position_argmax) != num_reqs:
        raise ValueError(
            f"target_per_position_argmax has {len(target_per_position_argmax)} "
            f"entries but draft_tokens has {num_reqs} requests"
        )

    if eos_ids is None:
        eos_set: set[int] = set()
    elif isinstance(eos_ids, (list, tuple, set, np.ndarray)):
        eos_set = {int(e) for e in eos_ids}
    else:
        eos_set = {int(eos_ids)}

    accepted_counts = np.zeros(num_reqs, dtype=np.int32)
    emitted_token_ids: list[list[int]] = []
    finished = np.zeros(num_reqs, dtype=bool)

    for i in range(num_reqs):
        t = np.asarray(target_per_position_argmax[i]).astype(np.int64)
        if t.shape[0] != K + 1:
            raise ValueError(
                f"request {i}: target argmax has length {t.shape[0]}, "
                f"expected K+1={K + 1}"
            )
        d = draft_tokens[i].astype(np.int64)

        accepted = 0
        for j in range(K):
            if int(d[j]) == int(t[j]):
                accepted += 1
            else:
                break

        if accepted == K:
            # All drafts accepted -> append the bonus token t[K].
            out = [int(x) for x in d[:K]] + [int(t[K])]
        else:
            # accepted drafts + the recovered/corrected target token.
            out = [int(x) for x in d[:accepted]] + [int(t[accepted])]

        # EOS truncation: cut at and including the first eos token.
        if eos_set:
            for pos, tok in enumerate(out):
                if tok in eos_set:
                    out = out[: pos + 1]
                    finished[i] = True
                    break

        emitted_token_ids.append(out)
        accepted_counts[i] = len(out)

    return accepted_counts, emitted_token_ids, finished


# ---------------------------------------------------------------------------
# Draft KV free-list (python-side; owns blocks drawn from draft_runner's KV).
# ---------------------------------------------------------------------------
class _DraftBlockPool:
    """Minimal block free-list over ``draft_runner.kv_cache``.

    The C++ scheduler manages *target* KV only; the draft model's paged KV is
    bookkept here in pure Python so S1 stays self-contained. Block 0 is kept
    as a reserved sentinel (never handed out) to mirror common engine
    conventions and to make an accidental ``block_id == 0`` slot easy to spot.
    """

    def __init__(self, num_blocks: int, block_size: int):
        if num_blocks < 2:
            raise ValueError("draft KV needs >= 2 blocks (block 0 reserved)")
        self.num_blocks = num_blocks
        self.block_size = block_size
        # Hand out blocks [1 .. num_blocks-1]; 0 reserved. Stack discipline.
        self._free: list[int] = list(range(num_blocks - 1, 0, -1))
        self._alloc: dict[int, list[int]] = {}

    def num_free(self) -> int:
        return len(self._free)

    def blocks_for(self, req_id: int) -> list[int]:
        return self._alloc.get(req_id, [])

    def ensure_capacity(self, req_id: int, num_tokens: int) -> list[int]:
        """Ensure ``req_id`` owns enough blocks for ``num_tokens`` positions.

        Allocates additional blocks from the free-list as needed; returns the
        full (ordered) block list for the request.
        """
        cur = self._alloc.setdefault(req_id, [])
        need_blocks = (num_tokens + self.block_size - 1) // self.block_size
        while len(cur) < need_blocks:
            if not self._free:
                raise RuntimeError(
                    f"draft KV block pool exhausted (req {req_id} needs "
                    f"{need_blocks} blocks, has {len(cur)}, 0 free)"
                )
            cur.append(self._free.pop())
        return cur

    def slot_for(self, req_id: int, position: int) -> int:
        """Flat slot index for an absolute draft position.

        ``slot = block_id * block_size + offset`` — identical formula to the
        target side (see ``key-interfaces.md``).
        """
        blocks = self._alloc[req_id]
        blk_idx = position // self.block_size
        if blk_idx >= len(blocks):
            raise RuntimeError(
                f"draft slot_for: position {position} maps to block index "
                f"{blk_idx} but req {req_id} owns only {len(blocks)} blocks"
            )
        offset = position % self.block_size
        return blocks[blk_idx] * self.block_size + offset

    def block_table_row(self, req_id: int, max_blocks: int) -> np.ndarray:
        """Padded block-table row for the draft model forward."""
        blocks = self._alloc.get(req_id, [])
        row = np.zeros(max_blocks, dtype=np.int32)
        n = min(len(blocks), max_blocks)
        if n:
            row[:n] = blocks[:n]
        return row

    def free(self, req_id: int) -> None:
        for blk in self._alloc.pop(req_id, []):
            self._free.append(blk)


def mtp_prefix_caching(mtp_speculative: bool, enable_prefix_caching: bool, model) -> bool:
    """The prefix-caching bit once MTP speculation has had its say (`LLM` API).

    A model that keys its speculative state (the next draft, the reject flag,
    the shadow accumulators) by the sequence's FIRST block id cannot share
    blocks: prefix caching lets two sequences share that block, and the state
    with it -- measured 2026-09-15 as GSM8K 46/200 with garbage text. Such a
    model turns the cache off. A model keyed by the engine's request slot
    (`spec_slots_available`) has no alias and keeps it. `tnd.serve` applies the
    same rule (`serve._mtp_prefix_caching`).
    """
    if not (mtp_speculative and enable_prefix_caching):
        return enable_prefix_caching
    if getattr(model, "spec_slots_available", False):
        return True
    logger.warning("mtp_speculative=True forces enable_prefix_caching=False "
                   "(the speculative state is keyed by the first block id)")
    return False


def verify_rows_from_spec_k(batch: dict, num_reqs: int, num_spec_tokens: int) -> list[int]:
    """The rows of a step that verify drafts: the rows with ``spec_k > 0``.

    The C++ scheduler writes ``spec_k``, the draft tokens at the end of each
    row, into every batch it builds (plan-2026-11-10 phase R). A batch without
    the key (a dict built by hand) has no verify rows: ``spec_k`` defaults to
    all zero. A prompt chunk has ``spec_k == 0`` whatever its length.

    A verify row carries all ``num_spec_tokens`` drafts: the scheduler never
    cuts a row to fewer (`whole_verify_row`, scheduler_core.cpp), and the
    draft write and the accept rule depend on it. A row that breaks this is a
    scheduler defect, so it raises here instead of failing on a shape later.
    """
    spec_k = batch.get("spec_k")
    if spec_k is None or num_reqs <= 0:
        return []
    k = np.asarray(spec_k)[:num_reqs]
    rows = np.flatnonzero(k > 0)
    if rows.size and np.any(k[rows] != num_spec_tokens):
        raise ValueError(
            f"verify rows must carry {num_spec_tokens} drafts each; spec_k="
            f"{k.tolist()} (a budget cut left a partial verify row)")
    return [int(i) for i in rows]


def cut_verify_rows_at_eos(accepted, emitted, rows, eos_ids):
    """`verify_greedy`'s EOS rule on the accept decision the model made on the
    device (plan-2026-11-09 M1a), for every row at once.

    ``accepted`` int ``[n]``, ``emitted`` int ``[n, K+1]``: a row yields
    ``emitted[i, :accepted[i]]``. ``rows`` bool ``[n]``: the rows the rule
    applies to (the verify rows whose request does not ignore EOS). On such a
    row the yield is cut at and including its first EOS token, and the row
    finishes. Other rows are left as they are.

    Returns ``(accepted [n] int32, eos_hit [n] bool)``. Numpy over the step's
    rows, no per-request loop."""
    accepted = np.asarray(accepted, dtype=np.int32)
    emitted = np.asarray(emitted)
    rows = np.asarray(rows, dtype=bool)
    if len(eos_ids) == 0 or not rows.any():
        return accepted, np.zeros(accepted.shape[0], dtype=bool)
    live = np.arange(emitted.shape[1])[None, :] < accepted[:, None]
    hit = np.isin(emitted, np.asarray(list(eos_ids))) & live & rows[:, None]
    eos_hit = hit.any(axis=1)
    cut = np.where(eos_hit, hit.argmax(axis=1) + 1, accepted).astype(np.int32)
    return cut, eos_hit


def ragged_rows(accepted, emitted):
    """The bridge's ragged form of ``emitted[i, :accepted[i]]`` per row:
    ``(new_token_offsets [n+1] int32, emitted_token_ids [total] int32)``, the
    tokens flat in row order (`forward_bridge.cpp` copies the array as is)."""
    accepted = np.asarray(accepted, dtype=np.int32)
    offsets = np.zeros(accepted.shape[0] + 1, dtype=np.int32)
    np.cumsum(accepted, out=offsets[1:])
    keep = np.arange(emitted.shape[1])[None, :] < accepted[:, None]
    return offsets, np.ascontiguousarray(np.asarray(emitted)[keep], dtype=np.int32)


def drafts_from_accept(emitted_row, accepted: int, num_spec_tokens: int) -> np.ndarray:
    """Drafts that make `verify_greedy` reproduce a decision made elsewhere.

    The model accepted ``accepted - 1`` drafts, and every accepted draft equals
    the main model's token at its position, so the drafts were
    ``emitted_row[:accepted - 1]`` followed by one that did not match. -1 (no
    token id) stands for that one. `verify_greedy(emitted_row, drafts)` then
    yields ``emitted_row[:accepted]`` again, with its own EOS rule on top."""
    t = np.asarray(emitted_row, dtype=np.int64)
    d = t[:num_spec_tokens].copy()
    if accepted - 1 < num_spec_tokens:
        d[accepted - 1] = -1
    return d


def proposer_needs_context(proposer) -> bool:
    """Whether a proposer drafts from the request's token history.

    A host-side proposer (n-gram, a draft model) does, so the callers keep
    each request's tokens and write its drafts into the batch. A model that
    drafts for itself (`ModelDraftProposer`) sets ``needs_context = False``:
    its drafts live on the device and the callers skip both. A proposer class
    without the attribute keeps the old behaviour (True)."""
    return bool(getattr(proposer, "needs_context", True))


# ---------------------------------------------------------------------------
# The draft proposer.
# ---------------------------------------------------------------------------
class ModelDraftProposer:
    """A proposer for a model that DRAFTS FOR ITSELF (DeepSeek-V4's MTP head).

    The verify pipeline (`serve.make_forward_cb`, `worker._prepare_verify_batch`)
    needs a proposer to (1) mark which rows are verify steps and (2) supply the
    K draft ids it later feeds to `verify_greedy`. Here the model keeps the
    draft on the device from one step to the next and overwrites the placeholder
    the callback injected; after the forward it reports the draft it verified
    (``out["spec_drafts"]``), and the callers use that in place of the array
    returned by `propose`. So `propose` returns placeholders (zeros), and the
    class holds no state.

    ``needs_context = False``: the callers keep no token history for it and
    write no drafts into the batch (`proposer_needs_context`). The model fills
    the draft slots from its own store.
    """

    needs_context = False
    #: The K it drafts: one MTP block, one token. A verify row holds K + 1 tokens; the EP
    #: convoy's bucket cap reads it (`tnd.serve.export_convoy_buckets`).
    NUM_SPEC_TOKENS = 1

    def __init__(self, num_spec_tokens: int = NUM_SPEC_TOKENS, eos_token_ids=None):
        if int(num_spec_tokens) != self.NUM_SPEC_TOKENS:
            raise ValueError(
                f"the model-draft proposer supports K={self.NUM_SPEC_TOKENS} (one MTP block), "
                f"got {num_spec_tokens}")
        self.num_spec_tokens = self.NUM_SPEC_TOKENS
        self.eos_token_ids = eos_token_ids

    def free_request(self, req_id: int) -> None:  # parity no-op
        return None

    def reset(self) -> None:  # parity no-op
        return None

    def propose(self, context_token_ids, req_ids, draft_block_tables=None) -> np.ndarray:
        n = len(np.asarray(req_ids).reshape(-1))
        return np.zeros((n, 1), dtype=np.int32)


class SpeculativeProposer:
    """Produces K greedy draft tokens per request by driving the draft model.

    The proposer owns no GPU state beyond a python-side draft-KV free-list; it
    DRIVES ``draft_runner`` (a ``GenerationModelRunner``) which owns the draft
    model and its separate ``PagedKVCache``. Each ``propose`` round:

      1. **Resync** the draft KV to the accepted prefix. The proposer tracks
         ``self._draft_computed[req_id]`` = number of positions whose draft KV
         is written. On the first round this is a full prefill over ``ctx``;
         on later rounds it is a varlen catch-up forward over only the
         newly-confirmed tokens since the previous round (this catch-up is
         what overwrites previously-rejected draft KV positions — the
         free-nothing rule for draft KV). The catch-up forward also yields the
         logits for the FIRST draft token ``d[0]``.
      2. **Speculate** K-1 further tokens with single-token cached decode
         steps, feeding each argmax back as the next input.
      3. **Greedy** argmax only — no sampler / penalty / EOS machinery (EOS in
         a draft does not stop drafting; the target verify decides finish).

    The per-token cached decode steps (steps 2–3) replay through the draft
    model's captured CUDA graph (``_draft_decode_token`` →
    ``draft_runner._graph_runner.run(...)``) when one is available — a graphed
    bs=1 decode is a single graph launch versus the ~hundreds of eager kernel
    launches the proposer paid before, which is what made spec-decode
    launch-bound. The manual draft-KV bookkeeping is preserved: the proposer
    still computes each step's real slot / block-table row / seq_len and hands
    them to the graph runner's ``populate``, so the captured ``reshape_and_cache``
    writes the draft KV at the correct paged slot. Only the first-round full
    prefill (step 1) stays eager — CUDA graphs are decode-only. Falls back to
    the eager ``draft_runner.model(...)`` forward when the draft has no graph
    runner (``enable_cuda_graph=False``) or a replay raises.
    """

    def __init__(
        self,
        draft_runner: "GenerationModelRunner",
        num_spec_tokens: int,
        eos_token_ids: int | list[int] | None = None,
    ):
        if num_spec_tokens < 1:
            raise ValueError(f"num_spec_tokens must be >= 1, got {num_spec_tokens}")
        self.draft_runner = draft_runner
        self.num_spec_tokens = int(num_spec_tokens)

        if eos_token_ids is None:
            self.eos_token_ids: list[int] = []
        elif isinstance(eos_token_ids, (list, tuple, set, np.ndarray)):
            self.eos_token_ids = [int(e) for e in eos_token_ids]
        else:
            self.eos_token_ids = [int(eos_token_ids)]

        kv = draft_runner.kv_cache
        self.block_size = kv.block_size
        self.device = draft_runner.device
        self._max_blocks_per_seq = getattr(
            draft_runner, "max_blocks_per_seq", kv.num_blocks,
        )

        self._pool = _DraftBlockPool(kv.num_blocks, kv.block_size)
        # req_id -> number of draft positions whose KV is currently written.
        self._draft_computed: dict[int, int] = {}

        # Draft CUDA-graph fast path. The proposer's per-token cached decodes
        # are bs=1 single-token decodes — exactly the shape draft_runner's
        # CUDAGraphRunner captures — so they replay through the graph instead
        # of an eager forward (~hundreds of kernel launches each). None when
        # the draft was built eager (enable_cuda_graph=False) or graph init
        # failed → _draft_decode_token falls back to the eager forward.
        self._graph_runner = getattr(draft_runner, "_graph_runner", None)
        self._draft_graph_ok = self._graph_runner is not None
        # FlashInfer-active threshold (mirrors model_runner.forward's gate).
        # With the default 0, FI is active whenever the draft has a FI runner.
        from tnd.attention import _FLASHINFER_MIN_SEQ_LEN
        self._fi_min_seq_len = _FLASHINFER_MIN_SEQ_LEN
        # The C++ CUDAGraphBuffers.populate requires a non-None int32 bitmask
        # (the normal decode path always supplies one from the BatchAssembler).
        # The draft applies NO grammar constraint, which in the kernel's
        # convention (`allowed = (word >> bit) & 1`; bit=1 ⇒ ALLOWED) is an
        # ALL-ONES mask — exactly what BatchAssembler memsets (0xFF) for
        # unconstrained rows. int32 -1 == 0xFFFFFFFF reinterprets to "all
        # tokens allowed", so fused_greedy_sample argmaxes over the full vocab.
        # (An all-ZERO mask would forbid every token → -1e38 logits → constant
        # garbage drafts → ~0 acceptance.) Built once; reused per draft decode.
        if self._graph_runner is not None:
            ncols = int(self._graph_runner._u32_logit_bitmasks.shape[1])
            self._allow_all_bitmask = np.full((1, ncols), -1, dtype=np.int32)
        else:
            self._allow_all_bitmask = None

    # -- lifecycle -----------------------------------------------------------
    def free_request(self, req_id: int) -> None:
        """Release a finished request's draft KV blocks back to the pool."""
        self._pool.free(req_id)
        self._draft_computed.pop(req_id, None)

    def reset(self) -> None:
        """Drop all draft-KV bookkeeping (e.g. between independent runs)."""
        for rid in list(self._draft_computed.keys()):
            self._pool.free(rid)
        self._draft_computed.clear()

    # -- the forward driver --------------------------------------------------
    @torch.inference_mode()
    def _draft_forward(
        self,
        req_id: int,
        token_ids: list[int],
        start_pos: int,
        num_prefills: int,
        num_decodes: int,
    ) -> torch.Tensor:
        """Run one draft-model forward over ``token_ids``.

        ``token_ids`` are placed at absolute positions ``start_pos ..
        start_pos + len-1``. KV for those positions is written via slot_mapping.
        Returns the full ``[num_tokens, vocab]`` logits tensor.

        The batch is a single request — either a varlen prefill
        (``num_prefills=1, num_decodes=0``) or single/multi decode
        (``num_decodes=len, num_prefills=0``). The draft model is invoked
        eagerly (no CUDA graph).
        """
        n = len(token_ids)
        seq_len_after = start_pos + n
        self._pool.ensure_capacity(req_id, seq_len_after)

        positions = list(range(start_pos, start_pos + n))
        slots = [self._pool.slot_for(req_id, p) for p in positions]
        block_row = self._pool.block_table_row(req_id, self._max_blocks_per_seq)

        dev = self.device
        tok_t = torch.as_tensor(token_ids, dtype=torch.long, device=dev)
        pos_t = torch.as_tensor(positions, dtype=torch.long, device=dev)
        slot_t = torch.as_tensor(slots, dtype=torch.long, device=dev)
        block_table = torch.as_tensor(block_row, dtype=torch.long, device=dev).unsqueeze(0)
        seq_lens = torch.as_tensor([seq_len_after], dtype=torch.long, device=dev)
        query_start_loc = torch.as_tensor([0, n], dtype=torch.long, device=dev)

        runner = self.draft_runner
        fi = getattr(runner.kv_cache, "_flashinfer_runner", None)
        if fi is not None and num_decodes > 0:
            # Mirror the runner's eager FlashInfer prepare/invalidate dance so
            # the decode kernel sees a valid plan for THIS step's shapes.
            bt_i32 = block_table[:num_decodes].to(torch.int32)
            sl_i32 = seq_lens[:num_decodes].to(torch.int32)
            fi.prepare(bt_i32, sl_i32)
        try:
            logits = runner.model(
                token_ids=tok_t,
                positions=pos_t,
                kv_cache=runner.kv_cache,
                slot_mapping=slot_t,
                block_table=block_table,
                seq_lens=seq_lens,
                query_start_loc=query_start_loc,
                num_decodes=num_decodes,
                num_prefills=num_prefills,
                max_seq_len=int(seq_len_after),
            )
        finally:
            if fi is not None:
                fi._plan_valid = False

        # KV for [start_pos .. start_pos+n) is now written.
        self._draft_computed[req_id] = seq_len_after
        return logits

    @torch.inference_mode()
    def _draft_decode_token(self, req_id: int, token: int, pos: int) -> int:
        """One bs=1 cached-decode step for the draft model.

        Writes the draft KV for ``token`` at absolute position ``pos``
        (seq_len after = ``pos+1``) and returns the greedy argmax of the
        resulting logits — i.e. the next draft token.

        Runs through the draft model's captured CUDA graph when available (the
        whole point of graphing the draft: a graphed bs=1 decode replays as a
        single graph launch instead of the ~hundreds of eager kernel launches
        the proposer was paying per draft token). Falls back to the eager
        ``_draft_forward`` when the draft has no graph runner or a replay
        raises.

        Greedy-equivalence (why parity is preserved):
          * the captured graph computes the next token via the SAME
            ``fused_greedy_sample`` kernel the target's graphed greedy decode
            uses, so the returned id matches eager ``torch.argmax``; and
          * the draft's proposals only influence WHICH tokens the target
            verifies, never the emitted output (the acceptance rule emits
            target-argmax / recovered-target tokens), so graphing the draft
            cannot change spec-decode's greedy output regardless.
        """
        seq_len_after = pos + 1
        self._pool.ensure_capacity(req_id, seq_len_after)

        gr = self._graph_runner
        if gr is not None and self._draft_graph_ok:
            slot = self._pool.slot_for(req_id, pos)
            block_row = self._pool.block_table_row(req_id, self._max_blocks_per_seq)
            fi_runner = getattr(self.draft_runner.kv_cache, "_flashinfer_runner", None)
            fi_active = (
                fi_runner is not None
                and seq_len_after > self._fi_min_seq_len
                and getattr(gr, "_fi_template", None) is not None
            )
            try:
                next_tok, _fin = gr.run(
                    token_ids_cpu=np.asarray([token], dtype=np.int32),
                    positions_cpu=np.asarray([pos], dtype=np.int32),
                    slot_mapping_cpu=np.asarray([slot], dtype=np.int32),
                    block_table_cpu=block_row.reshape(1, -1).astype(np.int32, copy=False),
                    seq_lens_cpu=np.asarray([seq_len_after], dtype=np.int32),
                    query_start_loc_cpu=np.asarray([0, 1], dtype=np.int32),
                    sample_indices_cpu=np.asarray([0], dtype=np.int32),
                    logit_bitmasks_cpu=self._allow_all_bitmask,
                    flashinfer_active=fi_active,
                    sampling_cohort=None,
                )
                # KV for position `pos` is now written by the captured
                # reshape_and_cache (real slot, slot >= 0).
                self._draft_computed[req_id] = seq_len_after
                return int(next_tok[0].item())
            except Exception as e:  # pragma: no cover - defensive fallback
                logger.warning(
                    "draft CUDA-graph decode failed (%s); eager fallback for "
                    "the remainder of this run", e,
                )
                self._draft_graph_ok = False

        # Eager fallback (draft built without a graph runner, or replay raised).
        logits = self._draft_forward(
            req_id, [token], start_pos=pos, num_prefills=0, num_decodes=1,
        )
        return int(torch.argmax(logits[-1]).item())

    @torch.inference_mode()
    def _propose_one(self, req_id: int, ctx: list[int]) -> np.ndarray:
        """Produce K greedy draft tokens for a single request.

        ``ctx`` is the confirmed context: prompt + all accepted output tokens
        so far. The draft KV is resynced to ``ctx`` (full prefill on the first
        round, catch-up varlen forward on later rounds) and the FIRST draft
        token is read from the resync forward's last-position logits. The
        remaining K-1 tokens come from single-token cached decode steps.
        """
        if len(ctx) == 0:
            raise ValueError(f"req {req_id}: empty context cannot be drafted")
        K = self.num_spec_tokens

        computed = self._draft_computed.get(req_id, 0)
        if computed > len(ctx):
            # The confirmed prefix shrank vs what the draft KV holds — this
            # can only happen on misuse (ctx must be monotonically growing).
            # Rebuild from scratch to stay correct.
            self._pool.free(req_id)
            self._draft_computed.pop(req_id, None)
            computed = 0

        if computed == 0:
            # First round: full prefill over the whole context. The last
            # position's logits predict d[0].
            logits = self._draft_forward(
                req_id, list(ctx), start_pos=0,
                num_prefills=1, num_decodes=0,
            )
            d0 = int(torch.argmax(logits[-1]).item())
        else:
            # Later rounds: catch-up varlen forward over the just-confirmed
            # tokens ctx[computed:]. If nothing new was confirmed (idempotent
            # re-propose with the same ctx), re-run the single last token as a
            # 1-token decode so d[0] is recomputed from the same prefix —
            # numerically identical to the prior round and KV-neutral (it
            # overwrites the same physical slot it wrote before).
            if computed == len(ctx):
                # KV up to ctx[:-1] is the prefix; re-feed the last token at
                # position len(ctx)-1 as a decode whose seq_len covers ctx.
                self._draft_computed[req_id] = len(ctx) - 1
                d0 = self._draft_decode_token(
                    req_id, int(ctx[-1]), len(ctx) - 1,
                )
            else:
                # Catch-up over the just-confirmed tokens ctx[computed:]. TND's
                # prefill (varlen) attention attends ONLY within the query
                # window — it does NOT read the paged-KV prefix — so a
                # multi-token catch-up MUST be driven as SEQUENTIAL single-token
                # decode steps (the decode path attends to the full cached
                # prefix at q_len=1). Each step writes one position's KV and
                # advances the prefix the next step attends to. The LAST step's
                # logits predict d[0]. This also overwrites any speculative draft
                # KV left at these positions from the previous round.
                catchup = list(ctx[computed:])
                d0 = None
                for tok in catchup:
                    cur_pos = self._draft_computed[req_id]
                    d0 = self._draft_decode_token(req_id, int(tok), cur_pos)

        drafts = [d0]
        # Remaining K-1 tokens: single-token cached decode steps.
        for _ in range(K - 1):
            cur_pos = self._draft_computed[req_id]
            drafts.append(
                self._draft_decode_token(req_id, int(drafts[-1]), cur_pos)
            )

        # The K drafts wrote SPECULATIVE draft-KV at positions [len(ctx),
        # len(ctx)+K-1). Those positions are NOT part of the confirmed prefix:
        # the target may reject some drafts, in which case the accepted tokens
        # appended to ctx next round differ from the drafts written here. Record
        # _draft_computed as the CONFIRMED prefix length (len(ctx)) so the next
        # round's catch-up forward re-runs over ctx[len(ctx):] (= the just-
        # accepted tokens) and OVERWRITES the speculative KV (free-nothing rule,
        # S1 step 1). Draft KV for [0, len(ctx)) stays valid (it is the
        # confirmed prefix the catch-up attends to); only the speculative tail
        # is invalidated. Without this, a partial-accept round would catch up
        # from a position INSIDE the speculative tail and condition the next
        # drafts on stale/rejected KV. (Idempotent re-propose is unaffected:
        # computed==len(ctx) takes the re-run-last-token branch above.)
        self._draft_computed[req_id] = len(ctx)
        return np.asarray(drafts, dtype=np.int32)

    @torch.inference_mode()
    def propose(
        self,
        context_token_ids: list[list[int]],
        req_ids: np.ndarray,
        draft_block_tables: dict[int, np.ndarray] | None = None,
    ) -> np.ndarray:
        """Produce K greedy draft tokens for each request.

        Args:
            context_token_ids: list of length ``num_reqs``; the confirmed
                context (prompt + all accepted output tokens so far) per
                request.
            req_ids: ``[num_reqs]`` request ids (used as keys for the draft-KV
                bookkeeping). Each id's draft KV is managed independently.
            draft_block_tables: accepted for forward-compatibility with the S5
                wiring (an externally-provided draft block table). In S1 the
                proposer owns its own draft KV free-list, so this argument is
                ignored when ``None`` (the default).

        Returns:
            int32 array ``[num_reqs, K]`` of K greedy draft token ids per
            request.
        """
        req_ids = np.asarray(req_ids).reshape(-1)
        num_reqs = len(req_ids)
        if len(context_token_ids) != num_reqs:
            raise ValueError(
                f"context_token_ids has {len(context_token_ids)} entries but "
                f"req_ids has {num_reqs}"
            )

        out = np.zeros((num_reqs, self.num_spec_tokens), dtype=np.int32)
        for i in range(num_reqs):
            rid = int(req_ids[i])
            out[i] = self._propose_one(rid, list(context_token_ids[i]))
        return out
