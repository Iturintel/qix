"""tnd._ep_warm -- the steps an expert-parallel rank runs once at load, so that every kernel
a served step launches is compiled before the server is ready.

(4x B300, DeepSeek-V4-Flash, EP4) served 0 requests: rank 1
compiled three `_compressor_feed_kernel` variants for 51 s inside its first served prompt
chunk, and the convoy aborted the group. On one GPU the model runner warms the serving
kernels on the served KV pool before it grows (`GenerationModelRunner._measure_serve_step`).
Under EP that warm was skipped, because the KV growth keeps the GPU share outside
``gpu_memory_utilization`` there (`tnd.kv_growth.kv_growth_keeps_util_share`).

It exists so the first served steps under EP do not stall on a compile or a first-touch
allocation that every rank of the convoy would wait for.

Every forward under EP exchanges with the peers at each MoE layer, so every rank must run
the same steps in the same order with the same agreement. This module builds them from inputs
the ranks agreed on (`tnd._ep_load_agree.agree_min`), and stamps each step with the
agreement the convoy would send for it (``batch["ep_lockstep"]``, read by
`tnd._ep_runner.plan_from_batch`). Identical inputs give identical steps on every rank, so
every rank issues the same exchanges.

The step classes a served step can take (`SERVED_STEP_CLASSES`):

- this rank's own prompt: a first chunk from position 0, a chunk 2+ at depth (eager, the
  failing step's class), the decode row at the end of a deep sequence;
- one-token prompts, decode rows at the row cap, decode rows beside a fresh prompt chunk and
  beside a mid-sequence chunk;
- the padded group rows a peer's step gives this rank: prefill-shaped pad rows alone (a peer
  prompts, this rank has nothing), beside this rank's decode rows, and one-token pad rows
  (a peer decodes, this rank has nothing). The pad rows are built as the C++ assembler builds
  them (`batch_assembler.cpp`, ``fill_pad_row``).

Steps whose lockstep route can go either way (the group prefills and runs two forwards or
more on the per-kind route) run once per route the convoy may send (`routes`).

Torch-free: the tests build every rank's steps on a CPU.
"""
from __future__ import annotations

import os
from typing import Optional, Sequence

import numpy as np

from tnd._ep_runner import (LOCKSTEP_ROUTE_NONE, LOCKSTEP_ROUTE_PER_KIND,
                            LOCKSTEP_ROUTE_RAGGED, EpLockstepPlan, context_bands,
                            plan_from_batch, schedule)

#: The step classes the warm covers, one per way a served step can look to one rank.
SERVED_STEP_CLASSES = (
    "own_prompt_first_chunk",
    "own_prompt_chunk_at_depth",
    "decode_at_depth",
    "one_token_prompts",
    "decode_rows",
    "decode_beside_prompt",
    "decode_beside_context_chunk",
    "peer_prompt_pads",
    "peer_prompt_pads_beside_decode",
    "peer_decode_pads",
)

#: The ids the assembler gives a pad row (``kPadReqIdSentinel - row``).
PAD_REQ_ID_SENTINEL = np.uint64(0xFFFFFFFFFFFFFFFF)


def merge_context_on(env=None) -> bool:
    """``TND_V4_CONTEXT_BATCH`` exactly "1", as the C++ serve loop and the V4 runner read it."""
    return str((os.environ if env is None else env).get("TND_V4_CONTEXT_BATCH", "")) == "1"


def row_shape(lens: Sequence[int], first: Sequence[int], merge_context: bool) -> tuple:
    """``(n_multi_forwards, n_context_forwards, has_single)`` of one rank's real rows, the
    rule of ``csrc/server/ep_row_shape.h`` (bands with ``merge_context``)."""
    multi = ctx = 0
    single = False
    ends = []
    for n, p in zip(lens, first):
        if n > 1:
            if merge_context and p > 0:
                ends.append((0, int(p), int(n)))
            else:
                multi += 1
                ctx += 1 if p > 0 else 0
        elif n == 1:
            single = True
    if ends:
        bands = len(context_bands(ends))
        multi += bands
        ctx += bands
    return multi, ctx, single


def with_pads(batch: dict, pad_lens: Sequence[int], max_tokens_per_pad: int) -> dict:
    """``batch`` with pad rows appended as the assembler appends them: request index -1,
    slot -1, a zeroed block-table row, token 0, positions from 0. A pad of one token is a
    decode pad; a longer one is prefill-shaped and split into rows of at most
    ``max_tokens_per_pad`` tokens (the block-table row's length)."""
    lens = []
    for n in pad_lens:
        n = int(n)
        while n > 0:
            lens.append(min(n, int(max_tokens_per_pad)) if n > 1 else 1)
            n -= lens[-1]
    if not lens:
        return batch
    out = dict(batch)
    n0 = int(batch["num_reqs"])
    qsl = list(np.asarray(batch["query_start_loc"], dtype=np.int64)[:n0 + 1])
    cols = int(np.asarray(batch["block_table"]).shape[1])
    tok, pos, slot, sl, samp, rid, ridx = [], [], [], [], [], [], []
    for j, n in enumerate(lens):
        tok.append(np.zeros(n, dtype=np.int32))
        pos.append(np.arange(n, dtype=np.int32))
        slot.append(np.full(n, -1, dtype=np.int32))
        sl.append(n)
        qsl.append(qsl[-1] + n)
        samp.append(qsl[-1] - 1)
        rid.append(PAD_REQ_ID_SENTINEL - np.uint64(n0 + j))
        ridx.append(-1)
    out["token_ids"] = np.concatenate([np.asarray(batch["token_ids"], dtype=np.int32)] + tok)
    out["positions"] = np.concatenate([np.asarray(batch["positions"], dtype=np.int32)] + pos)
    out["slot_mapping"] = np.concatenate(
        [np.asarray(batch["slot_mapping"], dtype=np.int32)] + slot)
    out["block_table"] = np.concatenate(
        [np.asarray(batch["block_table"], dtype=np.int32),
         np.zeros((len(lens), cols), dtype=np.int32)])
    out["seq_lens"] = np.concatenate([np.asarray(batch["seq_lens"], dtype=np.int32),
                                      np.asarray(sl, dtype=np.int32)])
    out["query_start_loc"] = np.asarray(qsl, dtype=np.int32)
    out["sample_indices"] = np.concatenate(
        [np.asarray(batch["sample_indices"], dtype=np.int32), np.asarray(samp, dtype=np.int32)])
    out["req_ids"] = np.concatenate([np.asarray(batch["req_ids"], dtype=np.uint64),
                                     np.asarray(rid, dtype=np.uint64)])
    out["req_indices"] = np.concatenate([np.asarray(batch["req_indices"], dtype=np.int32),
                                         np.asarray(ridx, dtype=np.int32)])
    if "spec_k" in batch:
        # MTP pairs (`memory_probe._row_batch(pairs=True)`): a pad row has no draft
        out["spec_k"] = np.concatenate([np.asarray(batch["spec_k"], dtype=np.int32),
                                        np.zeros(len(lens), dtype=np.int32)])
    n_dec = sum(1 for n in lens if n == 1)
    out["num_reqs"] = n0 + len(lens)
    out["num_tokens"] = int(qsl[-1])
    out["num_decodes"] = int(batch["num_decodes"]) + n_dec
    out["num_prefills"] = int(batch["num_prefills"]) + len(lens) - n_dec
    out["max_seq_len"] = int(max(out["seq_lens"]))
    return out


def stamp(batch: dict, *, peer_multi: int = 0, peer_single: bool = False,
          peer_prefill: bool = False, route: int = LOCKSTEP_ROUTE_NONE,
          merge_context: bool = False) -> dict:
    """``batch`` with ``ep_lockstep`` set to the agreement the convoy sends when this rank
    reports ``batch``'s real rows and a peer reports ``peer_multi`` multi-token forwards,
    ``peer_single`` one-token rows and ``peer_prefill`` prefill rows (the peer whose step
    the pad rows stand for)."""
    n = int(batch["num_reqs"])
    qsl = np.asarray(batch["query_start_loc"], dtype=np.int64)[:n + 1]
    lens = [int(x) for x in np.diff(qsl)]
    ridx = np.asarray(batch.get("req_indices", np.arange(n)), dtype=np.int64)[:n]
    real = [i for i in range(n) if ridx[i] != -1]
    pos = np.asarray(batch["positions"], dtype=np.int64)
    first = [int(pos[qsl[i]]) for i in range(n)]
    multi, ctx, single = row_shape([lens[i] for i in real], [first[i] for i in real],
                                   merge_context)
    n_real_prefill = int(batch.get("num_prefills", 0)) - sum(
        1 for i in range(n) if ridx[i] == -1 and lens[i] > 1)
    # Under MTP pad mode a pair (a row with a draft, ``spec_k`` > 0) is prefill-class, as
    # the C++ report counts it (`csrc/server/ep_row_shape.h`, `counts_as_prefill`); a
    # batch without ``spec_k`` (MTP off) has none.
    spec_k = batch.get("spec_k")
    n_pairs = (sum(1 for i in real if int(spec_k[i]) > 0) if spec_k is not None else 0)
    plan = (int(batch["num_tokens"]), max(multi, int(peer_multi)),
            int(single or peer_single),
            int(n_real_prefill > 0 or n_pairs > 0 or peer_prefill or any(
                ridx[i] == -1 and lens[i] > 1 for i in range(n))),
            int(route), ctx)
    out = dict(batch)
    out["ep_lockstep"] = plan
    return out


def two_routes(plan: EpLockstepPlan) -> bool:
    """Can rank 0's price send either route for this step? The ragged forward is a candidate
    only when the group prefills and the per-kind route runs two forwards or more
    (`deepseek_v4_runner.lockstep_ragged_wanted`)."""
    return bool(plan.has_prefill and plan.multi_rows + (1 if plan.has_single else 0) >= 2)


def ep_warm_steps(rows: int, decodes: int, block_size: int, max_blocks_per_seq: int,
                  vocab_size: int, max_tokens: int, blocks: int, depth: int = 0, *,
                  routes: Sequence[int] = (LOCKSTEP_ROUTE_NONE,),
                  merge_context: bool = False, pairs: bool = False) -> list:
    """``[(label, step_class, batch)]``: the warm steps, in the order they must run, each
    stamped with its lockstep agreement. Every argument must be the same on every rank
    (agree them first). The block layout is `tnd.memory_probe.serve_steps`': decode row
    ``j`` owns blocks ``j*k .. j*k+k-1`` (``k`` blocks hold 3 tokens), the fresh prompt the
    blocks after them, the deep sequence the blocks after the prompt. Every row reads only
    positions an earlier step wrote.

    ``pairs`` (DeepSeek-V4 MTP with pad mode, `GenerationModelRunner._serves_pairs`, E3b
    of): every decode row is an MTP pair, built by the row
    builder the memory probe uses (`memory_probe._row_batch(pairs=True)`): two positions,
    ``spec_k`` 1, prefill-class in the agreement as the C++ report counts it. So every
    step with a real row is a prompt-class round and runs the MTP convoy step
    (`V4ForCausalLM._lockstep_mtp_step`) with its one MTP exchange. Row ``j`` owns blocks
    for 4 tokens (a pair at position 2 writes positions 2 and 3), and a pair counts 2
    tokens against ``max_tokens``. The decode-shaped round (``peer_decode_pads``: a peer's
    1-token decode rows, this rank idle) does not exist under pad mode: the same class is
    then a peer's pairs, this rank idle, a prompt-class round of prompt-shaped pad rows.
    ``pairs`` False: the steps are exactly those of MTP off."""
    from tnd.memory_probe import _deep_steps, _row_batch
    bs = int(block_size)
    rows = int(rows)
    mbps = int(max_blocks_per_seq)
    w = 2 if pairs else 1                        # tokens of one decode row
    k = -(-(2 + w) // bs)
    kp = -(-rows // bs)
    if rows <= 0 or kp > blocks:
        raise ValueError(f"a {rows}-token prompt needs {kp} blocks, the pool maps {blocks}")
    d = max(0, min(int(decodes), (int(blocks) - kp) // k))
    prompt_blocks = list(range(d * k, d * k + kp))
    own = [list(range(j * k, (j + 1) * k)) for j in range(d)]
    deep0 = d * k + kp
    spare = int(blocks) - deep0
    pad_max = mbps * bs
    routes = tuple(routes) or (LOCKSTEP_ROUTE_NONE,)

    def batch_of(rs, dec):
        return _row_batch(rs, dec, bs, mbps, vocab_size, pairs=pairs and dec > 0)

    steps: list = []

    def add(label, cls, b, **peer):
        first = stamp(b, route=routes[0], merge_context=merge_context, **peer)
        plan = plan_from_batch(first)
        if len(routes) > 1 and two_routes(plan):
            for r in routes:
                steps.append((f"{label} [route {r}]", cls,
                              stamp(b, route=r, merge_context=merge_context, **peer)))
        else:
            steps.append((label, cls, first))

    add(f"prompt of {rows} tokens", "own_prompt_first_chunk",
        batch_of([(0, rows, prompt_blocks)], 0))
    deep = _deep_steps(rows, depth, bs, mbps, vocab_size, spare, deep0, pairs=pairs)
    for i, (label, b) in enumerate(deep):
        cls = ("decode_at_depth" if i == len(deep) - 1
               else "own_prompt_first_chunk" if i == 0 else "own_prompt_chunk_at_depth")
        add(label, cls, b)
    kind = " (MTP pairs)" if pairs else ""
    if d >= 1:
        add(f"{d} one-token prompts", "one_token_prompts",
            batch_of([(0, 1, b) for b in own], 0))
        add(f"decode at {d} rows{kind}", "decode_rows", batch_of([(1, 1, b) for b in own], d))
        dm = min(d - 1, (int(max_tokens) - rows) // w)
        if dm >= 1:
            add(f"{dm} decode rows beside a prompt of {rows} tokens", "decode_beside_prompt",
                batch_of([(2, 1, b) for b in own[:dm]] + [(0, rows, prompt_blocks)], dm))
            if len(deep) >= 3:
                # chunk 1 of the deep sequence again (its chunk 0 is written), beside the
                # decode rows: a mid-sequence chunk in a mixed step
                end = (len(deep) - 1) * rows
                deep_own = list(range(deep0, deep0 + -(-(end + 1) // bs)))
                add(f"{dm} decode rows beside a chunk of {rows} tokens from position {rows}",
                    "decode_beside_context_chunk",
                    batch_of([(2, 1, b) for b in own[:dm]] + [(rows, rows, deep_own)], dm))
        # A peer's prompt takes no row of this rank: a full rank serves all `d` decode rows
        # and its pad rows go past them (`BatchAssembler::max_rows`,
        # the convoy's pad-row capacity). Its own prompt above takes one of the d.
        dp = min(d, (int(max_tokens) - rows) // w)
        if dp >= 1:
            add(f"{dp} decode rows{kind} padded for a peer's prompt of {rows} tokens",
                "peer_prompt_pads_beside_decode",
                with_pads(batch_of([(2, 1, b) for b in own[:dp]], dp), [rows], pad_max),
                peer_multi=1, peer_prefill=True)
    add(f"a peer's prompt of {rows} tokens, this rank idle", "peer_prompt_pads",
        with_pads(_empty(mbps, vocab_size), [rows], pad_max),
        peer_multi=1, peer_prefill=True)
    p = max(1, d)
    if pairs:
        # Pad mode: a peer's p pairs are p prefill-class rows of 2 tokens, so this idle
        # rank's pads are prompt-shaped, 2p tokens, and it runs the MTP convoy step's
        # dummy (every main layer, then the MTP FFN). No decode-shaped round exists.
        add(f"a peer's decode of {p} MTP pairs, this rank idle", "peer_decode_pads",
            with_pads(_empty(mbps, vocab_size), [2 * p], pad_max),
            peer_multi=p, peer_prefill=True)
        return steps
    add(f"a peer's decode of {p} rows, this rank idle", "peer_decode_pads",
        with_pads(_empty(mbps, vocab_size), [1] * p, pad_max), peer_single=True)
    return steps


def _empty(max_blocks_per_seq: int, vocab_size: int) -> dict:
    """A batch with no rows, to append pad rows to."""
    return {
        "token_ids": np.zeros(0, dtype=np.int32), "positions": np.zeros(0, dtype=np.int32),
        "slot_mapping": np.zeros(0, dtype=np.int32),
        "block_table": np.zeros((0, int(max_blocks_per_seq)), dtype=np.int32),
        "seq_lens": np.zeros(0, dtype=np.int32), "query_start_loc": np.zeros(1, dtype=np.int32),
        "sample_indices": np.zeros(0, dtype=np.int32), "req_ids": np.zeros(0, dtype=np.uint64),
        "req_indices": np.zeros(0, dtype=np.int32), "num_reqs": 0, "num_tokens": 0,
        "num_decodes": 0, "num_prefills": 0, "max_seq_len": 0,
    }


def clear_pad_planes(batch: dict) -> dict:
    """A pad row owns no window plane: the assembler fills its row of the window-plane table
    with -1 (``fill_pad_row``). `tnd.mixed_route.window_plane_table` builds the real rows'."""
    wpt = batch.get("window_plane_table")
    if wpt is not None:
        ridx = np.asarray(batch["req_indices"])[: int(batch["num_reqs"])]
        wpt = np.array(wpt, copy=True)
        wpt[np.flatnonzero(ridx == -1)] = -1
        batch["window_plane_table"] = wpt
    return batch


def exchange_signature(batch: dict, merge_context: bool = False,
                       mtp_bound: Optional[int] = None) -> tuple:
    """What one warm step makes this rank exchange: the agreement and the per-kind route's
    forwards (`tnd._ep_runner.schedule`, which raises when the batch and the agreement
    disagree). Equal on every rank means the same exchanges in the same order.

    ``mtp_bound`` (MTP with pad mode under EP: the model's request-slot bound, the one
    `V4ForCausalLM._decode_pad` reads, the group's smallest by `_agree_ep_start`): the
    step is the MTP convoy step instead, ONE forward whose exchanges are every main layer
    at T_group and then the MTP FFN (`_ep_mtp_moe`) at ``W_mtp = min(T_group,
    mtp_bound)``, the units and pads of `V4ForCausalLM.ep_exchange_plan`. Such a step must
    be prompt-class (``has_prefill``); a decode-shaped one raises, as the model does."""
    plan = plan_from_batch(batch)
    if plan is None:
        raise ValueError("a warm step without an ep_lockstep agreement")
    if mtp_bound is not None:
        if not plan.has_prefill:
            raise ValueError("an MTP convoy step where no rank prefills: under pad mode "
                             "every round with a real row is prompt-class")
        return (plan.tokens, plan.has_prefill, "one forward", "main", plan.tokens,
                "mtp", min(int(plan.tokens), int(mtp_bound)))
    n = int(batch["num_reqs"])
    qsl = np.asarray(batch["query_start_loc"], dtype=np.int64)[:n + 1]
    lens = [int(x) for x in np.diff(qsl)]
    pos = np.asarray(batch["positions"], dtype=np.int64)
    first = [int(pos[qsl[i]]) for i in range(n)]
    sch = schedule(lens, first, plan, merge_context=merge_context)
    return (plan.tokens, plan.multi_rows, plan.has_single, plan.has_prefill, plan.route,
            plan.context_rows, len(sch.multi) + len(sch.context) + sch.dummy_multi,
            sch.single_forward)


def warm_routes(static_tokens: Optional[int]) -> tuple:
    """The routes the convoy may send: both when rank 0 prices them (the model returned its
    token rule from ``lockstep_route_static_tokens``), else none (each rank's token rule)."""
    if static_tokens is None:
        return (LOCKSTEP_ROUTE_NONE,)
    return (LOCKSTEP_ROUTE_PER_KIND, LOCKSTEP_ROUTE_RAGGED)
