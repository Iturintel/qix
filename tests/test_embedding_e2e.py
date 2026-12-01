"""End-to-end mixed-batch test for the embeddings pipeline.

Drives the real PagedAttentionEngine (C++ core) to schedule a mixed
generate+embed batch, then runs the Python Pooler on a deterministic
fabricated hidden-state tensor — verifying the index arrays from the
assembler correctly drive the pooler.

This does NOT require a model or a GPU. It exercises the C++ side of
Phase 1 + the Python pooler from Phase 2.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'python')))

from tnd import PagedAttentionEngine, EngineConfig
from tnd.embedder import _drain_embed_requests
from tnd.embedding.pooler import Pooler


def _make_engine() -> PagedAttentionEngine:
    cfg = EngineConfig()
    cfg.cache.num_gpu_blocks = 128
    cfg.scheduler.max_num_seqs = 16
    cfg.scheduler.max_num_batched_tokens = 256
    return PagedAttentionEngine(cfg)


def test_mixed_batch_step_emits_embed_metadata():
    engine = _make_engine()

    # 2 GENERATE + 2 EMBED, all prefill in one step.
    engine.add_request(10, [1, 2, 3, 4, 5, 6, 7, 8],
                       max_new_tokens=4, task="generate")
    engine.add_request(11, [11, 12, 13, 14, 15, 16],
                       max_new_tokens=4, task="generate")
    engine.add_request(20, [21, 22, 23, 24, 25, 26, 27, 28],
                       max_new_tokens=0, task="embed")
    engine.add_request(21, [31, 32, 33, 34],
                       max_new_tokens=0, task="embed")

    batch = engine.step(None)

    assert batch["num_reqs"] == 4
    assert batch["num_embed_reqs"] == 2

    # EMBED rows have slot_mapping == -1 across their full token range.
    for k in range(batch["num_embed_reqs"]):
        s = int(batch["embed_token_starts"][k])
        e = int(batch["embed_token_ends"][k])
        assert (batch["slot_mapping"][s:e] == -1).all(), f"slice {s}:{e}"
        # And the request id at that row matches embed_req_ids[k].
        row = int(batch["embed_req_indices"][k])
        assert int(batch["req_ids"][row]) == int(batch["embed_req_ids"][k])
        assert int(batch["embed_req_ids"][k]) in (20, 21)

    # GENERATE rows have valid (non-negative) slots.
    embed_rows = set(int(batch["embed_req_indices"][k])
                     for k in range(batch["num_embed_reqs"]))
    for row in range(batch["num_reqs"]):
        if row in embed_rows:
            continue
        s = int(batch["query_start_loc"][row])
        e = int(batch["query_start_loc"][row + 1])
        assert (batch["slot_mapping"][s:e] >= 0).all(), \
            f"generate row {row} slice {s}:{e}"


def test_mixed_batch_pooler_picks_correct_tokens():
    """Build fabricated hidden_states, run the Pooler over the EMBED slices,
    and verify each output vector is exactly the hidden state at the last
    token of its slice (last_token pooling, no normalize)."""
    engine = _make_engine()
    engine.add_request(100, [1, 2, 3, 4], max_new_tokens=2, task="generate")
    engine.add_request(200, [10, 11, 12, 13, 14, 15], max_new_tokens=0, task="embed")
    engine.add_request(300, [20, 21, 22, 23], max_new_tokens=0, task="embed")

    batch = engine.step(None)
    assert batch["num_embed_reqs"] == 2

    hidden_size = 4
    num_tokens = int(batch["num_tokens"])
    # Deterministic per-token hidden state: dimension 0 carries the token
    # index so we can read it back from the pooled output.
    hidden_states = torch.arange(num_tokens, dtype=torch.float32).unsqueeze(1)
    hidden_states = hidden_states.repeat(1, hidden_size)

    starts = torch.from_numpy(np.asarray(batch["embed_token_starts"][:batch["num_embed_reqs"]])).long()
    ends = torch.from_numpy(np.asarray(batch["embed_token_ends"][:batch["num_embed_reqs"]])).long()

    pooler = Pooler("last_token", hidden_size=hidden_size, normalize=False,
                    out_dtype=torch.float32)
    vectors = pooler(hidden_states, starts, ends)

    assert vectors.shape == (2, hidden_size)
    # vector[k][0] is the index of the last token of slice k.
    for k in range(2):
        expected_last_token_index = int(ends[k].item()) - 1
        assert vectors[k, 0].item() == float(expected_last_token_index)


def _ack(batch: dict) -> dict:
    """Build a `model_output` ack carrying the previous batch's req_ids
    (with empty tokens/finished) — required so the C++ engine actually
    calls `update_from_output` and runs the EMBED retirement clause."""
    req_ids = np.asarray(batch["req_ids"][:batch["num_reqs"]]).astype(np.uint64)
    return {
        "req_ids": req_ids,
        "tokens": np.zeros(len(req_ids), dtype=np.int32),
        "finished": np.zeros(len(req_ids), dtype=bool),
    }


def test_pure_embed_step_retires_requests_after_one_step():
    engine = _make_engine()
    engine.add_request(1, [10, 11, 12, 13, 14, 15], max_new_tokens=0, task="embed")
    engine.add_request(2, [20, 21, 22, 23], max_new_tokens=0, task="embed")

    batch = engine.step(None)
    assert batch["num_reqs"] == 2
    assert batch["num_embed_reqs"] == 2

    # Acknowledge the scheduled requests; the C++ retirement clause runs
    # inside update_from_output for any EMBED request whose prefill completed.
    next_batch = engine.step(_ack(batch))
    finished = list(next_batch.get("finished_ids", []))
    assert sorted(int(x) for x in finished) == [1, 2]
    assert next_batch["num_reqs"] == 0


def test_chunked_embed_only_emits_on_completion():
    """An embed request that spans multiple prefill chunks should only
    surface in ``embed_*`` arrays on the step where prefill completes."""
    cfg = EngineConfig()
    cfg.cache.num_gpu_blocks = 64
    cfg.scheduler.max_num_seqs = 4
    cfg.scheduler.max_num_batched_tokens = 64
    # Bound the prefill chunk so a 200-token prompt takes >1 step.
    cfg.scheduler.max_prefill_tokens = 64
    engine = PagedAttentionEngine(cfg)

    long_prompt = list(range(1, 201))  # 200 tokens
    engine.add_request(7, long_prompt, max_new_tokens=0, task="embed")

    # First step — chunked, no embed entry yet.
    b = engine.step(None)
    assert b["num_reqs"] == 1
    assert b["num_embed_reqs"] == 0

    seen_emit = False
    for _ in range(20):
        b = engine.step(_ack(b))
        if b["num_reqs"] == 0:
            break
        if b.get("num_embed_reqs", 0) > 0:
            seen_emit = True
            assert int(b["embed_req_ids"][0]) == 7
    assert seen_emit, "embed entry never emitted across chunked prefill steps"


def _fake_embed_forward(batch: dict) -> dict:
    """GPU-free stand-in for ``EmbeddingModelRunner.forward``.

    Returns the same keys the real runner does — ``req_ids`` / ``finished``
    so the C++ scheduler retires the batch on the next step, and
    ``embed_req_ids`` / ``embed_vectors`` so the drain loop can collect.
    The vector contents are a deterministic function of the request id so
    the caller can sanity-check identity if it wants.
    """
    n = int(batch["num_reqs"])
    ne = int(batch["num_embed_reqs"])
    eids = np.asarray(batch["embed_req_ids"][:ne]).astype(np.uint64)
    vecs = np.stack(
        [np.full(4, float(rid), dtype=np.float16) for rid in eids.tolist()],
        axis=0,
    ) if ne > 0 else np.zeros((0, 4), dtype=np.float16)
    return {
        "req_ids": np.asarray(batch["req_ids"][:n]).astype(np.uint64),
        "tokens": np.zeros(n, dtype=np.int32),
        "finished": np.ones(n, dtype=bool),
        "embed_req_ids": eids,
        "embed_vectors": vecs,
    }


def test_repeated_embed_drain_does_not_starve_past_max_num_seqs():
    """Regression for the ``Embedder.embed()`` retire-leak.

    The drain loop forwards a batch and only feeds its ``model_output`` back
    on the *next* ``engine.step``; the final batch's output therefore must be
    fed back explicitly or its requests stay live in the C++ scheduler. If it
    isn't, the leak accumulates across calls until it reaches ``max_num_seqs``
    and starves new requests — which surfaced as missing vectors for the Nth
    batch (``KeyError`` in ``Embedder.embed``).

    This drives the real engine through ``_drain_embed_requests`` (the helper
    ``Embedder.embed`` uses) with a GPU-free fake forward, for many more
    batches than ``max_num_seqs`` can hold. Every call must return its full
    set. Without the final retire step this fails by ~the 3rd batch.
    """
    cfg = EngineConfig()
    cfg.cache.num_gpu_blocks = 128
    cfg.scheduler.max_num_seqs = 8        # small cap so a leak bites fast
    cfg.scheduler.max_num_batched_tokens = 256
    engine = PagedAttentionEngine(cfg)

    batch_size = 4
    n_calls = 20                          # 80 requests >> 8-slot cap
    base_id = 0
    for call in range(n_calls):
        for i in range(batch_size):
            engine.add_request(
                base_id + i, [1, 2, 3, 4, 5], max_new_tokens=0, task="embed",
            )
        out = _drain_embed_requests(engine, batch_size, _fake_embed_forward)
        expected = {base_id + i for i in range(batch_size)}
        assert expected.issubset(out.keys()), (
            f"call {call}: missing {sorted(expected - out.keys())} "
            f"(got {sorted(out.keys())}) — requests leaked past max_num_seqs"
        )
        base_id += batch_size

    # After the last drain the engine must hold no live requests: a bare
    # step returns an empty batch (proves the final batch was retired).
    assert engine.step(None)["num_reqs"] == 0
