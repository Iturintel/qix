"""N-gram / prompt-lookup speculative drafting (#7 / v42).

A drop-in replacement for ``SpeculativeProposer`` that proposes K draft tokens
with **zero GPU cost** — no draft model, no draft KV. The "draft" is a suffix
match against the request's own context: find the most recent earlier
occurrence of the last ``n`` tokens and propose the K tokens that followed it
(vLLM ``NgramProposer`` / "prompt lookup decoding"). Reuses the exact verify
machinery (the graphed paged-prefill verify, v41 + the ragged accept) — only
the proposer changes.

This is the net-win lever the draft-model path can't reach at bs=1: with a free
draft a spec step costs just the ~8 ms graphed verify producing up to K+1
tokens, so on **input-grounded / repetitive** traffic (summarization, QA over a
context, code edit, structured/repeated output) it clears non-spec decode. On
non-matching traffic it degrades to ~non-spec (the verify still emits the one
recovered target token) — a heuristic that wins on the right workloads.

Interface parity with ``SpeculativeProposer``: ``propose(context_token_ids,
req_ids) -> [N, K] int32`` plus no-op ``free_request`` / ``reset`` (there is no
per-request GPU state to release).
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)


class NgramProposer:
    """Propose K draft tokens per request by suffix-matching the context.

    For each request with context ``ctx`` (prompt + accepted output): for
    ``n`` from ``max_ngram`` down to ``min_ngram``, look for the most recent
    earlier occurrence of the length-``n`` suffix ``ctx[-n:]`` strictly before
    the suffix; the K tokens following that occurrence are the draft. Longer
    matches are preferred (more specific → higher acceptance). On no match the
    fallback repeats the last token K times (the verify rejects it and emits
    the single recovered target token — i.e. that step degrades to non-spec).
    """

    def __init__(
        self,
        num_spec_tokens: int,
        min_ngram: int = 1,
        max_ngram: int = 4,
        eos_token_ids: int | list[int] | None = None,
    ):
        if num_spec_tokens < 1:
            raise ValueError(f"num_spec_tokens must be >= 1, got {num_spec_tokens}")
        if min_ngram < 1 or max_ngram < min_ngram:
            raise ValueError(
                f"require 1 <= min_ngram <= max_ngram, got "
                f"min={min_ngram} max={max_ngram}"
            )
        self.num_spec_tokens = int(num_spec_tokens)
        self.min_ngram = int(min_ngram)
        self.max_ngram = int(max_ngram)
        # eos is accepted for interface parity; n-gram drafting does not stop on
        # a draft EOS (the target verify decides finish), so it is unused here.

    # -- lifecycle (no GPU/KV state to manage) -------------------------------
    def free_request(self, req_id: int) -> None:  # noqa: D401 - parity no-op
        pass

    def reset(self) -> None:  # parity no-op
        pass

    # -- proposal ------------------------------------------------------------
    def _propose_one(self, ctx: np.ndarray) -> np.ndarray:
        K = self.num_spec_tokens
        L = ctx.shape[0]
        if L < 2:
            # Nothing earlier to match — repeat last token (will be rejected).
            return np.full(K, int(ctx[-1]) if L else 0, dtype=np.int32)

        n_hi = min(self.max_ngram, L - 1)
        for n in range(n_hi, self.min_ngram - 1, -1):
            suffix = ctx[L - n:]
            # Candidate window starts are [0 .. L-n-1] (strictly before the
            # suffix). sliding_window_view over ctx[:L-1] gives all length-n
            # windows; keep those whose start < L-n and that equal the suffix.
            search_region = ctx[: L - 1]
            if search_region.shape[0] < n:
                continue
            windows = np.lib.stride_tricks.sliding_window_view(search_region, n)
            # windows[s] == ctx[s:s+n]; valid starts s satisfy s < L-n.
            n_starts = windows.shape[0]
            limit = min(n_starts, L - n)
            if limit <= 0:
                continue
            matches = np.all(windows[:limit] == suffix, axis=1)
            hits = np.nonzero(matches)[0]
            if hits.shape[0] == 0:
                continue
            start = int(hits[-1]) + n  # token right after the latest match
            draft = ctx[start: start + K]
            if draft.shape[0] < K:
                # Ran off the end — pad with the last context token (rejected
                # at the tail; the accepted prefix is still a valid speedup).
                pad = np.full(K - draft.shape[0], int(ctx[-1]), dtype=ctx.dtype)
                draft = np.concatenate([draft, pad])
            return draft.astype(np.int32, copy=False)

        # No suffix matched at any n — degrade to non-spec for this step.
        return np.full(K, int(ctx[-1]), dtype=np.int32)

    def propose(
        self,
        context_token_ids: list[list[int]],
        req_ids: np.ndarray,
        draft_block_tables: dict | None = None,
    ) -> np.ndarray:
        """Return ``[num_reqs, K]`` int32 draft tokens (one row per request)."""
        req_ids = np.asarray(req_ids).reshape(-1)
        num_reqs = len(req_ids)
        if len(context_token_ids) != num_reqs:
            raise ValueError(
                f"context_token_ids has {len(context_token_ids)} entries but "
                f"req_ids has {num_reqs}"
            )
        out = np.zeros((num_reqs, self.num_spec_tokens), dtype=np.int32)
        for i in range(num_reqs):
            out[i] = self._propose_one(np.asarray(context_token_ids[i]))
        return out
