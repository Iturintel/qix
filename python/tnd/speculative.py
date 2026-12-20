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


SPEC_VERIFY_COL_ACCEPTED = 0
SPEC_VERIFY_COL_TOKENS_START = 1

_PHILOX_MUL0 = 0xD2511F53
_PHILOX_MUL1 = 0xCD9E8D57
_PHILOX_WEYL0 = 0x9E3779B9
_PHILOX_WEYL1 = 0xBB67AE85
_U32_MASK = 0xFFFFFFFF


def spec_verify_packed_cols(k_max: int) -> int:
    """Packed int32 row width of ``spec_verify``: ``[accepted_count, tokens[0..k_max], hit_eos]``."""
    return int(k_max) + 3


def philox_uniform_f32(
    seed: int, offset: int, subseq: int, ctr: int = 0
) -> float:
    """Exact CPU mirror of ``tnd::sampling_rng::philox_uniform_f32`` in
    ``csrc/sampling/spec_verify.cuh`` (Philox-4x32-10, strictly in ``[0.0, 1.0)``).
    """
    s = int(seed) & 0xFFFFFFFFFFFFFFFF
    o = int(offset) & 0xFFFFFFFFFFFFFFFF
    c0 = o & _U32_MASK
    c1 = (o >> 32) & _U32_MASK
    c2 = int(subseq) & _U32_MASK
    c3 = int(ctr) & _U32_MASK
    k0 = s & _U32_MASK
    k1 = (s >> 32) & _U32_MASK
    for _ in range(10):
        p0 = _PHILOX_MUL0 * c0
        p1 = _PHILOX_MUL1 * c2
        hi0 = (p0 >> 32) & _U32_MASK
        lo0 = p0 & _U32_MASK
        hi1 = (p1 >> 32) & _U32_MASK
        lo1 = p1 & _U32_MASK
        c0 = (hi1 ^ c1 ^ k0) & _U32_MASK
        c1 = lo1
        c2 = (hi0 ^ c3 ^ k1) & _U32_MASK
        c3 = lo0
        k0 = (k0 + _PHILOX_WEYL0) & _U32_MASK
        k1 = (k1 + _PHILOX_WEYL1) & _U32_MASK
    return float(c0 >> 8) * (1.0 / 16777216.0)


def _expand_per_row(val, num_reqs: int, dtype, name: str) -> np.ndarray:
    if isinstance(val, (list, tuple, np.ndarray, torch.Tensor)):
        arr = (
            val.detach().cpu().numpy()
            if isinstance(val, torch.Tensor)
            else np.asarray(val)
        )
        arr = arr.astype(dtype, copy=False).reshape(-1)
        if arr.shape[0] != num_reqs:
            raise ValueError(
                f"{name} has {arr.shape[0]} entries, expected {num_reqs}"
            )
        return arr
    return np.full(num_reqs, val, dtype=dtype)


def verify_rejection_one_hot(
    target_logits: list[np.ndarray],
    draft_tokens: list[np.ndarray] | np.ndarray,
    temperatures: float | list[float] | np.ndarray = 1.0,
    eos_ids: int | list[int] | None = None,
    rng: np.random.Generator | None = None,
    uniforms_accept: list[np.ndarray] | None = None,
    uniforms_sample: np.ndarray | None = None,
    top_ks: int | list[int] | np.ndarray = -1,
    top_ps: float | list[float] | np.ndarray = 1.0,
    min_ps: float | list[float] | np.ndarray = 0.0,
    ignore_eos: bool | list[bool] | np.ndarray = False,
) -> tuple[np.ndarray, list[list[int]], np.ndarray]:
    """Exact CPU reference for one-hot speculative rejection sampling (Track C).

    Deterministic proposers (n-gram suffix matching, greedy draft heads) emit a
    one-hot draft distribution ``q_j(x) = 1[x == d_j]`` at each draft position
    ``j in [0, k_i)``. For target distribution ``p_j`` obtained by applying
    temperature scaling plus optional ``top_k``, ``top_p``, and ``min_p``
    filters to sanitized logits:

      * Accept draft ``d_j`` iff ``u_j < p_j(d_j)`` (for ``u_j ~ Uniform[0, 1)``).
      * On first rejection at ``j``: sample recovery token from the exact
        residual distribution ``p'_j(x) = max(0, p_j(x) - q_j(x)) / Z``, which
        simplifies to ``p_j(x) / (1 - p_j(d_j))`` for ``x != d_j`` and ``0``
        for ``x == d_j``.
      * If all ``k_i`` drafts are accepted: sample bonus token from ``p_{k_i}``.
      * When ``temperature == 0``, ``top_k == 1``, or ``top_p <= 0``: collapses
        to exact greedy argmax (``verify_greedy`` semantics, supporting
        variable ``k_i`` per row). Negative ``temperature`` samples unscaled
        (``T = 1.0``), matching ``sampler.py`` and ``fused_sample.cu``.

    Supports variable per-row draft length ``k_i >= 0``, per-row ``ignore_eos``,
    and explicit uniform draws (``uniforms_accept``, ``uniforms_sample``) so
    the CUDA ``spec_verify`` kernel (``csrc/sampling/spec_verify.cu``) shares
    exact semantics with this CPU reference.
    """
    num_reqs = len(target_logits)
    if isinstance(draft_tokens, np.ndarray) and draft_tokens.ndim == 2:
        draft_rows = [draft_tokens[i] for i in range(num_reqs)]
    else:
        draft_rows = list(draft_tokens)
    if len(draft_rows) != num_reqs:
        raise ValueError(
            f"target_logits has {num_reqs} entries but draft_tokens has "
            f"{len(draft_rows)} rows"
        )

    temps = _expand_per_row(temperatures, num_reqs, np.float64, "temperatures")
    tks = _expand_per_row(top_ks, num_reqs, np.int64, "top_ks")
    tps = _expand_per_row(top_ps, num_reqs, np.float64, "top_ps")
    mps = _expand_per_row(min_ps, num_reqs, np.float64, "min_ps")
    ign = _expand_per_row(ignore_eos, num_reqs, bool, "ignore_eos")

    if eos_ids is None:
        eos_set: set[int] = set()
    elif isinstance(eos_ids, (list, tuple, set, np.ndarray, torch.Tensor)):
        eos_arr = (
            eos_ids.detach().cpu().numpy()
            if isinstance(eos_ids, torch.Tensor)
            else eos_ids
        )
        eos_set = {int(e) for e in eos_arr}
    else:
        eos_set = {int(eos_ids)}

    if rng is None and (uniforms_accept is None or uniforms_sample is None):
        rng = np.random.default_rng()

    def _sanitize(logits_1d: np.ndarray) -> np.ndarray:
        return np.nan_to_num(
            np.asarray(logits_1d, dtype=np.float64),
            nan=0.0, posinf=1e4, neginf=-1e4,
        )

    def _filtered_probs(
        logits_1d: np.ndarray, temp: float, tk: int, tp: float, mp: float
    ) -> np.ndarray:
        san = _sanitize(logits_1d)
        eff_temp = max(temp, 1e-6) if temp > 0.0 else 1.0
        x = (san - float(np.max(san))) / eff_temp
        ex = np.exp(x)
        total = float(np.sum(ex))
        if not np.isfinite(total) or total <= 0.0:
            out_p = np.zeros_like(ex)
            out_p[int(np.argmax(san))] = 1.0
            return out_p
        probs = ex / total
        v = int(probs.shape[0])
        if 0 < tk < v:
            kth = float(np.partition(probs, v - tk)[v - tk])
            probs = np.where(probs >= kth, probs, 0.0)
        if 0.0 < tp < 1.0:
            order = np.argsort(-probs, kind="mergesort")
            sp = probs[order]
            cs = np.cumsum(sp)
            keep_sorted = (cs - sp) < tp
            keep_sorted[0] = True
            filtered = np.zeros_like(probs)
            filtered[order[keep_sorted]] = sp[keep_sorted]
            probs = filtered
        if mp > 0.0:
            pmax = float(np.max(probs))
            if pmax > 0.0:
                probs = np.where(probs >= pmax * mp, probs, 0.0)
        psum = float(np.sum(probs))
        if not np.isfinite(psum) or psum <= 0.0:
            out_p = np.zeros_like(probs)
            out_p[int(np.argmax(san))] = 1.0
            return out_p
        return probs / psum

    def _sample_categorical(probs: np.ndarray, u: float) -> int:
        cdf = np.cumsum(probs)
        total = float(cdf[-1]) if cdf.size else 0.0
        if total <= 0.0:
            return int(np.argmax(probs)) if probs.size else 0
        target = float(u) * total
        idx = int(np.searchsorted(cdf, target, side="right"))
        return min(idx, int(probs.shape[0]) - 1)

    accepted_counts = np.zeros(num_reqs, dtype=np.int32)
    emitted_token_ids: list[list[int]] = []
    finished = np.zeros(num_reqs, dtype=bool)

    for i in range(num_reqs):
        logits_i = np.asarray(target_logits[i], dtype=np.float64)
        d_i = np.asarray(draft_rows[i], dtype=np.int64).reshape(-1)
        k_i = int(d_i.shape[0])
        if logits_i.ndim != 2 or logits_i.shape[0] != k_i + 1:
            raise ValueError(
                f"request {i}: target_logits has shape {logits_i.shape}, "
                f"expected ({k_i + 1}, vocab_size)"
            )
        vocab = int(logits_i.shape[1])
        temp = float(temps[i])
        tk = int(tks[i])
        tp = float(tps[i])
        mp = float(mps[i])
        greedy_row = (temp == 0.0) or (tk == 1) or (tp <= 0.0)

        if greedy_row:
            san_i = np.nan_to_num(logits_i, nan=0.0, posinf=1e4, neginf=-1e4)
            t_argmax = np.argmax(san_i, axis=-1)
            accepted = 0
            for j in range(k_i):
                if int(d_i[j]) == int(t_argmax[j]):
                    accepted += 1
                else:
                    break
            if accepted == k_i:
                out = [int(x) for x in d_i[:k_i]] + [int(t_argmax[k_i])]
            else:
                out = [int(x) for x in d_i[:accepted]] + [int(t_argmax[accepted])]
        else:
            if uniforms_accept is not None:
                u_acc = np.asarray(uniforms_accept[i], dtype=np.float64).reshape(-1)
                if u_acc.shape[0] < k_i:
                    raise ValueError(
                        f"request {i}: uniforms_accept has {u_acc.shape[0]} entries, "
                        f"need at least {k_i}"
                    )
            else:
                u_acc = rng.random(k_i) if k_i > 0 else np.empty(0, dtype=np.float64)

            if uniforms_sample is not None:
                u_samp = float(uniforms_sample[i])
            else:
                u_samp = float(rng.random())

            accepted = 0
            rejected_at = -1
            rejected_probs = None
            for j in range(k_i):
                p_j = _filtered_probs(logits_i[j], temp, tk, tp, mp)
                dj = int(d_i[j])
                p_draft = float(p_j[dj]) if 0 <= dj < vocab else 0.0
                if float(u_acc[j]) < p_draft:
                    accepted += 1
                else:
                    rejected_at = j
                    rejected_probs = p_j
                    break

            if rejected_at >= 0:
                dj = int(d_i[rejected_at])
                res = rejected_probs.copy()
                if 0 <= dj < vocab:
                    res[dj] = 0.0
                res_sum = float(np.sum(res))
                if res_sum > 0.0:
                    res /= res_sum
                    rec_tok = _sample_categorical(res, u_samp)
                elif vocab > 1:
                    # Rejected draft dj: NEVER emit dj when V > 1; fall back to
                    # highest-logit valid residual token != dj.
                    san_rej = _sanitize(logits_i[rejected_at]).copy()
                    if 0 <= dj < vocab:
                        san_rej[dj] = -np.inf
                    cand = int(np.argmax(san_rej))
                    rec_tok = cand if cand != dj else (1 if dj == 0 else 0)
                else:
                    rec_tok = 0
                out = [int(x) for x in d_i[:accepted]] + [int(rec_tok)]
            else:
                p_bonus = _filtered_probs(logits_i[k_i], temp, tk, tp, mp)
                bonus_tok = _sample_categorical(p_bonus, u_samp)
                out = [int(x) for x in d_i[:k_i]] + [int(bonus_tok)]

        if eos_set and not bool(ign[i]):
            for pos, tok in enumerate(out):
                if tok in eos_set:
                    out = out[: pos + 1]
                    finished[i] = True
                    break

        emitted_token_ids.append(out)
        accepted_counts[i] = len(out)

    return accepted_counts, emitted_token_ids, finished


def unpack_spec_verify(
    packed: np.ndarray | torch.Tensor,
) -> tuple[np.ndarray, list[list[int]], np.ndarray]:
    """Unpack ``[B, K_max + 3]`` int32 output from ``spec_verify`` into
    ``(accepted_counts, emitted_token_ids, finished)``.
    """
    arr = (
        packed.detach().cpu().numpy()
        if isinstance(packed, torch.Tensor)
        else np.asarray(packed)
    )
    if arr.ndim != 2 or arr.shape[1] < 3:
        raise ValueError(
            f"packed spec_verify output must be [B, K_max + 3], got {arr.shape}"
        )
    batch_size = int(arr.shape[0])
    accepted = arr[:, SPEC_VERIFY_COL_ACCEPTED].astype(np.int32, copy=True)
    emitted: list[list[int]] = []
    for i in range(batch_size):
        cnt = int(accepted[i])
        row_toks = arr[
            i, SPEC_VERIFY_COL_TOKENS_START : SPEC_VERIFY_COL_TOKENS_START + cnt
        ]
        emitted.append([int(x) for x in row_toks])
    finished = arr[:, -1].astype(bool, copy=True)
    return accepted, emitted, finished


def effective_argmax_from_verify(
    emitted_token_ids: list[list[int]],
    accepted_counts: np.ndarray,
    spec_k: list[int] | np.ndarray,
) -> list[np.ndarray]:
    """Encode lossless verify outcomes as equivalent ``per_position_argmax``
    arrays of length ``k_i + 1`` so callers running ``verify_greedy``
    (such as ``serve.py._forward_cb_spec_impl``) reproduce the exact sampled
    sequence and EOS cut without re-evaluating target logits.
    """
    out: list[np.ndarray] = []
    for i, em in enumerate(emitted_token_ids):
        k_i = int(spec_k[i])
        cnt = min(int(accepted_counts[i]), k_i + 1)
        arr = np.full(k_i + 1, -1, dtype=np.int32)
        for j in range(cnt):
            arr[j] = int(em[j])
        out.append(arr)
    return out


def verify_gpu_or_cpu(
    logits: torch.Tensor | np.ndarray,
    logit_offsets: torch.Tensor | np.ndarray | list[int],
    draft_tokens: torch.Tensor | np.ndarray,
    spec_k: torch.Tensor | np.ndarray | list[int],
    temperatures: torch.Tensor | np.ndarray | list[float] | float = 0.0,
    top_ks: torch.Tensor | np.ndarray | list[int] | int = -1,
    top_ps: torch.Tensor | np.ndarray | list[float] | float = 1.0,
    min_ps: torch.Tensor | np.ndarray | list[float] | float = 0.0,
    seeds: torch.Tensor | np.ndarray | list[int] | int = 0,
    offsets: torch.Tensor | np.ndarray | list[int] | int = 0,
    ignore_eos: torch.Tensor | np.ndarray | list[bool] | bool | None = None,
    eos_ids: torch.Tensor | np.ndarray | list[int] | int | None = None,
    *,
    return_packed: bool = False,
) -> torch.Tensor | tuple[np.ndarray, list[list[int]], np.ndarray]:
    """Single-entry lossless speculative verifier dispatching to the CUDA
    ``spec_verify`` kernel on GPU and falling back identically to
    ``verify_rejection_one_hot`` (with matching Philox-4x32-10 uniforms) on CPU.
    """
    from tnd import _cuda_ops as _cops

    if isinstance(draft_tokens, torch.Tensor):
        if draft_tokens.ndim != 2:
            raise ValueError(
                f"draft_tokens must be [B, K_max], got {tuple(draft_tokens.shape)}"
            )
        batch_size, k_max = int(draft_tokens.shape[0]), int(draft_tokens.shape[1])
    else:
        dt_arr = np.asarray(draft_tokens, dtype=np.int32)
        if dt_arr.ndim != 2:
            raise ValueError(
                f"draft_tokens must be [B, K_max], got {dt_arr.shape}"
            )
        batch_size, k_max = int(dt_arr.shape[0]), int(dt_arr.shape[1])

    packed_cols = spec_verify_packed_cols(k_max)

    if batch_size == 0:
        if return_packed:
            dev = logits.device if isinstance(logits, torch.Tensor) else torch.device("cpu")
            return torch.empty((0, packed_cols), dtype=torch.int32, device=dev)
        return np.zeros(0, dtype=np.int32), [], np.zeros(0, dtype=bool)

    if (
        isinstance(logits, torch.Tensor)
        and logits.is_cuda
        and _cops.available("spec_verify")
    ):
        dev = logits.device

        def _to_dev(val, dtype, name: str) -> torch.Tensor:
            if isinstance(val, torch.Tensor):
                t = val.to(device=dev, dtype=dtype).reshape(-1)
                if t.shape[0] != batch_size:
                    raise ValueError(
                        f"{name} has {t.shape[0]} entries, expected {batch_size}"
                    )
                return t.contiguous()
            np_dtype = (
                np.float32 if dtype == torch.float32
                else np.int64 if dtype == torch.int64
                else np.int32
            )
            arr = _expand_per_row(val, batch_size, np_dtype, name)
            return torch.from_numpy(np.ascontiguousarray(arr)).to(
                device=dev, dtype=dtype
            )

        dt_t = (
            draft_tokens.to(device=dev, dtype=torch.int32).contiguous()
            if isinstance(draft_tokens, torch.Tensor)
            else torch.from_numpy(
                np.ascontiguousarray(draft_tokens, dtype=np.int32)
            ).to(device=dev)
        )
        lo_t = _to_dev(logit_offsets, torch.int32, "logit_offsets")
        sk_t = _to_dev(spec_k, torch.int32, "spec_k")
        temp_t = _to_dev(temperatures, torch.float32, "temperatures")
        topk_t = _to_dev(top_ks, torch.int32, "top_ks")
        topp_t = _to_dev(top_ps, torch.float32, "top_ps")
        minp_t = _to_dev(min_ps, torch.float32, "min_ps")
        seeds_t = _to_dev(seeds, torch.int64, "seeds")
        offs_t = _to_dev(offsets, torch.int64, "offsets")
        if ignore_eos is None:
            ign_t = torch.empty(0, dtype=torch.int32, device=dev)
        else:
            ign_t = _to_dev(ignore_eos, torch.int32, "ignore_eos")
        if eos_ids is None:
            eos_t = torch.empty(0, dtype=torch.int32, device=dev)
        elif isinstance(eos_ids, torch.Tensor):
            eos_t = eos_ids.to(device=dev, dtype=torch.int32).reshape(-1).contiguous()
        elif isinstance(eos_ids, (list, tuple, set, np.ndarray)):
            eos_list = [int(e) for e in eos_ids]
            eos_t = torch.tensor(eos_list, dtype=torch.int32, device=dev)
        else:
            eos_t = torch.tensor([int(eos_ids)], dtype=torch.int32, device=dev)

        packed_out = torch.empty((batch_size, packed_cols), dtype=torch.int32, device=dev)
        _cops.spec_verify(
            logits.contiguous(), lo_t, dt_t, sk_t, temp_t, topk_t, topp_t,
            minp_t, seeds_t, offs_t, ign_t, eos_t, packed_out,
        )
        if return_packed:
            return packed_out
        return unpack_spec_verify(packed_out)

    # CPU reference fallback: exact parity with spec_verify.cu using the same
    # Philox-4x32-10 counters (seed, offset, j, 0) and (seed, offset, 0, 1).
    logits_np = (
        logits.detach().to(torch.float32).cpu().numpy()
        if isinstance(logits, torch.Tensor)
        else np.asarray(logits, dtype=np.float32)
    )
    dt_np = (
        draft_tokens.detach().cpu().numpy().astype(np.int32, copy=False)
        if isinstance(draft_tokens, torch.Tensor)
        else np.asarray(draft_tokens, dtype=np.int32)
    )
    lo_np = _expand_per_row(logit_offsets, batch_size, np.int64, "logit_offsets")
    sk_np = _expand_per_row(spec_k, batch_size, np.int64, "spec_k")
    seeds_np = _expand_per_row(seeds, batch_size, np.int64, "seeds")
    offs_np = _expand_per_row(offsets, batch_size, np.int64, "offsets")
    ign_np = (
        np.zeros(batch_size, dtype=bool)
        if ignore_eos is None
        else _expand_per_row(ignore_eos, batch_size, bool, "ignore_eos")
    )

    target_slices: list[np.ndarray] = []
    draft_slices: list[np.ndarray] = []
    u_accept_rows: list[np.ndarray] = []
    u_sample_arr = np.zeros(batch_size, dtype=np.float64)
    for i in range(batch_size):
        k_i = max(0, min(int(sk_np[i]), k_max))
        lo_i = int(lo_np[i])
        target_slices.append(logits_np[lo_i : lo_i + k_i + 1])
        draft_slices.append(dt_np[i, :k_i])
        s_i = int(seeds_np[i])
        o_i = int(offs_np[i])
        u_accept_rows.append(
            np.array(
                [philox_uniform_f32(s_i, o_i, j, 0) for j in range(k_i)],
                dtype=np.float64,
            )
        )
        u_sample_arr[i] = philox_uniform_f32(s_i, o_i, 0, 1)

    acc, emitted, fin = verify_rejection_one_hot(
        target_slices,
        draft_slices,
        temperatures=temperatures,
        eos_ids=eos_ids,
        uniforms_accept=u_accept_rows,
        uniforms_sample=u_sample_arr,
        top_ks=top_ks,
        top_ps=top_ps,
        min_ps=min_ps,
        ignore_eos=ign_np,
    )
    if return_packed:
        packed_np = np.zeros((batch_size, packed_cols), dtype=np.int32)
        for i in range(batch_size):
            cnt = int(acc[i])
            packed_np[i, SPEC_VERIFY_COL_ACCEPTED] = cnt
            for j in range(cnt):
                packed_np[i, SPEC_VERIFY_COL_TOKENS_START + j] = int(emitted[i][j])
            packed_np[i, -1] = 1 if bool(fin[i]) else 0
        dev = logits.device if isinstance(logits, torch.Tensor) else torch.device("cpu")
        return torch.from_numpy(packed_np).to(device=dev)
    return acc, emitted, fin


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

    A verify row carries ``0 < spec_k[i] <= num_spec_tokens`` drafts: external
    proposers and MTP draft ``num_spec_tokens`` (fixed K), while the C++
    ``NgramSuffixProposer`` + ``SpecBudgetGovernor`` (Track C PR 1) emit
    variable per-row ``k_row in [0, num_spec_tokens]`` (0 on miss -> plain
    1-token decode, or shorter when near history tail / governed below K).
    Negative values or rows exceeding ``num_spec_tokens`` indicate a scheduler
    defect and raise ``ValueError``.
    """
    spec_k = batch.get("spec_k")
    if spec_k is None or num_reqs <= 0:
        return []
    k = np.asarray(spec_k)[:num_reqs]
    if np.any(k < 0):
        raise ValueError(
            f"spec_k must be non-negative; spec_k={k.tolist()}"
        )
    rows = np.flatnonzero(k > 0)
    if rows.size and np.any(k[rows] > num_spec_tokens):
        raise ValueError(
            f"verify rows must carry at most {num_spec_tokens} drafts each; "
            f"spec_k={k.tolist()}"
        )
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
    k_eff = min(int(num_spec_tokens), max(0, int(t.shape[0]) - 1))
    d = t[:k_eff].copy()
    if accepted - 1 < k_eff:
        d[accepted - 1] = -1
    return d


def proposer_needs_context(proposer) -> bool:
    """Whether a proposer drafts from the request's token history.

    A host-side proposer (n-gram, a draft model) does, so the callers keep
    each request's tokens and write its drafts into the batch. A model that
    drafts for itself (`ModelDraftProposer`) or the C++ n-gram proposer
    (`CppNgramProposer`) sets ``needs_context = False``: its drafts are
    already supplied without Python-side history duplication. A proposer class
    without the attribute keeps the old behaviour (True)."""
    return bool(getattr(proposer, "needs_context", True))


def proposer_drafts_in_batch(proposer) -> bool:
    """Whether the C++ BatchAssembler already wrote draft tokens into
    ``batch["token_ids"]`` (Track C PR 1: ``CppNgramProposer``)."""
    return bool(getattr(proposer, "drafts_in_batch", False))


class CppNgramProposer:
    """Marker proposer for the zero-GIL C++ ``NgramSuffixProposer`` (Track C PR 1).

    The C++ ``SchedulerCore`` proposes variable-length suffix continuations
    ``k_row in [0, num_spec_tokens]`` (0 on miss -> plain 1-token decode) and
    ``BatchAssembler::write_draft_slots`` writes them directly into pinned
    ``batch["token_ids"]``.

    ``needs_context = False`` skips Python ``_ctx`` token duplication and batch
    mutation; ``drafts_in_batch = True`` directs ``make_forward_cb`` to slice
    the C++-written draft tokens directly from ``batch["token_ids"]`` for
    verification.
    """

    needs_context = False
    drafts_in_batch = True

    def __init__(
        self,
        num_spec_tokens: int,
        min_ngram: int = 1,
        max_ngram: int = 4,
        eos_token_ids=None,
    ):
        self.num_spec_tokens = int(num_spec_tokens)
        self.min_ngram = int(min_ngram)
        self.max_ngram = int(max_ngram)
        self.eos_token_ids = eos_token_ids

    def free_request(self, req_id: int) -> None:
        return None

    def reset(self) -> None:
        return None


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
