"""DeepSeek-V4 MTP: verify rows inside the ONE-pass ragged forward give what the
split step gives (phase G of).

TERMS. A *verify row* is one running request's share of a step: its last emitted
token at p+1 and its draft at p+2 (K = 1, ``spec_k = 1``). A *mixed step* holds
verify rows and other rows (a fresh prompt, a later chunk of a long prompt, a
plain 1-token row). The *split step* (`V4ForCausalLM._forward_spec`, today's
route) runs the other rows through `_forward_paged`, then the verify rows through
`_verify_paged`. The *merged step* (`_forward_merged_spec`, opt-in
``TND_V4_MTP_RAGGED=1``) runs every row as one `V4LayerStack.prefill_ragged`.

THE TEST. Each scenario runs twice from the same model and the same requests:
once with the opt-in off (split) and once on (merged). Every step goes through
the REAL `GenerationModelRunner._forward_impl` (the CPU shell of
`tests/v4_mtp_accept_driver.py`) and the server callback, and is folded the way
the C++ side folds it. Each request owns two KV blocks, so its positions cross
128 (ratio 128 closes its first entry at 127). Compared per step:

  * exactly: each row's emitted tokens and finished flag after the fold, the
    callback's ``accepted_counts``, the draft store, the reject flags, the
    argmax of every row the step returns (both rows of a verify row, the last
    row of every other row), the key-coverage bits;
  * to ``TOL``: those rows' logits, every compressor arena (``m``, ``l``,
    ``acc``, ``entries`` at ratios 4 and 128 and the indexer lane), every
    compressor shadow row, the main window K/V and the MTP block's window K/V.
    The two routes add the same numbers in another order: the ragged attention
    and the ragged feed pool a segment at once where the decode step goes token
    by token, and every GEMM sees another row count. ``-inf`` patterns must match.

THE RULES, EACH SHOWN TO MATTER (`RuleMattersTest`): with any one removed the
merged step no longer equals the split one -- the draft fill, the shadow save
and restore, the restore alone, the decode-path feed of decode-region rows, the
decode step's tail (accept + MTP block), the draft seed of prompts and chunks.

NOT COVERED: any GPU kernel (the fused feed, `compressor_step` on a ragged
plan) -- see `FusedFeedGpuTest`, skipped on the CPU; CUDA graphs; the served
path (the opt-in is off by default; lifting it is phase L).

``PYTHONPATH=python python tests/test_v4_ragged_spec.py``
"""
from __future__ import annotations

import contextlib
import copy
import os
import sys
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))
sys.path.insert(0, _HERE)

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_grad_enabled(False)

import v4_mtp_accept_driver as drv  # noqa: E402
from test_v4_decode_indexer import BS, VOCAB  # noqa: E402
from tnd.models import deepseek_v4_attention as attn_mod  # noqa: E402
from tnd.models import deepseek_v4_runner as v4  # noqa: E402
from tnd.models.deepseek_v4_stack import V4LayerStack  # noqa: E402

TOL = 1e-4                         # the ragged forward's own tolerance (test_v4_ragged_forward)
BLOCKS = 2                         # per request: positions 0 .. 255
MAX_REQS = 6
SPLIT = {"TND_V4_MTP_RAGGED": "0", "TND_V4_RAGGED": "1", "TND_V4_FEED_FUSED": "1"}
MERGED = {**SPLIT, "TND_V4_MTP_RAGGED": "1"}


class _Cache:
    num_blocks, block_size = 1 + BLOCKS * MAX_REQS, BS
    _flashinfer_runner = None


class Req(drv.Req):
    """The driver's request with two blocks: ``1 + 2 slot`` and ``2 + 2 slot``."""

    def __init__(self, spec: dict, slot: int):
        super().__init__(spec, slot)
        self.blocks = [1 + BLOCKS * slot + k for k in range(BLOCKS)]


def _token_arrays(order):
    ids, pos, sm, qsl = [], [], [], [0]
    for rq, (_, toks, p0, _) in order:
        ps = list(range(p0, p0 + len(toks)))
        ids += toks
        pos += ps
        sm += [rq.blocks[q // BS] * BS + q % BS for q in ps]
        qsl.append(qsl[-1] + len(toks))
    return {"token_ids": np.array(ids, np.int32), "positions": np.array(pos, np.int32),
            "slot_mapping": np.array(sm, np.int32), "query_start_loc": np.array(qsl, np.int32),
            "sample_indices": np.array(qsl[1:], np.int32) - 1, "num_tokens": len(ids)}


def make_batch(rows):
    """The driver's batch (assembler order) with each request's two blocks."""
    order, batch = drv.make_batch(rows)
    batch.update(_token_arrays(order))
    batch["block_table"] = np.array([rq.blocks for rq, _ in order], np.int32)
    return order, batch


def build_runner(env, eos):
    with mock.patch.dict(os.environ, env):
        r = drv.build_runner(eos)
    r.kv_cache = _Cache()
    return r


def _live_window(m):
    """The main window and the MTP window of the live blocks (not the trash block)."""
    pool = m._win.pool[:, :_Cache.num_blocks * BS]
    n = len(m.stack.blocks)
    return {"window": pool[:n], "mtp_window": pool[n:]}


def state(m) -> dict:
    """Everything a step persists: the draft store, the reject flags, every arena
    and shadow row, the window K/V. The trash block and the trash slot are left
    out: dummy rows write there on purpose."""
    nb, ns = _Cache.num_blocks, m._spec_trash_slot
    out = {"draft": m._spec_draft[:ns], "reject": m._spec_reject[:ns], **_live_window(m)}
    for k, c in m._comps.items():
        for f in ("m", "l", "acc", "entries"):
            out[f"arena[{k}].{f}"] = getattr(c, f)[:, :nb]
        out[f"arena[{k}].keyed"] = c._indexer_keyed[:nb]
        for f in ("shadow_m", "shadow_l", "shadow_acc"):
            out[f"arena[{k}].{f}"] = getattr(c, f)[:, :ns]
    return {k: v.clone() for k, v in out.items()}


def _segments(order):
    """(kind, first position, tokens) per row of the step."""
    return [(r[0], r[2], len(r[1])) for _, r in order]


def run(sc: dict, env: dict, truth=None, patches=()) -> list:
    """One scenario on a fresh model under ``env``; one record per step."""
    runner = build_runner(env, sc["eos"])
    reqs = [Req(r, i) for i, r in enumerate(sc["reqs"])]
    consumer = drv.ServeConsumer(runner, sc) if sc.get("consumer", "serve") == "serve" else None
    torch.manual_seed(int(sc.get("seed", 1)))
    seen = []
    runner.model.register_forward_hook(lambda mod, inp, out: seen.append(out.clone()))
    steps = []
    with mock.patch.dict(os.environ, env), _started(patches), mock.patch.object(
            V4LayerStack, "prefill_ragged", side_effect=V4LayerStack.prefill_ragged,
            autospec=True) as ragged:
        for step in range(int(sc["steps"])):
            live = [rq for rq in reqs if rq.arrive <= step and not rq.finished]
            if not live:
                break
            n0, seen[:] = ragged.call_count, []
            rec = _one_step((runner, consumer, truth, seen), live)
            steps.append({**rec, "ragged": ragged.call_count - n0})
    return steps


@contextlib.contextmanager
def _started(patches):
    """Every patch in ``patches`` started for the block."""
    for p in patches:
        p.start()
    try:
        yield
    finally:
        for p in reversed(patches):
            p.stop()


def _one_step(ctx, live) -> dict:
    """One step of the live requests; its record. ``ctx = (runner, consumer,
    truth, seen)``; ``seen`` collects the model's output through a forward hook."""
    runner, consumer, truth, seen = ctx
    order, batch = make_batch([(rq, rq.row()) for rq in live])
    drv.force_drafts(runner.model, order, truth or {})
    out = drv._forward(runner, consumer, order, batch)
    # A short result (`sampled_rows_only`) is one row per request: the row the runner
    # samples (`sample_indices`), a verify row's draft row included. A full one also
    # has a verify row's first row, compared as `logits` / `argmax`.
    got = seen[-1]
    full = int(got.shape[0]) >= int(batch["num_tokens"])
    sampled = got[batch["sample_indices"]] if full else got
    rec = {"segments": _segments(order), "rows": drv._fold_step(order, out),
           "short": not full, "multi": int(batch["num_tokens"]) > len(order),
           "accepted": np.asarray(out.get("accepted_counts", [])).tolist(),
           "sampled": sampled, "sampled_argmax": sampled.argmax(-1).tolist(),
           **state(runner.model)}
    if full:
        logits = got[_returned_rows(order, batch)]
        rec.update(logits=logits, argmax=logits.argmax(-1).tolist())
    return rec


def _returned_rows(order, batch):
    """The rows a step returns: both rows of a verify row, the last of any other."""
    qsl = batch["query_start_loc"]
    rows = []
    for i, (_, r) in enumerate(order):
        lo, hi = int(qsl[i]), int(qsl[i + 1])
        rows += list(range(lo, hi)) if r[0] == "verify" else [hi - 1]
    return rows


def truth_of(sc: dict) -> dict:
    """Each request's plain greedy chain (no drafts): what a forced draft is
    right or wrong against."""
    plain = copy.deepcopy(sc)
    for r in plain["reqs"]:
        r.update(force={}, plain=list(range(400)), max_new=0, arrive=0)
    plain.update(eos=[], steps=int(sc.get("truth_len", 40)))
    reqs = [Req(r, i) for i, r in enumerate(plain["reqs"])]
    runner = build_runner(SPLIT, [])
    with mock.patch.dict(os.environ, SPLIT):
        for _ in range(int(plain["steps"])):
            order, batch = make_batch([(rq, rq.row()) for rq in reqs])
            drv._fold_step(order, runner.forward(batch, drv.SamplingParams(temperature=0), None))
    return {rq.rid: list(rq.out) for rq in reqs}


EXACT = ("rows", "accepted", "argmax", "sampled_argmax", "segments", "draft", "reject")


def differences(split: list, merged: list, tol: float = TOL) -> list:
    """Every way the merged run departs from the split run, as text; empty when equal."""
    if len(split) != len(merged):
        return [f"{len(split)} steps split, {len(merged)} merged"]
    return [f"step {i}: {why}" for i, (a, b) in enumerate(zip(split, merged))
            for why in _step_diffs(a, b, tol)]


#: the rows only a full result has (a verify row's first row): compared when both are full
FULL_ONLY = ("logits", "argmax")


def _step_diffs(a: dict, b: dict, tol: float) -> list:
    """One step's records compared, quantity by quantity (the route count and the
    result's layout apart; `FULL_ONLY` when either result is short)."""
    out = []
    either_short = a.get("short") or b.get("short")
    for k in dict.fromkeys([*a, *b]):
        if k in ("ragged", "short") or (k in FULL_ONLY and either_short):
            continue
        if k not in a or k not in b:
            out.append(f"{k}: in one record only")
            continue
        why = _value_diff(k, a[k], b[k], tol)
        if why:
            out.append(f"{k}: {why}")
    return out


def _value_diff(k: str, x, y, tol: float):
    if not torch.is_tensor(x):
        return None if x == y else f"split {x} merged {y}"
    exact = k in EXACT or x.dtype in (torch.bool, torch.uint8, torch.long)
    return _tensor_diff(x, y, tol, exact)


def _tensor_diff(x, y, tol, exact) -> str | None:
    if exact:
        return None if torch.equal(x, y) else f"differs at {int((x != y).sum())} places"
    fx, fy = torch.isfinite(x), torch.isfinite(y)
    if not torch.equal(fx, fy):
        return "-inf pattern differs"
    d = float((x[fx] - y[fx]).abs().max()) if fx.any() else 0.0
    return None if d <= tol else f"max |diff| {d:.3g} > {tol}"


def max_diffs(split: list, merged: list) -> dict:
    """The largest difference per quantity over the run (the report's numbers)."""
    out = {}
    for a, b in zip(split, merged):
        for k, x in a.items():
            if torch.is_tensor(x) and x.is_floating_point() and k in b:
                out[k] = max(out.get(k, 0.0), _max_abs(x, b[k]))
    return out


def _max_abs(x, y) -> float:
    fin = torch.isfinite(x) & torch.isfinite(y)
    return float((x[fin] - y[fin]).abs().max()) if fin.any() else 0.0


def boundary_cases(steps) -> set:
    """Where the verify rows of the run's mixed steps sit against the compression
    windows: ``(ratio, "first")`` a row whose first token closes a window,
    ``(ratio, "not first")`` one whose first token does not, ``(ratio, "draft")``
    one whose draft does."""
    return {c for s in steps if _mixed(s) for k, p, _ in s["segments"] if k == "verify"
            for c in _cases_at(p)}


def _cases_at(p: int) -> set:
    out = set()
    for r in (4, 128):
        out.add((r, "first" if (p + 1) % r == 0 else "not first"))
        if (p + 2) % r == 0:
            out.add((r, "draft"))
    return out


_A = {str(i): "a" for i in range(40)}
_R = {str(i): "r" for i in range(40)}
_AR = {str(i): "ar"[i % 2] for i in range(40)}


def _sc(reqs, steps, **over):
    sc = {"eos": [], "steps": steps, "truth_len": 40, "consumer": "serve", "reqs": reqs}
    sc.update(over)
    return sc


SCENARIOS = {
    # step 2: A's verify row beside B's fresh prompt
    "verify_beside_prompt": _sc([
        {"rid": 1, "prompt_len": 20},
        {"rid": 2, "prompt_len": 30, "arrive": 2}], 10),
    # three verify rows beside a prompt (step 3) and beside another (step 6); own drafts
    "verify_rows_beside_prompts": _sc([
        {"rid": 1, "prompt_len": 20}, {"rid": 2, "prompt_len": 25},
        {"rid": 3, "prompt_len": 17},
        {"rid": 4, "prompt_len": 40, "arrive": 3},
        {"rid": 5, "prompt_len": 12, "arrive": 6}], 12),
    # step 2: A beside B's first chunk; step 3: beside B's later chunk (start 24)
    "verify_beside_later_chunk": _sc([
        {"rid": 1, "prompt_len": 20, "force": _AR},
        {"rid": 2, "prompt_len": 60, "arrive": 2, "chunk": 24}], 10),
    # step 3: A's plain 1-token row, B's verify row, C's prompt
    "verify_plain_and_prompt": _sc([
        {"rid": 1, "prompt_len": 20, "plain": [2, 3]},
        {"rid": 2, "prompt_len": 18},
        {"rid": 3, "prompt_len": 30, "arrive": 3}], 9),
    # A rejects in a verify-only step (step 3); step 4 is merged and restores
    "reject_then_merged": _sc([
        {"rid": 1, "prompt_len": 20, "force": {"0": "a", "1": "a", "2": "r", "3": "a"}},
        {"rid": 2, "prompt_len": 22, "force": _A},
        {"rid": 3, "prompt_len": 33, "arrive": 4}], 9),
    # A rejects in a merged step (step 2); steps 3 and 4 are merged again
    "reject_in_merged_then_merged": _sc([
        {"rid": 1, "prompt_len": 20, "force": {"0": "a", "1": "r", "2": "a", "3": "r"}},
        {"rid": 2, "prompt_len": 15, "arrive": 2},
        {"rid": 3, "prompt_len": 50, "arrive": 3, "chunk": 20}], 9),
    # ratio 128 closes at 127: A's verify row starts there (step 2), B's draft
    # lands there (step 2); prompts arrive beside them at steps 1, 2 and 3
    "window_boundaries": _sc([
        {"rid": 1, "prompt_len": 125, "force": _A},
        {"rid": 2, "prompt_len": 124, "force": _A},
        {"rid": 3, "prompt_len": 9, "arrive": 1},
        {"rid": 4, "prompt_len": 11, "arrive": 2},
        {"rid": 5, "prompt_len": 7, "arrive": 3}], 8),
    # step 1: a later chunk and a fresh prompt, no verify row: drafts seeded
    "prompt_rows_only": _sc([
        {"rid": 1, "prompt_len": 60, "chunk": 24},
        {"rid": 2, "prompt_len": 30, "arrive": 1}], 6),
    # twelve steps, drafts forced right and wrong, arrivals, a chunk, EOS ids
    "long_forced": _sc([
        {"rid": 1, "prompt_len": 21, "force": _AR},
        {"rid": 2, "prompt_len": 19, "force": _R},
        {"rid": 3, "prompt_len": 23, "force": _A},
        {"rid": 4, "prompt_len": 45, "arrive": 2, "chunk": 16, "force": _AR},
        {"rid": 5, "prompt_len": 14, "arrive": 5, "force": _A},
        {"rid": 6, "prompt_len": 10, "arrive": 8}], 14, eos=[1, 41]),
}

_RUNS: dict = {}


def runs(name: str):
    """(split, merged) records of one scenario, run once per process."""
    if name not in _RUNS:
        sc = SCENARIOS[name]
        forced = any(r.get("force") for r in sc["reqs"])
        truth = truth_of(sc) if forced else None
        _RUNS[name] = (run(sc, SPLIT, truth), run(sc, MERGED, truth))
    return _RUNS[name]


def _mixed(step) -> bool:
    kinds = {k for k, _, _ in step["segments"]}
    return "verify" in kinds and "prefill" in kinds


class MergedEqualsSplitTest(unittest.TestCase):

    def _check(self, name):
        split, merged = runs(name)
        self.assertEqual([], differences(split, merged), name)
        self.assertEqual(0, sum(s["ragged"] for s in split if _mixed(s)),
                         f"{name}: a split mixed step went ragged")
        n_mixed = sum(1 for s in merged if _mixed(s))
        self.assertGreater(n_mixed, 0, f"{name}: no mixed step")
        for s in merged:
            if _mixed(s):
                self.assertEqual(1, s["ragged"], f"{name}: a mixed step was not one ragged pass")
        return split, merged

    def test_verify_beside_prompt(self):
        self._check("verify_beside_prompt")

    def test_verify_rows_beside_prompts(self):
        split, _ = self._check("verify_rows_beside_prompts")
        self.assertGreaterEqual(max(sum(1 for k, _, _ in s["segments"] if k == "verify")
                                    for s in split if _mixed(s)), 3)

    def test_verify_beside_later_chunk(self):
        split, _ = self._check("verify_beside_later_chunk")
        self.assertTrue(any(_mixed(s) and any(k == "prefill" and p > 0 for k, p, _ in s["segments"])
                            for s in split), "no later chunk beside a verify row")

    def test_verify_plain_and_prompt(self):
        split, _ = self._check("verify_plain_and_prompt")
        self.assertTrue(any({k for k, _, _ in s["segments"]} == {"plain", "verify", "prefill"}
                            for s in split))

    def test_reject_in_verify_only_step_then_merged(self):
        split, _ = self._check("reject_then_merged")
        i = next(i for i, s in enumerate(split) if not _mixed(s) and 1 in [
            a for a, (_, k, _, _) in zip(s["accepted"], s["rows"]) if k == "verify"])
        self.assertTrue(_mixed(split[i + 1]), "the reject is not followed by a merged step")

    def test_reject_inside_merged_then_merged(self):
        split, _ = self._check("reject_in_merged_then_merged")
        rej = [i for i, s in enumerate(split) if _mixed(s) and 1 in [
            a for a, (_, k, _, _) in zip(s["accepted"], s["rows"]) if k == "verify"]]
        self.assertTrue(any(_mixed(split[i + 1]) for i in rej if i + 1 < len(split)))

    def test_window_boundaries(self):
        split, _ = self._check("window_boundaries")
        self.assertEqual({(r, w) for r in (4, 128) for w in ("first", "not first", "draft")},
                         boundary_cases(split))

    def test_prompt_rows_only(self):
        split, merged = self._check_prompt_only()
        self.assertEqual([], differences(split, merged))

    def _check_prompt_only(self):
        split, merged = runs("prompt_rows_only")
        step = 1
        self.assertEqual({"prefill"}, {k for k, _, _ in split[step]["segments"]})
        self.assertEqual(0, split[step]["ragged"])
        self.assertEqual(1, merged[step]["ragged"], "prompt rows of a speculating model "
                                                    "did not take the ragged route")
        return split, merged

    def test_long_runs_forced_and_own_drafts(self):
        for name in ("long_forced", "verify_rows_beside_prompts"):
            split, _ = self._check(name)
            self.assertGreaterEqual(len(split), 8, name)
        accepted = [a for s in runs("long_forced")[0] for a in s["accepted"]]
        self.assertIn(1, accepted)
        self.assertIn(2, accepted)


class RuleMattersTest(unittest.TestCase):
    """Each rule of the merged step, removed: the merged run departs from the split run."""

    SC = "reject_in_merged_then_merged"

    def _broken(self, *patches):
        sc = SCENARIOS[self.SC]
        split = runs(self.SC)[0]
        merged = run(sc, MERGED, truth_of(sc), patches=[mock.patch.object(*p) for p in patches])
        self.assertNotEqual([], differences(split, merged))

    def test_draft_fill(self):
        self._broken((v4.V4ForCausalLM, "_fill_drafts", lambda self, ids, kinds, keys: ids))

    def test_shadow_save_and_restore(self):
        real = attn_mod._feed_decode_rows

        def no_shadow(*a):
            return real(*a[:-1], None)
        self._broken((attn_mod, "_feed_decode_rows", no_shadow))

    def test_shadow_restore(self):
        real = attn_mod.RaggedDecodeRegion.__init__

        def never_rejected(self, rg, dec, keys, reject):
            real(self, rg, dec, keys, torch.zeros_like(reject))
        self._broken((attn_mod.RaggedDecodeRegion, "__init__", never_rejected))

    def test_decode_rows_take_the_decode_feed(self):
        def ragged_feed(self, f, rg, kv, sc):
            attn_mod._feed_segments(f, (rg.bt, rg.start, rg.len), kv, sc)
        self._broken((attn_mod.RaggedDecodeRegion, "feed", ragged_feed))

    def test_decode_step_tail(self):
        self._broken((v4.V4ForCausalLM, "_decode_region_tail", lambda *a: None))

    def test_seed_of_prompts_and_chunks(self):
        self._broken((v4.V4ForCausalLM, "_seed_segments", lambda *a: None))


class SampledRowsServedTest(unittest.TestCase):
    """The served path with the short result under MTP: the model runner sets
    `sampled_rows_only` on V4 at load (model_runner.py, `supports_sampled_rows`), and
    every step with a multi-token row then returns one row per request -- a verify
    row's draft row, the row `sample_indices` names -- which `select_sampled_logits`
    reads as it is. Through the real `_forward_impl`, on both routes, every step's
    emitted tokens, accept counts, draft store, reject flags and sampled argmax equal
    the full-layout run exactly, and the sampled logits and arenas to ``TOL``.
    Covered: three fresh prompts in one step (the batched prompt road), a first and a
    later chunk, pure-verify steps, verify rows beside a prompt, beside a later chunk
    and beside a plain 1-token row and a prompt (a short sub-batch of mixed lengths),
    a reject inside a merged step, and on the merged route the ragged prompt step and
    the merged verify step (`_SpecSegments.last_rows`)."""

    def test_short_result_changes_nothing_the_runner_reads(self):
        on = [mock.patch.object(v4.V4ForCausalLM, "sampled_rows_only", True)]
        for name in ("verify_rows_beside_prompts", "verify_beside_later_chunk",
                     "verify_plain_and_prompt", "prompt_rows_only",
                     "reject_in_merged_then_merged"):
            sc = SCENARIOS[name]
            truth = truth_of(sc) if any(r.get("force") for r in sc["reqs"]) else None
            for env, base in zip((SPLIT, MERGED), runs(name)):
                with self.subTest(name, merged=env is MERGED):
                    got = run(sc, env, truth, patches=on)
                    self.assertEqual([], differences(base, got))
                    self.assertEqual([s["ragged"] for s in base], [s["ragged"] for s in got])
                    self.assertFalse(any(s["short"] for s in base))
                    # every step with a multi-token row is short, verify steps included
                    self.assertEqual([s["multi"] for s in got], [s["short"] for s in got])
                    if name != "prompt_rows_only":
                        self.assertTrue(any(s["short"] and _has_verify(s) for s in got),
                                        "no verify step took the short result")
                    if env is MERGED and name != "prompt_rows_only":
                        self.assertTrue(any(s["short"] and _mixed(s) and s["ragged"]
                                            for s in got), "no short merged verify step")

    def test_no_step_allocates_a_row_per_token_of_logits(self):
        """What the startup probe relies on (`GenerationModelRunner._measure_memory`
        runs prompt steps only): under MTP no served step holds a logits-wide tensor
        with a row per token. Every vocab-wide tensor any op of the step makes (the
        result, the verify pairs, the head, the sampler) has at most two rows per
        request, so its size follows the request count, not the step's token count.
        The vocab is widened to 1,031, a width no other tensor of the toy model has.
        Without `sampled_rows_only` the same run holds a ``[T, vocab]`` result, so the
        check can see one."""
        vocab = 1031
        widest = {}
        for short in (False, True):
            seen = []
            patches = [mock.patch.object(v4.V4ForCausalLM, "sampled_rows_only", short),
                       mock.patch.object(drv, "_forward", _vocab_rows_of(drv._forward,
                                                                         vocab, seen))]
            for name in ("verify_rows_beside_prompts", "verify_plain_and_prompt"):
                for env in (SPLIT, MERGED):
                    with mock.patch.dict(drv.CFG, {"vocab_size": vocab}):
                        run(SCENARIOS[name], env, None, patches=patches)
            widest[short] = seen
        self.assertTrue(any(rows >= tokens for rows, tokens, _, _ in widest[False]),
                        "the full run made no [T, vocab] tensor: the check sees nothing")
        verify_multi = [s for s in widest[True] if s[3] and s[1] > s[2]]
        self.assertGreater(len(verify_multi), 0, "no step with verify rows and a prompt")
        for rows, tokens, reqs, _ in widest[True]:
            self.assertLessEqual(rows, 2 * reqs, f"{rows} vocab rows at {tokens} tokens, "
                                                  f"{reqs} requests")


def _has_verify(step) -> bool:
    return any(k == "verify" for k, _, _ in step["segments"])


def _vocab_rows_of(forward, vocab: int, seen: list):
    """``forward`` (the driver's step) that also records, per step, ``(the most rows
    of any vocab-wide tensor an op made, tokens, requests, has a verify row)``."""
    from torch.utils._python_dispatch import TorchDispatchMode

    class Widest(TorchDispatchMode):
        rows = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            for t in (out if isinstance(out, (tuple, list)) else (out,)):
                if torch.is_tensor(t) and t.dim() >= 2 and int(t.shape[-1]) == vocab:
                    Widest.rows = max(Widest.rows, t.numel() // vocab)
            return out

    def step(runner, consumer, order, batch):
        Widest.rows = 0
        with Widest():
            out = forward(runner, consumer, order, batch)
        seen.append((Widest.rows, int(batch["num_tokens"]), len(order),
                     any(r[0] == "verify" for _, r in order)))
        return out
    return step


class GuardTest(unittest.TestCase):

    def test_opt_in_is_off_by_default(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TND_V4_MTP_RAGGED", None)
            self.assertFalse(v4.mtp_ragged_on())
            self.assertFalse(build_runner({}, []).model.spec_ragged)

    def test_merges_mixed_step_still_refuses_mtp(self):
        m = build_runner(MERGED, []).model
        with mock.patch.dict(os.environ, MERGED):
            self.assertFalse(m.merges_mixed_step({"num_tokens": 9000, "num_decodes": 2}))

    def test_a_step_past_the_mega_buffer_is_refused(self):
        m = build_runner(MERGED, []).model
        buf = mock.Mock(max_tokens=16)
        m._mega_ctx = mock.Mock(buffer_for=lambda path: buf)
        m._check_mega_rows(16)
        with self.assertRaisesRegex(ValueError, "does not fit the mega MoE prefill buffer"):
            m._check_mega_rows(17)

    def test_a_verify_row_of_three_tokens_is_refused(self):
        with self.assertRaisesRegex(ValueError, "two rows per sequence"):
            v4._verify_spec_k([0, 3, 8], 2, [0])


def _gpu_ready() -> bool:
    if not torch.cuda.is_available():
        return False
    from tnd.kernels import v4_compress_prefill as cp
    return bool(cp.HAVE_TRITON) and torch.cuda.get_device_capability()[0] >= 8


# The GPU step: A verifies after a reject (the restore), B runs a plain 1-token
# row, C's fresh prompt and D's later chunk ride beside them.
GPU_SC = _sc([
    {"rid": 1, "prompt_len": 20},
    {"rid": 2, "prompt_len": 18, "plain": [1]},
    {"rid": 3, "prompt_len": 30, "arrive": 2},
    {"rid": 4, "prompt_len": 40, "arrive": 1, "chunk": 16}], 3)


@unittest.skipUnless(_gpu_ready(), "needs a CUDA GPU (sm_80+, bf16) with Triton: the fused feeds")
class FusedFeedGpuTest(unittest.TestCase):
    """The two fused paths the merged step reaches, against their torch twins, in
    situ: ONE merged step of the tiny model in bf16 on CUDA from one state, run
    twice -- once with the fused compressor step on the decode-region plan
    (`compressor_step`, with the shadow) and the fused segment feed on the other
    segments (`compressor_feed`), once with both on their torch twins
    (`feed_planned` + `write_planned`, `compressor_feed_torch`). Everything else
    runs the same kernels in both arms. Compared: every arena, shadow row and
    key-coverage bit, the window K/V, the step's returned logits."""

    BF16_TOL = 5e-2
    DEVICE = "cuda"                # a dry run of the harness may set "cpu"

    def _before(self):
        """The runner after steps 0 and 1 (merged on step 1), A's reject flag set."""
        dev = torch.device(self.DEVICE)
        with mock.patch.object(drv.v4, "V4ForCausalLM", _on_cuda(dev)):
            runner = build_runner(MERGED, [])
        runner.device = self.DEVICE
        reqs = [Req(r, i) for i, r in enumerate(GPU_SC["reqs"])]
        with mock.patch.dict(os.environ, MERGED):
            for step in range(2):
                live = [rq for rq in reqs if rq.arrive <= step]
                order, batch = make_batch([(rq, rq.row()) for rq in live])
                drv._fold_step(order, runner.forward(batch, drv.SamplingParams(temperature=0),
                                                     None))
        with torch.inference_mode():          # the flags are inference tensors
            runner.model._spec_reject[reqs[0].slot] = 1
        return runner, reqs

    def _arm(self, runner, reqs, fused: bool):
        from tnd.kernels import v4_compress_prefill as cp
        from tnd.kernels import v4_decode_fused as df
        r = copy.copy(runner)
        r.model = copy.deepcopy(runner.model)
        seen = []
        r.model.register_forward_hook(lambda mod, inp, out: seen.append(out.clone()))
        order, batch = make_batch([(rq, rq.row()) for rq in copy.deepcopy(reqs)])
        self.assertEqual({"verify", "plain", "prefill"}, {k for _, (k, *_ ) in order})
        patches = [mock.patch.object(df, "compressor_step", side_effect=df.compressor_step),
                   mock.patch.object(cp, "compressor_feed", side_effect=cp.compressor_feed),
                   mock.patch.object(V4LayerStack, "prefill_ragged",
                                     side_effect=V4LayerStack.prefill_ragged, autospec=True)]
        if not fused:
            patches += [mock.patch.object(attn_mod, "_fused_ok", lambda *a, **k: False),
                        mock.patch.object(cp, "feed_fused_ok", lambda *a, **k: False)]
        with mock.patch.dict(os.environ, MERGED):
            mocks = [p.start() for p in patches]
            try:
                with torch.inference_mode():     # `r.forward` is bound to the original
                    r._bind_request_slots(batch)     # as `forward` does (per-request HCA rings)
                    r._forward_impl(batch, drv.SamplingParams(temperature=0), None)
            finally:
                for p in reversed(patches):
                    p.stop()
        self.assertEqual(1, mocks[2].call_count, "the step was not one ragged pass")
        launches = mocks[0].call_count + mocks[1].call_count
        return {"logits": seen[-1][_returned_rows(order, batch)].float().cpu(),
                **{k: v.float().cpu() if v.is_floating_point() else v.cpu()
                   for k, v in state(r.model).items()}}, launches

    def test_fused_feed_equals_twin(self):
        runner, reqs = self._before()
        fused, n_fused = self._arm(runner, reqs, fused=True)
        twin, n_twin = self._arm(runner, reqs, fused=False)
        self.assertGreater(n_fused, 0, "the fused arm launched no fused feed")
        self.assertEqual(0, n_twin, "the twin arm launched a fused feed")
        bad = [f"{k}: {why}" for k in twin if k not in ("draft", "reject", "logits")
               for why in [_tensor_diff(fused[k], twin[k], self.BF16_TOL,
                                        exact=twin[k].dtype in (torch.bool, torch.uint8))] if why]
        self.assertEqual([], bad)
        torch.testing.assert_close(fused["logits"], twin["logits"], rtol=self.BF16_TOL,
                                   atol=self.BF16_TOL)


def _on_cuda(dev):
    """`V4ForCausalLM` built in bf16 and moved to ``dev``."""
    real = v4.V4ForCausalLM

    def build(config, **kw):
        kw["dtype"] = torch.bfloat16
        return real(config, **kw).to(dev)
    return build


if __name__ == "__main__":
    unittest.main()
