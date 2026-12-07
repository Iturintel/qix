"""DeepSeek-V4 MTP: verify rows inside the ONE-pass ragged forward give what the
split step gives (phase G of).

TERMS. A *verify row* is one running request's share of a step: its last emitted
token at p+1 and its draft at p+2 (K = 1, ``spec_k = 1``). A *mixed step* holds
verify rows and other rows (a fresh prompt, a later chunk of a long prompt, a
plain 1-token row). The *split step* (`V4ForCausalLM._forward_paged` with the
ragged forward off, ``TND_V4_RAGGED=0``) runs the other rows, then the verify rows
through `_pairs_into` -> `_decode_pairs`. The *merged step* (`_forward_paged` ->
`_forward_ragged` -> `_ragged_spec_rows`, ``TND_V4_RAGGED=1``, the default) runs
every row as one `V4LayerStack.prefill_ragged`; a mixed step takes it by the same
rule as with MTP off.

THE TEST. Each scenario runs twice from the same model and the same requests:
once with the ragged forward off (split) and once on (merged). Every step goes through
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
plan) -- see `FusedFeedGpuTest`, skipped on the CPU; CUDA graphs; the async shift
carry (tests/test_a4_fixup_cpu.py, `RaggedStepCarryTest`).

``PYTHONPATH=python python tests/test_v4_ragged_spec.py``
"""
from __future__ import annotations

import contextlib
import copy
import os
import sys
import types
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
SPLIT = {"TND_V4_RAGGED": "0", "TND_V4_FEED_FUSED": "1"}
MERGED = {**SPLIT, "TND_V4_RAGGED": "1"}


class _Cache:
    num_blocks, block_size = 1 + BLOCKS * MAX_REQS, BS
    _flashinfer_runner = None


class Req(drv.Req):
    """The driver's request with two blocks: ``1 + 2 slot`` and ``2 + 2 slot``.
    ``padded``: the decode steps (by index) it runs as a PADDED row, pad mode's
    decode row without a draft: its token, then a dead position (token 0, position
    0, slot -1)."""

    def __init__(self, spec: dict, slot: int):
        super().__init__(spec, slot)
        self.blocks = [1 + BLOCKS * slot + k for k in range(BLOCKS)]
        self.padded = set(spec.get("padded", []))

    def row(self):
        r = super().row()
        if r[0] != "prefill" and self.n_decode in self.padded:
            return ("padded", [self.out[-1], 0], r[2], 0)
        return r


def _token_arrays(order):
    ids, pos, sm, qsl, si = [], [], [], [0], []
    for rq, (kind, toks, p0, _) in order:
        ps = list(range(p0, p0 + len(toks)))
        sl = [rq.blocks[q // BS] * BS + q % BS for q in ps]
        if kind == "padded":                 # the dead second position
            ps, sl = ps[:1] + [0], sl[:1] + [-1]
        ids += toks
        pos += ps
        sm += sl
        si.append(qsl[-1] if kind == "padded" else qsl[-1] + len(toks) - 1)
        qsl.append(qsl[-1] + len(toks))
    return {"token_ids": np.array(ids, np.int32), "positions": np.array(pos, np.int32),
            "slot_mapping": np.array(sm, np.int32), "query_start_loc": np.array(qsl, np.int32),
            "sample_indices": np.array(si, np.int32), "num_tokens": len(ids)}


def make_batch(rows):
    """The driver's batch (assembler order) with each request's two blocks. A padded
    row sits with the 1-token rows, before the verify rows, and samples its first
    position, as the batch assembler orders and samples it."""
    kind = {id(rq): r for rq, r in rows}
    order, batch = drv.make_batch([(rq, ("plain",) + tuple(r[1:]) if r[0] == "padded" else r)
                                   for rq, r in rows])
    order = [(rq, kind[id(rq)]) for rq, _ in order]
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
    """The rows a step returns: both rows of a verify row, the sampled row of any
    other (its last; a padded row's first)."""
    qsl, si = batch["query_start_loc"], batch["sample_indices"]
    rows = []
    for i, (_, r) in enumerate(order):
        lo, hi = int(qsl[i]), int(qsl[i + 1])
        rows += list(range(lo, hi)) if r[0] == "verify" else [int(si[i])]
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
    # step 2: A's plain 1-token row, B's verify row, C's later chunk (start 24) and
    # D's fresh prompt in one step: every kind of row that needs a draft
    "every_kind": _sc([
        {"rid": 1, "prompt_len": 20, "plain": [1]},
        {"rid": 2, "prompt_len": 18},
        {"rid": 3, "prompt_len": 60, "arrive": 1, "chunk": 24},
        {"rid": 4, "prompt_len": 30, "arrive": 2}], 6),
    # step 2: A's padded row (no draft), B's verify row, C's later chunk and D's
    # prompt; step 3: A verifies the draft its padded row left
    "padded_beside_prompt": _sc([
        {"rid": 1, "prompt_len": 20, "padded": [1]},
        {"rid": 2, "prompt_len": 18},
        {"rid": 3, "prompt_len": 60, "arrive": 1, "chunk": 24},
        {"rid": 4, "prompt_len": 30, "arrive": 2}], 6),
    # step 1: three padded rows (no verify row: nv == 0) beside D's prompt
    "padded_rows_only_beside_prompt": _sc([
        {"rid": 1, "prompt_len": 20, "padded": [0]},
        {"rid": 2, "prompt_len": 18, "padded": [0]},
        {"rid": 3, "prompt_len": 25, "padded": [0]},
        {"rid": 4, "prompt_len": 30, "arrive": 1}], 4),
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


class OneMtpPassTest(unittest.TestCase):
    """E2 of the ragged forward runs the MTP block ONCE
    (`_mtp_one_pass`), over every row that needs a draft, where it ran it once per kind
    of decode row and once per prompt or chunk segment before."""

    def test_one_mtp_call_per_ragged_forward(self):
        """A counter on `V4MTPBlock.decode_rows`: every ragged forward of the run makes
        exactly one call, the one that holds a 1-token row, a verify row, a later chunk
        and a fresh prompt included (four calls before E2). The run equals the per-kind
        road's (split) exactly where `differences` is exact and to ``TOL`` elsewhere:
        logits, accept counts, emitted tokens, the draft store (seeded drafts included),
        reject flags, arenas and the MTP window."""
        from tnd.models.deepseek_v4_mtp import V4MTPBlock
        calls, forwards = [], []
        real_rows, real_fwd = V4MTPBlock.decode_rows, v4.V4ForCausalLM._forward_ragged

        def decode_rows(blk, *a, **kw):
            calls.append(1)
            return real_rows(blk, *a, **kw)

        def forward_ragged(self, *a, **kw):
            qsl, n_seqs, n0 = a[4], a[5], len(calls)
            out = real_fwd(self, *a, **kw)
            spec_k = (kw.get("spec") or (None, None))[1] or [0] * n_seqs
            forwards.append((sorted(v4._segment_kind(int(qsl[i + 1]) - int(qsl[i]), spec_k[i])
                                    for i in range(n_seqs)), len(calls) - n0))
            return out
        sc = SCENARIOS["every_kind"]
        merged = run(sc, MERGED, None, patches=[
            mock.patch.object(V4MTPBlock, "decode_rows", decode_rows),
            mock.patch.object(v4.V4ForCausalLM, "_forward_ragged", forward_ragged)])
        self.assertEqual([], differences(runs("every_kind")[0], merged))
        self.assertTrue(forwards, "no ragged forward ran")
        self.assertEqual([1] * len(forwards), [n for _, n in forwards], forwards)
        self.assertIn(["plain", "seeded", "seeded", "verify"], [k for k, _ in forwards])


class PaddedRowTest(unittest.TestCase):
    """E2 of a step with a padded row takes the ragged
    forward on one GPU, which leaves the dead position out and runs the padded row as
    a 1-token decode segment (`_forward_ragged`)."""

    def test_a_padded_row_rides_the_ragged_forward(self):
        """A padded row beside a verify row, a later chunk and a prompt: the merged
        step is one ragged pass (the per-kind road runs it through `_pairs_into`), and
        every sequence's result equals the per-kind road's, in the compact layout
        (`sampled_rows_only`) and the full one: sampled logits, emitted tokens, accept
        counts, the draft store (the padded row's draft included, which the next step
        verifies), reject flags, arenas and windows."""
        sc = SCENARIOS["padded_beside_prompt"]
        for short in (True, False):
            with self.subTest(short=short):
                on = [mock.patch.object(v4.V4ForCausalLM, "sampled_rows_only", short)]
                split, merged = run(sc, SPLIT, None, patches=on), run(sc, MERGED, None, patches=on)
                self.assertEqual([], differences(split, merged))
                i = next(i for i, s in enumerate(merged)
                         if _mixed(s) and any(k == "padded" for k, _, _ in s["segments"]))
                self.assertEqual((0, 1), (split[i]["ragged"], merged[i]["ragged"]))
                self.assertEqual(short, merged[i]["short"])
                self.assertIn("verify", [r[1] for r in merged[i + 1]["rows"] if r[0] == 1])

    def test_padded_rows_without_a_verify_row_ride_the_ragged_forward(self):
        """Three padded rows and no verify row (``nv == 0``) beside a prompt, in the
        compact layout: one ragged pass, every sequence equal to the per-kind road."""
        sc = SCENARIOS["padded_rows_only_beside_prompt"]
        on = [mock.patch.object(v4.V4ForCausalLM, "sampled_rows_only", True)]
        split, merged = run(sc, SPLIT, None, patches=on), run(sc, MERGED, None, patches=on)
        self.assertEqual([], differences(split, merged))
        self.assertEqual(["padded"] * 3 + ["prefill"], [k for k, _, _ in merged[1]["segments"]])
        self.assertEqual((0, 1, True), (split[1]["ragged"], merged[1]["ragged"], merged[1]["short"]))


#: Where the MTP block's FFN is called from, and whether that call must be marked
#: prompt-side (`deepseek_v4_mega.prompt_side`: Mega MoE's prompt buffer P on one GPU).
_MTP_SITES = {"_mtp_prefill_from": True, "_mtp_eager_draft": True, "_mtp_chunk_captured": True,
              "_mtp_one_pass": True, "_draft_after_stack": False}


class PromptSideMarkTest(unittest.TestCase):
    """M1d of every MTP call made from a prompt-side forward
    runs inside `prompt_side`, so with Mega MoE on it takes buffer P, and the verify and
    plain decode steps' call runs outside it (buffer D). Without the mark a prefill or chunk
    graph would record D. Here no FFN is converted: the mark is recorded, not the buffer
    (the buffer choice itself is `tests/test_v4_mega_ffn.py` `BufferChoiceTest`)."""

    def _calls(self, env) -> set:
        """``{(site, marked)}`` for every MTP FFN call of the ``every_kind`` scenario
        under ``env``; ``site`` the innermost of `_MTP_SITES` on the stack."""
        from tnd.models import deepseek_v4_stack as stack_mod
        from tnd.models.deepseek_v4_moe import V4MoE
        site, depth, marked_for, seen = [], [0], [], set()

        @contextlib.contextmanager
        def mark(moe):
            marked_for.append(moe)
            depth[0] += 1
            try:
                yield
            finally:
                depth[0] -= 1

        def entered(cls, name):
            real = getattr(cls, name)

            def call(self, *a, **kw):
                site.append(name)
                try:
                    return real(self, *a, **kw)
                finally:
                    site.pop()
            return mock.patch.object(cls, name, call)
        real_forward = V4MoE.forward

        def forward(moe, *a, **kw):
            if site:                        # inside a site only the MTP block runs its FFN
                seen.add((site[-1], depth[0] > 0, id(moe)))
            return real_forward(moe, *a, **kw)
        patches = [mock.patch.object(stack_mod, "prompt_side", mark),
                   mock.patch.object(v4, "prompt_side", mark),
                   mock.patch.object(V4MoE, "forward", forward)]
        patches += [entered(V4LayerStack, n) for n in
                    ("_mtp_prefill_from", "_mtp_eager_draft", "_mtp_chunk_captured")]
        patches += [entered(v4.V4ForCausalLM, n) for n in ("_mtp_one_pass", "_draft_after_stack")]
        run(SCENARIOS["every_kind"], env, None, patches=patches)
        ffns = {f for *_, f in seen}
        self.assertEqual(1, len(ffns), "one FFN, the MTP block's, runs inside the sites")
        self.assertTrue(all(id(m) in ffns for m in marked_for), "the mark names the MTP FFN")
        return {(s, m) for s, m, _ in seen}

    def test_prompt_side_calls_are_marked_and_decode_side_calls_are_not(self):
        """Per-kind road with the chunk's prefill road (first chunk, later chunk, verify
        and plain decode steps), with the chunk's decode road (later chunk), and the
        ragged forward (its one pass). `_mtp_chunk_captured` runs only inside a chunk
        graph's capture, which the CPU does not make."""
        for env, must in ((SPLIT, {"_mtp_prefill_from", "_mtp_eager_draft", "_draft_after_stack"}),
                          ({**SPLIT, "TND_V4_CHUNK_ROAD": "decode"}, {"_mtp_eager_draft"}),
                          (MERGED, {"_mtp_one_pass"})):
            got = self._calls(env)
            for s, want in _MTP_SITES.items():
                self.assertNotIn((s, not want), got, f"{s}: marked={not want} ({env})")
            self.assertLessEqual(must, {s for s, _ in got}, f"sites not reached ({env})")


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

    def test_merges_mixed_step_follows_the_mtp_off_rule(self):
        """Under MTP the runner's merge line is the MTP-off one: from 4,096 prefill
        tokens, counted past the decode region's tokens (two per verify row). The
        load-time price holds pairs, so the route chooser is free under MTP too."""
        m = build_runner(MERGED, []).model
        self.assertTrue(m.spec_active)
        pairs = {"num_decodes": 2, "num_spec_rows": 2, "num_decode_tokens": 4}
        with mock.patch.dict(os.environ, MERGED):
            self.assertTrue(m.merges_mixed_step({"num_tokens": 9000, "num_decodes": 2}))
            self.assertTrue(m.merges_mixed_step(dict(pairs, num_tokens=4 + 4096)))
            self.assertFalse(m.merges_mixed_step(dict(pairs, num_tokens=4 + 4095)))
            self.assertTrue(m.mixed_route_free(dict(pairs, num_tokens=4 + 4096)))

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

    def test_the_one_mtp_pass_plans_its_window_without_a_device_read(self):
        """The ragged step's one MTP pass (`_mtp_one_pass`) plans the MTP block's
        window with no device value read back to the host: no ``int()`` / ``.item()``
        of a tensor while `plan_window` runs, on a merged step with plain and verify
        rows. Its block bound is checked on host ints (`RaggedStep.check_blocks`). Only
        the window plan is watched: on the CPU the MoE's torch reference
        (`grouped_mxfp4_gemm_torch`) reads expert ids, which the GPU kernel does not."""
        from torch.utils._python_dispatch import TorchDispatchMode
        from tnd.models.deepseek_v4_paged_window import V4PagedWindow
        reads, plans, in_pass = [], [], []
        scalar = (torch.ops.aten.item.default, torch.ops.aten._local_scalar_dense.default)

        class Reads(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                if func in scalar:
                    reads.append(func)
                return func(*args, **(kwargs or {}))

        real_pass, real_plan = v4.V4ForCausalLM._mtp_one_pass, V4PagedWindow.plan_window

        def one_pass(self, stream, rows, parts, rg):
            in_pass.append(frozenset(p.kind for p in parts))
            try:
                return real_pass(self, stream, rows, parts, rg)
            finally:
                in_pass[-1] = None

        def plan(self, *a, **kw):
            if not (in_pass and in_pass[-1]):
                return real_plan(self, *a, **kw)
            plans.append(in_pass[-1])
            with Reads():
                return real_plan(self, *a, **kw)
        run(SCENARIOS["verify_plain_and_prompt"], MERGED, None,
            patches=[mock.patch.object(v4.V4ForCausalLM, "_mtp_one_pass", one_pass),
                     mock.patch.object(V4PagedWindow, "plan_window", plan)])
        self.assertTrue(any({"plain", "verify"} <= p for p in plans),
                        f"no pass with both decode kinds: {plans}")
        self.assertEqual([], reads)

    def test_a_verify_row_past_the_table_is_refused_on_the_host(self):
        """A sync verify row whose positions run past its block table, on the real
        merged step (`_forward_ragged` -> `_ragged_spec_rows` -> `prefill_ragged`):
        the step raises the host check's `IndexError` (`RaggedStep.check_blocks`,
        which the one MTP pass calls again before its graph-safe window plan), naming the
        row's last position. Without that check the step would gather past the table
        and fail with torch's own index error, or read another sequence's KV. The
        verify row is moved by ``BLOCKS * BS`` positions in the segment table and on
        the device alike. Not covered: a flagged async row (the carry path), whose
        in-bounds cases `test_a4_fixup_cpu.RaggedStepCarryTest` runs."""
        moved = []
        real = v4.V4ForCausalLM._ragged_spec_rows

        def past(self, rows, segs, out, spec, short=False, **kw):
            spec_k = spec[1] or []
            i = next((i for i, k in enumerate(spec_k) if k), None)
            if i is not None and not moved:
                lo, hi, p = segs[i]
                segs = list(segs)
                segs[i] = (lo, hi, p + BLOCKS * BS)
                pos = rows.positions.clone()
                pos[lo:hi] += BLOCKS * BS
                rows = rows._replace(positions=pos)
                moved.append((p + BLOCKS * BS + hi - lo - 1, int(rows.bt.shape[1])))
            return real(self, rows, segs, out, spec, short, **kw)
        with self.assertRaises(IndexError) as cm:
            run(SCENARIOS["verify_beside_prompt"], MERGED, None,
                patches=[mock.patch.object(v4.V4ForCausalLM, "_ragged_spec_rows", past)])
        self.assertEqual(1, len(moved), "no merged step with a verify row ran")
        last, cols = moved[0]
        self.assertEqual(f"position {last} needs block index {last // BS} but the "
                         f"block-table row has {cols}", str(cm.exception))


# ---- E3b of the MTP convoy step ---------------------
#
# Simulated ranks of an expert-parallel convoy, each its own copy of the tiny model,
# with every MoE layer's exchange (the main layers' and the MTP block's) forced and
# recorded: an EP=1 stand-in for `ep_dispatch` / `ep_combine`, as
# tests/test_ep_v4_lockstep.py records them. CPU only, so the dispatcher transport;
# Mega MoE's buffer choice is not seen here. Pad mode is the model's own predicate
# (`mtp_skips_load_decode_graphs`), True since the last E3b piece: every MoE layer here
# exchanges (`_ep_force_exchange`), and MTP is loaded.

#: The kinds of rank of one MTP convoy step. A request with ``fresh`` arrives in the
#: convoy step; the others ran their prompt (or, with ``chunk``, its first chunk) in one
#: step before it, off the convoy. ``padded: [0]``: its convoy-step row is a padded row.
CONVOY_RANKS = {
    # pairs only: a padded row and a verify row
    "pairs": [{"rid": 1, "prompt_len": 20, "padded": [0]}, {"rid": 2, "prompt_len": 18}],
    "prompt_and_pairs": [{"rid": 1, "prompt_len": 20, "padded": [0]},
                         {"rid": 2, "prompt_len": 18},
                         {"rid": 3, "prompt_len": 7, "fresh": True}],
    # one-token admissions only: the convoy runs one ragged forward of 1-token segments,
    # one GPU the 1-token decode forward (`_decode_paged(groups=1)`)
    "one_token": [{"rid": 1, "prompt_len": 1, "fresh": True},
                  {"rid": 2, "prompt_len": 1, "fresh": True}],
    # a later chunk (start 12) beside pairs
    "chunk_and_pairs": [{"rid": 1, "prompt_len": 20, "padded": [0]},
                        {"rid": 2, "prompt_len": 18},
                        {"rid": 4, "prompt_len": 40, "chunk": 12}],
    "prompt_only": [{"rid": 3, "prompt_len": 7, "fresh": True}],
    "padded_only": [{"rid": 1, "prompt_len": 20, "padded": [0]},
                    {"rid": 2, "prompt_len": 18, "padded": [0]}],
    "verify_only": [{"rid": 1, "prompt_len": 20}, {"rid": 2, "prompt_len": 18}],
    "token_and_padded": [{"rid": 1, "prompt_len": 20, "padded": [0]},
                         {"rid": 5, "prompt_len": 1, "fresh": True}],
    # a resumed one-token admission: its first chunk left one prompt token, so its row is
    # a 1-token prompt row at position 19 (`ConvoyMtpStepTest`, the resumed case)
    "resumed_token": [{"rid": 6, "prompt_len": 20, "chunk": 19}],
    "idle": [],
}

#: The ranks that hold a verify row: their accept is compared with one GPU's.
_VERIFYING = ("pairs", "prompt_and_pairs", "chunk_and_pairs", "verify_only")


class _Wire:
    """`ep_dispatch` / `ep_combine` at EP=1 (every slot stays on this process), logging
    ``(unit, rows)`` per dispatch, by rank. ``live``: the convoy step is running (the
    rank's earlier prompt step is not logged); ``log``: what else the step ran."""

    def __init__(self):
        self.rank, self.live, self.calls, self.log, self._open = "", False, {}, {}, []

    def dispatch(self, d, hidden, ids, w):
        T, k = ids.shape
        if self.live:
            self.calls.setdefault(self.rank, []).append((d.name, T))
        self._open.append((T, k, w.reshape(-1)))
        return (hidden.repeat_interleave(k, 0), w.reshape(-1).clone(),
                ids.reshape(-1).to(torch.int32))

    def combine(self, d, packet):
        T, k, w = self._open.pop()
        return (packet.float() * w.unsqueeze(-1)).reshape(T, k, -1).sum(1).to(torch.bfloat16)

    def note(self, what):
        if self.live:
            self.log.setdefault(self.rank, []).append(what)


def _watching(wire):
    """Patches that log which forward each rank's convoy step runs (`_Wire.note`)."""
    from tnd.models.deepseek_v4_moe import V4MoE
    real = {n: getattr(v4.V4ForCausalLM, n) for n in ("_pairs_into", "_forward_ragged",
                                                      "_decode_paged")}
    real_dummy = V4MoE.ep_dummy_dispatch

    def pairs_into(self, *a, **kw):
        # E4: the convoy step hands the verify forward the group's width (`ep_tokens`), so
        # it may replay the key of T_group / 2 rows; on the CPU it runs eagerly
        wire.note(("verify forward", "at T_group" if kw.get("ep_tokens") else "no group width"))
        return real["_pairs_into"](self, *a, **kw)

    def forward_ragged(self, *a, **kw):
        qsl, n = a[4], a[5]
        spec_k = (kw.get("spec") or (None, None))[1] or [0] * n
        dead = list(kw.get("dead") or ())
        kinds = [v4._segment_kind(int(qsl[i + 1]) - int(qsl[i]) - sum(
            1 for d in dead if int(qsl[i]) <= d < int(qsl[i + 1])), spec_k[i]) for i in range(n)]
        wire.note(("ragged forward", tuple(kinds)))
        return real["_forward_ragged"](self, *a, **kw)

    def decode_paged(self, token_ids, *a, **kw):
        wire.note(("decode forward", int(token_ids.shape[0]), kw.get("groups", 1)))
        return real["_decode_paged"](self, token_ids, *a, **kw)

    def dummy(moe):
        wire.note(("dummy", moe._ep_dispatcher.name))
        return real_dummy(moe)
    return [mock.patch.object(v4.V4ForCausalLM, "_pairs_into", pairs_into),
            mock.patch.object(v4.V4ForCausalLM, "_forward_ragged", forward_ragged),
            mock.patch.object(v4.V4ForCausalLM, "_decode_paged", decode_paged),
            mock.patch.object(V4MoE, "ep_dummy_dispatch", dummy)]


def _convoy_rank(spec, wire):
    """``(runner, order, batch)``: a fresh model whose every MoE layer exchanges
    through ``wire``, its non-fresh requests prefilled off the convoy, and the convoy
    step's rows in the assembler's order (before the convoy's pads)."""
    r = build_runner(MERGED, [])
    stack = r.model.stack
    for name, ffn in [*((f"layer{i}", b.ffn) for i, b in enumerate(stack.blocks)),
                      ("mtp", stack.mtp.ffn)]:
        ffn.attach_ep_dispatcher(types.SimpleNamespace(name=name))
        ffn._ep_force_exchange = True
    reqs = [Req(s, i) for i, s in enumerate(spec)]
    old = [rq for rq, s in zip(reqs, spec) if not s.get("fresh")]
    if old:
        order, batch = make_batch([(rq, rq.row()) for rq in old])
        drv._fold_step(order, r.forward(batch, drv.SamplingParams(temperature=0), None))
    if not reqs:
        return r, [], None
    order, batch = make_batch([(rq, rq.row()) for rq in reqs])
    return r, order, batch


def _with_convoy_pad(batch, T, ep):
    """``batch`` with one prompt-shaped convoy pad row (slot -1, no request) to ``T``
    tokens, as the assembler appends it after every real row, and the convoy's
    agreement ``ep`` (`plan_from_batch`). ``batch`` None: a rank with no real row."""
    if batch is None:
        batch = {k: np.zeros(0, np.int32) for k in (
            "token_ids", "positions", "slot_mapping", "sample_indices", "req_indices",
            "spec_slots", "seq_lens", "spec_k")}
        batch.update(query_start_loc=np.zeros(1, np.int32), num_tokens=0, num_reqs=0,
                     num_decodes=0, num_prefills=0, num_decode_tokens=0, num_spec_rows=0,
                     block_table=np.zeros((0, BLOCKS), np.int32), max_seq_len=1,
                     req_ids=np.zeros(0, np.uint64), ignore_eos=np.zeros(0, np.uint8))
    b, Tr = dict(batch), int(batch["num_tokens"])
    n = T - Tr
    if n > 0:
        b["token_ids"] = np.concatenate([b["token_ids"], np.zeros(n, np.int32)])
        b["positions"] = np.concatenate([b["positions"], np.arange(n, dtype=np.int32)])
        b["slot_mapping"] = np.concatenate([b["slot_mapping"], np.full(n, -1, np.int32)])
        b["sample_indices"] = np.append(b["sample_indices"], T - 1).astype(np.int32)
        b["query_start_loc"] = np.append(b["query_start_loc"], T).astype(np.int32)
        for k, v in (("req_ids", 0), ("req_indices", -1), ("spec_slots", -1),
                     ("ignore_eos", 0), ("seq_lens", n), ("spec_k", 0)):
            b[k] = np.append(b[k], v).astype(b[k].dtype)
        b["block_table"] = np.concatenate([b["block_table"], np.zeros((1, BLOCKS), np.int32)])
        b.update(num_reqs=b["num_reqs"] + 1, num_prefills=b["num_prefills"] + 1)
    b.update(num_tokens=T, ep_lockstep=ep)
    return b


def convoy_step(names, short=False, convoy=True, watch=(), env_patches=(), prefills=True,
                prepare=None, T_group=None):
    """One MTP convoy step over the ranks ``names`` (`CONVOY_RANKS`), pad mode on.
    Returns ``(T_group, wire, {name: record})``; a record holds the rank's model, rows,
    batch, the model's output, its ledger plan expanded to ``[(unit, pad)]`` and the
    ledger's count when the forward returned. ``convoy`` False: each rank's rows run
    as one GPU runs them (no convoy pad, no agreement), the exchanges still logged.
    ``prefills`` False: the agreement says no rank prefills (a round pad mode never makes).
    ``prepare(name, model, T_group)``: called before each rank's convoy forward.
    ``T_group``: the group width, as the convoy rounds it up to a bucket (default: the
    widest rank's tokens)."""
    from tnd import _ep_ops
    from tnd._ep_ledger import LEDGER, ExchangeLedger
    from tnd._ep_runner import plan_from_batch
    wire, out = _Wire(), {}
    on = [mock.patch.object(_ep_ops, "ep_dispatch", wire.dispatch),
          mock.patch.object(_ep_ops, "ep_combine", wire.combine),
          mock.patch.object(v4.V4ForCausalLM, "sampled_rows_only", short),
          *(_watching(wire) if "forwards" in watch else ()), *env_patches]
    with mock.patch.dict(os.environ, MERGED), _started(on):
        ranks = {}
        for name in names:
            wire.rank = name
            ranks[name] = _convoy_rank(CONVOY_RANKS[name], wire)
        T = max(int(b["num_tokens"]) for _, _, b in ranks.values() if b is not None)
        T = T if T_group is None else max(T, int(T_group))
        ep = (T, 3, 1, 1 if prefills else 0)   # T_group; under MTP only it and "prefills" count
        for name, (r, order, batch) in ranks.items():
            b = _with_convoy_pad(batch, T, ep) if convoy else batch
            if b is None:
                continue
            m, seen = r.model, []
            if prepare is not None:
                prepare(name, m, T)
            h = m.register_forward_hook(lambda mod, inp, o: seen.append(o.clone()))
            led = ExchangeLedger()
            led.step_begin(True)
            got = m.ep_exchange_plan(plan_from_batch(b), b) if convoy else None
            if got is not None:
                led.plan(*got)
            wire.rank, wire.live = name, True
            LEDGER.reset()
            LEDGER.step_begin(convoy)
            try:
                res = r.forward(b, drv.SamplingParams(temperature=0), None)
                # the runner closes the step (`LEDGER.complete`); a count that broke or
                # was distrusted leaves its reason
                count = (LEDGER.distrust or LEDGER.why, LEDGER.done, LEDGER.planned,
                         LEDGER.open)
            finally:
                wire.live = False
                h.remove()
                LEDGER.reset()
            out[name] = {"model": m, "order": order, "batch": b, "out": seen[-1],
                         "plan": [(u._ep_dispatcher.name, p) for u, p in led.remaining() or []],
                         "count": count, "result": res,
                         "calls": list(wire.calls.get(name, []))}
    return T, wire, out


def _want_calls(T, m) -> list:
    """The exchange list every rank of an MTP convoy step makes: each main layer once at
    T_group, then the MTP FFN once at ``W_mtp = min(T_group, max_num_seqs)``."""
    w_mtp = min(T, int(m._spec_slot_space))
    return [(f"layer{i}", T) for i in range(len(m.stack.blocks))] + [("mtp", w_mtp)]


def _accept_of(rec) -> tuple:
    """What the runner hands the server for the real rows: each row's emitted tokens and
    finished flag (`drv.rows_of`) and the accept counts."""
    n, res = len(rec["order"]), rec["result"]
    acc = res.get("accepted_counts")
    return (drv.rows_of(res, n)[:n] if n else [],
            None if acc is None else np.asarray(acc)[:n].tolist())


def _same_as_one_gpu(case, names, short, check_accept=()):
    """Each rank of ``names`` on the convoy road against the same rows on one GPU's road:
    the sampled rows' logits to ``TOL`` (short layout: row i is sequence i; full: both
    rows of a verify row, a padded row's live row, the last row of the others), the
    draft store and the reject flags exactly, pad rows zero, the exchange list equal to
    the plan's; for the ranks of ``check_accept`` the accept the runner hands over."""
    T, _, on = convoy_step(names, short=short)
    _, _, off = convoy_step(names, short=short, convoy=False)
    for name in names:
        with case.subTest(rank=name, short=short):
            a, b = on[name], off[name]
            n_real, Tr = len(a["order"]), int(b["batch"]["num_tokens"])
            rows = list(range(n_real)) if short else _returned_rows(a["order"], a["batch"])
            case.assertEqual(a["out"].shape[0],
                             int(a["batch"]["num_reqs" if short else "num_tokens"]))
            case.assertIsNone(_tensor_diff(a["out"][rows], b["out"][rows], TOL, False))
            case.assertEqual(0, int(torch.count_nonzero(a["out"][n_real if short else Tr:])))
            ns = a["model"]._spec_trash_slot
            for k in ("_spec_draft", "_spec_reject"):
                case.assertTrue(torch.equal(getattr(a["model"], k)[:ns],
                                            getattr(b["model"], k)[:ns]), k)
            want = _want_calls(T, a["model"])
            case.assertEqual(want, a["calls"])
            case.assertEqual(want, a["plan"])
            if name in check_accept:
                case.assertEqual(_accept_of(b), _accept_of(a))
                case.assertIsNotNone(_accept_of(a)[1], "no accept counts to compare")


_CONVOY: dict = {}


def convoy(key="step"):
    """The four-rank convoy step with every forward logged, run once per process."""
    if key not in _CONVOY:
        _CONVOY[key] = convoy_step(list(CONVOY_RANKS), watch=("forwards",))
    return _CONVOY[key]


class ConvoyMtpStepTest(unittest.TestCase):
    """E3b of, the model side of the MTP convoy step
    (`V4ForCausalLM._lockstep_mtp_step`), on four simulated ranks of the tiny model:
    pairs only, a prompt beside pairs, one-token admissions only, and no row. CPU only:
    the dispatcher transport, not Mega MoE."""

    def test_every_rank_makes_the_plans_exchanges(self):
        """Each rank's full exchange list of the step, the main layers' and the MTP
        block's (every attached dispatcher, not only `_ep_moes`), is the same on every
        rank: each main layer once at T_group, in layer order, then the MTP FFN once at
        ``W_mtp = min(T_group, max_num_seqs)``. It equals the model's plan for the
        exchange ledger (`ep_exchange_plan`, one pad per unit), and the process ledger
        counted exactly that many exchanges, in its units' order, none left open."""
        T, wire, recs = convoy()
        want = _want_calls(T, recs["pairs"]["model"])
        self.assertLess(want[-1][1], T, "the MTP pad must differ from T_group to be seen")
        for name in CONVOY_RANKS:
            with self.subTest(rank=name):
                self.assertEqual(want, wire.calls[name])
                self.assertEqual(want, recs[name]["plan"])
                self.assertEqual(("", len(want), len(want), False), recs[name]["count"])

    def test_each_rank_runs_one_forward_chosen_by_its_rows(self):
        """The forward follows the rank's kinds of rows, not its token count: pairs
        only, the verify forward at T_group (eager on the CPU: no graph replays there); a
        prompt beside pairs, one ragged forward with
        the padded row as a 1-token segment (its dead position left out), the verify row
        and the prompt; one-token admissions only, one ragged forward of 1-token
        segments, never the 1-token decode forward (`Tr == n_real` sent them there
        before); no row, a dummy on every main layer and then on the MTP FFN."""
        _, wire, recs = convoy()
        n = len(recs["pairs"]["model"].stack.blocks)
        # two pairs: the verify forward's 2 x 2 rows, group-major (`_verify_rows`)
        self.assertEqual([("verify forward", "at T_group"), ("decode forward", 4, 2)],
                         wire.log["pairs"])
        self.assertEqual([("ragged forward", ("plain", "verify", "seeded"))],
                         wire.log["prompt_and_pairs"])
        self.assertEqual([("ragged forward", ("plain", "plain"))], wire.log["one_token"])
        self.assertEqual([("dummy", f"layer{i}") for i in range(n)] + [("dummy", "mtp")],
                         wire.log["idle"])

    def test_a_padded_rows_sampled_row_is_its_live_row(self):
        """Every kind of rank with a real row, on the convoy road, against the same rows
        on one GPU's road (the shortcut's verify forward, the ragged forward, or the
        1-token decode forward that one GPU runs for one-token admissions only), in the
        short layout (`sampled_rows_only`: row i is sequence i) and the full one: a
        padded row samples its LIVE position (its first), a verify row its two, the
        others their last; logits to ``TOL``, the draft store and reject flags exactly,
        the convoy's pad row zeros, and each rank's exchange list the plan's. For the
        ranks with a verify row, the accept the runner hands over (each row's emitted
        tokens and finished flag, the accept counts) is the one GPU's."""
        names = [n for n in CONVOY_RANKS if n not in ("idle", "resumed_token")]
        for short in (True, False):
            _same_as_one_gpu(self, names, short, check_accept=_VERIFYING)

    def test_a_pairs_rank_replays_the_verify_graph_of_half_the_group_width(self):
        """E4: on the convoy road a pairs-only rank replays the verify graph of
        ``T_group / 2`` rows (`_decode_pairs` -> `_verify_ep` -> `_VerifyGraphs.run`), whatever
        its own row count. Only the graph is a stub: its replay runs the forward the
        capture would have recorded on the static buffers, with the ledger's per-exchange
        hooks silent (a replay runs no Python), and the real ledger counts the replay once
        (`replayed`). The routing is the model's own. Against the same step run eagerly:
        the same logits, draft store, reject flags and exchange list, and the process
        ledger complete and trusted."""
        from tnd._ep_ledger import ExchangeLedger
        state = {}

        def prepare(name, m, T):
            if name != "pairs":
                return
            Bb = T // 2
            g = v4._VerifyGraphs([Bb])
            cols, dt = m._bt_like
            # one key per lane the model's own rule can pick for a context in the table
            # (the tiny model's limit is short, so its contexts take a selecting lane)
            lanes = {m._verify_graph_kmax(n)[1] for n in range(1, cols * m._win.block_size)}

            def stub(key):
                buf = g._alloc(m, Bb, torch.zeros(1, cols, dtype=dt))

                def replay():
                    with mock.patch.object(ExchangeLedger, "opened", lambda s, unit=None: None), \
                            mock.patch.object(ExchangeLedger, "closed", lambda s, unit=None: None):
                        out = m._verify_rows(buf["ids0"], buf["pos_g"], buf["sl_g"], buf["bt1"],
                                             0, buf["slots"] if m.spec_slots_available else None,
                                             select_kmax=key[1])
                    buf["logits"], buf["drafts"], buf["accepted"], buf["emitted"] = out
                    state.setdefault("replays", []).append(key)
                g._graphs[key] = types.SimpleNamespace(replay=replay)
                g._buf[key] = buf
                g.ep_pads_at[key] = g.ep_pads(m, Bb)
            for kmax in lanes:
                stub((Bb, kmax))
            m._verify_graphs = g

        # 11 tokens rounded up to the bucket width 12, as the convoy rounds T_group: the
        # pairs rank (2 pairs) replays the key of 6 rows, within the exchange-pad bound 8
        names, width = ["pairs", "prompt_and_pairs"], 12
        replayable = mock.patch.object(v4._VerifyGraphs, "can_replay",
                                       staticmethod(lambda t: True))
        # a selecting replay queues the lane's fault counters to pinned host memory, which
        # needs a GPU; that copy is the graph's side job, not the routing
        no_faults = mock.patch.object(v4.V4ForCausalLM, "_queue_select_faults",
                                      lambda self: None)
        T, wire, graph = convoy_step(names, env_patches=[replayable, no_faults],
                                     prepare=prepare,
                                     watch=("forwards",), T_group=width)
        _, _, eager = convoy_step(names, T_group=width)
        self.assertEqual(width, T)
        self.assertEqual(1, len(state.get("replays", [])), "the verify graph did not replay")
        self.assertEqual(T // 2, state["replays"][0][0])
        self.assertEqual(1, graph["pairs"]["model"]._verify_graphs.replays)
        self.assertGreater(T // 2, len(graph["pairs"]["order"]),
                           "the key must be wider than the rank's own rows to be seen")
        self.assertEqual([("verify forward", "at T_group"), ("decode forward", T, 2)],
                         wire.log["pairs"])
        a, b = graph["pairs"], eager["pairs"]
        self.assertIsNone(_tensor_diff(a["out"], b["out"], TOL, False))
        ns = a["model"]._spec_trash_slot
        for k in ("_spec_draft", "_spec_reject"):
            self.assertTrue(torch.equal(getattr(a["model"], k)[:ns],
                                        getattr(b["model"], k)[:ns]), k)
        want = _want_calls(T, a["model"])
        self.assertEqual(want, a["calls"])
        self.assertEqual(("", len(want), len(want), False), a["count"])

    def test_a_resumed_one_token_admission_rides_the_ragged_forward(self):
        """A one-token admission whose first position is past 0 (a resumed request, or
        a prefix hit that leaves one prompt token; here its first chunk left one token):
        on the convoy road one 1-token segment of the ragged forward at position 19, equal
        to one GPU's 1-token decode forward, in both layouts, beside a pairs-only rank."""
        T, wire, recs = convoy_step(["resumed_token", "pairs"], watch=("forwards",))
        self.assertEqual([("ragged forward", ("plain",))], wire.log["resumed_token"])
        self.assertEqual(19, int(recs["resumed_token"]["batch"]["positions"][0]))
        for short in (True, False):
            _same_as_one_gpu(self, ["resumed_token", "pairs"], short)

    def test_no_host_read_of_the_device_on_the_convoy_road(self):
        """With the model runner's host rows (`takes_host_rows`) no line of the runner
        module reads a tensor back to the host (``.tolist()``, ``.item()``, ``int()`` of
        a tensor) while a rank runs the MTP convoy step: the first positions come from
        the host rows (`_first_positions`), the offsets and the verify mask too
        (`forward`). ONLY the lines of `deepseek_v4_runner.py` are watched (the frame
        that makes the read): a read in another module that the road calls (the stack,
        the attention, the MoE) is not seen. On the CPU the MoE's torch reference reads
        expert ids, which the GPU kernel does not. Without the host rows
        the same step reads the positions back, so the watch sees a read when there is
        one."""
        from torch.utils._python_dispatch import TorchDispatchMode
        scalar = (torch.ops.aten.item.default, torch.ops.aten._local_scalar_dense.default)

        def reads(host_rows: bool) -> set:
            seen = set()

            def note(frame):
                if frame.f_code.co_filename.endswith("deepseek_v4_runner.py"):
                    seen.add(frame.f_code.co_name)

            class Reads(TorchDispatchMode):
                def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                    if func in scalar:
                        note(sys._getframe(1))
                    return func(*args, **(kwargs or {}))
            real_tolist, real_fwd = torch.Tensor.tolist, v4.V4ForCausalLM.forward

            def tolist(t):
                if watching:
                    note(sys._getframe(1))
                return real_tolist(t)
            watching = []

            def forward(self, *a, **kw):
                if self._ep_plan is None:            # the rank's prompt step, off the convoy
                    return real_fwd(self, *a, **kw)
                watching.append(1)
                try:
                    with Reads():
                        return real_fwd(self, *a, **kw)
                finally:
                    watching.pop()
            patches = [mock.patch.object(torch.Tensor, "tolist", tolist),
                       mock.patch.object(v4.V4ForCausalLM, "forward", forward)]
            if not host_rows:
                patches.append(mock.patch.object(v4.V4ForCausalLM, "takes_host_rows", False))
            convoy_step(["pairs", "prompt_and_pairs", "one_token"], env_patches=patches)
            return seen
        self.assertEqual(set(), reads(True))
        self.assertIn("_first_positions", reads(False))


def _group_of(*peers):
    """An ``exchange`` for `tnd._ep_load_agree`, seen from rank 0 of a group: this rank's
    int32 tensor, then one tensor per peer, each peer's next value taken from ``peers``
    (one list per call). ``peers`` empty: every peer sends what this rank sends."""
    calls = iter(peers)

    def exchange(t):
        vals = next(calls, None)
        rows = [t] + ([torch.tensor([v], dtype=t.dtype) for v in vals] if vals else [t])
        return torch.stack(rows)
    return exchange


class _Ranks:
    """An in-process EP group of ``world`` ranks for `tnd._ep_load_agree`: ``exchange_for(r)``
    returns every rank's int32 tensor in rank order once every rank has sent, like the
    dispatcher's byte all-to-all; ``run(fn)`` calls ``fn(rank)`` on one thread per rank and
    returns each rank's result or exception (both ranks' views, not rank 0's alone)."""

    def __init__(self, world=2):
        import threading
        self.world, self.slots = world, [None] * world
        self.barrier = threading.Barrier(world, timeout=20)
        self.sent = [[] for _ in range(world)]

    def exchange_for(self, rank):
        def exchange(t):
            self.sent[rank].append(t.tolist())
            self.slots[rank] = t.clone()
            self.barrier.wait()
            out = torch.stack(self.slots)
            self.barrier.wait()
            return out
        return exchange

    def run(self, fn):
        import threading
        got = [None] * self.world

        def body(r):
            try:
                got[r] = fn(r)
            except BaseException as e:  # noqa: BLE001 -- the test reads it
                got[r] = e
        ts = [threading.Thread(target=body, args=(r,)) for r in range(self.world)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(timeout=30)
        assert not any(t.is_alive() for t in ts), "a rank hung in a collective"
        return got


class ConvoyMtpStartTest(unittest.TestCase):
    """The last E3b piece of and its review, at start: what the
    EP ranks agree at load, before any forward (the MTP block, --mtp-speculative, the
    ragged forward, the exchange-pad bound), and the refusals that then fire on every rank
    together. CPU only; the exchanges are in-process stand-ins."""

    def test_the_ranks_agree_the_smallest_exchange_pad_bound_and_neither_stops(self):
        """Defect 1 of the review. Two ranks whose pre-load max_num_seqs differ (64, 32)
        agree the smaller as the bound of their exchange pads, both of them, and neither
        stops; each keeps its own slot space. A model without an exchange pad
        (`set_ep_pad_bound`) makes no exchange; no peer (`runner_exchange` None): none."""
        from tnd import _ep_load_agree as la
        from tnd.model_runner import GenerationModelRunner as GMR
        ranks = _Ranks(2)
        models = [types.SimpleNamespace(bound=None) for _ in range(2)]
        for m in models:
            m.set_ep_pad_bound = (lambda n, m=m: setattr(m, "bound", n))
        runners = [types.SimpleNamespace(device="cpu", max_batch_size=n, model=m,
                                         _ex=ranks.exchange_for(r))
                   for r, (n, m) in enumerate(zip((64, 32), models))]
        with mock.patch.object(la, "runner_exchange", lambda r: r._ex):
            got = ranks.run(lambda r: GMR._agree_ep_start(runners[r]))
        self.assertEqual([None, None], got)
        self.assertEqual([32, 32], [m.bound for m in models])
        self.assertEqual([64, 32], [r.max_batch_size for r in runners])

        def never(r):
            raise AssertionError("a model without an exchange pad exchanged")
        plain = types.SimpleNamespace(device="cpu", max_batch_size=64,
                                      model=types.SimpleNamespace())
        with mock.patch.object(la, "runner_exchange", never):
            GMR._agree_ep_start(plain)
        lone = types.SimpleNamespace(device="cpu", max_batch_size=64, model=models[0])
        with mock.patch.object(la, "runner_exchange", lambda r: None):
            GMR._agree_ep_start(lone)
        # the model reads the agreed bound for its exchange pads only
        m = object.__new__(v4.V4ForCausalLM)
        object.__setattr__(m, "_spec_slot_space", 64)
        object.__setattr__(m, "_ep_pad_bound", 32)
        self.assertEqual(32, m._decode_pad(4096))
        self.assertEqual(8, m._decode_pad(8))
        object.__setattr__(m, "_ep_pad_bound", 0)
        self.assertEqual(64, m._decode_pad(4096))
        # after the load, with the MTP block built, the bound drops to the engine's agreed
        # max_num_seqs when smaller; MTP off it stays (a lower pad may miss a graph bucket)
        from tnd import serve
        mdl = types.SimpleNamespace(_ep_pad_bound=32, spec_active=True)
        mdl.set_ep_pad_bound = lambda n: setattr(mdl, "_ep_pad_bound", n)
        for engine, want in ((64, 32), (16, 16)):
            serve.tighten_ep_pad_bound(types.SimpleNamespace(model=mdl), engine)
            self.assertEqual(want, mdl._ep_pad_bound)
        plain = types.SimpleNamespace(_ep_pad_bound=32, spec_active=False)
        plain.set_ep_pad_bound = lambda n: setattr(plain, "_ep_pad_bound", n)
        serve.tighten_ep_pad_bound(types.SimpleNamespace(model=plain), 16)
        self.assertEqual(32, plain._ep_pad_bound)
        unagreed = types.SimpleNamespace(_ep_pad_bound=0, set_ep_pad_bound=None)
        serve.tighten_ep_pad_bound(types.SimpleNamespace(model=unagreed), 8)
        self.assertEqual(0, unagreed._ep_pad_bound)

    def test_the_engine_never_admits_more_sequences_than_the_mtp_exchange_carries(self):
        """Confirmation review, defect 1. With the MTP block built, the engine's
        max_num_seqs (here 1,024: auto, no graph captured) is capped at the agreed
        exchange-pad bound, so no rank holds more live rows than ``W_mtp``. MTP off, a
        value under the bound, or no agreed bound (no EP peers): unchanged."""
        from tnd import serve
        cap = serve.cap_ep_max_num_seqs
        ns = types.SimpleNamespace
        self.assertEqual(64, cap(ns(model=ns(_ep_pad_bound=64, spec_active=True)), 1024))
        self.assertEqual(32, cap(ns(model=ns(_ep_pad_bound=64, spec_active=True)), 32))
        self.assertEqual(1024, cap(ns(model=ns(_ep_pad_bound=64, spec_active=False)), 1024))
        self.assertEqual(1024, cap(ns(model=ns(_ep_pad_bound=0, spec_active=True)), 1024))
        self.assertEqual(1024, cap(ns(model=None), 1024))

    def test_the_mtp_convoy_step_refuses_the_ragged_forward_off(self):
        """Item 3, the model's own guard (for a caller past the start-up agreement): an
        MTP convoy step with the ragged forward off raises before any forward runs."""
        ran = []
        with self.assertRaisesRegex(RuntimeError, "MTP convoy step needs the ragged forward"):
            convoy_step(["pairs"], env_patches=[
                mock.patch.dict(os.environ, {"TND_V4_RAGGED": "0"}),
                mock.patch.object(v4.V4ForCausalLM, "_pairs_into",
                                  lambda *a, **kw: ran.append(1))])
        self.assertEqual([], ran)

    def _start(self, per_rank, entry="serve", slots=(64, 64)):
        """`GenerationModelRunner._agree_ep_start` on two simulated ranks, each on its own
        thread, each with its own settings ``(built, requested, ragged_off)``. REAL: the
        method, `agree_settings`, `agree_min`, `mtp_under_ep_refusal`, the order of the
        two exchanges. FAKED: the runner and the model (namespaces holding what the method
        reads; the model's ``forward`` raises if anything calls it), the dispatcher's byte
        all-to-all (`_Ranks`), each rank's ragged-forward reading (`ragged_off_by`, per
        thread, since threads share one environment) and the EP world (2). Returns each
        rank's result or exception, the exchanges each sent, and each model."""
        import threading
        from tnd import _ep_load_agree as la
        from tnd import config as cfg
        from tnd.model_runner import GenerationModelRunner as GMR
        ranks = _Ranks(2)
        off = {}

        def no_forward(*a, **kw):
            raise AssertionError("a forward ran before the start-up agreement")
        models, runners = [], []
        for r, (built, requested, ragged_off) in enumerate(per_rank):
            m = types.SimpleNamespace(spec_active=built, bound=None, forward=no_forward)
            m.set_ep_pad_bound = (lambda n, m=m: setattr(m, "bound", n))
            models.append(m)
            runners.append(types.SimpleNamespace(
                device="cpu", max_batch_size=slots[r], model=m, _ex=ranks.exchange_for(r),
                _mtp_entry=entry, _mtp_requested=requested))
            off[f"rank{r}"] = ragged_off

        def run(r):
            threading.current_thread().name = f"rank{r}"
            return GMR._agree_ep_start(runners[r])
        with mock.patch.object(la, "runner_exchange", lambda rr: rr._ex), \
                mock.patch.object(cfg, "ep_world_size", lambda: 2), \
                mock.patch.object(v4, "ragged_off_by",
                                  lambda: off[threading.current_thread().name]):
            got = ranks.run(run)
        return got, ranks.sent, models

    def test_the_ranks_agree_what_they_built_before_any_forward_and_stop_together(self):
        """Review defect 2. Both ranks' views. Equal settings: both agree, then the pad
        bound (two exchanges each). MTP on against off, and the ragged forward on against
        off with MTP: BOTH ranks raise the same agreement error after ONE exchange, before
        the pad bound and before any forward. The ragged forward is not agreed with MTP off
        (MTP-off V4 groups are not stopped by it)."""
        on, off_r = (True, True, None), (True, True, "TND_V4_RAGGED='0'")
        got, sent, models = self._start([on, on])
        self.assertEqual([None, None], got)
        self.assertEqual([2, 2], [len(s) for s in sent])
        self.assertEqual([64, 64], [m.bound for m in models])
        for per_rank, named in (([on, (False, False, None)], "DeepSeek-V4 MTP block"),
                                ([on, off_r], "the ragged forward")):
            got, sent, models = self._start(per_rank)
            for r in (0, 1):
                with self.subTest(case=named, rank=r):
                    self.assertIsInstance(got[r], RuntimeError)
                    self.assertIn("EP load agreement: the ranks disagree on", str(got[r]))
                    self.assertIn(named, str(got[r]))
                    self.assertIn("rank 0: 1, rank 1: 0", str(got[r]))
                    self.assertEqual(1, len(sent[r]), "the pad bound came after the error")
                    self.assertIsNone(models[r].bound)
            self.assertEqual(str(got[0]), str(got[1]))
        got, _, _ = self._start([(False, False, None), (False, False, "TND_V4_RAGGED='0'")])
        self.assertEqual([None, None], got)

    def test_unequal_slot_spaces_stop_every_rank_only_with_the_mtp_block_built(self):
        """Confirmation review, defect 2. Pre-load max_num_seqs 64 against 32: with the MTP
        block built on both, BOTH ranks raise the same error naming the slot space after
        ONE exchange, before the pad bound. Without the block, both agree the smaller as
        the pad bound and neither stops (MTP-off groups untouched)."""
        on = (True, True, None)
        got, sent, models = self._start([on, on], slots=(64, 32))
        for r in (0, 1):
            self.assertIsInstance(got[r], RuntimeError)
            self.assertIn("the pre-load max_num_seqs", str(got[r]))
            self.assertIn("rank 0: 64, rank 1: 32", str(got[r]))
            self.assertEqual(1, len(sent[r]))
            self.assertIsNone(models[r].bound)
        self.assertEqual(str(got[0]), str(got[1]))
        off = (False, False, None)
        got, sent, models = self._start([off, off], slots=(64, 32))
        self.assertEqual([None, None], got)
        self.assertEqual([32, 32], [m.bound for m in models])
        self.assertEqual([4, 4], [len(s[0]) for s in sent])

    def test_mtp_without_a_convoy_road_stops_every_rank_after_the_agreement(self):
        """Review defect 2 (and items 3, 4). With the values agreed, a refusal fires on
        every rank at the same point: the ragged forward off on every rank with
        --mtp-speculative on; a bare TND_V4_MTP=1 on every rank without the flag; the LLM
        API with the block built. One exchange each, no pad bound, no forward."""
        cases = [((True, True, "TND_V4_FEED_FUSED='0'"), "serve",
                  "TND_V4_FEED_FUSED='0' turns it off"),
                 ((True, False, None), "serve", "the variable belongs to DeepSeek-V4's MTP"),
                 ((True, True, None), "llm", "the LLM API runs no EP convoy")]
        for settings, entry, said in cases:
            got, sent, models = self._start([settings, settings], entry=entry)
            for r in (0, 1):
                with self.subTest(said=said, rank=r):
                    self.assertIsInstance(got[r], RuntimeError)
                    self.assertIn(said, str(got[r]))
                    self.assertEqual(1, len(sent[r]))
                    self.assertIsNone(models[r].bound)

    def test_the_agreement_comes_before_any_forward_of_the_load(self):
        """The call order of the real `GenerationModelRunner.__init__`: the start-up
        agreement right after the dispatcher attaches, before the expert-load counter, the
        memory probe and the graph setup, which run the load's first forwards. REAL: the
        constructor body. FAKED (each records its name): the base load, which builds no
        model, and every step the constructor calls; the model's ``forward``."""
        from tnd import model_runner as mr
        calls = []

        def rec(name, ret=None):
            return lambda *a, **kw: (calls.append(name), ret)[1]

        def base(self, **kw):
            self.model = types.SimpleNamespace(forward=rec("forward"))
            self.config, self._kv_probe_pending = None, True
        GMR = mr.GenerationModelRunner
        steps = ["_declare_slot_space", "_agree_ep_start", "_measure_memory",
                 "_register_kv_for_rdma", "_setup_graphs"]
        with mock.patch.object(mr.BaseModelRunner, "__init__", base),                 mock.patch.object(mr, "Sampler", rec("Sampler")),                 mock.patch.object(mr, "maybe_attach_ep_dispatcher", rec("dispatcher")),                 mock.patch.object(mr, "maybe_attach_expert_load", rec("expert_load")),                 mock.patch.object(mr, "maybe_attach_tp_group", rec("tp_group")),                 mock.patch.multiple(GMR, **{n: rec(n) for n in steps}):
            GMR("stub")
        self.assertEqual(["Sampler", "_declare_slot_space", "dispatcher", "_agree_ep_start",
                          "expert_load", "tp_group", "_measure_memory",
                          "_register_kv_for_rdma", "_setup_graphs"], calls)

    def test_the_refusal_reads_the_same_ragged_flag_as_the_model(self):
        """Item 5. `ragged_on` and `ragged_off_by` are one reading."""
        from tnd.config import mtp_under_ep_refusal as why
        for env in ({}, {"TND_V4_RAGGED": "0"}, {"TND_V4_FEED_FUSED": "0"},
                    {"TND_V4_RAGGED": "0", "TND_V4_FEED_FUSED": "0"}, {"TND_V4_RAGGED": "1"}):
            with mock.patch.dict(os.environ, env, clear=False):
                for k in ("TND_V4_RAGGED", "TND_V4_FEED_FUSED"):
                    if k not in env:
                        os.environ.pop(k, None)
                self.assertEqual(v4.ragged_on(), v4.ragged_off_by() is None, env)
        self.assertIsNone(why("serve", True, 1, True, "TND_V4_RAGGED='0'"))
        self.assertIsNone(why("serve", False, 2, False, None))
        self.assertIsNone(why("serve", True, 2, True, None))
        self.assertIsNone(why("llm", True, 2, False, None))

    def test_an_mtp_convoy_model_without_pad_mode_stops_at_start(self):
        """Review defect 3. Under the EP convoy, a model that runs the MTP convoy step on a
        server that cannot turn pad mode on stops before serving (`mtp_pad_mode_refusal`,
        whose inputs are the same on every rank). Pad mode on, no convoy, or a model
        without the step: nothing."""
        from tnd import serve
        with self.assertRaisesRegex(SystemExit, "needs the assembler's pad mode"):
            serve.mtp_pad_mode_refusal(True, True, False)
        for args in ((True, True, True), (False, True, False), (True, False, False)):
            serve.mtp_pad_mode_refusal(*args)

    def test_the_llm_api_hands_its_mtp_request_to_the_runner(self):
        """Item 5. `tnd.LLM` passes ``mtp_entry="llm"`` and its ``mtp_speculative`` to the
        model runner, whose start-up agreement refuses MTP under EP. REAL: `LLM.__init__`
        up to the runner. FAKED: the tokenizer and the runner (which stops the
        constructor); the model is a local config.json only."""
        import json
        import tempfile
        try:
            import transformers  # noqa: F401
        except ImportError:
            # this PC has no transformers: a stand-in with the two config readers LLM calls
            fake = types.ModuleType("transformers")

            class PretrainedConfig:
                @staticmethod
                def get_config_dict(path, **kw):
                    with open(os.path.join(path, "config.json")) as f:
                        return json.load(f), {}

            class AutoConfig:
                @staticmethod
                def from_pretrained(path, **kw):
                    return types.SimpleNamespace(**PretrainedConfig.get_config_dict(path)[0])
            fake.PretrainedConfig, fake.AutoConfig = PretrainedConfig, AutoConfig
            sys.modules["transformers"] = fake
            self.addCleanup(sys.modules.pop, "transformers", None)
            self.addCleanup(sys.modules.pop, "tnd.llm", None)     # it bound the stand-in
        from tnd import llm as llm_mod

        class Stop(Exception):
            pass
        seen = {}

        def runner(**kw):
            seen.update(kw)
            raise Stop
        tok = types.SimpleNamespace(vocab_size=100, eos_token_id=2)
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "config.json"), "w") as f:
                json.dump({"model_type": "llama", "hidden_size": 64, "num_attention_heads": 4,
                           "num_hidden_layers": 1, "intermediate_size": 128,
                           "vocab_size": 100, "max_position_embeddings": 256}, f)
            with mock.patch.object(llm_mod, "Tokenizer", lambda *a, **k: tok), \
                    mock.patch.object(llm_mod, "GenerationModelRunner", runner), \
                    mock.patch("tnd.config.set_mtp_env", lambda *a, **k: None), \
                    self.assertRaises(Stop):
                llm_mod.LLM(d, device="cpu", mtp_speculative=True)
        self.assertEqual("llm", seen["mtp_entry"])
        self.assertTrue(seen["mtp_requested"])


class ConvoyMtpSwitchTest(unittest.TestCase):
    """The switch of the last E3b piece: with MTP loaded and the MoE layers exchanging,
    the model's own pad-mode predicate holds (no patch; `ConvoyMtpStepTest` runs on it),
    and what is only safe with it on."""

    def test_under_ep_a_pair_never_replays_or_captures_a_verify_graph(self):
        """Item 7. Off the convoy (no agreement: the startup probe's road), a step of
        pairs takes `forward`'s decode-only shortcut to `_decode_pairs` without
        ``eager``. Under EP it still runs `_verify_rows` eagerly: the verify bank here
        would replay (or capture) any bucket if asked, and is never asked."""
        class Bank:
            families: dict = {}

            def can_replay(self, t):
                return True

            def bucket_for(self, B):
                return B

            def run(self, *a, **kw):
                raise AssertionError("a verify graph replayed or captured under EP")
        asked = []
        real = v4.V4ForCausalLM._decode_pairs

        def watch(self, *a, **kw):
            asked.append(bool(kw.get("eager")))
            return real(self, *a, **kw)
        _, _, recs = convoy_step(["verify_only", "padded_only"], convoy=False, env_patches=[
            mock.patch.object(v4.V4ForCausalLM, "_verify_graphs", Bank(), create=True),
            mock.patch.object(v4.V4ForCausalLM, "_decode_pairs", watch)])
        self.assertEqual([False, False], asked, "the shortcut does not ask for eager")
        for rec in recs.values():
            self.assertTrue(rec["model"].mtp_skips_load_decode_graphs())

    def test_a_convoy_round_where_no_rank_prefills_stops_before_any_exchange(self):
        """Item 7. Under pad mode every pair is prefill-class, so a convoy round with a
        real row and no prefill is not reachable. If the agreement said so anyway, a rank
        of pairs (the decode-only shortcut) and an idle rank (its prompt-shaped pad takes
        it to the MTP convoy step) both raise, before any forward or dummy exchange."""
        from tnd.models.deepseek_v4_moe import V4MoE
        for names, where in ((["verify_only"], "_verify_only_step"),
                             (["idle", "verify_only"], "ep_dummy_dispatch")):
            with self.subTest(ranks=names):
                ran = []
                owner = V4MoE if where == "ep_dummy_dispatch" else v4.V4ForCausalLM
                with self.assertRaisesRegex(RuntimeError, "where no rank prefills"):
                    convoy_step(names, prefills=False, env_patches=[
                        mock.patch.object(owner, where,
                                          lambda *a, **kw: ran.append(1))])
                self.assertEqual([], ran)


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
