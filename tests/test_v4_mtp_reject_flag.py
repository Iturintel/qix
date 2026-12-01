"""DeepSeek-V4 MTP: the compressor's rollback flag must agree with what the host
committed (two holes, H1 and H2, of the 2026-11-13 read).

TERMS. A *verify row* is a running request's share of an MTP step: its last
token at p and a draft at p+1. The compressors' open accumulators cannot be
un-updated, so group 0 of every step (the committed token) stores its
post-update state in a per-slot SHADOW, and when the previous step's draft was
rejected (`_spec_reject[slot]` = 1) group 0 of the next step loads the shadow
instead of the arena (`V4PagedCompressor.carry_planned`). A *slot* is the
request's index into that state, handed out by the C++ scheduler and reused
last-in first-out.

H1 -- THE FLAG SURVIVES SLOT REUSE. Request A ends on a rejected draft: its
slot's flag stays 1. Request B takes the slot; its prompt is 129 tokens and the
first 128 are a prefix-cache hit (another request's cold prefill wrote block 3),
so B's first row is ONE token at position 128, which the model runs as a decode
row: group 0 crosses into B's own block and, with the flag set, carries A's
shadow instead of the cached block's ring. Entry 32 (ratio 4, positions
128..131, block 5 offset 0) is then built from A's state.

H2 -- THE HOST COMMITS FEWER TOKENS THAN THE DEVICE ACCEPTED. The draft is
accepted on the device (flag 0, the arena has absorbed both rows), the serve
path cuts the row at an EOS (`speculative.cut_verify_rows_at_eos`) and the
request keeps running (`min_tokens`, serve_loop.cpp). The next row re-feeds the
committed token at p+1: group 0 absorbs it a second time.

Each reproduction compares two arms that feed the model the same committed
tokens: the hole (current behaviour) and a reference where the flag holds what
the host committed. The reference for H1 clears the flag; for H2 it is the same
step with the draft forced wrong (the device rejects, the next step restores the
shadow), and the next step's draft is pinned to the same token in both arms.

    PYTHONPATH=python python tests/test_v4_mtp_reject_flag.py
"""
from __future__ import annotations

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

import test_v4_mtp_prefill_graphs as G  # noqa: E402

BS = G.BS
ENV = {**G.ENV, **G.GEMV}


def step(m, rows):
    """One forward. ``rows``: dicts ``slot, blocks, toks, p0`` and ``kind`` in
    ``plain`` (a 1-token decode row), ``verify`` (decode region, two tokens) or
    ``prefill`` (the prefill region: an admitted row), in the assembler's order
    (plain, verify, prefill). Returns the logits of the rows the step returns."""
    ids, pos, sl, qsl, bt = [], [], [], [0], []
    for r in rows:
        ps = list(range(r["p0"], r["p0"] + len(r["toks"])))
        ids += r["toks"]
        pos += ps
        sl += [r["blocks"][p // BS] * BS + p % BS for p in ps]
        qsl.append(qsl[-1] + len(r["toks"]))
        bt.append(r["blocks"])
    n_dec = sum(r["kind"] != "prefill" for r in rows)
    verify = [r["kind"] == "verify" for r in rows]
    kw = {"spec_verify_mask": torch.tensor(verify), "num_verify": sum(verify)} if any(verify) else {}
    with mock.patch.dict(os.environ, ENV):
        out = m(torch.tensor(ids), torch.tensor(pos), kv_cache=G._Cache(),
                slot_mapping=torch.tensor(sl), block_table=torch.tensor(bt, dtype=torch.int32),
                query_start_loc=torch.tensor(qsl), num_decodes=n_dec,
                num_prefills=len(rows) - n_dec,
                max_seq_len=max(r["p0"] + len(r["toks"]) for r in rows),
                spec_slots=torch.tensor([r["slot"] for r in rows], dtype=torch.int32), **kw)
    keep = []
    for i, r in enumerate(rows):
        keep += [qsl[i], qsl[i] + 1] if r["kind"] == "verify" else [qsl[i + 1] - 1]
    return out[keep]


def row(slot, blocks, at, kind):
    """One row: request ``slot`` on ``blocks``, ``at = (tokens, first position)``."""
    toks, p0 = at
    return {"slot": slot, "blocks": blocks, "toks": list(toks), "p0": p0, "kind": kind}


def arena(m, ratio, blocks):
    """The ratio-``ratio`` arena of ``blocks``: entries, rings, and the indexer
    lane's entries (ratio 4 only)."""
    c = m._comps[ratio]
    out = {f"{ratio}.{f}": getattr(c, f)[:, blocks].clone() for f in ("entries", "m", "l", "acc")}
    lane = c.indexer_lane
    if lane is not None:
        out[f"{ratio}.lane"] = lane.entries[:, blocks].clone()
    return out


def worst(a: dict, b: dict) -> dict:
    """The largest |difference| per key (the -inf pattern as a count), 0 where equal."""
    out = {}
    for k in a:
        x, y = a[k].float(), b[k].float()
        fx, fy = torch.isfinite(x), torch.isfinite(y)
        if not torch.equal(fx, fy):
            out[k] = f"-inf pattern differs at {int((fx != fy).sum())}"
            continue
        out[k] = float((x[fx] - y[fx]).abs().max()) if fx.any() else 0.0
    return out


def serve_cut(m, accept, eos, slot=0):
    """The serve path's EOS rule on one verify row's result
    (`serve.finish_verify_rows` through `_step_finisher`, with the runner's
    rollback hook): when the first emitted token is in ``eos`` an accepted row
    is cut to one token. ``accept = (counts, emitted)`` from `take_spec_accept`."""
    from tnd.model_runner import GenerationModelRunner
    from tnd.serve import _step_finisher
    runner = GenerationModelRunner.__new__(GenerationModelRunner)
    runner.model = m
    acc, emitted = accept
    out = {"req_ids": np.array([1], np.uint64), "req_indices": np.array([slot], np.int32),
           "tokens": emitted[:, 0].numpy().astype(np.int32),
           "finished": np.array([False]), "accepted_counts": acc.numpy().astype(np.int32),
           "spec_emitted": emitted.numpy().astype(np.int32),
           "spec_verify": np.array([True])}
    batch = {"num_reqs": 1, "spec_slots": np.array([slot], np.int32)}
    return _step_finisher(object(), 1, eos, runner)(batch, out)


A, C, B = 0, 1, 0                       # request slots: B reuses A's slot
A_BLK, C_BLK, B_BLK = [1, 2], [3, 4], [3, 5]   # B shares block 3 with C (the cache hit)


class SlotReuseTest(unittest.TestCase):
    """H1."""

    def _a_ends_rejected(self, m):
        prompt = G.tokens(20, 1)
        tok = int(step(m, [row(A, A_BLK, (prompt, 0), "prefill")])[0].argmax())
        # force the draft wrong: one past the main model's own token at p+1
        nxt = int(step(copy.deepcopy(m), [row(A, A_BLK, ([tok], 20), "plain")])[0].argmax())
        m._spec_draft[A] = (nxt + 1) % G.VOCAB
        step(m, [row(A, A_BLK, ([tok, 0], 20), "verify")])
        self.assertEqual(1, int(m._spec_reject[A]), "A ended on a rejected draft")
        return nxt

    def _a_ends_cut(self, m):
        """A's last verify row is ACCEPTED on the device and the serve path cuts
        it at an EOS, so A finishes. The cut sets the flag (`mark_spec_rollback`)
        on a slot that is then released."""
        prompt = G.tokens(20, 1)
        tok = int(step(m, [row(A, A_BLK, (prompt, 0), "prefill")])[0].argmax())
        nxt = int(step(copy.deepcopy(m), [row(A, A_BLK, ([tok], 20), "plain")])[0].argmax())
        m._spec_draft[A] = nxt
        step(m, [row(A, A_BLK, ([tok, 0], 20), "verify")])
        accept = m.take_spec_accept()
        self.assertEqual(2, int(accept[0][0]), "the device accepted A's draft")
        self.assertEqual(0, int(m._spec_reject[A]))
        out = serve_cut(m, accept, eos=[nxt])
        self.assertEqual([1], out["accepted_counts"].tolist())
        self.assertEqual(1, int(m._spec_reject[A]), "the cut left the flag set")

    def _run(self, clear: bool, ending: str = "_a_ends_rejected"):
        m = G.mtp_model()
        getattr(self, ending)(m)
        b_prompt = G.tokens(129, 2)
        step(m, [row(C, C_BLK, (b_prompt[:128], 0), "prefill")])      # the cached block 3
        if clear:
            m._spec_reject[B] = 0
        first = step(m, [row(B, B_BLK, (b_prompt[128:], 128), "prefill")])   # ONE token
        toks = G.tokens(3, 3)
        for t, p in zip(toks, range(129, 132)):                       # close entry 32
            step(m, [row(B, B_BLK, ([t], p), "plain")])
        return m, first

    def test_b_s_entry_32_matches_a_clean_slot(self):
        hole, lg_h = self._run(clear=False)
        ref, lg_r = self._run(clear=True)
        diff = {**worst(arena(hole, 4, [5]), arena(ref, 4, [5])),
                **worst(arena(hole, 128, [5]), arena(ref, 128, [5]))}
        torch.testing.assert_close(lg_h, lg_r, rtol=0, atol=0)
        self.assertEqual({k: 0.0 for k in diff}, diff,
                         "B's block 5 differs from the clean-slot run")

    def test_b_matches_a_clean_slot_after_a_s_last_row_was_cut(self):
        """H2's fix sets the flag of a request that then finishes; H1's fix must
        clear it for the slot's next owner."""
        hole, lg_h = self._run(clear=False, ending="_a_ends_cut")
        ref, lg_r = self._run(clear=True, ending="_a_ends_cut")
        diff = {**worst(arena(hole, 4, [5]), arena(ref, 4, [5])),
                **worst(arena(hole, 128, [5]), arena(ref, 128, [5]))}
        torch.testing.assert_close(lg_h, lg_r, rtol=0, atol=0)
        self.assertEqual({k: 0.0 for k in diff}, diff)

    def _a_next_row(self, beside_prefill: bool, clear_first: bool = False):
        """A ends a step on a rejected draft and KEEPS RUNNING: its next row is
        one token in the decode region, alone or beside another request's
        prefill row. Returns A's ratio-4 arena after that row."""
        m = G.mtp_model()
        nxt = self._a_ends_rejected(m)
        if clear_first:
            m._spec_reject[A] = 0
        rows = [row(A, A_BLK, ([nxt], 21), "plain")]
        if beside_prefill:
            rows.append(row(C, C_BLK, (G.tokens(24, 5), 0), "prefill"))
        step(m, rows)
        return arena(m, 4, A_BLK)

    def test_a_running_row_beside_a_prefill_row_keeps_its_rollback(self):
        """The clear touches the prefill region only: a decode-region row with a
        rollback pending still restores from the shadow when a prompt is admitted
        in the same step."""
        alone, beside = self._a_next_row(False), self._a_next_row(True)
        diff = worst(alone, beside)
        self.assertEqual({k: 0.0 for k in diff}, diff)
        lost = worst(alone, self._a_next_row(True, clear_first=True))
        self.assertGreater(max(v for v in lost.values() if not isinstance(v, str)), 0.1,
                           "the comparison cannot see a lost rollback")

    def test_without_the_clear_entry_32_is_built_from_the_previous_owner(self):
        """The hole itself: with the clear disabled, B's block 5 entry 32 (ratio 4
        and the indexer lane) differs from the clean-slot run."""
        with mock.patch.object(G.R.V4ForCausalLM, "_clear_admitted_reject",
                               lambda *a, **k: None):
            hole, _ = self._run(clear=False)
        ref, _ = self._run(clear=True)
        e_h, e_r = hole._comps[4].entries[:, 5], ref._comps[4].entries[:, 5]
        rows = sorted({int(o) for o in torch.nonzero((e_h - e_r).abs().amax(-1) > 0)[:, 1]})
        self.assertEqual([0], rows, "entry 32 is offset 0 of block 5; only it differs")
        self.assertGreater(float((e_h - e_r).abs().max()), 0.1)


class CutRowContinuesTest(unittest.TestCase):
    """H2."""

    def _run(self, p_len: int, accept: bool):
        """`_to_cut`, then the next verify step re-feeds the committed token at
        p+1 with a pinned draft."""
        m, committed, _ = self._to_cut(p_len, accept)
        m._spec_draft[A] = 5                               # the next draft, pinned
        step(m, [row(A, A_BLK, ([committed, 0], p_len + 1), "verify")])
        return m

    def _to_cut(self, p_len: int, accept: bool):
        """Prompt of ``p_len`` tokens; one verify step at p = p_len whose draft is
        the true token (``accept``) or one past it; the host commits ONE token
        either way (the EOS cut, then min_tokens keeps the request). Returns the
        model, the committed token and the step's emitted tokens."""
        m = G.mtp_model()
        prompt = G.tokens(p_len, 4)
        tok = int(step(m, [row(A, A_BLK, (prompt, 0), "prefill")])[0].argmax())
        true_next = int(step(copy.deepcopy(m), [row(A, A_BLK, ([tok], p_len), "plain")])[0].argmax())
        m._spec_draft[A] = true_next if accept else (true_next + 1) % G.VOCAB
        lg = step(m, [row(A, A_BLK, ([tok, 0], p_len), "verify")])
        acc, emitted = m.take_spec_accept()
        self.assertEqual(2 if accept else 1, int(acc[0]))
        committed = int(emitted[0, 0])                     # the host keeps one token
        self.assertEqual(true_next, committed)
        out = serve_cut(m, (acc, emitted), eos=[committed])
        self.assertEqual([1], out["accepted_counts"].tolist(), "the EOS cut keeps one token")
        return m, committed, emitted

    def test_a_cut_row_s_next_draft_is_the_token_after_the_cut(self):
        """The device accepted two tokens and stored the MTP draft for the
        position after them. The host kept one, so the next verify row needs the
        draft for the position after THAT: the second token the step emitted.
        The proof is the next verify row: it re-feeds the committed token with
        the stored draft, and the device accepts it. A row the device rejected
        is not cut, and its draft is left alone."""
        m, committed, emitted = self._to_cut(22, accept=True)
        self.assertEqual(int(emitted[0, 1]), int(m._spec_draft[A]))
        step(m, [row(A, A_BLK, ([committed, 0], 23), "verify")])
        self.assertEqual(2, int(m.take_spec_accept()[0][0]),
                         "the next row's draft is the main model's own next token")
        with mock.patch.object(G.R.V4ForCausalLM, "mark_spec_rollback") as mark:
            self._to_cut(22, accept=False)
        mark.assert_not_called()

    def test_a_cut_on_a_model_without_request_slots_is_an_error(self):
        """A model that drafts and keeps its state by first block id (no slot
        space) cannot be told which request was cut: the runner raises, it does
        not drop the cut."""
        from tnd.model_runner import GenerationModelRunner

        class BlockKeyed:
            spec_active = True
            spec_slots_available = False

            def take_spec_accept(self):
                return None

            def mark_spec_rollback(self, slots, drafts=None):
                raise AssertionError("no slots to mark")

        runner = GenerationModelRunner.__new__(GenerationModelRunner)
        runner.model = BlockKeyed()
        with self.assertRaises(RuntimeError):
            runner.mark_spec_rollback({"num_reqs": 1}, [0])

    def test_a_model_that_accepts_on_the_device_must_have_the_hook(self):
        """`GenerationModelRunner.mark_spec_rollback` is a no-op for a model that
        makes no accept decision, and an error for one that does and lacks the
        hook."""
        from tnd.model_runner import GenerationModelRunner
        runner = GenerationModelRunner.__new__(GenerationModelRunner)
        runner.model = object()
        runner.mark_spec_rollback({"num_reqs": 1}, [0])

        class Accepts:
            def take_spec_accept(self):
                return None

        runner.model = Accepts()
        with self.assertRaises(RuntimeError):
            runner.mark_spec_rollback({"num_reqs": 1}, [0])

    def _check(self, p_len):
        hole, ref = self._run(p_len, True), self._run(p_len, False)
        diff = worst(arena(hole, 4, A_BLK), arena(ref, 4, A_BLK))
        self.assertEqual({k: 0.0 for k in diff}, diff,
                         f"p+1 = {p_len + 1}: the arena after the re-fed row differs")

    def test_p_plus_1_closes_a_ratio_4_entry(self):
        self._check(22)                                     # (22 + 1 + 1) % 4 == 0

    def test_p_plus_1_does_not_close_an_entry(self):
        self._check(20)

    def test_without_the_rollback_the_re_fed_row_is_absorbed_twice(self):
        """The hole itself: with the serve path's rollback disabled the arena
        differs, in the entries when p+1 closes one and in the rings otherwise."""
        from tnd.model_runner import GenerationModelRunner
        with mock.patch.object(GenerationModelRunner, "mark_spec_rollback",
                               lambda *a, **k: None):
            for p_len, keys in ((22, ("4.entries", "4.lane", "4.acc")), (20, ("4.acc", "4.l"))):
                hole, ref = self._run(p_len, True), self._run(p_len, False)
                diff = worst(arena(hole, 4, A_BLK), arena(ref, 4, A_BLK))
                for k in keys:
                    self.assertGreater(diff[k], 0.1, f"p+1 = {p_len + 1}: {k}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
