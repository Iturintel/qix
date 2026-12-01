"""DeepSeek-V4 MTP: two pieces of wasted work in prefill, cut (part 2 of the
2026-11-12 session on).

TERMS. The *MTP block* is V4's extra decoder block; a prompt's forward runs it
to store the request's first draft. A *first chunk* is a prompt forward from
position 0; a *later chunk* starts past 0. A *dummy row* is a prefill-graph row
with no prompt (length 0, every slot -1).

THE TWO CUTS.

1. A first chunk ran the MTP block's attention, FFN and head on every token
   (`V4MTPBlock.prefill_rows`) and used one row per prompt. Now
   `V4LayerStack._mtp_prefill_from` runs the block's decode form over the
   ``B * S`` rows with ``keep`` = each prompt's last real row: the window K/V of
   every row, then the heavy part on ``B`` rows.
2. A later chunk under MTP ran the main head on every token. Now the runner
   passes ``last_only`` under MTP too, and `prefill_paged(start_pos > 0,
   with_mtp=True, last_only=True)` returns ``(logits [1, V], draft [1])``.

THE REFERENCE is the code before the cuts, on a copy of the same model:
`_old_mtp_prefill_from` below is the replaced function verbatim, patched in;
for a later chunk the full-head call, which is unchanged. Compared: the drafts
and reject flags exactly, every window K/V entry (the MTP block's included),
every compressor ring and shadow and the indexer arena, and the logits row the
runner reads. Tolerance: none, everything is equal to the last bit on the CPU
(fp32), except the later chunk's logits row, which the head now computes over 1
row instead of S: to 1e-5, the bound the M1b keep test uses for the same
reason, with the argmax equal. ROW COUNTS are asserted too: the rows that reach the MTP
block's FFN, its head and the main head, so the saving cannot silently regress.

Cases: one prompt (the single-sequence form); a padded group of two lengths
(the batched form); a bucket with a dummy row (the prefill graph's eager
stand-in); a later chunk that does not end the prompt and one that does; the
same on the dummy checkpoint (`scripts/make_dummy_v4.py`).

    PYTHONPATH=python python tests/test_v4_mtp_prefill_cut.py
"""
from __future__ import annotations

import contextlib
import copy
import os
import sys
import tempfile
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(_REPO, "python"))
sys.path.insert(0, os.path.join(_REPO, "scripts"))
sys.path.insert(0, _HERE)

import torch  # noqa: E402

torch.set_grad_enabled(False)

import test_v4_mtp_prefill_graphs as G  # noqa: E402
from tnd.models.deepseek_v4_mtp import V4MTPBlock  # noqa: E402
from tnd.models.deepseek_v4_stack import V4LayerStack, _last_rows  # noqa: E402


def _old_mtp_prefill_from(self, stream, token_ids, n, where):
    """`V4LayerStack._mtp_prefill_from` before part 2: the MTP block's prefill
    form over every row, the head on each prompt's last real row."""
    window, slots_v, brow, length_t = where
    B, S = token_ids.shape
    dev = token_ids.device
    rows, last = _last_rows(token_ids, length_t)
    ids_shift = torch.cat([token_ids[:, 1:], token_ids[:, :1]], dim=1).clone()
    ids_shift[rows, last] = n
    bt = brow if brow.dim() == 2 else brow.unsqueeze(0)
    paged = {"window": window, "slots": slots_v, "block_row": brow,
             "comp": None, "icomp": None, "comp_row": 0,
             "pos_flat": torch.arange(S, device=dev).repeat(B),
             "bt_i32": bt.to(torch.int32).contiguous()}
    if length_t is not None:
        paged["lengths"] = length_t
        paged["lens_i32"] = length_t.to(torch.int32).contiguous()
    else:
        paged["lens_i32"] = torch.full((B,), S, dtype=torch.int32, device=dev)
    out = self.mtp.prefill_rows(stream, ids_shift, embed=self.embed,
                                freqs_cis=self.mtp_freqs(), paged=paged)
    return self.mtp.head(out[rows, last], self.lm_head).float().argmax(-1)


def _rows(t) -> int:
    """Rows of a ``[..., d]`` input (an FFN's) or a ``[..., hc, d]`` stream."""
    return t.numel() // t.shape[-1]


@contextlib.contextmanager
def counting(stack):
    """``{"mtp_ffn": [...], "mtp_head": [...], "head": [...]}``: the rows each
    call of the MTP block's FFN, its head and the main head received."""
    got = {"mtp_ffn": [], "mtp_head": [], "head": []}
    h = stack.mtp.ffn.register_forward_pre_hook(
        lambda mod, args: got["mtp_ffn"].append(_rows(args[0])))
    real_head, real_mtp_head = V4LayerStack._head, V4MTPBlock.head

    def head(self, s):
        got["head"].append(_rows(s) // s.shape[-2])
        return real_head(self, s)

    def mtp_head(self, s, lm_head):
        got["mtp_head"].append(_rows(s) // s.shape[-2])
        return real_mtp_head(self, s, lm_head)
    try:
        with mock.patch.object(V4LayerStack, "_head", head), \
                mock.patch.object(V4MTPBlock, "head", mtp_head):
            yield got
    finally:
        h.remove()


def old_code():
    return mock.patch.object(V4LayerStack, "_mtp_prefill_from", _old_mtp_prefill_from)


class FirstChunkTest(unittest.TestCase):
    """Cut 1: a prompt's MTP block runs its heavy part on one row per prompt."""

    def _pair(self, graphs=False):
        ref, cand = G.pair() if graphs else (G.mtp_model(), None)
        if not graphs:
            G.warm(ref)
            cand = copy.deepcopy(ref)
        return ref, cand

    def _check(self, rows, graphs=False):
        ref, cand = self._pair(graphs)
        if graphs:
            ref._pf_graphs = G._EagerStandIn(G.SHAPES, *ref._bt_like)
            ref._pf_graphs.capture_all(ref)
        with old_code():
            lg_ref = G.step(ref, rows)
        with counting(cand.stack) as got:
            lg = G.step(cand, rows)
        self.assertTrue(torch.equal(lg, lg_ref), "logits")
        self.assertEqual([], G.differences(G.state(cand), G.state(ref), tol=0))
        return got, cand

    def test_one_prompt(self):
        got, _ = self._check([(0, G.tokens(37, 1), 0)])
        self.assertEqual([1], got["mtp_ffn"], "was 37: every token")
        self.assertEqual([1], got["mtp_head"])

    def test_a_padded_group_of_two_lengths(self):
        got, _ = self._check([(0, G.tokens(40, 2), 0), (1, G.tokens(23, 3), 0)])
        self.assertEqual([2], got["mtp_ffn"], "was 2 x 40: every padded column")
        self.assertEqual([2], got["mtp_head"])

    def test_a_bucket_with_a_dummy_row(self):
        got, cand = self._check([(0, G.tokens(30, 4), 0), (1, G.tokens(17, 5), 0),
                                 (2, G.tokens(9, 6), 0)], graphs=True)
        self.assertEqual(1, cand._pf_graphs.replays)
        self.assertEqual([4], got["mtp_ffn"], "bucket (4, 128): was 4 x 128")
        self.assertEqual([4], got["mtp_head"])
        self.assertEqual([4], got["head"], "the main head: one row per bucket row")


class LaterChunkTest(unittest.TestCase):
    """Cut 2: a later chunk under MTP heads its last row only."""

    def _chunk(self, m, toks, start, **kw):
        ids = torch.tensor([toks])
        sl = torch.tensor([G.slot_of(0, start + t) for t in range(len(toks))])
        with mock.patch.dict(os.environ, G.ENV):
            return m.stack.prefill_paged(ids, m._win, torch.tensor(G.blocks_of(0)), sl,
                                         comps=m._comps, start_pos=start, with_mtp=True, **kw)

    def _check(self, model):
        prompt = G.tokens(100, 11)
        G.step(model, [(0, prompt[:40], 0)])
        ref, cand = copy.deepcopy(model), copy.deepcopy(model)
        for lo, hi in ((40, 72), (72, 100)):              # does not end / ends the prompt
            what = f"chunk {lo}..{hi - 1}"
            full, d_ref = self._chunk(ref, prompt[lo:hi], lo)
            with counting(cand.stack) as got:
                last, d = self._chunk(cand, prompt[lo:hi], lo, last_only=True)
            self.assertEqual((1, full.shape[-1]), tuple(last.shape), what)
            # the head over 1 row against S rows: a CPU GEMM rounds them differently
            torch.testing.assert_close(last[0], full[0, -1], rtol=1e-5, atol=1e-5,
                                       msg=f"{what}: the row read")
            self.assertEqual(int(last[0].argmax()), int(full[0, -1].argmax()), what)
            self.assertEqual(d_ref.tolist(), d.tolist(), f"{what}: draft")
            self.assertEqual([], G.differences(G.state(cand), G.state(ref), tol=0), what)
            self.assertEqual({"head": [1], "mtp_head": [1], "mtp_ffn": [1]}, got,
                             f"{what}: rows reaching the heads and the MTP FFN")

    def test_tiny_model(self):
        m = G.mtp_model()
        G.warm(m)
        self._check(m)

    def test_runner_passes_last_only_under_mtp(self):
        m = G.mtp_model()
        G.warm(m)
        prompt = G.tokens(70, 12)
        G.step(m, [(0, prompt[:40], 0)])
        with mock.patch.object(m.stack, "prefill_paged", wraps=m.stack.prefill_paged) as pp:
            G.step(m, [(0, prompt[40:], 40)])
        self.assertTrue(pp.call_args.kwargs.get("last_only"))
        self.assertTrue(pp.call_args.kwargs.get("with_mtp"))


class DummyCheckpointTest(unittest.TestCase):
    """Both cuts on the dummy checkpoint (dim 512, head dim 512, the real
    storage formats), loaded the way the server loads it, in fp32."""

    @classmethod
    def setUpClass(cls):
        import make_dummy_v4 as D
        cls._dir = tempfile.TemporaryDirectory()
        D.write(cls._dir.name)
        cls.D = D

    @classmethod
    def tearDownClass(cls):
        cls._dir.cleanup()

    def test_first_chunk_and_later_chunks(self):
        m, rep, _ = self.D.load(self._dir.name, mtp=True)
        self.assertEqual([], rep["unfilled"])
        m.set_spec_slot_space(G.MAX_REQS)
        ref, cand = copy.deepcopy(m), copy.deepcopy(m)
        rows = [(0, G.tokens(40, 21), 0)]
        with old_code():
            G.step(ref, rows)
        with counting(cand.stack) as got:
            G.step(cand, rows)
        self.assertEqual([1], got["mtp_ffn"])
        self.assertEqual([], G.differences(G.state(cand), G.state(ref), tol=0))
        LaterChunkTest()._check(m)


if __name__ == "__main__":
    unittest.main(verbosity=2)
