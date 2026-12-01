"""A prefix-cache suffix prefill must equal the full prompt it resumes.

Phase 1 of prefix caching for DeepSeek-V4-Flash: the scheduler fast-forwards
past the cached blocks, so the model is handed only the UNCACHED suffix plus
its absolute offset. The contract:

    V4LayerStack.prefill_paged(token_ids, window, block_row, slots,
                                comps=None, lengths=None, start_pos=0)

With ``start_pos > 0`` the token rows are the suffix starting at absolute
position ``start_pos``, the arenas already hold the cached prefix's KV, and
the call must

  (a) leave the arenas where a FULL prompt prefill would have left them, and
  (b) return logits identical to the full prompt's logits at those positions.

This is that proof, modelled on tests/test_v4_prefill_paged.py (same stack,
same arenas, same tolerances): Run A prefills the whole prompt in one call;
Run B prefills the prefix, then the suffix with ``start_pos=cut`` on FRESH
arenas. The suffix logits, every compressed entry, the compressor
accumulators, the window pool, and one decode step past the prompt must all
agree -- and the suffix call must not have rewritten a single prefix byte.

The cut is a multiple of the max compress ratio (128), because pooling is
block-local and a cut off the ratio boundary would straddle an entry. The
runner refuses such a cut -- the guard lives in
``V4ForCausalLM._forward_paged`` (deepseek_v4_runner.py), which raises
``ValueError`` on ``start % max(ratios)`` before the stack is called; the
last test exercises that guard through the runner.
"""
from __future__ import annotations

import os
import sys
import types
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch                                                            # noqa: E402

from tnd.models.deepseek_v4_paged_compressor import V4PagedCompressor   # noqa: E402
from tnd.models.deepseek_v4_paged_window import V4PagedWindow           # noqa: E402
from tnd.models.deepseek_v4_runner import V4ForCausalLM                 # noqa: E402

# Same small config as tests/test_v4_prefill_paged.py.
RATIOS = [0, 0, 4, 128, 0]
NL, DIM, HD, VOCAB, WIN, BS = 4, 64, 32, 64, 8, 128
COLS = 8

CFG = dict(
    compress_ratios=RATIOS, num_hidden_layers=NL, hidden_size=DIM,
    num_attention_heads=4, head_dim=HD, qk_rope_head_dim=8, q_lora_rank=32,
    o_lora_rank=8, o_groups=2, sliding_window=WIN, vocab_size=VOCAB,
    rope_theta=10000, compress_rope_theta=160000,
    rope_scaling={"original_max_position_embeddings": 65536, "factor": 16,
                  "beta_fast": 32, "beta_slow": 1},
    index_n_heads=4, index_head_dim=32, index_topk=512, n_routed_experts=4,
    num_experts_per_tok=2, moe_intermediate_size=64, num_hash_layers=0,
    n_shared_experts=1, scoring_func="sqrtsoftplus", routed_scaling_factor=1.5,
    swiglu_limit=10.0, hc_mult=4, hc_sinkhorn_iters=20, rms_norm_eps=1e-6,
    hc_eps=1e-6,
)

# Prompt: long enough to hold TWO HCA (ratio 128) entries and to bury the
# sliding window (8) deep in the compressed region. The cut sits exactly on
# the first HCA boundary -- a multiple of the max ratio, as a real cache hit
# always is.
N_PROMPT = 256
CUT = 128
TOL = 2e-4  # the parity tolerance test_v4_prefill_paged.py uses


def _stack():
    torch.manual_seed(0)
    return V4ForCausalLM(types.SimpleNamespace(**CFG), max_seq_len=1024,
                         dtype=torch.float32).stack


def _rig(stack, n_blocks=64):
    win = V4PagedWindow(NL, n_blocks, BS, HD, device="cpu", dtype=torch.float32)
    comps = {r: V4PagedCompressor(n, n_blocks, BS, r, HD, device="cpu",
                                  dtype=torch.float32, entry_dtype=torch.float32)
             for r, n in stack.ratio_counts.items() if r}
    row = torch.tensor([c + 1 for c in range(COLS)], dtype=torch.int32)
    return win, comps, row


def _slot(row, pos):
    return int(row[pos // BS]) * BS + pos % BS


def _slots(row, positions):
    return torch.tensor([_slot(row, p) for p in positions], dtype=torch.long)


def _ids(n):
    return [(i * 7 + 3) % VOCAB for i in range(n)]


def _arena_snapshot(win, comps):
    """Every byte of state a decode step can read: window pool, finished
    entries and the open-window accumulators (m, l, acc)."""
    # Snapshot VALUES, not storage: an fp8 arena cannot be compared with a
    # tolerance (`assert_close` refuses rtol/atol on low-dimensional floats).
    snap = {"win": win.read_slots(slice(None), slice(None)).clone()}
    for r, c in comps.items():
        snap[r] = {"entries": c.entries.clone(), "m": c.m.clone(),
                   "l": c.l.clone(), "acc": c.acc.clone()}
    return snap


def _decode_one(stack, win, comps, row, token, pos):
    """One decode step at absolute position ``pos``; returns its logits."""
    lg = stack.decode_step_paged(
        torch.tensor([[token]]), win, row.view(1, -1),
        torch.tensor([pos]), torch.tensor([_slot(row, pos)]),
        comps=comps)
    return lg[0, -1].clone()


class PrefixCacheSuffixPrefillTest(unittest.TestCase):
    """Run A: one full-prompt prefill. Run B: prefix prefill, then the
    suffix prefill with ``start_pos=CUT`` on fresh arenas. Everything the
    two runs leave behind must agree."""

    def _run_full(self, stack, ids):
        win, comps, row = _rig(stack)
        n = len(ids)
        with torch.no_grad():
            logits = stack.prefill_paged(torch.tensor([ids]), win, row,
                                         _slots(row, range(n)), comps=comps)
            nxt = int(logits[0, -1].argmax())
            dec = _decode_one(stack, win, comps, row, nxt, n)
        return logits, nxt, dec, _arena_snapshot(win, comps)

    def _run_split(self, stack, ids, cut):
        win, comps, row = _rig(stack)
        n = len(ids)
        with torch.no_grad():
            pre = stack.prefill_paged(torch.tensor([ids[:cut]]), win, row,
                                      _slots(row, range(cut)), comps=comps,
                                      start_pos=0)
            suf = stack.prefill_paged(torch.tensor([ids[cut:]]), win, row,
                                      _slots(row, range(cut, n)), comps=comps,
                                      start_pos=cut)
            nxt = int(suf[0, -1].argmax())
            dec = _decode_one(stack, win, comps, row, nxt, n)
        return pre, suf, nxt, dec, _arena_snapshot(win, comps)

    def _assert_arenas_equal(self, full, split):
        torch.testing.assert_close(
            split["win"], full["win"], rtol=TOL, atol=TOL,
            msg=lambda m: f"window pool differs: {m}")
        for r in full:
            if r == "win":
                continue
            for name in ("entries", "m", "l", "acc"):
                torch.testing.assert_close(
                    split[r][name], full[r][name], rtol=TOL, atol=TOL,
                    msg=lambda m, r=r, name=name:
                        f"ratio {r} compressor {name} differs: {m}")

    def test_suffix_logits_and_arenas_match_full_prefill(self):
        """Contract (b) and (a): suffix logits equal the full prompt's logits
        at those positions, and the arenas end where the full prefill left
        them."""
        stack = _stack()
        ids = _ids(N_PROMPT)
        full_logits, _, _, full_snap = self._run_full(stack, ids)
        pre, suf, _, _, split_snap = self._run_split(stack, ids, CUT)
        torch.testing.assert_close(
            suf[0], full_logits[0, CUT:], rtol=TOL, atol=TOL,
            msg=lambda m: f"suffix prefill logits differ from the full "
                          f"prompt's logits at positions {CUT}..{N_PROMPT - 1}"
                          f": {m}")
        torch.testing.assert_close(
            pre[0], full_logits[0, :CUT], rtol=TOL, atol=TOL,
            msg=lambda m: f"prefix-only logits differ from the full "
                          f"prompt's prefix logits: {m}")
        self._assert_arenas_equal(full_snap, split_snap)

    def test_suffix_call_does_not_rewrite_the_prefix(self):
        """Cache-hit accounting: the suffix prefill attends the cached prefix
        but writes nothing before the cut -- the prefix's window slots and
        finished entries must be byte-identical before and after the suffix
        call."""
        stack = _stack()
        ids = _ids(N_PROMPT)
        win, comps, row = _rig(stack)
        n = len(ids)
        with torch.no_grad():
            stack.prefill_paged(torch.tensor([ids[:CUT]]), win, row,
                                _slots(row, range(CUT)), comps=comps,
                                start_pos=0)
            slots = _slots(row, range(CUT))
            blocks = row[: CUT // BS].long()
            win_pre = win.pool[:, slots].clone()
            ent_pre = {r: c.entries[:, blocks].clone() for r, c in comps.items()}
            stack.prefill_paged(torch.tensor([ids[CUT:]]), win, row,
                                _slots(row, range(CUT, n)), comps=comps,
                                start_pos=CUT)
        torch.testing.assert_close(
            win.pool[:, slots], win_pre, rtol=0, atol=0,
            msg=lambda m: f"the suffix prefill rewrote prefix window KV: {m}")
        for r, c in comps.items():
            torch.testing.assert_close(
                c.entries[:, blocks], ent_pre[r], rtol=0, atol=0,
                msg=lambda m, r=r: f"the suffix prefill rewrote ratio {r} "
                                   f"prefix entries: {m}")

    def test_decode_continues_from_the_split_arena(self):
        """One token past the prompt: decoding from the split arenas must
        match decoding from the full-prefill arena, generated token
        included."""
        stack = _stack()
        ids = _ids(N_PROMPT)
        _, full_tok, full_dec, _ = self._run_full(stack, ids)
        _, _, split_tok, split_dec, _ = self._run_split(stack, ids, CUT)
        self.assertEqual(full_tok, split_tok,
                         "the token after the prompt differs between the "
                         "full and split prefills")
        torch.testing.assert_close(
            split_dec, full_dec, rtol=TOL, atol=TOL,
            msg=lambda m: f"decode at position {N_PROMPT} differs: {m}")


class MisalignedStartPosRaisesTest(unittest.TestCase):
    """A cache cut that is not a multiple of the max compress ratio would
    straddle a pooled entry. The guard lives in
    ``V4ForCausalLM._forward_paged`` (deepseek_v4_runner.py) -- it raises
    ``ValueError`` on ``start % max(ratios)`` before the stack is called --
    so it is exercised here through the runner, with no server."""

    def test_runner_refuses_a_start_off_the_ratio_boundary(self):
        model = V4ForCausalLM(types.SimpleNamespace(**CFG), max_seq_len=1024,
                              dtype=torch.float32)
        row = torch.tensor([c + 1 for c in range(COLS)], dtype=torch.int32)
        start = max(RATIOS) // 2  # 64: not a multiple of 128
        n = 8  # > 1, so the runner takes the prefill path that guards
        token_ids = torch.tensor(_ids(n), dtype=torch.long)
        positions = torch.arange(start, start + n, dtype=torch.long)
        slots = _slots(row, range(start, start + n))
        with self.assertRaises(ValueError) as cm:
            model._forward_paged(token_ids, positions, slots,
                                 row.view(1, -1), [0, n], 1,
                                 "cpu", torch.float32)
        self.assertIn("aligned", str(cm.exception))


if __name__ == "__main__":
    unittest.main(verbosity=2)
