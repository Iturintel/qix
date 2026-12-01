"""Stateless decode must equal stateful decode PAST the sliding window.

WHAT WAS BROKEN. `tnd_serve` loaded V4-Flash and wrote fluent English with the
wrong content -- asked for the capital of France it answered "United States of
America". `decode_step_paged` attended the sliding window only and refused
outright past it:

    if self.compress_ratio and pos >= self.window_size:
        raise NotImplementedError(...)

41 of V4-Flash's 43 layers compress. Below `window_size` the window IS the whole
history, so the path was exact and the tests that covered it passed. Above it the
compressed blocks were simply absent.

WHAT THIS TESTS. The same tokens through both paths:

    decode_step        stateful, `V4DecodeState`, the reference
    decode_step_paged  stateless, `V4PagedWindow` + `V4PagedCompressor`

and the logits must agree at every position -- including well past
`window_size`, which is the only region where the bug lived. Positions below it
agreeing proves nothing: that always worked.

Not bit-exact by construction. The stateful window is a RING addressed by
`pos % window_size`, the paged one is ascending by position, so the same values
are summed in a different order. fp32 round-off is the tolerance; a real
disagreement is orders of magnitude larger.
"""
from __future__ import annotations

import os
import sys
import types
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch                                                              # noqa: E402

from tnd.models.deepseek_v4_decode import V4DecodeState                   # noqa: E402
from tnd.models.deepseek_v4_paged_compressor import V4PagedCompressor     # noqa: E402
from tnd.models.deepseek_v4_paged_window import V4PagedWindow             # noqa: E402
from tnd.models.deepseek_v4_runner import V4ForCausalLM                   # noqa: E402

RATIOS = [0, 0, 4, 128, 0]          # trailing 0 is the MTP head
NL, DIM, HD, VOCAB, WIN = 4, 64, 32, 64, 8
BLOCK_SIZE = 128                    # must be a multiple of the largest ratio

CFG = dict(
    compress_ratios=RATIOS, num_hidden_layers=NL, hidden_size=DIM,
    num_attention_heads=4, head_dim=HD, qk_rope_head_dim=8, q_lora_rank=32,
    o_lora_rank=8, o_groups=2, sliding_window=WIN, vocab_size=VOCAB,
    rope_theta=10000, compress_rope_theta=160000,
    rope_scaling={"original_max_position_embeddings": 65536, "factor": 16,
                  "beta_fast": 32, "beta_slow": 1},
    index_n_heads=4, index_head_dim=32, index_topk=512, n_routed_experts=4,
    num_experts_per_tok=2, moe_intermediate_size=64, num_hash_layers=3,
    n_shared_experts=1, scoring_func="sqrtsoftplus", routed_scaling_factor=1.5,
    swiglu_limit=10.0, hc_mult=4, hc_sinkhorn_iters=20, rms_norm_eps=1e-6,
    hc_eps=1e-6,
)


def _stack(max_seq_len=512):
    torch.manual_seed(0)
    return V4ForCausalLM(types.SimpleNamespace(**CFG), max_seq_len=max_seq_len,
                         dtype=torch.float32).stack


def _paged_pieces(stack, num_blocks=4):
    win = V4PagedWindow(NL, num_blocks, BLOCK_SIZE, HD, device="cpu",
                        dtype=torch.float32, fp8=False)
    comps = {}
    for r, n in stack.ratio_counts.items():
        if not r:
            continue
        comps[r] = V4PagedCompressor(n, num_blocks, BLOCK_SIZE, r, HD,
                                     device="cpu", dtype=torch.float32,
                                     entry_dtype=torch.float32)
    return win, comps


def _run_both(n_tokens: int, num_blocks: int = 4):
    """Same tokens through the stateful and stateless paths."""
    stack = _stack()
    toks = (torch.arange(n_tokens) % VOCAB).view(1, -1)

    state = V4DecodeState(stack, 1, 512, device="cpu", dtype=torch.float32)
    stateful = [stack.decode_step(toks[:, p:p + 1], state, p)
                for p in range(n_tokens)]

    win, comps = _paged_pieces(stack, num_blocks)
    row = torch.tensor([3, 1, 2, 0][:num_blocks], dtype=torch.int32)
    stateless = []
    for p in range(n_tokens):
        slot = int(row[p // BLOCK_SIZE]) * BLOCK_SIZE + p % BLOCK_SIZE
        stateless.append(stack.decode_step_paged(
            toks[:, p:p + 1], win, row, p, slot, comps=comps))
    return stateful, stateless, comps


class ParityTest(unittest.TestCase):

    def _assert_parity(self, n_tokens, num_blocks=4, first=0):
        a, b, _ = _run_both(n_tokens, num_blocks)
        for p in range(first, n_tokens):
            torch.testing.assert_close(
                b[p], a[p], rtol=2e-4, atol=2e-5,
                msg=lambda m, p=p: f"position {p} (window_size={WIN}): {m}")

    def test_inside_the_window_still_matches(self):
        """The region that always worked. If this breaks, the wiring broke."""
        self._assert_parity(WIN)

    def test_past_the_window_matches(self):
        """THE REGRESSION. Every position here used to raise."""
        self._assert_parity(40, first=WIN)

    def test_far_past_the_window_matches(self):
        self._assert_parity(64, first=WIN)

    def test_across_a_block_boundary(self):
        """With overlap, feeding the last window of a block opens an entry that
        lives in the NEXT block -- which is why the accumulator is addressed by
        the current token's block and carried across."""
        self._assert_parity(BLOCK_SIZE + 12, first=WIN)

    def test_the_hca_layer_gets_entries_too(self):
        """Ratio 128 emits nothing until 128 tokens, so a shorter run leaves the
        HCA layer untested -- it would pass while attending nothing."""
        _, _, comps = _run_both(BLOCK_SIZE + 12)
        self.assertEqual(1, comps[128].n_entries_at(BLOCK_SIZE + 11))
        self.assertGreater(float(comps[128].entries.abs().sum()), 0.0,
                           "the HCA pool is still zeroed")


    def test_the_compressed_blocks_actually_change_the_answer(self):
        """Guards every parity test above from passing vacuously.

        If the compressed half were dropped on BOTH paths the logits would still
        agree, and every assertion here would be green while the model attended
        a truncated context -- which is exactly the bug being fixed. So show
        that zeroing the entries moves the output.
        """
        stack = _stack()
        toks = (torch.arange(40) % VOCAB).view(1, -1)
        row = torch.tensor([3, 1, 2, 0], dtype=torch.int32)

        def run(blank_entries: bool):
            win, comps = _paged_pieces(stack)
            out = None
            for p in range(40):
                slot = int(row[p // BLOCK_SIZE]) * BLOCK_SIZE + p % BLOCK_SIZE
                out = stack.decode_step_paged(toks[:, p:p + 1], win, row, p,
                                              slot, comps=comps)
                if blank_entries:
                    for c in comps.values():
                        c.entries.zero_()
            return out

        with_entries, without = run(False), run(True)
        d = (with_entries - without).abs().max()
        self.assertGreater(float(d), 1e-3,
                           "zeroing the compressed entries did not move the "
                           "logits, so they were never being attended")


class TheRefusalIsGoneTest(unittest.TestCase):

    def test_no_compressor_still_refuses_past_the_window(self):
        """Attending a truncated context silently is the failure being avoided,
        so the refusal must survive for callers that pass no compressor."""
        stack = _stack()
        win, _ = _paged_pieces(stack)
        row = torch.tensor([3], dtype=torch.int32)
        toks = (torch.arange(WIN + 2) % VOCAB).view(1, -1)
        with self.assertRaises(NotImplementedError) as cm:
            for p in range(WIN + 2):
                stack.decode_step_paged(toks[:, p:p + 1], win, row, p, p)
        self.assertIn("no compressor was passed", str(cm.exception))

    def test_with_a_compressor_it_does_not_refuse(self):
        stack = _stack()
        win, comps = _paged_pieces(stack)
        row = torch.tensor([3], dtype=torch.int32)
        toks = (torch.arange(WIN + 20) % VOCAB).view(1, -1)
        for p in range(WIN + 20):
            stack.decode_step_paged(toks[:, p:p + 1], win, row, p, p,
                                    comps=comps)


class LayerRowTest(unittest.TestCase):
    """One arena per ratio holds every layer at that ratio, so the row mapping
    must match the one `V4PagedKVCache` computes for the entry pools -- one
    writes the row the other reads."""

    def test_rows_match_the_kv_cache_mapping(self):
        from tnd.kv_cache import V4PagedKVCache
        stack = _stack()
        c = V4PagedKVCache(compress_ratios=RATIOS, num_layers=NL, num_blocks=4,
                           block_size=BLOCK_SIZE, entry_width=HD,
                           sliding_window=WIN, max_num_seqs=2, device="cpu")
        for li in range(NL):
            _, row = c.layer_slot[li]
            self.assertEqual(row, stack._comp_row(li),
                             f"layer {li}: stack says row {stack._comp_row(li)}, "
                             f"the KV cache says {row}")

    def test_two_layers_at_one_ratio_do_not_share_a_row(self):
        ratios = [4, 4, 128, 0]
        cfg = dict(CFG); cfg["compress_ratios"] = ratios + [0]
        torch.manual_seed(0)
        st = V4ForCausalLM(types.SimpleNamespace(**cfg), max_seq_len=256,
                           dtype=torch.float32).stack
        self.assertEqual([0, 1, 0, 0], [st._comp_row(i) for i in range(NL)])


if __name__ == "__main__":
    unittest.main(verbosity=2)
