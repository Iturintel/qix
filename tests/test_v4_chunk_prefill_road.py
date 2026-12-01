"""Chunk 2+ of a chunked prefill on the PREFILL road equals the whole prompt.

Lever 3 of (Phase 4 of
). `V4LayerStack.prefill_paged`
with ``start_pos > 0`` used to run `decode_step_paged(chunk_start=p)`, one row
per token (~3.5 s per 2,048-token chunk on a B300 against 11 ms for the first
chunk). It now runs the prefill layer loop over the chunk and attends the
arenas the earlier chunks wrote (`V4Attention._chunk_attend`); the old route
stays under ``TND_V4_CHUNK_ROAD=decode`` as the reference.

What is pinned, on the CPU twin (fp32, toy V4 with CSA ratio 4, HCA ratio
128, index_topk 2 so selection is live past 8 tokens, window 8):

  * a 300-token prompt as three chunks -- block-aligned and NOT aligned to the
    ratio or the window -- gives the same logits at every position as one
    unchunked prefill, AND leaves the same arenas: window slots, the attention
    compressors' entries at both ratios, the indexer lane's keys. Chunk 2+ is
    read from the stack (`prefill_paged(start_pos=p)`), which returns every
    row; the runner keeps only the last one;
  * decoding 6 tokens after the chunked prefill equals decoding after the
    unchunked one (the arenas' open accumulators carry correctly);
  * the prefill road is what ran (`_chunk_attend` was called, the decode
    road's chunk form was not), and the decode road still equals it;
  * through the runner (`V4ForCausalLM.forward` with context rows), the
    per-row route takes the prefill road;
  * with ``last_only`` the head runs on the chunk's last row only, on both
    roads, and that row equals the last row of the full head
    (P1b). The model runner samples
    only that row (`csrc/core/batch_assembler.cpp`,
    ``sample_indices[row] = end - 1``);
  * through the runner, a chunk 2+ reduces one head row, with or without MTP,
    and its last row equals the stack's full head (under MTP since
    , part 2).
"""
from __future__ import annotations

import os
import sys
import types
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

from tnd.models import deepseek_v4_attention as attn_mod  # noqa: E402
from tnd.models.deepseek_v4_attention import V4Attention  # noqa: E402
from tnd.models.deepseek_v4_runner import V4ForCausalLM  # noqa: E402
from tnd.models.deepseek_v4_stack import V4LayerStack  # noqa: E402

VOCAB = 64
CFG = dict(
    architectures=["DeepseekV4ForCausalLM"],
    compress_ratios=[0, 4, 128, 4, 0], num_hidden_layers=4,
    hidden_size=64, num_attention_heads=4, head_dim=32, qk_rope_head_dim=8,
    q_lora_rank=32, o_lora_rank=8, o_groups=2, sliding_window=8,
    vocab_size=VOCAB, rope_theta=10000, compress_rope_theta=160000,
    rope_scaling={"original_max_position_embeddings": 65536, "factor": 16,
                  "beta_fast": 32, "beta_slow": 1},
    index_n_heads=4, index_head_dim=32, index_topk=2,
    n_routed_experts=4, num_experts_per_tok=2, moe_intermediate_size=64,
    num_hash_layers=1, n_shared_experts=1, scoring_func="sqrtsoftplus",
    routed_scaling_factor=1.5, swiglu_limit=10.0, hc_mult=4,
    hc_sinkhorn_iters=20, rms_norm_eps=1e-6, hc_eps=1e-6,
    num_nextn_predict_layers=1,
)
BS = 128
N_TOK = 300
BLOCK_ID = 1          # one sequence, blocks 1, 2, 3 (300 tokens over 128-token blocks)


class _Cache:
    num_blocks, block_size = 8, BS


def _model():
    torch.manual_seed(0)
    return V4ForCausalLM(types.SimpleNamespace(**CFG), max_seq_len=512,
                         dtype=torch.float32)


def _btab(n_tok):
    return torch.tensor([[BLOCK_ID + i for i in range((n_tok + BS - 1) // BS)]])


def _forward(m, tokens, start, n_total=N_TOK):
    """Tokens ``start .. start+n-1`` of the one sequence through the runner:
    a first chunk when ``start == 0``, else a context row (chunk 2+)."""
    n = len(tokens)
    pos = torch.arange(n) + start
    bt = _btab(n_total)
    slots = (bt[0][pos // BS] * BS + pos % BS)
    with torch.no_grad():
        return m(torch.tensor(tokens), pos, kv_cache=_Cache(), slot_mapping=slots,
                 block_table=bt, query_start_loc=torch.tensor([0, n]), num_prefills=1)


def _chunk_args(m, tokens, start, n_total=N_TOK):
    """`prefill_paged`'s positional arguments for tokens ``start .. start+n-1``
    of the one sequence."""
    pos = torch.arange(len(tokens)) + start
    bt = _btab(n_total)[0]
    return torch.tensor([tokens]), m._win, bt, bt[pos // BS] * BS + pos % BS


def _decode(m, token, pos, n_total=N_TOK + 8):
    bt = _btab(n_total)
    slot = bt[0][pos // BS] * BS + pos % BS
    with torch.no_grad():
        return m(torch.tensor([token]), torch.tensor([pos]), kv_cache=_Cache(),
                 slot_mapping=torch.tensor([slot]), block_table=bt,
                 query_start_loc=torch.tensor([0, 1]), num_prefills=0)


def _arenas(m, n_tok):
    """Everything the prefill leaves behind, as plain tensors: the window
    slots of every position, the entries of every compressing layer at both
    ratios, and the indexer lane's keys."""
    bt = _btab(n_tok)[0]
    out = {}
    win = m._win
    pos = torch.arange(n_tok)
    slots = bt[pos // BS] * BS + pos % BS
    for li in range(win.pool.shape[0]):
        out[f"window[{li}]"] = win.read_slots(li, slots).clone()
    for r, comp in m._comps.items():
        if r == "index":
            continue
        n_ent = n_tok // r
        for row in range(comp.entries.shape[0]):
            out[f"comp{r}[{row}]"] = comp.read_entries(row, bt, n_ent).clone()
        lane = comp.indexer_lane
        if lane is not None:
            for row in range(lane.entries.shape[0]):
                out[f"index{r}[{row}]"] = lane.read_entries(row, bt, n_ent).clone()
    ic = m._comps.get("index")
    if ic is not None:
        n_ent = n_tok // ic.ratio
        for row in range(ic.entries.shape[0]):
            out[f"index[{row}]"] = ic.read_entries(row, bt, n_ent).clone()
    return out


def _run_chunked(cuts, tokens, road=None):
    """The prompt as chunks ``[0:cuts[0]], [cuts[0]:cuts[1]], ...``; returns
    (model, logits [n, V], chunk-road calls, decode-road calls).

    The first chunk runs through the runner. Chunk 2+ calls
    `prefill_paged(start_pos=lo)` on the stack, the call the runner makes for a
    context row, because the runner keeps only a chunk's last row (P1b) and
    this compares every row."""
    m = _model()
    env = {"TND_V4_CHUNK_ROAD": road} if road else {}
    outs = []
    with mock.patch.dict(os.environ, env), \
            mock.patch.object(V4Attention, "_chunk_attend",
                              side_effect=V4Attention._chunk_attend, autospec=True) as road_calls, \
            mock.patch.object(V4LayerStack, "decode_step_paged",
                              side_effect=V4LayerStack.decode_step_paged, autospec=True) as dec:
        lo = 0
        for hi in list(cuts) + [len(tokens)]:
            if lo == 0:
                outs.append(_forward(m, tokens[lo:hi], lo))
            else:
                with torch.no_grad():
                    outs.append(m.stack.prefill_paged(
                        *_chunk_args(m, tokens[lo:hi], lo), comps=m._comps,
                        start_pos=lo)[0])
            lo = hi
    chunk_calls = sum(1 for c in dec.call_args_list if c.kwargs.get("chunk_start") is not None)
    return m, torch.cat(outs, 0), road_calls.call_count, chunk_calls


class ChunkPrefillRoadTest(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(1)
        self.tokens = torch.randint(0, VOCAB, (N_TOK,)).tolist()
        self.one_model = _model()
        self.one = _forward(self.one_model, self.tokens, 0)
        self.one_arenas = _arenas(self.one_model, N_TOK)

    def _check(self, cuts, road=None, expect_road_calls=True):
        m, got, road_calls, dec_calls = _run_chunked(cuts, self.tokens, road)
        torch.testing.assert_close(got, self.one, rtol=1e-4, atol=1e-4)
        arenas = _arenas(m, N_TOK)
        self.assertEqual(set(arenas), set(self.one_arenas))
        for k in self.one_arenas:
            torch.testing.assert_close(arenas[k], self.one_arenas[k], rtol=1e-4, atol=1e-4,
                                       msg=f"arena {k} differs after chunks at {cuts}")
        if expect_road_calls:
            self.assertGreater(road_calls, 0, "chunk 2+ did not take the prefill road")
            self.assertEqual(dec_calls, 0, "chunk 2+ still ran the decode road")
        else:
            self.assertEqual(road_calls, 0, "the decode road still entered the prefill road")
            self.assertGreater(dec_calls, 0, "the decode road did not run")
        return m

    def test_three_block_aligned_chunks(self):
        self._check([128, 256])

    def test_three_chunks_not_aligned_to_ratio_or_window(self):
        # 97 and 203: neither a multiple of 4 (the CSA ratio), 8 (the window)
        # nor 128 (the block); the second chunk crosses a block boundary.
        self._check([97, 203])

    def test_many_short_chunks(self):
        self._check([5, 9, 40, 129, 130, 250])

    def test_decode_road_is_the_same_reference(self):
        self._check([97, 203], road="decode", expect_road_calls=False)

    def test_decode_after_chunked_prefill_matches(self):
        m = self._check([97, 203])
        want = [self.one]
        nxt = int(self.one[-1].argmax())
        for i in range(6):
            a = _decode(self.one_model, nxt, N_TOK + i)
            b = _decode(m, nxt, N_TOK + i)
            torch.testing.assert_close(b, a, rtol=1e-4, atol=1e-4, msg=f"decode step {i}")
            nxt = int(a[-1].argmax())


class RunnerTakesThePrefillRoadTest(unittest.TestCase):
    """A context row through `V4ForCausalLM.forward` (`_forward_paged`'s
    per-row route, the one the served lockstep path also calls as
    `prefill_paged(start_pos=p)`) runs `_chunk_attend`, not the decode
    road's chunk form."""

    def test_context_row_runs_the_chunk_road(self):
        torch.manual_seed(2)
        tokens = torch.randint(0, VOCAB, (60,)).tolist()
        m = _model()
        _forward(m, tokens[:30], 0, n_total=60)
        with mock.patch.object(V4Attention, "_chunk_attend",
                               side_effect=V4Attention._chunk_attend, autospec=True) as road:
            _forward(m, tokens[30:], 30, n_total=60)
        # every compressing-or-not layer of the toy stack runs the chunk road
        self.assertEqual(road.call_count, CFG["num_hidden_layers"])


def _head_rows(call) -> int:
    """How many rows one `V4LayerStack._head` call reduced: its stream is
    ``[..., hc, dim]``."""
    stream = call.args[1]
    return stream.numel() // (stream.shape[-2] * stream.shape[-1])


class LastRowHeadTest(unittest.TestCase):
    """P1b. A 2,048-row chunk 2+ ran
    the vocab head on every row, ``[1, 2048, 129280]`` on V4-Flash, and the
    runner sampled one of them. With ``last_only`` the head reduces one row,
    as the captured chunk road (`_ChunkGraphs`) already does."""

    START, END = 30, 60

    def setUp(self):
        torch.manual_seed(4)
        self.tokens = torch.randint(0, VOCAB, (self.END,)).tolist()

    def _after_first_chunk(self):
        m = _model()
        _forward(m, self.tokens[:self.START], 0, n_total=self.END)
        return m

    def _chunk(self, m, **kw):
        args = _chunk_args(m, self.tokens[self.START:], self.START, self.END)
        with torch.no_grad():
            return m.stack.prefill_paged(*args, comps=m._comps, start_pos=self.START, **kw)

    def test_last_only_equals_the_last_row_of_the_full_head(self):
        for road in ("prefill", "decode"):
            with self.subTest(road=road), \
                    mock.patch.dict(os.environ, {"TND_V4_CHUNK_ROAD": road}):
                a, b = self._after_first_chunk(), self._after_first_chunk()
                full = self._chunk(a)
                with mock.patch.object(V4LayerStack, "_head", side_effect=V4LayerStack._head,
                                       autospec=True) as head:
                    last = self._chunk(b, last_only=True)
                self.assertEqual((1, VOCAB), tuple(last.shape))
                self.assertEqual([1], [_head_rows(c) for c in head.call_args_list])
                torch.testing.assert_close(last[0], full[0, -1])

    def _mtp_after_first_chunk(self):
        with mock.patch.dict(os.environ, {"TND_V4_MTP": "1"}):
            m = _model()
        self.assertTrue(m.spec_active)
        _forward(m, self.tokens[:self.START], 0, n_total=self.END)
        return m

    def test_last_only_with_mtp_heads_the_last_row(self):
        """Under MTP too (part 2), on both
        roads: ``last_only`` returns the last row's logits ``[1, V]`` and the
        same draft as the full head, and the main head reduces one row."""
        for road in ("prefill", "decode"):
            with self.subTest(road=road),                     mock.patch.dict(os.environ, {"TND_V4_CHUNK_ROAD": road}):
                a, b = self._mtp_after_first_chunk(), self._mtp_after_first_chunk()
                full, d_full = self._chunk(a, with_mtp=True)
                with mock.patch.object(V4LayerStack, "_head", side_effect=V4LayerStack._head,
                                       autospec=True) as head:
                    last, d_last = self._chunk(b, last_only=True, with_mtp=True)
                self.assertEqual((1, VOCAB), tuple(last.shape))
                self.assertEqual([1], [_head_rows(c) for c in head.call_args_list])
                torch.testing.assert_close(last[0], full[0, -1])
                self.assertEqual(d_full.tolist(), d_last.tolist())

    def test_the_runner_heads_the_last_row_only(self):
        """`_forward_paged`'s eager chunk road passes ``last_only`` without MTP:
        the head reduces one row, and the chunk's last row equals the last row
        of the stack's full head. The rows before it are never sampled."""
        a, b = self._after_first_chunk(), self._after_first_chunk()
        full = self._chunk(a)                                         # [1, s, V]
        with mock.patch.object(V4LayerStack, "_head", side_effect=V4LayerStack._head,
                               autospec=True) as head:
            out = _forward(b, self.tokens[self.START:], self.START, n_total=self.END)
        self.assertEqual((self.END - self.START, VOCAB), tuple(out.shape))
        self.assertEqual([1], [_head_rows(c) for c in head.call_args_list])
        torch.testing.assert_close(out[-1], full[0, -1])

    def test_with_mtp_the_runner_heads_the_last_row_only(self):
        """Under MTP the runner passes ``last_only`` too (part 2 of
        ): the main head reduces one row
        and the chunk's last row equals the last row of the stack's full MTP
        form. The rows before it are never sampled, as without MTP."""
        a, b = self._mtp_after_first_chunk(), self._mtp_after_first_chunk()
        with torch.no_grad():
            want, _ = a.stack.prefill_paged(
                *_chunk_args(a, self.tokens[self.START:], self.START, self.END),
                comps=a._comps, start_pos=self.START, with_mtp=True)
        with mock.patch.object(b.stack, "prefill_paged", wraps=b.stack.prefill_paged) as pp,                 mock.patch.object(V4LayerStack, "_head", side_effect=V4LayerStack._head,
                                  autospec=True) as head:
            out = _forward(b, self.tokens[self.START:], self.START, n_total=self.END)
        self.assertEqual(1, pp.call_count)
        self.assertTrue(pp.call_args.kwargs.get("last_only", False))
        self.assertEqual([1], [_head_rows(c) for c in head.call_args_list])
        torch.testing.assert_close(out[-1], want[0, -1])


if __name__ == "__main__":
    unittest.main()
