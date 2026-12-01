"""DEC-1 R1 and R2 on a GPU: the Triton kernels against the torch chains they
replace, with EXACT equality (0 differing elements, ``torch.equal``). The CPU
half is `tests/test_v4_index_query_select_flat.py`.

R1, `index_query_rows` (`kernels/v4_index_prefill.py`):
  * equals the torch chain of `V4Indexer.decode_query` (RoPE through complex
    numbers, Hadamard butterfly, fp4 round trip) at per-row positions spread
    over 0..32k, for B in {1, 16, 128}, also from a row-strided input;
  * equals `index_query_prefill` when the positions are ``start + arange``;
  * captured once in a CUDA graph, replays at other positions and equals the
    eager launch there (no position is baked into the launch);
  * `decode_query(positions=)` takes it and equals the chain
    (``TND_V4_FUSED_PREFILL_INDEX=0``);
  * refuses host positions (the kernel would read them as a device address).

R2, the KEY route (`kernels/v4_index_score.py`):
  * the key the score kernel writes equals `low_index_key` of the fp32 kernel's
    masked score after ``+ 0.0``, and a row of -0.0 scores (q = 0, every head
    weight negative) keys as +0.0;
  * `select_blocks_decode_gathered(flat_of=)` gives, per row, the same ids as
    entry numbers + `selected_flat_ids` + ``where`` + int32 (the fused top-k
    writes them in entry order, the chain in score order: compared sorted), on
    random, tie-heavy (q = 0: every score +-0.0) and overflowing (+inf) rows,
    B in {1, 16, 64}, lane widths 2,048 and 4,096, plan-style padding (ids
    past ``n_comp`` are real ids under ``valid = False``);
  * a captured replay equals the eager call;
  * `TND_V4_WIDE_TOPK` (`WideTopKSwitch`): lanes at 16,448 entries (past
    `TOPK_FLAT_MAX_KC`) call `topk_flat_wide` only with the switch on, and then
    give the same ids as the switch-off chain.

Mutation checks: drop the fold ``tl.where(s == 0.0, 0.0, s)`` in
`_low_index_key` -> `test_negative_zero_scores_key_as_positive_zero` fails (and
the B = 16/64 cases of `test_the_key_epilogue_equals_low_index_key`); drop the
``positions.device`` check in `index_query_rows` ->
`test_host_positions_are_refused` fails.
"""
from __future__ import annotations

import os
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

H, D, RD = 64, 128, 64                       # V4-Flash indexer: heads, head dim, rope dim
CUDA = torch.cuda.is_available()


def _freqs(n: int, rd: int, theta: float = 160000.0) -> torch.Tensor:
    inv = 1.0 / (theta ** (torch.arange(0, rd, 2).float() / rd))
    t = torch.arange(n).float()
    return torch.polar(torch.ones(n, rd // 2), torch.outer(t, inv)).to(torch.complex64)


def _chain(q_raw, freqs, pos):
    """`V4Indexer.decode_query`'s torch chain after ``wq_b``: ``[T, H, D]``."""
    from tnd.kernels.v4_rotate import rotate_activation
    from tnd.models.deepseek_v4_attention import apply_rotary_emb
    from tnd.models.deepseek_v4_quant import fp4_act_quant
    q = q_raw.reshape(-1, 1, H, D)
    q = torch.cat([q[..., :-RD], apply_rotary_emb(q[..., -RD:], freqs[pos].unsqueeze(1))], dim=-1)
    return fp4_act_quant(rotate_activation(q), 32)[:, 0]


def _n_diff(a, b) -> int:
    return int((a.float() != b.float()).sum())


@unittest.skipUnless(CUDA, "needs CUDA + Triton")
class IndexQueryRowsTest(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(0)
        self.freqs = _freqs(32768, RD).cuda()

    def test_equals_the_torch_chain_at_spread_positions(self):
        from tnd.kernels.v4_index_prefill import index_query_rows
        for B in (1, 16, 128):
            q_raw = torch.randn(B, H * D, device="cuda", dtype=torch.bfloat16)
            pos = torch.randint(0, 32768, (B,), device="cuda")
            pos[0] = 32767
            if B > 1:
                pos[1] = 0
            got = index_query_rows(q_raw, self.freqs, pos, H, D, RD)
            self.assertEqual(0, _n_diff(got, _chain(q_raw, self.freqs, pos)), f"B={B}")
            # a column slice of a wider GEMM output: the kernel takes its row stride
            wide = torch.randn(B, H * D + 256, device="cuda", dtype=torch.bfloat16)
            got = index_query_rows(wide[:, 256:], self.freqs, pos, H, D, RD)
            self.assertEqual(0, _n_diff(got, _chain(wide[:, 256:].contiguous(), self.freqs, pos)))

    def test_host_positions_are_refused(self):
        # the old gather took a CPU index; the kernel would read it as a device address
        from tnd.kernels.v4_index_prefill import index_query_rows
        q_raw = torch.randn(4, H * D, device="cuda", dtype=torch.bfloat16)
        with self.assertRaises(ValueError):
            index_query_rows(q_raw, self.freqs, torch.arange(4), H, D, RD)

    def test_equals_the_prefill_kernel_on_consecutive_positions(self):
        from tnd.kernels.v4_index_prefill import index_query_prefill, index_query_rows
        S, start = 37, 1000
        q_raw = torch.randn(1, S, H * D, device="cuda", dtype=torch.bfloat16)
        want = index_query_prefill(q_raw, self.freqs, start, H, D, RD)
        got = index_query_rows(q_raw[0], self.freqs, start + torch.arange(S, device="cuda"), H, D, RD)
        self.assertTrue(torch.equal(got, want[0]))

    def test_a_captured_launch_replays_at_other_positions(self):
        from tnd.kernels.v4_index_prefill import index_query_rows
        B = 16
        q_raw = torch.randn(B, H * D, device="cuda", dtype=torch.bfloat16)
        pos = torch.randint(0, 4096, (B,), device="cuda")
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            index_query_rows(q_raw, self.freqs, pos, H, D, RD)           # compile + warm
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = index_query_rows(q_raw, self.freqs, pos, H, D, RD)
        for lo in (0, 9000, 28000):
            pos.copy_(torch.randint(lo, lo + 4096, (B,), device="cuda"))
            g.replay()
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(out, index_query_rows(q_raw, self.freqs, pos, H, D, RD)))
            self.assertEqual(0, _n_diff(out, _chain(q_raw, self.freqs, pos)))

    def test_decode_query_takes_the_kernel_and_equals_the_chain(self):
        from tnd.kernels import v4_index_prefill as qk
        from tnd.models.deepseek_v4_compressor import V4Indexer
        ix = V4Indexer(dim=256, q_lora_rank=1024, index_n_heads=H, index_head_dim=D,
                       rope_head_dim=RD, index_topk=512, ratio=4,
                       dtype=torch.bfloat16, dense_fp8=False).cuda()
        torch.nn.init.normal_(ix.wq_b.weight, std=0.03)
        qr = torch.randn(16, 1, 1024, device="cuda", dtype=torch.bfloat16)
        pos = torch.randint(0, 32768, (16,), device="cuda")
        with torch.no_grad(), mock.patch.object(qk, "index_query_rows",
                                                wraps=qk.index_query_rows) as spy:
            got = ix.decode_query(qr, None, self.freqs, pos)
            self.assertEqual(1, spy.call_count, "the kernel route was not taken")
            with mock.patch.dict(os.environ, {"TND_V4_FUSED_PREFILL_INDEX": "0"}):
                want = ix.decode_query(qr, None, self.freqs, pos)
            self.assertEqual(1, spy.call_count)
        self.assertEqual(0, _n_diff(got, want))


def _old_flat(sel, bt, ratio=4, block_size=256, epb=64):
    from tnd.models.deepseek_v4_paged_compressor import V4PagedCompressor
    geom = SimpleNamespace(ratio=ratio, block_size=block_size, entries_per_block=epb)
    ids, ok = V4PagedCompressor.selected_flat_ids(geom, bt, sel)
    return torch.where(ok, ids, torch.full_like(ids, -1)).to(torch.int32)


@unittest.skipUnless(CUDA, "needs CUDA + Triton")
class SelectFlatKernelTest(unittest.TestCase):

    def _case(self, B, Kc, seed):
        g = torch.Generator().manual_seed(seed)
        N = 50_000
        arena = (torch.randn(N, D, generator=g) * 0.5).to(torch.bfloat16).cuda()
        q = (torch.randn(B, 1, H, D, generator=g) * 0.5).to(torch.bfloat16)
        hw = torch.rand(B, 1, H, generator=g) - 0.3                  # some negative weights
        ids = torch.randint(0, N, (B, Kc), generator=g)              # padding keeps real ids
        n = torch.randint(0, Kc + 1, (B,), generator=g)
        n[0] = Kc
        if B > 2:
            n[1], n[2] = 0, 300                                      # nothing; fewer than k
            q[1:3] = 0                                               # every score +-0.0: ties
        if B > 3:
            hw[3] = 3e38                                             # dot * 3e38 overflows: +inf
        if B > 4:
            # q = 0 under all-negative weights: every term +0 * w < 0, so every
            # score is -0.0 -- the key epilogue's fold is what makes it +0.0
            n[4], q[4] = Kc, 0
            hw[4] = -(hw[4].abs() + 0.1)
        valid = torch.arange(Kc).view(1, -1) < n.view(-1, 1)
        bt = torch.randint(0, N // 64, (B, Kc // 64), generator=g, dtype=torch.int32)
        return (q.cuda(), arena, ids.cuda(), valid.cuda(), hw.cuda(), bt.cuda())

    def test_the_key_epilogue_equals_low_index_key(self):
        from tnd.dsa_index import low_index_key
        from tnd.kernels.v4_index_score import index_score_gathered
        for B, Kc in ((1, 2048), (16, 4096), (64, 2048)):
            q, arena, ids, valid, hw, _ = self._case(B, Kc, B)
            q3, hw2 = q.reshape(B, H, D), hw.reshape(B, H)
            # the 128-entry, 4-warp tile: there the key and the score builds sum the heads
            # in one order. V4's 64 x 2 tile compiles the two builds into different sums
            # (last-bit differences, same top-k sets as fp64: lane D keyacc.py), and this
            # test pins the epilogue, not the sum
            key = index_score_gathered(q3, arena, ids, hw2, valid=valid, block_k=128)
            score = index_score_gathered(q3, arena, torch.where(valid, ids, -1), hw2, block_k=128)
            want = low_index_key(score.masked_fill(~valid, float("-inf")) + 0.0)
            self.assertTrue(torch.equal(key, want), f"B={B} Kc={Kc}")

    def test_negative_zero_scores_key_as_positive_zero(self):
        # row 4 scores -0.0 wherever the head sum keeps the sign (a reduction with
        # no +0 seed); its key must carry +0.0's high word, 0, which only the
        # epilogue's fold gives (`_low_index_key`)
        from tnd.kernels.v4_index_score import index_score_gathered
        q, arena, ids, valid, hw, _ = self._case(16, 2048, 5)
        q3, hw2 = q.reshape(16, H, D), hw.reshape(16, H)
        if not torch.signbit(index_score_gathered(q3, arena, ids, hw2)[4]).all():
            self.skipTest("this build's head sum gives +0.0: nothing reaches the fold")
        key = index_score_gathered(q3, arena, ids, hw2, valid=valid)[4]
        self.assertTrue(torch.equal(key >> 32, torch.zeros_like(key)))

    def test_flat_ids_equal_todays_chain(self):
        from tnd.dsa_index import select_blocks_decode_gathered
        for B, Kc in ((1, 2048), (16, 4096), (64, 2048), (64, 4096)):
            q, arena, ids, valid, hw, bt = self._case(B, Kc, 100 + B)
            got = select_blocks_decode_gathered(q, arena, ids, valid, hw, 512,
                                                flat_of=(bt, 4, 256, 64))
            want = _old_flat(select_blocks_decode_gathered(q, arena, ids, valid, hw, 512), bt)
            self.assertEqual(torch.int32, got.dtype)
            got, want = got.sort(-1).values, want.sort(-1).values      # entry vs score order
            self.assertTrue(torch.equal(got, want), f"B={B} Kc={Kc}: "
                            f"{int((got != want).sum())} ids differ")

    def test_a_captured_selection_replays_equal(self):
        from tnd.dsa_index import select_blocks_decode_gathered
        q, arena, ids, valid, hw, bt = self._case(16, 4096, 7)

        def run():
            return select_blocks_decode_gathered(q, arena, ids, valid, hw, 512,
                                                 flat_of=(bt, 4, 256, 64))
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            run()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = run()
        q.copy_(torch.randn_like(q.float()).to(q.dtype))
        g.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(out, run()))


@unittest.skipUnless(CUDA, "needs CUDA + Triton")
class WideTopKSwitch(unittest.TestCase):
    """``TND_V4_WIDE_TOPK``: a lane past `TOPK_FLAT_MAX_KC` takes `topk_flat_wide`
    only when the switch is on (the default since 2026-11-10). ``0``: the wide call
    never runs."""
    KC = 16448                                   # 16,384 + 64: past the cap, a multiple of 64

    def _case(self, B, seed):
        return SelectFlatKernelTest._case(self, B, self.KC, seed)

    def _select(self):
        from tnd.dsa_index import select_blocks_decode_gathered
        q, arena, ids, valid, hw, bt = self._case(4, 21)
        return select_blocks_decode_gathered(q, arena, ids, valid, hw, 512,
                                             flat_of=(bt, 4, 256, 64))

    def test_zero_turns_it_off_and_the_wide_call_does_not_run(self):
        from tnd import dsa_index
        from tnd.kernels import v4_index_score
        with mock.patch.dict(os.environ, {"TND_V4_WIDE_TOPK": "0"}), \
                mock.patch.object(v4_index_score, "topk_flat_wide",
                                  wraps=v4_index_score.topk_flat_wide) as spy:
            self.assertFalse(dsa_index.wide_topk_on())
            self._select()
        spy.assert_not_called()

    def test_on_by_default(self):
        from tnd import dsa_index
        with mock.patch.dict(os.environ):
            os.environ.pop("TND_V4_WIDE_TOPK", None)          # unset, not "1"
            self.assertTrue(dsa_index.wide_topk_on())

    def test_on_takes_flashinfer_and_equals_the_chain_off(self):
        from tnd.kernels import v4_index_score
        if not v4_index_score.wide_topk_available():
            self.skipTest("FlashInfer top_k cannot run on this box")
        with mock.patch.dict(os.environ, {"TND_V4_WIDE_TOPK": "0"}):
            off = self._select()
        with mock.patch.dict(os.environ, {"TND_V4_WIDE_TOPK": "1"}), \
                mock.patch.object(v4_index_score, "topk_flat_wide",
                                  wraps=v4_index_score.topk_flat_wide) as spy:
            on = self._select()
        spy.assert_called_once()
        self.assertEqual(torch.int32, on.dtype)
        self.assertTrue(torch.equal(on.sort(-1).values, off.sort(-1).values),
                        f"{int((on.sort(-1).values != off.sort(-1).values).sum())} ids differ")


if __name__ == "__main__":
    unittest.main()
