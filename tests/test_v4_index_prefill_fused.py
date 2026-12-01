"""The fused indexer prefill selection (`kernels/v4_index_prefill`) against the torch
chain it replaces: RoPE + Hadamard + fp4 on the queries, `build_dsa_index` on the
scores.

GPU (CUDA + Triton): `FusedIndexerPrefillTest`, `IndexQueryTilesTest`. CPU, no Triton needed:
  * `IndexQueryLaunchTest`: what `index_query_prefill` hands `_index_query_kernel`,
    a recorder standing in for the Triton kernel (`index_query_rows` refuses a CPU
    tensor before its launch; tests/test_v4_index_query_select_flat_gpu.py pins it);
  * `ChunkRoadIndexQueryTest`: chunk 2+ (`V4Attention._chunk_lists`) builds its
    indexer query with `index_query_rows` at the rows' own positions, eager and in
    the capture form (`V4Indexer.decode_query` with the device positions takes the
    kernel, DEC-1 R1), never the torch chain;
  * `RowPositionsTest`, `EveryTableTest`: the per-layer positions and the unread
    ratio-4 ``every`` table are gone from the chunk road.
Rows 1, 7 and 8 of the 2026-10-14 V4 chunk copy census.
tests/test_v4_chunk_index_query_gpu.py checks `index_query_rows` against
`decode_query` on the GPU, bit for bit and under CUDA-graph replay."""
from __future__ import annotations

import contextlib
import os
import sys
import types
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

import test_v4_chunk_graph_mode as gm  # noqa: E402
import test_v4_chunk_prefill_road as road  # noqa: E402


try:
    import triton
    import triton.language as tl
    from tnd.kernels.v4_index_prefill import _e2m1_round

    @triton.jit
    def _e2m1_round_kernel(x_ptr, y_ptr, HW: tl.constexpr):
        i = tl.program_id(0) * 1024 + tl.arange(0, 1024)
        tl.store(y_ptr + i, _e2m1_round(tl.load(x_ptr + i), HW))
except ImportError:                                  # no Triton: the GPU classes skip
    pass


def _freqs(n: int, rd: int, theta: float = 10000.0) -> torch.Tensor:
    inv = 1.0 / (theta ** (torch.arange(0, rd, 2).float() / rd))
    t = torch.arange(n).float()
    return torch.polar(torch.ones(n, rd // 2), torch.outer(t, inv)).to(torch.complex64)


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA + Triton")
class FusedIndexerPrefillTest(unittest.TestCase):
    def _run(self, B, S, K, lengths, ratio=4, topk=512, offset=300, seed=0):
        from tnd.dsa_index import build_dsa_index
        from tnd.models.deepseek_v4_attention import apply_rotary_emb
        from tnd.models.deepseek_v4_quant import fp4_act_quant
        from tnd.kernels.v4_rotate import rotate_activation
        from tnd.kernels.v4_index_prefill import index_query_prefill, index_select_prefill
        torch.manual_seed(seed)
        dev = "cuda"; H, HD, RD = 64, 128, 64
        q_raw = torch.randn(B, S, H * HD, device=dev, dtype=torch.bfloat16)
        idx_kv = fp4_act_quant(rotate_activation(torch.randn(B, K, HD, device=dev, dtype=torch.bfloat16)), 32)
        hw = torch.randn(B, S, H, device=dev, dtype=torch.float32) * 0.1
        freqs = _freqs(4096, RD).to(dev)
        L = torch.tensor(lengths, device=dev) if lengths is not None else None
        # torch reference
        q = q_raw.unflatten(-1, (H, HD))
        q = torch.cat([q[..., :-RD], apply_rotary_emb(q[..., -RD:], freqs[:S])], dim=-1)
        q_ref = fp4_act_quant(rotate_activation(q), 32)
        idx_ref = build_dsa_index(q_ref.float(), idx_kv.float(), hw, topk, ratio, offset=offset,
                                  prefill=True, lengths=L)
        # fused
        q4 = index_query_prefill(q_raw, freqs, 0, H, HD, RD, 32)
        idx_got = index_select_prefill(q4, idx_kv, hw, topk, ratio, offset, L)
        return q_ref, q4, idx_ref, idx_got

    def _check(self, *a, **k):
        q_ref, q4, idx_ref, idx_got = self._run(*a, **k)
        self.assertEqual(q_ref.shape, q4.shape)
        # The kernel's Hadamard is a tensor-core sum, the reference's a butterfly:
        # a sum within an fp32 ulp of a bf16 midpoint rounds apart, and the fp4
        # round can carry it (test_topk_binds: 1 of 33.5M elements, its exact sum
        # 0.35 fp32 ulp from the midpoint). Allowed: 1 element per 4M.
        dq = (q_ref.float() - q4.float()).abs()
        n = int((dq > 0).sum())
        self.assertLessEqual(n, max(1, dq.numel() >> 22),
                             f"query transform differs at {n} elements, max {dq.max():.4g}")
        self.assertEqual(idx_ref.shape, idx_got.shape)
        # the -1 pattern (visibility) must be identical; the visible ids equal as SETS
        # per query (fp32 accumulation order may reorder near-ties)
        self.assertTrue(torch.equal(idx_ref < 0, idx_got < 0), "visibility masks differ")
        B, S, k = idx_ref.shape
        mism = 0
        for b in range(B):
            for s in range(S):
                a_ = set(idx_ref[b, s][idx_ref[b, s] >= 0].tolist()); g_ = set(idx_got[b, s][idx_got[b, s] >= 0].tolist())
                if a_ != g_:
                    mism += 1
        self.assertLessEqual(mism, max(1, (B * S) // 50), f"{mism} of {B * S} queries select a different set")

    def test_ragged_batch_ratio4(self):
        self._check(3, 300, 75, [300, 133, 7])

    def test_single_prompt_no_lengths(self):
        self._check(1, 512, 128, None)

    def test_topk_binds(self):
        self._check(2, 2048, 512, [2048, 1500], topk=512)

    def test_small_k(self):
        self._check(2, 60, 15, [60, 20])

    def test_query_at_a_later_start(self):
        """Chunk 2+ rotates at ``p + t``: the int-start and the device-positions
        forms both equal the torch chain on ``freqs[p:p + S]``."""
        from tnd.models.deepseek_v4_attention import apply_rotary_emb
        from tnd.models.deepseek_v4_quant import fp4_act_quant
        from tnd.kernels.v4_rotate import rotate_activation
        from tnd.kernels.v4_index_prefill import index_query_prefill, index_query_rows
        dev = "cuda"; H, HD, RD, S = 64, 128, 64, 300
        freqs = _freqs(8192 + S, RD).to(dev)
        for p in (128, 457, 8192):
            with self.subTest(start=p):
                torch.manual_seed(p)
                q_raw = torch.randn(1, S, H * HD, device=dev, dtype=torch.bfloat16)
                q = q_raw.unflatten(-1, (H, HD))
                q = torch.cat([q[..., :-RD], apply_rotary_emb(q[..., -RD:], freqs[p:p + S])], dim=-1)
                want = fp4_act_quant(rotate_activation(q), 32)
                got_int = index_query_prefill(q_raw, freqs, p, H, HD, RD, 32)
                got_rows = index_query_rows(q_raw[0], freqs, torch.arange(S, device=dev) + p,
                                            H, HD, RD, 32).view(1, S, H, HD)
                self.assertEqual(int((want != got_int).sum()), 0)
                self.assertEqual(int((want != got_rows).sum()), 0)


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA + Triton")
class IndexQueryTilesTest(unittest.TestCase):
    """`_index_query_kernel`'s own parts against the torch chain: the e2m1 round on
    both of its routes, the ``rint`` route end to end (what a pre-sm_100 GPU
    runs), and tiles that end part-way through, on both tile sizes and with
    several tiles per program (``_query_launch`` answers 8 programs)."""

    def test_e2m1_round_both_routes(self):
        from tnd.models.deepseek_v4_quant import round_to_e2m1
        # every bf16 value of magnitude <= 8: each tie, and the clamp past 6
        bits = torch.arange(0, 1 << 15, dtype=torch.int32).to(torch.int16)
        v = bits.view(torch.bfloat16).float()
        v = v[v.isfinite() & (v <= 8.0)]
        v = torch.cat([v, -v]).cuda()
        v = torch.nn.functional.pad(v, (0, -v.numel() % 1024))
        want = round_to_e2m1(v.clamp(-6.0, 6.0))
        for hw in (True, False):
            with self.subTest(hw=hw):
                got = torch.empty_like(v)
                _e2m1_round_kernel[(v.numel() // 1024,)](v, got, HW=hw)
                self.assertEqual(int((got != want).sum()), 0)

    def _check(self, H, T, fn, hw=None, start=None):
        """``fn`` (`index_query_rows`'s signature) against the torch chain at random
        positions, or at ``start + arange(T)``."""
        from tnd.kernels import v4_index_prefill as K
        HD, RD = 128, 64
        g = torch.Generator(device="cuda").manual_seed(T)
        freqs = _freqs(40_000, RD).cuda()
        q_raw = torch.randn(T, H * HD, device="cuda", generator=g).to(torch.bfloat16)
        pos = (torch.randint(0, 40_000, (T,), device="cuda", generator=g) if start is None
               else torch.arange(T, device="cuda") + start)
        want = _rows_twin([])(q_raw, freqs, pos, H, HD, RD)
        hw = K._query_launch(0)[1] if hw is None else hw
        with mock.patch.object(K, "_query_launch", lambda index: (8, hw)):
            got = fn(q_raw, freqs, pos, H, HD, RD)
        self.assertEqual(int((got.reshape(want.shape) != want).sum()), 0)

    def test_rint_route(self):
        from tnd.kernels.v4_index_prefill import index_query_rows
        self._check(64, 300, index_query_rows, hw=False)

    def test_tiles_that_end_part_way(self):
        """8 heads: 13 tokens are 104 rows (32-row tiles, the last holds 8), 1,201
        tokens 9,608 rows (64-row tiles, the last holds 8; ~19 per program)."""
        from tnd.kernels.v4_index_prefill import index_query_prefill, index_query_rows

        def prefill_at_37(q_raw, freqs, pos, H, HD, RD):        # the int-start form
            return index_query_prefill(q_raw.unsqueeze(0), freqs, 37, H, HD, RD)
        for T in (13, 1201):
            with self.subTest(tokens=T):
                self._check(8, T, index_query_rows)
                self._check(8, T, prefill_at_37, start=37)

    def test_tp_head_counts(self):
        """A rank's share of the 64 heads under tensor parallelism (TP 2 and 4):
        32 and 16 heads; 13 tokens of 16 heads take 32-row tiles, the rest 64."""
        from tnd.kernels.v4_index_prefill import index_query_rows
        for H in (32, 16):
            for T in (13, 1201):
                with self.subTest(heads=H, tokens=T):
                    self._check(H, T, index_query_rows)


class _Launch:
    """Stands in for a Triton kernel: records each ``kernel[grid](*args, **kw)``."""

    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        return lambda *args, **kw: self.calls.append((grid, args, kw))


class IndexQueryLaunchTest(unittest.TestCase):
    """What `index_query_prefill` hands `_index_query_kernel`. CPU only: a recorder
    replaces the Triton kernel, as `HeadsRopeDispatchTest` in
    tests/test_v4_decode_fused.py does, and the device query (`_query_launch`)
    answers 8 programs with the hardware e2m1 convert."""

    H, HD, RD, BLK, PROGS = 2, 8, 4, 4, 8

    def _launch(self, fn, *args):
        from tnd.kernels import v4_index_prefill as K
        rec = _Launch()
        with mock.patch.object(K, "_index_query_kernel", rec, create=True), \
                mock.patch.object(K, "_query_launch", lambda index: (self.PROGS, True)):
            out = fn(*args)
        return out, rec.calls

    def _kw(self, pos_ptr: bool, block: int):
        return dict(HD=self.HD, RD=self.RD, H=self.H, HSCALE=self.HD ** -0.5,
                    FP4_BLOCK=self.BLK, HAVE_POS=pos_ptr, BLOCK=block, FP4_HW=True, MX4=False, num_warps=4)

    def test_prefill_form_keeps_its_int_start(self):
        from tnd.kernels.v4_index_prefill import index_query_prefill
        b, s, w = 2, 3, self.H * self.HD
        q = torch.randn(b, s, w).to(torch.bfloat16)
        out, calls = self._launch(index_query_prefill, q, _freqs(64, self.RD), 7,
                                  self.H, self.HD, self.RD, self.BLK)
        grid, args, kw = calls[0]
        self.assertEqual(grid, (1,))
        self.assertEqual(args[4:9], (7, s, b * s * self.H, w, w))
        self.assertEqual(args[10], 0)                 # bf16 form: the scale pointer is unread
        # 12 rows: fewer than 8 x programs, so 16-row tiles (`query_block`, row Q of
        # the V4 decode-step gaps): the rule reads the row count, not the form
        self.assertEqual(kw, self._kw(False, 16))
        self.assertEqual(out.shape, (b, s, self.H, self.HD))

    def test_tiles_and_programs(self):
        """32-row tiles while 64-row tiles would number fewer than the SMs
        (``PROGS / 2``); then 64-row tiles, at most ``PROGS`` programs."""
        from tnd.kernels.v4_index_prefill import index_query_prefill
        for s, block, grid in ((127, 32, 8), (128, 64, 4), (1000, 64, 8)):
            with self.subTest(rows=s * self.H):
                q = torch.randn(1, s, self.H * self.HD).to(torch.bfloat16)
                _, calls = self._launch(index_query_prefill, q, _freqs(64, self.RD), 0,
                                        self.H, self.HD, self.RD, self.BLK)
                self.assertEqual(calls[0][0], (grid,))
                self.assertEqual(calls[0][2]["BLOCK"], block)

    def test_rows_forms_pick_their_kernel(self):
        """`index_query_rows`: V4's form (Hadamard, power-of-two scale, no
        ``dst``) takes the tiled kernel; DeepSeek-V4.1's forms (no Hadamard, the
        e4m3 scale, a ``dst`` scatter) take `_index_query_row_kernel`, one
        program per (token, head), with their flags passed through."""
        from tnd.kernels import v4_index_prefill as K

        class OnCuda(torch.Tensor):
            @property
            def is_cuda(self):
                return True
        T, w = 3, self.H * self.HD
        q = torch.randn(T, w).to(torch.bfloat16).as_subclass(OnCuda)
        pos = torch.arange(T).as_subclass(OnCuda)
        dst = torch.tensor([4, 0, 2])
        arena = torch.zeros(5, w, dtype=torch.bfloat16)
        cases = (({}, None),
                 (dict(hadamard=False), (False, False, False)),
                 (dict(e4m3_scale=True), (True, True, False)),
                 (dict(hadamard=False, e4m3_scale=True, dst=dst, out=arena), (False, True, True)))
        for extra, row_flags in cases:
            with self.subTest(**{k: v for k, v in extra.items() if k not in ("dst", "out")},
                              dst=extra.get("dst") is not None):
                tiled, rows = _Launch(), _Launch()
                with mock.patch.object(K, "_index_query_kernel", tiled, create=True), \
                        mock.patch.object(K, "_index_query_row_kernel", rows, create=True), \
                        mock.patch.object(K, "_query_launch", lambda index: (self.PROGS, True)), \
                        mock.patch.object(K, "HAVE_TRITON", True):
                    out = K.index_query_rows(q, _freqs(64, self.RD), pos, self.H, self.HD,
                                             self.RD, self.BLK, **extra)
                if row_flags is None:
                    self.assertEqual((len(tiled.calls), len(rows.calls)), (1, 0))
                    self.assertEqual(out.shape, (T, self.H, self.HD))
                    continue
                self.assertEqual((len(tiled.calls), len(rows.calls)), (0, 1))
                grid, _args, kw = rows.calls[0]
                self.assertEqual(grid, (T, self.H))
                self.assertEqual((kw["HADAMARD"], kw["E4M3"], kw["SCATTER"]), row_flags)
                self.assertIsNone(out) if row_flags[2] else self.assertEqual(
                    out.shape, (T, self.H, self.HD))


def _rows_twin(calls):
    """`index_query_rows` in torch: `decode_query`'s chain after `wq_b`, at the
    positions it is handed (``freqs_cis[positions]``, one per row)."""
    def index_query_rows(q_raw, freqs_cis, positions, n_heads, head_dim, rope_dim,
                         fp4_block=32):
        from tnd.kernels.v4_rotate import rotate_activation
        from tnd.models.deepseek_v4_attention import apply_rotary_emb
        from tnd.models.deepseek_v4_quant import fp4_act_quant
        calls.append(positions)
        q = q_raw.reshape(-1, 1, n_heads, head_dim)
        f = freqs_cis[positions].unsqueeze(1)
        q = torch.cat([q[..., :-rope_dim], apply_rotary_emb(q[..., -rope_dim:], f)], dim=-1)
        return fp4_act_quant(rotate_activation(q), fp4_block).reshape(-1, n_heads, head_dim)
    return index_query_rows


@contextlib.contextmanager
def _chunk_road(fused: bool):
    """Count `index_query_rows` and `decode_query` calls. ``fused``: force the fused
    gate on (the CPU twin is fp32 on the CPU) and stand the kernel in with
    `_rows_twin`. `decode_query` is the entry both routes share (DEC-1 R1): with
    the gate on, each call must reach `index_query_rows`."""
    import tnd.kernels.v4_index_prefill as K
    import tnd.models.deepseek_v4_compressor as C
    seen = {"rows": [], "decode": 0}
    real = C.V4Indexer.decode_query

    def decode_query(self, *a, **k):
        seen["decode"] += 1
        return real(self, *a, **k)
    with contextlib.ExitStack() as st:
        st.enter_context(mock.patch.object(C.V4Indexer, "decode_query", decode_query))
        st.enter_context(mock.patch.object(K, "index_query_rows", _rows_twin(seen["rows"])))
        if fused:
            st.enter_context(mock.patch.object(C, "_fused_prefill_index_ok", lambda x: True))
        yield seen


def _second(m, tokens, p, **kw):
    """Every row's logits of the chunk ``[p, gm.N)`` on the prefill road."""
    start = kw.pop("start_pos", p)
    with torch.no_grad():
        return m.stack.prefill_paged(torch.tensor([tokens[p:gm.N]]), m._win, gm._row(),
                                     gm._slots(p, gm.N), comps=m._comps,
                                     start_pos=start, **kw)


def _first(tokens, p):
    m = road._model()
    road._forward(m, tokens[:p], 0, n_total=gm.N)
    return m


def _csa_layers(m) -> int:
    return sum(1 for blk in m.stack.blocks if blk.attn.indexer is not None)


class ChunkRoadIndexQueryTest(unittest.TestCase):
    """Chunk 2+ on the prefill road builds the indexer query with ONE
    `index_query_rows` call per CSA layer, at the rows' own positions, in place of
    `V4Indexer.decode_query`'s torch chain (census row 1; DEC-1 R1).

    CPU twin of tests/test_v4_chunk_prefill_road.py: toy V4, CSA ratio 4 with
    index_topk 2, so every CSA layer of these chunks selects. The fused gate is
    forced on and `_rows_twin` stands in for the kernel. The chunk's logits equal
    the unpatched road's (`decode_query` with ``freqs_cis[p:p + s]``) only if the
    positions handed over are the rows' own: a representative or frozen start
    moves them."""

    def setUp(self):
        torch.manual_seed(3)
        self.tokens = torch.randint(0, road.VOCAB, (gm.N,)).tolist()

    def test_eager_chunk_takes_the_kernel_at_its_own_positions(self):
        for p in (128, 457):
            with self.subTest(start=p):
                with _chunk_road(fused=False) as ref:
                    want = _second(_first(self.tokens, p), self.tokens, p)
                m = _first(self.tokens, p)
                with _chunk_road(fused=True) as seen:
                    got = _second(m, self.tokens, p)
                n_csa = _csa_layers(m)
                self.assertGreater(n_csa, 0)
                self.assertEqual(ref["decode"], n_csa, "the reference road selects on every CSA layer")
                self.assertEqual(ref["rows"], [])
                self.assertEqual(len(seen["rows"]), n_csa)
                self.assertEqual(seen["decode"], n_csa, "a decode_query call took the torch chain")
                for pos in seen["rows"]:
                    self.assertTrue(torch.equal(pos, torch.arange(gm.N - p) + p))
                torch.testing.assert_close(got, want, rtol=0, atol=0)

    def test_capture_form_reads_the_device_start(self):
        # representative start 128, real start 256 (`_ChunkGraphs`): the
        # positions must come from `p_dev`
        with _chunk_road(fused=False):
            want = _second(_first(self.tokens, 256), self.tokens, 256)
        m = _first(self.tokens, 256)
        with _chunk_road(fused=True) as seen:
            got = _second(m, self.tokens, 256, start_pos=128,
                          p_dev=torch.tensor(256), ctx_bucket=gm.CTX)
        self.assertEqual(len(seen["rows"]), _csa_layers(m))
        self.assertEqual(seen["decode"], len(seen["rows"]))
        for pos in seen["rows"]:
            self.assertTrue(torch.equal(pos, torch.arange(gm.N - 256) + 256),
                            "positions from the representative start, not p_dev")
        torch.testing.assert_close(got[0, -1], want[0, -1], rtol=1e-4, atol=1e-4)

    def test_off_the_fused_gate_the_torch_chain_runs(self):
        # the CPU twin is fp32 on the CPU: the real gate is closed
        m = _first(self.tokens, 256)
        with _chunk_road(fused=False) as seen:
            _second(m, self.tokens, 256)
        self.assertEqual(seen["rows"], [])
        self.assertEqual(seen["decode"], _csa_layers(m))


class RowPositionsTest(unittest.TestCase):
    """`_row_positions`: the rows' positions, read from what the layer loop built
    once per call instead of rebuilt in every layer (census row 7)."""

    def test_reads_pos_flat_at_any_start(self):
        from tnd.models.deepseek_v4_attention import _row_positions
        pf = torch.arange(5) + 457
        for start in (0, 457):
            with self.subTest(start=start):
                self.assertIs(_row_positions({"pos_flat": pf}, start, 1, 5, "cpu"), pf)

    def test_a_ragged_forward_carries_its_own(self):
        from tnd.models.deepseek_v4_attention import _row_positions
        rg = types.SimpleNamespace(pos=torch.tensor([3, 4, 9]))
        self.assertIs(_row_positions({"ragged": rg, "pos_flat": torch.arange(3)}, 0, 1, 3, "cpu"),
                      rg.pos)

    def test_built_from_the_start_without_them(self):
        from tnd.models.deepseek_v4_attention import _row_positions
        self.assertTrue(torch.equal(_row_positions({}, 457, 1, 5, "cpu"), torch.arange(5) + 457))
        self.assertTrue(torch.equal(_row_positions(None, 0, 2, 3, "cpu"),
                                    torch.tensor([0, 1, 2, 0, 1, 2])))

    def test_capture_form_builds_from_p_dev(self):
        from tnd.models.deepseek_v4_attention import _row_positions
        got = _row_positions({"p_dev": torch.tensor(256)}, 128, 1, 4, "cpu")
        self.assertTrue(torch.equal(got, torch.arange(4) + 256))


class EveryTableTest(unittest.TestCase):
    """The ratio-4 ``every`` table (each visible entry, ``-1`` elsewhere, ``[s,
    n_ent]`` int64) is built only for a layer that does not select (census row
    8). The HCA layer (ratio 128, no indexer) still builds and reads its own."""

    def _cache(self, p, n):
        from tnd.models.deepseek_v4_attention import V4Attention
        torch.manual_seed(3)
        tokens = torch.randint(0, road.VOCAB, (gm.N,)).tolist()
        seen = []
        real = V4Attention._chunk_lists

        def chunk_lists(self, *a):
            out = real(self, *a)
            seen.append(a[5].get("chunk_cache"))                  # `paged`
            return out
        m = road._model()
        road._forward(m, tokens[:p], 0, n_total=gm.N)
        with mock.patch.object(V4Attention, "_chunk_lists", chunk_lists), torch.no_grad():
            m.stack.prefill_paged(torch.tensor([tokens[p:p + n]]), m._win, gm._row(),
                                  gm._slots(p, p + n), comps=m._comps, start_pos=p)
        self.assertTrue(seen)
        self.assertTrue(all(c is seen[0] for c in seen), "one chunk cache per chunk")
        return seen[0]

    def test_selecting_layers_skip_it(self):
        cc = self._cache(256, 256)                     # 128 entries > index_topk 2
        self.assertIn(("ent", 4), cc)
        self.assertNotIn(("every", 4), cc)
        self.assertIn(("every", 128), cc)

    def test_a_layer_under_index_topk_builds_it(self):
        cc = self._cache(4, 4)                         # 2 entries, index_topk 2
        self.assertIn(("every", 4), cc)


if __name__ == "__main__":
    unittest.main()
