"""DeepSeek-V4.1's paged decode road (``TND_V41_DECODE_ROAD``, default ``fast``)
against the reference road (``TND_V41_DECODE_ROAD=reference``).

Part of running V4.1 on V4's kernels, step A.

What is pinned:
1. A batch of three sequences of different lengths decodes bit-identically on
   both roads, over several steps, when the decode road's top-k is the per-row
   one. Their lengths straddle ratio-2 group ends, and they hold more entries
   than ``index_topk``, so the selection, the candidate mask and the parked
   ratio-2 rows all matter. The decode road's own top-k runs over the padded
   width; it picks entries of the same scores as the per-row one, but where bf16
   scores tie exactly it may pick other entries (seen on x86 at step 7 of 7,
   B200 box 2026-10-21; greedy tokens equal at every step).
2. A pure-decode step (``num_prefills == 0``) through ``forward`` reads nothing
   back from the GPU (MoE and Engram exempt: their CPU fallbacks loop on the
   host; V4MoE's stacked kernels do not). Its logits equal the mixed route's.
3. The decode road never copies a row's compressed history. The only gather of
   a whole row is the indexer's key gather.
4. The CUDA road's addressing (left-packed window ids into the pass's window
   table, arena flat ids for the entries) gives the same attention as the CPU
   road, checked through ``sparse_attn_2src``'s torch twin.

    python3 -m pytest tests/test_deepseek_v41_decode_road.py -v
"""
from __future__ import annotations

import contextlib
import os
import sys
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

BS = 16
LENS = (40, 23, 33)                 # prompt lengths: even, odd, odd
TABLES = ([5, 9, 2, 7, 11, 13], [1, 3, 14, 4, 6, 8], [10, 12, 15, 16, 17, 18])


@contextlib.contextmanager
def _road(name):
    with mock.patch.dict(os.environ, {"TND_V41_DECODE_ROAD": name}):
        yield


@contextlib.contextmanager
def _no_host_reads(model):
    """Every tensor-to-Python read raises, except inside the MoE and Engram (CPU
    fallbacks; the serving path runs V4MoE's stacked kernels)."""
    names = ["item", "tolist", "__int__", "__bool__", "__float__", "__index__", "numpy"]
    saved = {n: getattr(torch.Tensor, n) for n in names}

    def boom(name):
        def f(self, *a, **k):
            raise RuntimeError(f"device->host read via Tensor.{name}() on the decode road")
        return f

    def arm():
        for n in names:
            setattr(torch.Tensor, n, boom(n))

    def disarm():
        for n, fn in saved.items():
            setattr(torch.Tensor, n, fn)

    def exempt(fn):
        def run(*a, **k):
            disarm()
            try:
                return fn(*a, **k)
            finally:
                arm()
        return run

    patched = []
    for blk in model.layers:
        for mod in (blk.ffn, blk.engram):
            if mod is not None:
                patched.append((mod, mod.forward))
                mod.forward = exempt(mod.forward)
    arm()
    try:
        yield
    finally:
        disarm()
        for mod, fwd in patched:
            mod.forward = fwd


def _topk_per_row(s, n_ent, k):
    """The reference road's selection: each row's top-k over its own entries, in
    position order; padded with an out-of-range id."""
    out = torch.full((s.shape[0], k), 10 ** 9, dtype=torch.long, device=s.device)
    for b in range(s.shape[0]):
        n = int(n_ent[b])
        kk = min(k, n)
        if kk:
            out[b, :kk] = s[b, :n].topk(kk, sorted=False).indices.sort().values
    return out


def _slots(bt_row, positions):
    return torch.tensor([int(bt_row[p // BS]) * BS + p % BS for p in positions])


@unittest.skipIf(torch is None, "torch not installed")
class DecodeRoad(unittest.TestCase):
    def setUp(self):
        from test_deepseek_v41_model import _pair
        _, self.args, _, self.eager = _pair()
        g = torch.Generator().manual_seed(11)
        self.prompts = [torch.randint(0, self.args.vocab_size, (n,), generator=g) for n in LENS]
        self.bt = torch.tensor(TABLES, dtype=torch.int32)

    def _runner(self):
        from tnd.models.deepseek_v41_paged import V41PagedRunner
        return V41PagedRunner(self.eager, num_blocks=24, block_size=BS)

    def _prefill(self, r):
        """Each prompt alone, then the last token's logits per row."""
        outs = []
        for i, x in enumerate(self.prompts):
            n = x.numel()
            lg = r(x, torch.arange(n), slot_mapping=_slots(self.bt[i], range(n)),
                   block_table=self.bt[i:i + 1], query_start_loc=torch.tensor([0, n]))
            outs.append(lg[-1])
        return torch.stack(outs)

    def _step(self, r, toks, pos, pure: bool, guard=None):
        sm = torch.stack([_slots(self.bt[i], [int(pos[i])])[0] for i in range(len(toks))])
        kw = dict(slot_mapping=sm, block_table=self.bt)
        if pure:
            kw.update(num_decodes=len(toks), num_prefills=0, max_seq_len=int(pos.max()) + 1)
        else:
            kw.update(query_start_loc=torch.arange(len(toks) + 1))
        with (guard(self.eager) if guard else contextlib.nullcontext()):
            return r(toks, pos, **kw)

    def _decode(self, road, steps, pure=False, guard=None):
        with _road(road), torch.inference_mode():
            r = self._runner()
            lg = self._prefill(r)
            pos = torch.tensor(LENS)
            out = [lg]
            for _ in range(steps):
                toks = lg.argmax(-1)
                lg = self._step(r, toks, pos, pure, guard)
                out.append(lg)
                pos = pos + 1
        return out

    def test_the_road_is_taken(self):
        from tnd.models.deepseek_v41_paged import V41PagedRunner
        calls = []
        real = V41PagedRunner._attention_decode

        def spy(self, *a, **k):
            calls.append(1)
            return real(self, *a, **k)
        with mock.patch.object(V41PagedRunner, "_attention_decode", spy):
            self._decode("fast", 1)
        self.assertEqual(len(calls), len(self.eager.layers))
        calls.clear()
        with mock.patch.object(V41PagedRunner, "_attention_decode", spy):
            self._decode("reference", 1)
        self.assertEqual(calls, [])

    def test_batch_decode_equals_the_reference_road(self):
        """Bit for bit, with the per-row top-k: the addressing, the batched compressor
        and key writes, and the attention over the selected rows are exact."""
        from tnd.models.deepseek_v41_paged import V41PagedRunner
        want = self._decode("reference", 6)
        with mock.patch.object(V41PagedRunner, "_topk_entries", staticmethod(_topk_per_row)):
            got = self._decode("fast", 6)
        for k, (a, b) in enumerate(zip(want, got)):
            self.assertTrue(torch.equal(a, b), f"step {k}: max diff {(a - b).abs().max()}")

    def test_padded_topk_decodes_the_same_tokens(self):
        """The road's own top-k: the same greedy tokens as the reference road."""
        want = self._decode("reference", 6)
        got = self._decode("fast", 6)
        for k, (a, b) in enumerate(zip(want, got)):
            self.assertTrue(torch.equal(a.argmax(-1), b.argmax(-1)), f"step {k}")

    def test_padded_topk_picks_the_same_scores(self):
        """With many exact ties (bf16 scores on a coarse grid), the padded top-k and
        the per-row top-k pick entries whose scores are the same multiset."""
        from tnd.models.deepseek_v41_paged import V41PagedRunner
        g = torch.Generator().manual_seed(2)
        B, W, k = 5, 64, 16
        n_ent = torch.tensor([64, 40, 17, 16, 3])
        s = (torch.randint(0, 6, (B, W), generator=g).float() / 4).bfloat16()
        s = s.masked_fill(torch.arange(W) >= n_ent.view(B, 1), float("-inf"))
        a = V41PagedRunner._topk_entries(s, n_ent, k)
        b = _topk_per_row(s, n_ent, k)
        for r in range(B):
            n = int(n_ent[r])
            ka = a[r][a[r] < n]
            kb = b[r][b[r] < n]
            self.assertEqual(len(ka), min(k, n))
            self.assertEqual(sorted(s[r, ka].float().tolist()), sorted(s[r, kb].float().tolist()))

    def test_pure_decode_step_reads_nothing_back(self):
        want = self._decode("fast", 4, pure=False)
        got = self._decode("fast", 4, pure=True, guard=_no_host_reads)
        for k, (a, b) in enumerate(zip(want, got)):
            self.assertTrue(torch.equal(a, b), f"step {k}: max diff {(a - b).abs().max()}")

    def test_no_compressed_history_is_copied(self):
        """``_gather_entries`` runs on index keys only, never on a KV arena."""
        from tnd.models.deepseek_v41_paged import V41PagedRunner
        real = V41PagedRunner._gather_entries
        widths = []

        def spy(self, arena, *a, **k):
            widths.append(arena.shape[-1])
            return real(self, arena, *a, **k)
        with _road("fast"), torch.inference_mode():
            r = self._runner()
            lg = self._prefill(r)
            with mock.patch.object(V41PagedRunner, "_gather_entries", spy):
                self._step(r, lg.argmax(-1), torch.tensor(LENS), pure=True)
        self.assertTrue(widths)
        self.assertEqual(set(widths), {self.args.index_head_dim})

    def test_in_place_addressing_matches_the_cpu_road(self):
        """``_decode_attend_cuda``'s ids, run through ``sparse_attn_2src_torch``."""
        from tnd.kernels.v4_sparse_attn_split import sparse_attn_2src_torch
        from tnd.models.deepseek_v41_paged import V41PagedRunner
        seen = []
        real = V41PagedRunner._decode_attend

        def spy(self, a, q, tab, starts, r, flat, ctx=None):
            o = real(self, a, q, tab, starts, r, flat, ctx)
            seen.append((a, q, tab, starts, r, flat, o, self))
            return o
        with _road("fast"), torch.inference_mode():
            r = self._runner()
            lg = self._prefill(r)
            with mock.patch.object(V41PagedRunner, "_decode_attend", spy):
                self._step(r, lg.argmax(-1), torch.tensor(LENS), pure=True)
            compressed = 0
            for a, q, tab, starts, role, flat, o, run in seen:
                B, win, D = tab.shape
                n_win = (starts + 1).clamp(max=win).view(B, 1)
                j = torch.arange(win).view(1, win)
                base = (torch.arange(B) * win).view(B, 1)
                widx = torch.where(j < n_win, base + (win - n_win) + j, torch.full_like(j, -1))
                comp = run.comp[role.kv_from].view(-1, D) if role.ratio else None
                got = sparse_attn_2src_torch(q[:, 0], tab.reshape(B * win, D), widx,
                                             comp, flat if role.ratio else None,
                                             a.attn_sink, a.softmax_scale)
                torch.testing.assert_close(got.float(), o[:, 0].float(), atol=2e-2, rtol=2e-2)
                compressed += bool(role.ratio)
            self.assertGreater(compressed, 0)


@unittest.skipIf(torch is None, "torch not installed")
class PrefillTables(unittest.TestCase):
    """``V41Attention.attend``'s CUDA road (``_attend_cuda``) flattens ``[B, N, D]``
    tables into one; through the twins of both kernels it takes (FlashMLA's
    ``sparse_prefill_torch`` after ``combine_indices_torch``, and
    ``sparse_attn_2src_torch``) it equals the reference ``sparse_attn``."""

    def test_flat_tables_equal_the_reference(self):
        from tnd.kernels.v4_flashmla_prefill import combine_indices_torch, sparse_prefill_torch
        from tnd.kernels.v4_sparse_attn import sparse_attn
        from tnd.kernels.v4_sparse_attn_split import sparse_attn_2src_torch
        from tnd.models.deepseek_v41_model import flat_attention_tables
        g = torch.Generator().manual_seed(4)
        B, S, H, D, N, K = 2, 5, 4, 64, 30, 12
        q = torch.randn(B, S, H, D, generator=g).bfloat16()
        kv = torch.randn(B, N, D, generator=g).bfloat16()
        idxs = torch.randint(0, N, (B, S, K), generator=g)
        idxs[torch.rand(B, S, K, generator=g) < 0.3] = -1
        sink = torch.randn(H, generator=g)
        want = sparse_attn(q, kv, sink, idxs, D ** -0.5).float()
        tab, ids = flat_attention_tables(kv, idxs)
        q2 = q.reshape(B * S, H, D)
        got = sparse_attn_2src_torch(q2, tab, ids, None, None, sink, D ** -0.5)
        torch.testing.assert_close(got.view(B, S, H, D).float(), want, atol=2e-2, rtol=2e-2)
        idx, length = combine_indices_torch(ids)
        got = sparse_prefill_torch(q2, tab, idx, length, sink, D ** -0.5)
        torch.testing.assert_close(got.view(B, S, H, D).float(), want, atol=2e-2, rtol=2e-2)


@unittest.skipIf(torch is None, "torch not installed")
class PadRows(unittest.TestCase):
    """A convoy pad row (slot -1, all-zero block table) must touch no arena of
    block 0, on either road: its writes go to the trash block."""

    def _arenas(self, r):
        return {("comp", k): v[0].clone() for k, v in r.comp.items()} | \
               {("keys", k): v[0].clone() for k, v in r.keys.items()} | \
               {("pend", k, i): v[i][0].clone() for k, v in r.pend.items() for i in range(2)}

    def _check(self, road):
        from test_deepseek_v41_model import _pair
        from tnd.models.deepseek_v41_paged import V41PagedRunner
        _, args, _, eager = _pair()
        g = torch.Generator().manual_seed(3)
        with _road(road), torch.inference_mode():
            r = V41PagedRunner(eager, num_blocks=24, block_size=BS)
            # a real sequence that owns block 0, prefilled to 20 tokens
            x = torch.randint(0, args.vocab_size, (20,), generator=g)
            bt = torch.tensor([[0, 5, 7, 9, 11, 13]], dtype=torch.int32)
            r(x, torch.arange(20), slot_mapping=_slots(bt[0], range(20)), block_table=bt,
              query_start_loc=torch.tensor([0, 20]))
            before = self._arenas(r)
            # a decode step: the real row plus one pad row (slot -1, zero block table)
            toks = torch.tensor([3, 0]); pos = torch.tensor([20, 0])
            sm = torch.tensor([int(bt[0][1]) * BS + 4, -1])
            bt2 = torch.cat([bt, torch.zeros_like(bt)])
            kw = dict(slot_mapping=sm, block_table=bt2)
            kw.update(num_decodes=2, num_prefills=0, max_seq_len=21) if road == "fast" \
                else kw.update(query_start_loc=torch.tensor([0, 1, 2]))
            r(toks, pos, **kw)
            after = self._arenas(r)
        for k in before:
            self.assertTrue(torch.equal(before[k], after[k]), f"{road}: block 0 {k} changed")

    def test_fast_road(self):
        self._check("fast")

    def test_reference_road(self):
        self._check("reference")


@unittest.skipIf(torch is None, "torch not installed")
class Calibration(unittest.TestCase):
    def test_an_unindexed_cuda_device_is_keyed_like_a_tensors_device(self):
        """`calibrate_decode_attention("cuda")` and a tensor on cuda:0 must agree on
        the device key, or the load-time calibration and the decode step's check
        use two keys (2026-10-21: calibrated twice, the second time after the KV
        pool was sized)."""
        import tnd.models.deepseek_v41_paged as P
        calls = []
        with mock.patch.object(torch.cuda, "current_device", return_value=0), \
                mock.patch.object(P, "_FI_CALIBRATED", set()) as seen, \
                mock.patch.object(P, "_fi_decode_allowed", return_value=False):
            P.calibrate_decode_attention(64, 512, 128, "cuda")
            P.calibrate_decode_attention(64, 512, 128, torch.device("cuda", 0))
            self.assertEqual(seen, {torch.device("cuda", 0)})

    def test_cpu_device_calibrates_nothing(self):
        import tnd.models.deepseek_v41_paged as P
        with mock.patch.object(P, "_FI_CALIBRATED", set()) as seen:
            P.calibrate_decode_attention(64, 512, 128, "cpu")
            self.assertEqual(seen, {torch.device("cpu")})


if __name__ == "__main__":
    unittest.main()
