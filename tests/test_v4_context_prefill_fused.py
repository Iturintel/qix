"""The fused compressor prefill on a MID-SEQUENCE chunk
(`V4Attention._feed_context_fused`) against the torch one-pass feed it stands
in for (`V4PagedCompressor.feed_chunk_pooled` + finish + store), at both
ratios and on the indexer's rotating arena. GPU only (Triton).

The kernel pools a sequence that starts at 0; the chunk is handed to it with
the block table and the RoPE table shifted to its first block. The ratio-4
entry that straddles the start is closed from the arena's open accumulator
before the kernel runs and overwrites the kernel's local entry 0.
"""
from __future__ import annotations

import os
import sys
import types
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import torch  # noqa: E402

from tnd.models.deepseek_v4_attention import V4Attention  # noqa: E402
from tnd.models.deepseek_v4_compressor import V4Compressor  # noqa: E402
from tnd.models.deepseek_v4_paged_compressor import V4PagedCompressor  # noqa: E402

BS = 128


def _freqs(n: int, rd: int, theta: float = 160000.0) -> torch.Tensor:
    inv = 1.0 / (theta ** (torch.arange(0, rd, 2).float() / rd))
    t = torch.arange(n).float()
    return torch.polar(torch.ones(n, rd // 2), torch.outer(t, inv)).to(torch.complex64)


def _clone_arena(c: V4PagedCompressor) -> V4PagedCompressor:
    d = V4PagedCompressor(c.n_layers, c.num_blocks, c.block_size, c.ratio, c.width,
                          device=c.m.device, dtype=c.dtype,
                          entry_dtype=c.entries.dtype, kmax_comp=c.kmax_comp)
    d.trash_block = c.trash_block
    for name in ("m", "l", "acc", "entries"):
        getattr(d, name).copy_(getattr(c, name))
    d._indexer_keyed.copy_(c._indexer_keyed)
    return d


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA + Triton")
class FusedContextFeedTest(unittest.TestCase):
    def _run(self, ratio, width, rotate, n0, s, seed=0):
        dev = "cuda"
        torch.manual_seed(seed)
        dim, rd = 64, 16
        mod = V4Compressor(dim, width, rd, ratio, rotate=rotate, dtype=torch.bfloat16).to(dev)
        with torch.no_grad():
            mod.ape.normal_(); mod.norm.weight.uniform_(0.5, 1.5)
        freqs = _freqs(4096, rd).to(dev)
        nblk = (n0 + s + BS - 1) // BS
        brow = (torch.arange(nblk, device=dev) + 1).to(torch.int32)
        ref = V4PagedCompressor(1, nblk + 2, BS, ratio, width, device=dev, dtype=torch.float32,
                                entry_dtype=torch.bfloat16, kmax_comp=8)
        ref.trash_block = nblk + 1
        x0 = torch.randn(1, n0, dim, device=dev, dtype=torch.bfloat16)
        x1 = torch.randn(s, dim, device=dev, dtype=torch.bfloat16)
        with torch.no_grad():
            # the prefix, as a fresh prefill leaves it
            pooled, kv0, sc0 = mod.prefill_parts(x0, freqs)
            if pooled is not None:
                ref.write_entries_prefill(0, brow, pooled[0].to(ref.entries.dtype))
            ref.seed_prefill(0, brow, kv0[0], sc0[0], mod.ape, n0)
            got = _clone_arena(ref)
            kv, sc = mod.wkv(x1), mod.wgate(x1)
            # reference: the torch one-pass feed
            js, ent = ref.feed_chunk_pooled(0, brow, n0, kv.float(), sc.float(), mod.ape)
            if js.numel():
                e = mod.finish_entry(ent, freqs[js * ratio].unsqueeze(1), torch.bfloat16)
                ref.write_entries_at(0, brow, js, e.reshape(js.numel(), -1))
            ns = types.SimpleNamespace(compress_ratio=ratio)
            took = V4Attention._feed_context_fused(ns, got, 0, brow, n0, kv, sc, mod,
                                                   mod.finish_entry, freqs, torch.bfloat16)
        return took, ref, got

    def _check(self, ratio, width, rotate, n0, s):
        took, ref, got = self._run(ratio, width, rotate, n0, s)
        self.assertTrue(took, "the fused path declined a block-aligned chunk")
        live = torch.ones(ref.entries.shape[1], dtype=torch.bool, device=ref.entries.device)
        live[ref.trash_block] = False
        r_e, g_e = ref.entries[:, live].float(), got.entries[:, live].float()
        self.assertTrue(torch.equal((r_e != 0).any(-1), (g_e != 0).any(-1)),
                        "entries written at different addresses")
        scale = r_e.abs().max().item() + 1e-6
        self.assertLess((r_e - g_e).abs().max().item() / scale, 2e-2)
        # the live block's ring: where the next decode pools from
        last = int((n0 + s - 1) // BS) + 1
        self._ring_close(ref, got, last, slice(None), f"live block {last}")
        # the per-block seed at every block end inside the chunk: the open
        # accumulator a prefix-cache sharer starting there carries
        coff = ref.coff
        e = n0 + BS
        while e < n0 + s:
            if ref.overlap:
                self._ring_close(ref, got, e // BS, (e // ref.ratio) % coff,
                                 f"seed at block end {e}")
            e += BS

    def _ring_close(self, ref, got, blk, ring, tag):
        for name in ("m", "l", "acc"):
            a, b = getattr(ref, name)[:, blk, ring], getattr(got, name)[:, blk, ring]
            fin = torch.isfinite(a)
            self.assertTrue(torch.equal(fin, torch.isfinite(b)), f"{tag} {name}: -inf pattern differs")
            self.assertTrue(torch.allclose(a[fin], b[fin], rtol=1e-4,
                                           atol=1e-4 * (a[fin].abs().max().item() + 1)),
                            f"{tag} {name} differs: max {(a[fin] - b[fin]).abs().max():.4g}")

    def test_ratio4_from_a_block_boundary(self):
        self._check(4, 512, False, BS, 300)

    def test_ratio4_indexer_rotate_fp4(self):
        self._check(4, 128, True, 2 * BS, 130)

    def test_ratio128_from_a_block_boundary(self):
        self._check(128, 512, False, BS, 300)

    def test_ratio128_chunk_shorter_than_a_window(self):
        self._check(128, 512, False, 2 * BS, 5)

    def test_declines_an_unaligned_start(self):
        took, _, _ = self._run(4, 512, False, BS + 4, 64)
        self.assertFalse(took)

    def test_declines_a_ratio4_chunk_shorter_than_a_window(self):
        took, _, _ = self._run(4, 512, False, BS, 3)
        self.assertFalse(took)


if __name__ == "__main__":
    unittest.main()
