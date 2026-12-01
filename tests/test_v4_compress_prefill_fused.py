"""The fused compressor prefill (`kernels/v4_compress_prefill`) against the torch
path it replaces: `V4Compressor.prefill_parts` + `write_entries_prefill_batched` +
`seed_prefill_batched`, on a ragged batch, at both ratios, with and without the
indexer's Hadamard + fp4 rounding. GPU only (Triton)."""
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import torch  # noqa: E402

from tnd.models.deepseek_v4_compressor import V4Compressor  # noqa: E402
from tnd.models.deepseek_v4_paged_compressor import V4PagedCompressor  # noqa: E402

BS = 128


def _freqs(n: int, rd: int, theta: float = 160000.0) -> torch.Tensor:
    inv = 1.0 / (theta ** (torch.arange(0, rd, 2).float() / rd))
    t = torch.arange(n).float()
    return torch.polar(torch.ones(n, rd // 2), torch.outer(t, inv)).to(torch.complex64)


def _case(ratio: int, width: int, rotate: bool, lengths, S: int, dev, seed=0):
    torch.manual_seed(seed)
    dim, rd = 64, 16
    mod = V4Compressor(dim, width, rd, ratio, rotate=rotate, dtype=torch.bfloat16).to(dev)
    with torch.no_grad():
        mod.ape.normal_(); mod.norm.weight.uniform_(0.5, 1.5)
    B = len(lengths)
    x = torch.randn(B, S, dim, device=dev, dtype=torch.bfloat16)
    freqs = _freqs(4096, rd).to(dev)
    nblk = (S + BS - 1) // BS
    bt = (torch.arange(B * nblk, device=dev).view(B, nblk) + 1).to(torch.int32)
    NB = B * nblk + 2
    trash = NB - 1
    comps = []
    for _ in range(2):
        c = V4PagedCompressor(1, NB, BS, ratio, width, device=dev, dtype=torch.float32,
                              entry_dtype=torch.bfloat16, kmax_comp=8)
        c.trash_block = trash
        comps.append(c)
    L = torch.tensor(lengths, device=dev)
    # torch path
    with torch.no_grad():
        pooled, kv, sc = mod.prefill_parts(x, freqs)
        if pooled is not None:
            comps[0].write_entries_prefill_batched(0, bt, pooled, L // ratio)
        comps[0].seed_prefill_batched(0, bt, kv, sc, mod.ape, L)
        fused = mod.prefill_into_arena(x, freqs, comps[1], 0, bt, L)
    return pooled, fused, comps


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA + Triton")
class FusedCompressorPrefillTest(unittest.TestCase):
    def _check(self, ratio, width, rotate, lengths, S):
        pooled, fused, (ref, got) = _case(ratio, width, rotate, lengths, S, "cuda")
        if pooled is None:
            self.assertIsNone(fused)
        else:
            self.assertEqual(tuple(pooled.shape), tuple(fused.shape))
            d = (pooled.float() - fused.float()).abs()
            scale = pooled.float().abs().max().item() + 1e-6
            self.assertLess(d.max().item() / scale, 2e-2, f"dense entries differ: max {d.max():.4g} of {scale:.4g}")
            self.assertLess(d.mean().item() / scale, 1e-3)
        # the arena: entries stored where the torch path stored them, and nowhere
        # else -- except the trash block, where the torch path parks the padded
        # batch's incomplete windows and the kernel writes nothing
        live = torch.ones(ref.entries.shape[1], dtype=torch.bool, device=ref.entries.device)
        live[ref.trash_block] = False
        r_e, g_e = ref.entries[:, live], got.entries[:, live]
        self.assertTrue(torch.equal((r_e != 0).any(-1), (g_e != 0).any(-1)),
                        "entries written at different addresses")
        self.assertFalse(bool((got.entries[:, ref.trash_block] != 0).any()), "the kernel wrote the trash block")
        de = (r_e.float() - g_e.float()).abs()
        self.assertLess(de.max().item() / (r_e.float().abs().max().item() + 1e-6), 2e-2)
        # the open window's accumulators
        for name in ("m", "l", "acc"):
            a, b = getattr(ref, name), getattr(got, name)
            fin = torch.isfinite(a)
            self.assertTrue(torch.equal(fin, torch.isfinite(b)), f"{name}: -inf pattern differs")
            self.assertTrue(torch.allclose(a[fin], b[fin], rtol=1e-4, atol=1e-4 * (a[fin].abs().max().item() + 1)),
                            f"{name} differs: max {(a[fin] - b[fin]).abs().max():.4g}")

    def test_ratio4_overlap_attention_width(self):
        self._check(4, 512, False, [300, 133, 64, 7], 300)

    def test_ratio128_attention_width(self):
        self._check(128, 512, False, [300, 133, 64, 7], 300)

    def test_ratio4_indexer_rotate_fp4(self):
        self._check(4, 128, True, [300, 133, 64, 7], 300)

    def test_no_complete_window_still_seeds(self):
        self._check(128, 512, False, [60, 5], 60)

    def test_exact_multiple_lengths(self):
        self._check(4, 512, False, [256, 128, 4], 256)

    def test_open_window_starts_at_a_block_end(self):
        """cutoff is itself an interior block end (130 -> 128, 258 -> 256), so the
        per-block seed comes from the open-window program, not a finished
        entry's; 129 puts a one-token open window right after the block end."""
        self._check(4, 512, False, [258, 130, 129], 258)


if __name__ == "__main__":
    unittest.main()
