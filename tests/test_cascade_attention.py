"""Correctness gate: paged_attention_cascade vs paged_attention_v1.

Cascade decomposes each decode query's attention into a shared-prefix partition
(common_block_table, identical across all co-decoding requests) and a private
tail partition, then merges via log-sum-exp. The merged result must match the
monolithic v1 kernel within fp noise (cascade splits + re-merges, so bit-exact
equality is NOT expected — same rationale as test_paged_attention_v2.py).

Construction: N sequences whose block tables share the SAME leading P physical
blocks (the prefix) plus private tail blocks. v1 reads the whole [prefix||tail]
row; cascade reads the prefix from common_block_table and the tail from the
row's [P:] suffix — they index identical physical blocks, so outputs must agree.

Skipped automatically without GPU / libtnd_paged_cuda (with the cascade op).
"""

from __future__ import annotations

import os
import sys
import unittest

_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for _p in (os.path.join(_root, "python"), os.path.join(_root, "build")):
    if os.path.isdir(_p):
        sys.path.insert(0, _p)


def _has_cascade_op() -> bool:
    try:
        import torch
    except Exception:
        return False
    # Prefer an explicit lib path (VM correctness run sets TND_PAGED_CUDA_LIB)
    # so we don't need the full pybind/_paged_core stack just to exercise ops.
    lib = os.environ.get("TND_PAGED_CUDA_LIB")
    if lib and os.path.exists(lib):
        try:
            torch.ops.load_library(lib)
        except Exception:
            pass
    else:
        try:
            import tnd.sampler  # noqa: F401  (loads libtnd_paged_cuda.so)
        except Exception:
            pass
    try:
        return (torch.cuda.is_available()
                and hasattr(torch.ops.tnd_paged, "paged_attention_cascade")
                and hasattr(torch.ops.tnd_paged, "paged_attention_v1"))
    except Exception:
        return False


@unittest.skipUnless(_has_cascade_op(),
                     "CUDA + libtnd_paged_cuda with paged_attention_cascade required")
class TestCascadeAttention(unittest.TestCase):
    BLOCK_SIZE = 16

    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch
        torch.manual_seed(1234)
        cls.device = torch.device("cuda")

    def _build(self, n_seqs, p_blocks, tail_tokens, head_size, num_heads,
               num_kv_heads, dtype):
        torch = self.torch
        bs = self.BLOCK_SIZE
        # tail_tokens: int (uniform) OR list[int] (per-seq = mixed prompt sizes).
        tails = [tail_tokens] * n_seqs if isinstance(tail_tokens, int) else list(tail_tokens)
        assert len(tails) == n_seqs
        tail_blocks = [(t + bs - 1) // bs for t in tails]
        total_blocks = p_blocks + sum(tail_blocks) + 1
        scale = 1.0 / (head_size ** 0.5)

        kc = (torch.randn(total_blocks, num_kv_heads, bs, head_size,
                          dtype=dtype, device=self.device) * 0.1)
        vc = (torch.randn(total_blocks, num_kv_heads, bs, head_size,
                          dtype=dtype, device=self.device) * 0.1)
        q = (torch.randn(n_seqs, num_heads, head_size, dtype=dtype,
                         device=self.device) * 0.1)

        common = torch.arange(p_blocks, dtype=torch.int32, device=self.device)
        max_blocks = p_blocks + max(tail_blocks)
        bt = torch.zeros(n_seqs, max_blocks, dtype=torch.int32, device=self.device)
        seq_lens = torch.zeros(n_seqs, dtype=torch.int32, device=self.device)
        nxt = p_blocks
        for i in range(n_seqs):
            for b in range(p_blocks):
                bt[i, b] = b
            for j in range(tail_blocks[i]):
                bt[i, p_blocks + j] = nxt
                nxt += 1
            seq_lens[i] = p_blocks * bs + tails[i]
        return q, kc, vc, bt, seq_lens, common, scale

    def _check(self, n_seqs, p_blocks, tail_tokens, head_size, num_heads,
               num_kv_heads, dtype, atol):
        torch = self.torch
        q, kc, vc, bt, sl, common, scale = self._build(
            n_seqs, p_blocks, tail_tokens, head_size, num_heads, num_kv_heads, dtype)

        out_v1 = torch.empty_like(q)
        torch.ops.tnd_paged.paged_attention_v1(
            out_v1, q, kc, vc, bt, sl, float(scale), self.BLOCK_SIZE)

        out_c = torch.empty_like(q)
        torch.ops.tnd_paged.paged_attention_cascade(
            out_c, q, kc, vc, bt, sl, common, int(p_blocks), float(scale),
            self.BLOCK_SIZE)

        diff = (out_v1.float() - out_c.float()).abs().max().item()
        self.assertLessEqual(
            diff, atol,
            f"N={n_seqs} P={p_blocks} tail={tail_tokens} H={head_size} "
            f"heads={num_heads}/{num_kv_heads} {dtype}: max_abs={diff:.4g}")
        # Sanity: output is non-trivial.
        self.assertGreater(out_c.float().abs().max().item(), 0.0)

    def _check_graph(self, n_seqs, p_blocks, tail_tokens, head_size, num_heads,
                     num_kv_heads, dtype, atol, max_blocks=None):
        torch = self.torch
        if not hasattr(torch.ops.tnd_paged, "paged_attention_cascade_graph"):
            self.skipTest("paged_attention_cascade_graph op is missing")

        q, kc, vc, bt, sl, common, scale = self._build(
            n_seqs, p_blocks, tail_tokens, head_size, num_heads, num_kv_heads, dtype)

        out_ref = torch.empty_like(q)
        torch.ops.tnd_paged.paged_attention_cascade(
            out_ref, q, kc, vc, bt, sl, common, int(p_blocks), float(scale),
            self.BLOCK_SIZE)

        mb = int(max_blocks) if max_blocks is not None else int(p_blocks)
        ncb_dev = torch.tensor([p_blocks], dtype=torch.int32, device=self.device)
        common_g = common if mb <= common.numel() else torch.cat([common, torch.zeros(mb - common.numel(), dtype=torch.int32, device=self.device)])
        out_g = torch.empty_like(q)
        torch.ops.tnd_paged.paged_attention_cascade_graph(
            out_g, q, kc, vc, bt, sl, common_g, ncb_dev, mb, float(scale),
            self.BLOCK_SIZE)

        diff = (out_ref.float() - out_g.float()).abs().max().item()
        self.assertLessEqual(
            diff, atol,
            f"N={n_seqs} P={p_blocks} tail={tail_tokens} H={head_size} "
            f"heads={num_heads}/{num_kv_heads} {dtype} max_blocks={mb}: max_abs={diff:.4g}")
        self.assertGreater(out_g.float().abs().max().item(), 0.0)

    def test_cascade_matches_v1(self):
        torch = self.torch
        cases = []
        for n in (4, 8, 32, 64):
            for p in (1, 4, 16):
                for tail in (1, 8, 40):
                    cases.append((n, p, tail))
        for dtype, atol in ((torch.float16, 2e-2), (torch.bfloat16, 4e-2),
                            (torch.float32, 2e-3)):
            for head_size in (64, 128):
                for n, p, tail in cases:
                    # GQA: 8 heads / 2 kv heads (group of 4), plus an MHA case.
                    for num_heads, num_kv in ((8, 2), (4, 4)):
                        with self.subTest(dtype=str(dtype), H=head_size, N=n,
                                          P=p, tail=tail,
                                          heads=f"{num_heads}/{num_kv}"):
                            self._check(n, p, tail, head_size, num_heads,
                                        num_kv, dtype, atol)

    def test_cascade_multipartition_and_boundaries(self):
        """Firing regime: prefix >= 48 blocks (P_parts > 1). Includes the
        512-token PARTITION_SIZE boundary (32/33 blocks) and a 4-partition
        case (128 blocks) so the LSE merge across >1 prefix partition is
        exercised — the path the production gate (>= 48 blocks) actually uses.
        """
        torch = self.torch
        # p_blocks: 32 (P_parts=1, exact boundary), 33 (P_parts=2, ragged),
        # 48/64 (P_parts=2), 128 (P_parts=4).
        for dtype, atol in ((torch.float16, 3e-2), (torch.bfloat16, 5e-2)):
            for p in (32, 33, 48, 64, 128):
                for n in (4, 16, 64):
                    for tail in (8, 64):
                        with self.subTest(dtype=str(dtype), P=p, N=n, tail=tail):
                            self._check(n, p, tail, 128, 8, 2, dtype, atol)

    def test_cascade_heterogeneous_prompt_sizes(self):
        """Stability across MIXED prompt sizes in one batch: a shared prefix
        with per-sequence tails spanning short..long (1 token .. many blocks).
        Each row's private suffix differs, so the tail pass handles ragged
        lengths; the merged result must still match v1 for every row.
        """
        torch = self.torch
        rng = torch.Generator(device="cpu").manual_seed(7)
        for dtype, atol in ((torch.float16, 3e-2), (torch.bfloat16, 5e-2)):
            for p in (48, 64):
                for n in (8, 32, 64):
                    # tails span 1 token to ~50 blocks — heterogeneous sizes.
                    tails = (torch.randint(1, 800, (n,), generator=rng).tolist())
                    with self.subTest(dtype=str(dtype), P=p, N=n,
                                      tails=f"{min(tails)}..{max(tails)}"):
                        self._check(n, p, tails, 128, 8, 2, dtype, atol)

    def test_cascade_graph_matches_eager(self):
        torch = self.torch
        cases = []
        for n in (4, 8, 32, 64):
            for p in (16, 48, 64):
                for tail in (8, 40):
                    cases.append((n, p, tail))

        for dtype, atol in ((torch.float16, 2e-2), (torch.bfloat16, 4e-2),
                            (torch.float32, 2e-3)):
            for head_size in (64, 128):
                for n, p, tail in cases:
                    for num_heads, num_kv in ((8, 2), (4, 4)):
                        with self.subTest(dtype=str(dtype), H=head_size, N=n,
                                          P=p, tail=tail,
                                          heads=f"{num_heads}/{num_kv}"):
                            self._check_graph(n, p, tail, head_size, num_heads,
                                              num_kv, dtype, atol, max_blocks=p)

    def test_cascade_graph_overprovisioned_max(self):
        torch = self.torch
        cases = []
        for n in (4, 16, 64):
            for p in (48, 64):
                for tail in (8, 64):
                    cases.append((n, p, tail))

        for dtype, atol in ((torch.float16, 2e-2), (torch.bfloat16, 4e-2)):
            for n, p, tail in cases:
                for k in (16, 48):
                    max_blocks = p + k
                    for num_heads, num_kv in ((8, 2), (4, 4)):
                        with self.subTest(dtype=str(dtype), H=128, N=n,
                                          P=p, tail=tail, k=k,
                                          heads=f"{num_heads}/{num_kv}"):
                            self._check_graph(n, p, tail, 128, num_heads,
                                              num_kv, dtype, atol, max_blocks=max_blocks)


if __name__ == "__main__":
    unittest.main(verbosity=2)
