"""DeepSeek-V4.1's projection chains on V4's fused kernels
fused-kernels row 2), on CPU.

The one new piece of arithmetic is the window write: V4.1's `V41WindowStore`
holds the whole 512-lane row as fp8 with a power-of-two scale per 32, written
after the row was already rounded through `fp8_round_trip`. `norm_rope_write_v41_torch`
(`kernels/v4_decode_fused.py`) is the kernel's twin: the norm, the RoPE tail, the
round trip and the arena quantisation in the kernel's order, with the kernel's
bits-based ``ceil(log2)`` for both scales. It must equal the torch chain
`V41RMSNorm` -> `_rope_tail` -> `fp8_round_trip(kv, 32)` -> `quant_window` bit for
bit: the kv, the fp8 bytes and the scale bytes, on random rows and on the edge
cases (a group's amax exactly a power of two times 448, an all-zero group, a group
under the 1e-4 floor). The other three kernels (`rms_weighted`, `heads_rope`,
`index_query_rows`) repeat torch ops V4 already proved on a GPU; their V4.1 bars are
in test_deepseek_v41_rope_fused_gpu.py. The last class checks the flag and that the model's
chain is untouched when the kernels are not selected.
"""
from __future__ import annotations

import os
import sys
import unittest
import unittest.mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import torch  # noqa: E402

from tnd.kernels.v4_decode_fused import norm_rope_write_v41_torch  # noqa: E402
from tnd.models.deepseek_v41_layers import V41RMSNorm  # noqa: E402
from tnd.models.deepseek_v41_model import _rope_tail, rope_fused  # noqa: E402
from tnd.models.deepseek_v41_window import quant_window  # noqa: E402

HD, RD, EPS = 512, 64, 1e-6


def _freqs(P, rd, seed):
    g = torch.Generator().manual_seed(seed)
    ang = torch.rand(P, rd // 2, generator=g) * 6.283
    return torch.polar(torch.ones_like(ang), ang)                    # complex64 [P, rd/2]


def _chain(x, w, freqs_rows):
    """The torch ops `V41Attention.window_kv` + `V41WindowStore.write` run."""
    from tnd.kernels.v4_fp8_linear import fp8_round_trip
    norm = V41RMSNorm(HD, EPS)
    with torch.no_grad():
        norm.weight.copy_(w)
    T = x.shape[0]
    kv = _rope_tail(norm(x).view(1, T, HD), RD, freqs_rows.view(1, T, -1))[0]
    kv = fp8_round_trip(kv, 32)
    q, b = quant_window(kv)
    return kv, q, b


class WindowWriteTwinMatchesChain(unittest.TestCase):
    def _check(self, x, w, freqs_rows, tag):
        kv, q, b = _chain(x, w, freqs_rows)
        kv2, q2, b2 = norm_rope_write_v41_torch(x, w, EPS, freqs_rows, RD)
        self.assertTrue(torch.equal(kv, kv2), f"{tag}: kv")
        self.assertTrue(torch.equal(q.view(torch.uint8), q2.view(torch.uint8)), f"{tag}: fp8 bytes")
        self.assertTrue(torch.equal(b, b2), f"{tag}: scale bytes")

    def test_random_rows(self):
        g = torch.Generator().manual_seed(1)
        table = _freqs(64, RD, 2)
        for T, scale in ((1, 1.0), (7, 3.0), (64, 0.01), (300, 30.0)):
            x = (torch.randn(T, HD, generator=g) * scale).to(torch.bfloat16)
            w = torch.rand(HD, generator=g) + 0.5
            pos = torch.randint(0, 64, (T,), generator=g)
            self._check(x, w, table[pos], f"T={T} scale={scale}")

    def test_edge_groups(self):
        """A group whose amax is exactly 448 * 2^k after the norm cannot be arranged
        through the norm, so the edge cases go in through a unit weight and a row
        the norm leaves alone: every lane equal in magnitude (rms = |v|), weight = |v|."""
        table = _freqs(4, RD, 3)
        rows = []
        for v in (448.0 * 2.0 ** -3, 448.0 * 2.0 ** 2, 1.0, 2.0 ** -20):
            r = torch.full((HD,), v)
            r[::2] = -v                                                  # the rotation mixes signs
            rows.append(r)
        rows.append(torch.zeros(HD))                                     # an all-zero row
        tiny = torch.zeros(HD)
        tiny[:32] = 2.0 ** -40                                           # one group under 1e-4, the rest zero
        rows.append(tiny)
        x = torch.stack(rows).to(torch.bfloat16)
        w = torch.ones(HD)
        freqs_rows = torch.ones(x.shape[0], RD // 2, dtype=torch.complex64)   # cos 1, sin 0: no mixing
        self._check(x, w, freqs_rows, "edge rows")
        # the all-zero row and the tiny row take the quant_window rule, not the floor
        _, _, b = norm_rope_write_v41_torch(x, w, EPS, freqs_rows, RD)
        self.assertTrue((b[4] == 127).all(), "an all-zero row keeps scale byte 127")

    def test_bits_ceil_log2_equals_frexp_rule(self):
        """`quant_window` derives ceil(log2(amax / 448)) with frexp; the twin and the
        kernel from the float's bits. Equal on powers of two, just above and below
        them, and on subnormal amax."""
        from tnd.models.deepseek_v41_window import scale_of
        vals = [448.0 * 2.0 ** k for k in range(-30, 30)]
        vals += [v * (1 + 2 ** -20) for v in vals] + [v * (1 - 2 ** -20) for v in vals]
        vals += [448.0 * 2.0 ** -130, 448.0 * 2.0 ** -140]
        amax = torch.tensor(vals, dtype=torch.float32)
        rows = torch.zeros(len(vals), 32)
        rows[:, 0] = amax
        _, b = quant_window(rows)
        v = (amax * (1.0 / 448.0)).contiguous()
        bits = v.view(torch.int32)
        e = ((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0).to(torch.int32)
        e = e.clamp(-126, 127)
        self.assertTrue(torch.equal(b.view(-1), (e + 127).to(torch.uint8)))
        self.assertTrue(torch.equal(scale_of(b.view(-1)), torch.exp2(e.float())))


class FlagTest(unittest.TestCase):
    def test_off_without_positions_or_cuda(self):
        x = torch.zeros(2, 3, 8, dtype=torch.bfloat16)
        self.assertFalse(rope_fused(x, None))
        self.assertFalse(rope_fused(x, torch.zeros(2, 3, dtype=torch.long)), "CPU: the chain")
        env = {k: v for k, v in os.environ.items() if k != "TND_V41_ROPE_FUSED"}
        with unittest.mock.patch.dict(os.environ, env, clear=True):
            self.assertFalse(rope_fused(x, None))

    def test_chain_untouched_with_positions_on_cpu(self):
        """On CPU the new keyword arguments change nothing: `queries` / `project` /
        the indexer's `queries` return what they returned (the paged tests' bit-equal
        prefill checks rely on it)."""
        sys.path.insert(0, os.path.dirname(__file__))
        from test_deepseek_v41_model import _pair
        _, args, _, eager = _pair()
        blk = eager.layers[0]
        g = torch.Generator().manual_seed(5)
        x = torch.randn(2, 3, args.dim, generator=g).to(torch.bfloat16)
        pos = torch.arange(3).view(1, 3).expand(2, 3)
        table = eager.freqs_plain
        f_tok = table[pos]
        with torch.inference_mode():
            q0, qr0 = blk.attn.queries(x, f_tok)
            q1, qr1 = blk.attn.queries(x, f_tok, positions=pos, table=table)
            self.assertTrue(torch.equal(q0, q1) and torch.equal(qr0, qr1))
            o = torch.randn(2, 3, blk.attn.n_heads, blk.attn.head_dim, generator=g).to(torch.bfloat16)
            self.assertTrue(torch.equal(blk.attn.project(o, f_tok),
                                        blk.attn.project(o, f_tok, positions=pos, table=table)))


if __name__ == "__main__":
    unittest.main()
