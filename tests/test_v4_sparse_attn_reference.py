"""Their sparse-attention suite -- `sparse_attn_ref` and the top-k index
builders (`window_topk_idxs`, `compress_topk_idxs`).

Split out of `test_v4_sparse_attn.py` when the two V4 tracks merged. The
module now carries both APIs; the suites are kept apart so neither can
shadow the other's fixtures.
"""
from __future__ import annotations

import os
import sys
import math
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(_REPO, "python"))

import torch                       # noqa: E402
import torch.nn.functional as F    # noqa: E402

from tnd.kernels.v4_sparse_attn import (  # noqa: E402
    window_topk_idxs,
    compress_topk_idxs,
    sparse_attn_ref,
)


# ---------------------------------------------------------------------------
# Reference transcriptions (independent of the module under test)
# ---------------------------------------------------------------------------

def ref_window_topk_idxs(window_size, bsz, seqlen, start_pos):
    """Exact copy of model.py:255-265 (get_window_topk_idxs)."""
    if start_pos >= window_size - 1:
        start_pos %= window_size
        matrix = torch.cat(
            [torch.arange(start_pos + 1, window_size),
             torch.arange(0, start_pos + 1)],
            dim=0,
        )
    elif start_pos > 0:
        matrix = F.pad(
            torch.arange(start_pos + 1),
            (0, window_size - start_pos - 1),
            value=-1,
        )
    else:
        base = torch.arange(seqlen).unsqueeze(1)
        matrix = (base - window_size + 1).clamp(0) + torch.arange(
            min(seqlen, window_size)
        )
        matrix = torch.where(matrix > base, -1, matrix)
    return matrix.unsqueeze(0).expand(bsz, -1, -1)


def ref_compress_topk_idxs(ratio, bsz, seqlen, start_pos, offset):
    """Exact copy of model.py:269-276 (get_compress_topk_idxs)."""
    if start_pos > 0:
        matrix = torch.arange(0, (start_pos + 1) // ratio) + offset
    else:
        matrix = torch.arange(seqlen // ratio).repeat(seqlen, 1)
        mask = matrix >= torch.arange(1, seqlen + 1).unsqueeze(1) // ratio
        matrix = torch.where(mask, -1, matrix + offset)
    return matrix.unsqueeze(0).expand(bsz, -1, -1)


def slow_sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale):
    """Slow per-(b,s,h) transcription of kernel.py sparse_attn math.

    This is the ground truth: for each (b, s, h), gather valid kv by index,
    compute scores, online softmax with attn_sink, accumulate output.
    Independent of the vectorised fast path in v4_sparse_attn.py.
    """
    b, s, h, d = q.size()
    orig_h = h
    # Mirror head padding (kernel.py:360-362)
    pad_h = (16 - (h % 16)) % 16
    if pad_h:
        q = torch.cat([q, q.new_zeros(b, s, pad_h, d)], dim=2)
        attn_sink = torch.cat([attn_sink, attn_sink.new_zeros(pad_h)], dim=0)
    h_p = h + pad_h

    topk = topk_idxs.size(-1)
    out = torch.zeros(b, s, h_p, d, dtype=torch.float32, device=q.device)

    for bi in range(b):
        for si in range(s):
            idxs = topk_idxs[bi, si]
            valid_mask = idxs >= 0
            for hi in range(h_p):
                qh = q[bi, si, hi].to(torch.float32)  # [d]
                scores_max = float("-inf")
                sum_exp = 0.0
                acc = torch.zeros(d, dtype=torch.float32, device=q.device)

                for ti in range(topk):
                    idx = int(idxs[ti].item())
                    if idx < 0:
                        continue  # sentinel skip (kernel.py:323-327)
                    kvec = kv[bi, idx].to(torch.float32)  # [d]
                    score = float(torch.dot(qh, kvec).item()) * softmax_scale
                    # online softmax update
                    if score > scores_max:
                        new_max = score
                        scale = math.exp(scores_max - new_max)
                        sum_exp = sum_exp * scale
                        acc = acc * scale
                        scores_max = new_max
                    e = math.exp(score - scores_max)
                    sum_exp += e
                    acc += e * kvec

                # attn_sink term (kernel.py:346)
                sink_val = float(attn_sink[hi].item())
                if math.isinf(scores_max) and scores_max < 0:
                    # no valid keys: exp(sink - (-inf)) = inf → 0/inf = 0
                    out[bi, si, hi] = 0.0
                else:
                    sum_exp += math.exp(sink_val - scores_max)
                    if sum_exp == 0.0:
                        out[bi, si, hi] = 0.0
                    else:
                        out[bi, si, hi] = acc / sum_exp

    out = out.to(q.dtype)
    if pad_h:
        out = out.narrow(2, 0, orig_h).contiguous()
    return out


def full_softmax_attn(q, kv, attn_sink, softmax_scale):
    """Standard full softmax attention (no sparsity, no -1) with attn_sink.

    Used by the property test: when topk_idxs = all valid indices, sparse_attn
    must equal this. The attn_sink is added as an extra "virtual" key with
    score = attn_sink[h] and zero value.
    """
    b, s, h, d = q.size()
    n = kv.size(1)
    qf = q.to(torch.float32)
    kf = kv.to(torch.float32)
    # scores: [b, s, h, n]
    scores = torch.einsum("bshd,bnd->bshn", qf, kf) * softmax_scale
    # append sink as an extra column per head
    sink = attn_sink.to(torch.float32).view(1, 1, h, 1).expand(b, s, h, 1)
    scores_with_sink = torch.cat([scores, sink], dim=-1)  # [b,s,h,n+1]
    attn = torch.softmax(scores_with_sink, dim=-1)  # [b,s,h,n+1]
    # weighted sum over real keys (sink value = 0)
    out = torch.einsum("bshn,bnd->bshd", attn[..., :n], kf)
    return out.to(q.dtype)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestWindowTopkIdxs(unittest.TestCase):
    """(a) window_topk_idxs matches reference in all three regimes."""

    def _check(self, window_size, bsz, seqlen, start_pos):
        ref = ref_window_topk_idxs(window_size, bsz, seqlen, start_pos)
        got = window_topk_idxs(window_size, bsz, seqlen, start_pos)
        # Shapes may differ in the prefill regime when seqlen < window_size:
        # the reference returns [bsz, S, min(S, w)] but our fast path pads to
        # [bsz, S, w] with -1. Compare only the reference's columns.
        if ref.size(-1) != got.size(-1):
            self.assertLessEqual(ref.size(-1), got.size(-1))
            got = got[..., : ref.size(-1)]
        self.assertEqual(ref.shape, got.shape)
        self.assertTrue(torch.equal(ref.int(), got.int()),
                        f"Mismatch (w={window_size}, b={bsz}, s={seqlen}, sp={start_pos})")

    def test_ring_wrap(self):
        # start_pos >= window_size - 1: ring buffer full, wraps around.
        self._check(8, 2, 1, 7)    # exactly window_size-1
        self._check(8, 2, 1, 15)   # well past, wrap
        self._check(4, 1, 1, 3)
        self._check(4, 1, 1, 10)

    def test_partial_pad(self):
        # 0 < start_pos < window_size - 1: partial fill, -1 pad.
        self._check(8, 2, 1, 1)
        self._check(8, 2, 1, 3)
        self._check(8, 2, 1, 6)   # one short of full
        self._check(4, 1, 1, 1)
        self._check(4, 1, 1, 2)

    def test_prefill_matrix(self):
        # start_pos == 0: causal window matrix.
        self._check(8, 2, 16, 0)
        self._check(8, 1, 4, 0)    # seqlen < window_size
        self._check(8, 1, 8, 0)    # seqlen == window_size
        self._check(8, 2, 32, 0)   # seqlen > window_size
        self._check(4, 1, 10, 0)

    def test_ring_wrap_values(self):
        # Verify the exact wrap order for a known case.
        # window_size=4, start_pos=5 → sp=5%4=1 → [2,3,0,1]
        got = window_topk_idxs(4, 1, 1, 5)[0, 0]
        self.assertEqual([2, 3, 0, 1], got.tolist())

    def test_partial_pad_values(self):
        # window_size=4, start_pos=1 → [0,1,-1,-1]
        got = window_topk_idxs(4, 1, 1, 1)[0, 0]
        self.assertEqual([0, 1, -1, -1], got.tolist())


class TestCompressTopkIdxs(unittest.TestCase):
    """compress_topk_idxs matches reference (model.py:268-276)."""

    def _check(self, ratio, bsz, seqlen, start_pos, offset):
        ref = ref_compress_topk_idxs(ratio, bsz, seqlen, start_pos, offset)
        got = compress_topk_idxs(ratio, bsz, seqlen, start_pos, offset)
        self.assertEqual(ref.shape, got.shape)
        self.assertTrue(torch.equal(ref.int(), got.int()),
                        f"Mismatch (r={ratio}, b={bsz}, s={seqlen}, sp={start_pos}, off={offset})")

    def test_decode(self):
        # start_pos > 0: arange(0, (start_pos+1)//ratio) + offset
        self._check(4, 2, 1, 7, 8)
        self._check(4, 1, 1, 15, 8)
        self._check(2, 1, 1, 3, 4)

    def test_prefill(self):
        # start_pos == 0: causal mask matrix
        self._check(4, 2, 16, 0, 8)
        self._check(4, 1, 32, 0, 8)
        self._check(2, 1, 8, 0, 4)

    def test_decode_values(self):
        # ratio=4, start_pos=7, offset=8 → arange(0, 8//4=2) + 8 = [8, 9]
        got = compress_topk_idxs(4, 1, 1, 7, 8)[0, 0]
        self.assertEqual([8, 9], got.tolist())


class TestSparseAttnRef(unittest.TestCase):
    """(b) sparse_attn_ref matches slow per-(b,s,h) loop transcription."""

    def setUp(self):
        torch.manual_seed(42)
        self.b, self.s, self.h, self.d = 2, 3, 4, 16
        self.n = 8  # kv length
        self.q = torch.randn(self.b, self.s, self.h, self.d, dtype=torch.bfloat16)
        self.kv = torch.randn(self.b, self.n, self.d, dtype=torch.bfloat16)
        self.attn_sink = torch.randn(self.h, dtype=torch.float32)
        self.scale = self.d ** -0.5

    def test_matches_slow_reference(self):
        # Random topk_idxs with some -1 sentinels.
        topk = 5
        idxs = torch.randint(0, self.n, (self.b, self.s, topk))
        # Inject some -1 sentinels
        idxs[0, 0, 3] = -1
        idxs[1, 2, 0] = -1
        idxs = idxs.int()

        fast = sparse_attn_ref(self.q, self.kv, self.attn_sink, idxs, self.scale)
        slow = slow_sparse_attn(self.q, self.kv, self.attn_sink, idxs, self.scale)

        self.assertEqual(fast.shape, slow.shape)
        # bf16 round-off: use generous tolerance
        self.assertTrue(
            torch.allclose(fast.float(), slow.float(), atol=2e-2, rtol=2e-2),
            f"Max diff: {(fast.float() - slow.float()).abs().max().item()}",
        )

    def test_matches_slow_reference_all_valid(self):
        # All valid indices, no -1.
        topk = 6
        idxs = torch.randint(0, self.n, (self.b, self.s, topk)).int()

        fast = sparse_attn_ref(self.q, self.kv, self.attn_sink, idxs, self.scale)
        slow = slow_sparse_attn(self.q, self.kv, self.attn_sink, idxs, self.scale)

        self.assertTrue(
            torch.allclose(fast.float(), slow.float(), atol=2e-2, rtol=2e-2),
            f"Max diff: {(fast.float() - slow.float()).abs().max().item()}",
        )

    def test_matches_slow_reference_all_minus_one(self):
        # Edge: all -1 (no valid keys) → output should be all zeros.
        topk = 4
        idxs = torch.full((self.b, self.s, topk), -1, dtype=torch.int32)

        fast = sparse_attn_ref(self.q, self.kv, self.attn_sink, idxs, self.scale)
        slow = slow_sparse_attn(self.q, self.kv, self.attn_sink, idxs, self.scale)

        self.assertTrue(
            torch.allclose(fast.float(), slow.float(), atol=1e-2, rtol=1e-2),
            f"Fast: {fast.float().abs().max().item()}, Slow: {slow.float().abs().max().item()}",
        )
        self.assertTrue(torch.all(fast == 0))


class TestSparseAttnProperty(unittest.TestCase):
    """(c) With all-valid topk_idxs and no -1, sparse_attn == full softmax attn."""

    def setUp(self):
        torch.manual_seed(123)
        self.b, self.s, self.h, self.d = 1, 2, 4, 16
        self.n = 6
        self.q = torch.randn(self.b, self.s, self.h, self.d, dtype=torch.bfloat16)
        self.kv = torch.randn(self.b, self.n, self.d, dtype=torch.bfloat16)
        self.attn_sink = torch.randn(self.h, dtype=torch.float32)
        self.scale = self.d ** -0.5

    def test_equals_full_softmax(self):
        # topk_idxs = all n indices, in order, for every (b, s).
        idxs = torch.arange(self.n, dtype=torch.int32).unsqueeze(0).unsqueeze(0)
        idxs = idxs.expand(self.b, self.s, self.n).contiguous()

        sparse = sparse_attn_ref(self.q, self.kv, self.attn_sink, idxs, self.scale)
        full = full_softmax_attn(self.q, self.kv, self.attn_sink, self.scale)

        self.assertEqual(sparse.shape, full.shape)
        self.assertTrue(
            torch.allclose(sparse.float(), full.float(), atol=2e-2, rtol=2e-2),
            f"Max diff: {(sparse.float() - full.float()).abs().max().item()}",
        )

    def test_equals_full_softmax_zero_sink(self):
        # With attn_sink = 0, sparse attn over all keys == full softmax
        # attention with a zero-score virtual sink key. The sink term adds
        # exp(0 - scores_max) = exp(-scores_max) to the denominator — a key
        # with score 0 and zero value — NOT plain softmax without a sink.
        self.attn_sink = torch.zeros(self.h, dtype=torch.float32)
        idxs = torch.arange(self.n, dtype=torch.int32).unsqueeze(0).unsqueeze(0)
        idxs = idxs.expand(self.b, self.s, self.n).contiguous()

        sparse = sparse_attn_ref(self.q, self.kv, self.attn_sink, idxs, self.scale)
        full = full_softmax_attn(self.q, self.kv, self.attn_sink, self.scale)

        self.assertEqual(sparse.shape, full.shape)
        self.assertTrue(
            torch.allclose(sparse.float(), full.float(), atol=2e-2, rtol=2e-2),
            f"Max diff: {(sparse.float() - full.float()).abs().max().item()}",
        )


class TestTritonModuleImport(unittest.TestCase):
    """Triton module imports clean on CPU, no CUDA at module scope."""

    def test_imports_without_cuda(self):
        # Importing the triton module must not raise even without a GPU.
        from tnd.kernels import v4_sparse_attn_triton as mod
        self.assertTrue(hasattr(mod, "sparse_attn_triton"))
        self.assertTrue(hasattr(mod, "sparse_attn_triton_available"))

    def test_available_returns_bool(self):
        from tnd.kernels.v4_sparse_attn_triton import sparse_attn_triton_available
        # Must return a bool, not raise.
        result = sparse_attn_triton_available()
        self.assertIsInstance(result, bool)

    def test_no_triton_at_module_scope(self):
        # The module must not have imported triton at scope.
        import tnd.kernels.v4_sparse_attn_triton as mod
        import sys
        # triton may be in sys.modules from other tests, but the module's
        # namespace should not contain a 'triton' attribute.
        self.assertFalse(hasattr(mod, "triton"))


if __name__ == "__main__":
    unittest.main()
