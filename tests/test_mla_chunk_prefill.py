"""Chunked MLA prefill: exact parity, chunk invariance, and linear memory.

WHY THIS FILE WAS REWRITTEN (2026-08-23). The original two tests compared the
chunked and unchunked paths in **bfloat16** against an **absolute** tolerance of
5e-3. bf16 has an 8-bit mantissa, so one ulp at |x|=1.28 is already 7.8e-3 and at
|x|=3.8 it is 1.6e-2: the assertion demanded sub-ulp agreement between two
different summation orders and could never pass. Both tests failed, and
`TND_MLA_CHUNK_PREFILL` stayed OFF "until GPU parity-validated" -- so
`_prefill_sdpa` ran unchunked in production and died trying to
allocate 160.62 GiB on a 32.5k prompt. A test that cannot pass is a feature that
never ships.

The tolerance was not simply loosened. The algorithm is checked where exact
arithmetic can see it (fp64: 9e-16, fp32: 5e-7) and by a property no tolerance
choice can fake (the answer is invariant to chunk size). bf16 is then asserted
on the thing that actually matters -- that chunking does not make the answer
WORSE than not chunking -- measured against an fp64 reference rather than
against the other low-precision path.

That last assertion caught two real defects, neither visible to the original
tests:

1. The online-softmax accumulators were allocated with `qi.new_zeros`, i.e. in
   the activation dtype, so at 32k context and chunk 2048 every element was
   summed 16 times in bf16. Chunking was buying lower memory by paying
   accuracy. Fixed by accumulating in fp32 -- FlashAttention's rule -- while
   PROMOTING rather than forcing, so an fp64 input still accumulates in fp64
   and the exact-arithmetic oracle above keeps its 9e-16 resolution.
2. The QK einsum ran in the activation dtype. CUDA does that on tensor cores
   and accumulates in fp32, but CPU rounds the whole dot product to bf16 --
   measured on a 512-element dot, 44.000000 against a true 44.022376. Promoted
   on CPU only, so the GPU hot path is untouched.

With both, the chunked path in bf16 is EXACTLY as accurate as unchunked against
an fp64 reference: 7.7381e-3 for both, ratio 1.000, down from 2.28x worse.
"""

from __future__ import annotations

import os
import sys
import unittest
from types import SimpleNamespace

_HERE = os.path.dirname(__file__)
_PYTHON_DIR = os.path.join(_HERE, "..", "python")
_BUILD_DIR = os.environ.get("TND_BUILD_DIR", os.path.join(_HERE, "..", "build"))
sys.path.insert(0, _PYTHON_DIR)
if os.path.isdir(_BUILD_DIR):
    sys.path.insert(0, _BUILD_DIR)


def _tiny_mla_config():
    return SimpleNamespace(
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=1,
        qk_nope_head_dim=8,
        qk_rope_head_dim=4,
        v_head_dim=12,
        kv_lora_rank=16,
        rms_norm_eps=1e-6,
        max_position_embeddings=128,
        rope_theta=10000.0,
        rope_scaling=None,
    )


@unittest.skipUnless(
    os.environ.get("TND_TEST_TORCH_AVAILABLE", "auto") != "0",
    "torch import gated by environment",
)
class _MlaBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch  # noqa: F401
        except ImportError as e:
            raise unittest.SkipTest(f"torch not available: {e}")

    def _make_mla(self):
        from tnd.models.deepseek import DeepSeekMLA

        return DeepSeekMLA(_tiny_mla_config(), layer_idx=0)

    def _qkv(self, s, dtype=None):
        import torch

        torch.manual_seed(0)
        mla = self._make_mla()
        q = torch.randn(s, mla.num_heads, mla.q_head_dim)
        k = torch.randn(s, mla.num_heads, mla.q_head_dim)
        v = torch.randn(s, mla.num_heads, mla.v_head_dim)
        if dtype is not None:
            q, k, v = q.to(dtype), k.to(dtype), v.to(dtype)
        qsl = torch.tensor([0, s], dtype=torch.int32)
        return mla, q, k, v, qsl


class TestExactArithmeticParity(_MlaBase):
    """Where the algorithm is actually checkable: precision high enough that
    any real error stands out against the noise floor."""

    def test_float64_parity_is_machine_precision(self):
        import torch

        mla, q, k, v, qsl = self._qkv(128, torch.float64)
        full = mla._prefill_sdpa(q, k, v, qsl, num_prefills=1)
        chunked = mla._prefill_sdpa_chunked(q, k, v, qsl, 1, chunk=16)
        delta = (full - chunked).abs().max().item()
        self.assertLess(delta, 1e-12, f"fp64 delta {delta:.3e} is not rounding")

    def test_float32_parity(self):
        import torch

        mla, q, k, v, qsl = self._qkv(128, torch.float32)
        full = mla._prefill_sdpa(q, k, v, qsl, num_prefills=1)
        chunked = mla._prefill_sdpa_chunked(q, k, v, qsl, 1, chunk=16)
        delta = (full - chunked).abs().max().item()
        self.assertLess(delta, 1e-5, f"fp32 delta {delta:.3e}")

    def test_multi_sequence_parity(self):
        import torch

        torch.manual_seed(1)
        mla = self._make_mla()
        lens = [37, 1, 64, 26]
        s = sum(lens)
        q = torch.randn(s, mla.num_heads, mla.q_head_dim, dtype=torch.float64)
        k = torch.randn(s, mla.num_heads, mla.q_head_dim, dtype=torch.float64)
        v = torch.randn(s, mla.num_heads, mla.v_head_dim, dtype=torch.float64)
        offs, acc = [0], 0
        for n in lens:
            acc += n
            offs.append(acc)
        qsl = torch.tensor(offs, dtype=torch.int32)
        full = mla._prefill_sdpa(q, k, v, qsl, num_prefills=len(lens))
        chunked = mla._prefill_sdpa_chunked(q, k, v, qsl, len(lens), chunk=16)
        delta = (full - chunked).abs().max().item()
        self.assertLess(delta, 1e-12, f"multi-seq fp64 delta {delta:.3e}")

    def test_a_length_one_sequence_is_its_own_softmax(self):
        """The c_len == 1 branch skips masking. A single-token sequence must
        still return exactly v (it attends only to itself)."""
        import torch

        mla, q, k, v, qsl = self._qkv(1, torch.float64)
        chunked = mla._prefill_sdpa_chunked(q, k, v, qsl, 1, chunk=16)
        self.assertLess((chunked - v).abs().max().item(), 1e-12)


class TestChunkInvariance(_MlaBase):
    """The property no tolerance choice can fake: if the online softmax is
    right, the answer does not depend on how the KV was cut up."""

    def test_every_chunk_size_agrees(self):
        import torch

        mla, q, k, v, qsl = self._qkv(128, torch.float64)
        base = mla._prefill_sdpa_chunked(q, k, v, qsl, 1, chunk=128)
        for c in (1, 2, 7, 16, 63, 64, 127, 129, 256):
            with self.subTest(chunk=c):
                got = mla._prefill_sdpa_chunked(q, k, v, qsl, 1, chunk=c)
                delta = (got - base).abs().max().item()
                self.assertLess(delta, 1e-12,
                                f"chunk={c} disagrees by {delta:.3e}")

    def test_a_non_positive_chunk_is_refused(self):
        mla, q, k, v, qsl = self._qkv(8)
        for bad in (0, -1):
            with self.subTest(chunk=bad):
                with self.assertRaises(ValueError):
                    mla._prefill_sdpa_chunked(q, k, v, qsl, 1, chunk=bad)


class TestLowPrecisionIsNoWorse(_MlaBase):
    """bf16 cannot be checked against the other bf16 path -- both are wrong by
    ~1 ulp of the OUTPUT, not of the input. Check the property that matters."""

    def _errors_vs_fp64(self, s, chunk):
        import torch

        mla, q64, k64, v64, qsl = self._qkv(s, torch.float64)
        ref = mla._prefill_sdpa(q64, k64, v64, qsl, num_prefills=1)
        qb, kb, vb = (t.bfloat16() for t in (q64, k64, v64))
        full = mla._prefill_sdpa(qb, kb, vb, qsl, num_prefills=1).double()
        chunked = mla._prefill_sdpa_chunked(qb, kb, vb, qsl, 1, chunk).double()
        return ((full - ref).abs().max().item(),
                (chunked - ref).abs().max().item())

    def test_chunking_does_not_degrade_bf16_accuracy(self):
        """THE REGRESSION GUARD. With bf16 accumulators this was 1.76e-2 vs
        1.01e-2 -- chunking traded accuracy for memory. fp32 accumulators make
        the two level. 1.2x leaves room for summation order, not for a
        dtype-wide downgrade."""
        full_err, chunk_err = self._errors_vs_fp64(128, 16)
        self.assertLessEqual(
            chunk_err, full_err * 1.2 + 1e-6,
            f"chunked bf16 error {chunk_err:.3e} exceeds unchunked "
            f"{full_err:.3e} by more than 20% -- accumulators are probably "
            f"not fp32",
        )

    def test_bf16_error_is_within_a_few_ulp_of_the_output(self):
        import torch

        _, chunk_err = self._errors_vs_fp64(128, 16)
        mla, q, k, v, qsl = self._qkv(128, torch.float64)
        out_mag = mla._prefill_sdpa(q, k, v, qsl, 1).abs().max().item()
        ulp = out_mag * 2 ** -8   # bf16 has an 8-bit mantissa
        self.assertLess(chunk_err, 4 * ulp,
                        f"error {chunk_err:.3e} > 4 ulp ({4*ulp:.3e}) at "
                        f"output magnitude {out_mag:.2f}")

    def test_accumulators_promote_and_never_demote(self):
        """fp64 in must accumulate in fp64. Forcing fp32 unconditionally drops
        the exact-arithmetic oracle above from 9e-16 to 4e-7, which would stop
        it seeing an algorithmic error at all."""
        import torch

        mla, q, k, v, qsl = self._qkv(64, torch.float64)
        full = mla._prefill_sdpa(q, k, v, qsl, num_prefills=1)
        chunked = mla._prefill_sdpa_chunked(q, k, v, qsl, 1, chunk=8)
        self.assertEqual(torch.float64, chunked.dtype)
        self.assertLess((full - chunked).abs().max().item(), 1e-12)


class TestPeakMemoryIsLinearInContext(_MlaBase):
    """Plan step 1's gate, without a GPU. A TorchDispatchMode sees every aten
    allocation -- including the [H,s,s] matrix SDPA's math backend materialises
    inside `scaled_dot_product_attention`, which is the 160.62 GiB in run
    32588335436."""

    @staticmethod
    def _peak_bytes(fn):
        import torch
        from torch.utils._python_dispatch import TorchDispatchMode

        class _Peak(TorchDispatchMode):
            def __init__(self):
                self.peak = 0

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                out = func(*args, **(kwargs or {}))
                seq = out if isinstance(out, (tuple, list)) else [out]
                for t in seq:
                    if isinstance(t, torch.Tensor):
                        self.peak = max(self.peak,
                                        t.numel() * t.element_size())
                return out

        with _Peak() as m:
            fn()
        return m.peak

    def test_unchunked_is_quadratic_and_chunked_is_linear(self):
        import torch

        chunk = 64
        peaks = {}
        for s in (256, 512, 1024):
            mla, q, k, v, qsl = self._qkv(s, torch.float32)
            peaks[s] = (
                self._peak_bytes(
                    lambda: mla._prefill_sdpa(q, k, v, qsl, 1)),
                self._peak_bytes(
                    lambda: mla._prefill_sdpa_chunked(q, k, v, qsl, 1, chunk)),
            )
        # Doubling the context quadruples the unchunked peak and doubles the
        # chunked one. Bands, not equalities: allocator detail may add a little.
        for lo, hi in ((256, 512), (512, 1024)):
            with self.subTest(f"{lo}->{hi}"):
                un = peaks[hi][0] / peaks[lo][0]
                ch = peaks[hi][1] / peaks[lo][1]
                self.assertGreater(un, 3.5, f"unchunked grew {un:.2f}x, "
                                            f"expected ~4x (quadratic)")
                self.assertLess(ch, 2.5, f"chunked grew {ch:.2f}x, expected "
                                         f"~2x (linear) -- chunking is not "
                                         f"bounding the intermediate")

    def test_the_saving_scales_with_context_over_chunk(self):
        """At the dispatch band's top (55k tokens, chunk 2048) this ratio is
        what stands between a benchmark row and an OOM."""
        import torch

        chunk = 64
        mla, q, k, v, qsl = self._qkv(1024, torch.float32)
        un = self._peak_bytes(lambda: mla._prefill_sdpa(q, k, v, qsl, 1))
        ch = self._peak_bytes(
            lambda: mla._prefill_sdpa_chunked(q, k, v, qsl, 1, chunk))
        self.assertGreater(un / ch, 1024 / chunk / 2,
                           f"expected roughly {1024//chunk}x saving, got "
                           f"{un/ch:.1f}x")


if __name__ == "__main__":
    unittest.main()


class TestTheDefaultIsOn(_MlaBase):
    """The flag existed, worked, and was off. That is the whole defect."""

    def test_chunked_prefill_is_the_default(self):
        import importlib
        from tnd import config
        importlib.reload(config)
        self.assertEqual("1", config._MLA_CHUNK_PREFILL_DEFAULT)
        prev = os.environ.pop("TND_MLA_CHUNK_PREFILL", None)
        try:
            self.assertTrue(config.mla_chunk_prefill(),
                            "MLA prefill must chunk by default: unchunked "
                            "SDPA at qk head dim 192 materialises [H,s,s] and "
                            "OOMs above ~16k context (run 32588335436)")
        finally:
            if prev is not None:
                os.environ["TND_MLA_CHUNK_PREFILL"] = prev

    def test_it_can_still_be_turned_off_for_an_ab(self):
        import importlib
        from tnd import config
        importlib.reload(config)
        prev = os.environ.get("TND_MLA_CHUNK_PREFILL")
        os.environ["TND_MLA_CHUNK_PREFILL"] = "0"
        try:
            self.assertFalse(config.mla_chunk_prefill())
        finally:
            if prev is None:
                os.environ.pop("TND_MLA_CHUNK_PREFILL", None)
            else:
                os.environ["TND_MLA_CHUNK_PREFILL"] = prev

    def test_the_dispatch_reaches_the_chunked_path(self):
        """Guard the wiring, not just the flag: deepseek.py must consult
        `mla_chunk_prefill()` and call `_prefill_sdpa_chunked`."""
        import inspect
        from tnd.models import deepseek

        src = inspect.getsource(deepseek.DeepSeekMLA.forward)
        self.assertIn("mla_chunk_prefill()", src)
        self.assertIn("_prefill_sdpa_chunked", src)
