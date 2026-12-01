"""MLAPagedKVCache + reshape_and_cache_mla — GPU correctness (plan item #4).

Proves:
  * ``MLAPagedKVCache`` allocates the single latent tensor with shape
    ``[num_layers, num_blocks, block_size, kv_lora_rank + qk_rope_head_dim]``
    and records the documented scalar fields.
  * ``ckv_cache`` / ``kpe_cache`` are the ``[..., :Lkv]`` / ``[..., Lkv:]``
    views of ``latent_cache`` (FlashInfer's strided-slice consumption pattern).
  * ``torch.ops.tnd_paged.reshape_and_cache_mla`` round-trips a packed latent
    into the paged cache (slot = block*block_size + offset) within fp16 noise,
    matching the Python ``write`` fallback bit-for-bit on the same input, and
    honours the ``slot < 0`` sentinel-skip convention.
  * ``memory_bytes()`` equals ``nelement * element_size`` (no hidden ×2 — there
    is no K/V split in MLA).

Skipped automatically when there is no GPU, ``libtnd_paged_cuda`` is not built,
or ``MLAPagedKVCache`` is not importable. Imports are guarded so the file
collects/skips cleanly on a torch-less host (darwin editing box).

    python -m unittest tests.test_mla_kv_cache -v
    pytest tests/test_mla_kv_cache.py -v
"""
from __future__ import annotations

import os
import sys
import unittest

_HERE = os.path.dirname(__file__)
_PYTHON_DIR = os.path.join(_HERE, "..", "python")
_BUILD_DIR = os.environ.get("TND_BUILD_DIR", os.path.join(_HERE, "..", "build"))
sys.path.insert(0, _PYTHON_DIR)
if os.path.isdir(_BUILD_DIR):
    sys.path.insert(0, _BUILD_DIR)


def _capabilities() -> tuple[bool, str]:
    try:
        import torch
        if not torch.cuda.is_available():
            return False, "no CUDA"
        from tnd.kv_cache import MLAPagedKVCache  # noqa: F401
        return True, ""
    except Exception as e:
        return False, f"setup error: {e}"


def _mla_op_available() -> bool:
    try:
        import torch
        import tnd.sampler  # noqa: F401  — triggers libtnd_paged_cuda load
        return hasattr(torch.ops.tnd_paged, "reshape_and_cache_mla")
    except Exception:
        return False


_OK, _SKIP_REASON = _capabilities()


@unittest.skipUnless(_OK, _SKIP_REASON)
class TestMLAPagedKVCacheShape(unittest.TestCase):
    """Shape, fields, and ckv/kpe views (no CUDA op needed)."""

    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch
        cls.num_layers = 3
        cls.num_blocks = 64
        cls.block_size = 16
        cls.kv_lora_rank = 512   # Lkv
        cls.qk_rope_head_dim = 64  # R
        cls.latent_dim = cls.kv_lora_rank + cls.qk_rope_head_dim  # 576
        cls.dtype = torch.float16
        from tnd.kv_cache import MLAPagedKVCache
        cls.cache = MLAPagedKVCache(
            num_layers=cls.num_layers,
            num_blocks=cls.num_blocks,
            block_size=cls.block_size,
            kv_lora_rank=cls.kv_lora_rank,
            qk_rope_head_dim=cls.qk_rope_head_dim,
            dtype=cls.dtype,
            device="cuda",
        )

    def test_cache_tensor_shape(self):
        self.assertEqual(
            tuple(self.cache.cache.shape),
            (self.num_layers, self.num_blocks, self.block_size, self.latent_dim),
        )
        self.assertEqual(self.cache.cache.dtype, self.dtype)

    def test_scalar_fields(self):
        c = self.cache
        self.assertEqual(c.num_layers, self.num_layers)
        self.assertEqual(c.num_blocks, self.num_blocks)
        self.assertEqual(c.block_size, self.block_size)
        self.assertEqual(c.kv_lora_rank, self.kv_lora_rank)
        self.assertEqual(c.qk_rope_head_dim, self.qk_rope_head_dim)
        self.assertEqual(c.latent_dim, self.latent_dim)
        self.assertEqual(c.dtype, self.dtype)

    def test_runner_handles_are_none(self):
        """The standard if-chain probes these via getattr; they must be None
        so a stray decode_attention_cuda never fires for an MLA cache."""
        c = self.cache
        self.assertIsNone(c._flashinfer_runner)
        self.assertIsNone(c._flashinfer_prefill_runner)
        self.assertIsNone(c._mla_runner)
        self.assertIsNone(c._attn_backend)

    def test_no_standard_kv_accessors(self):
        """MLA cache deliberately does NOT expose key_cache/value_cache/
        num_kv_heads so accidental standard routing fails loud."""
        self.assertFalse(hasattr(self.cache, "num_kv_heads"))
        # key_cache / value_cache must not be present (the MLA layout has no
        # K/V split). If they exist the standard dispatch could mis-route.
        self.assertFalse(hasattr(self.cache, "key_cache"))
        self.assertFalse(hasattr(self.cache, "value_cache"))

    def test_latent_cache_zero_copy(self):
        latent0 = self.cache.latent_cache(0)
        self.assertEqual(
            tuple(latent0.shape),
            (self.num_blocks, self.block_size, self.latent_dim),
        )
        # Zero-copy: mutating the view mutates the backing tensor.
        latent0[0, 0, 0] = 1.5
        self.assertAlmostEqual(
            float(self.cache.cache[0, 0, 0, 0].item()), 1.5, places=2,
        )
        latent0[0, 0, 0] = 0.0  # restore

    def test_ckv_kpe_views(self):
        ckv = self.cache.ckv_cache(1)
        kpe = self.cache.kpe_cache(1)
        self.assertEqual(
            tuple(ckv.shape),
            (self.num_blocks, self.block_size, self.kv_lora_rank),
        )
        self.assertEqual(
            tuple(kpe.shape),
            (self.num_blocks, self.block_size, self.qk_rope_head_dim),
        )
        # ckv is the leading slice, kpe the trailing slice of latent_cache.
        latent = self.cache.latent_cache(1)
        self.torch.testing.assert_close(ckv, latent[..., : self.kv_lora_rank])
        self.torch.testing.assert_close(kpe, latent[..., self.kv_lora_rank :])

    def test_memory_bytes_theory(self):
        expected = (
            self.num_layers * self.num_blocks * self.block_size
            * self.latent_dim
            * self.cache.cache.element_size()
        )
        self.assertEqual(self.cache.memory_bytes(), expected)
        # And no hidden ×2 (MLA has no K/V split — must equal raw nelement*size).
        self.assertEqual(
            self.cache.memory_bytes(),
            self.cache.cache.nelement() * self.cache.cache.element_size(),
        )


@unittest.skipUnless(_OK, _SKIP_REASON)
class TestMLAPythonWrite(unittest.TestCase):
    """Python fallback write() + sentinel skip (no CUDA op needed)."""

    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch
        cls.block_size = 16
        cls.kv_lora_rank = 128
        cls.qk_rope_head_dim = 64
        cls.latent_dim = cls.kv_lora_rank + cls.qk_rope_head_dim

    def _fresh_cache(self):
        from tnd.kv_cache import MLAPagedKVCache
        return MLAPagedKVCache(
            num_layers=1, num_blocks=8, block_size=self.block_size,
            kv_lora_rank=self.kv_lora_rank,
            qk_rope_head_dim=self.qk_rope_head_dim,
            dtype=self.torch.float16, device="cuda",
        )

    def test_write_roundtrip(self):
        torch = self.torch
        cache = self._fresh_cache()
        num_tokens = 5
        latent = torch.randn(
            num_tokens, self.latent_dim, dtype=torch.float16, device="cuda",
        )
        # slots scattered across two blocks.
        slot_mapping = torch.tensor(
            [0, 1, self.block_size, self.block_size + 3, 2],
            dtype=torch.int32, device="cuda",
        )
        cache.write(0, slot_mapping, latent)
        for i in range(num_tokens):
            slot = int(slot_mapping[i].item())
            b = slot // self.block_size
            off = slot % self.block_size
            torch.testing.assert_close(
                cache.cache[0, b, off, :], latent[i], atol=1e-4, rtol=1e-3,
            )

    def test_write_sentinel_skip(self):
        torch = self.torch
        cache = self._fresh_cache()
        latent = torch.randn(3, self.latent_dim, dtype=torch.float16, device="cuda")
        slot_mapping = torch.tensor([-1, 4, -1], dtype=torch.int32, device="cuda")
        cache.write(0, slot_mapping, latent)
        # Slot 4 written; everything else stays zero (no OOB / no -1 write).
        b, off = 4 // self.block_size, 4 % self.block_size
        torch.testing.assert_close(
            cache.cache[0, b, off, :], latent[1], atol=1e-4, rtol=1e-3,
        )
        # Block 0 slot 0 (would be touched by a buggy -1 write) stays zero.
        self.assertEqual(float(cache.cache[0, 0, 0, :].abs().sum().item()), 0.0)


@unittest.skipUnless(_OK and _mla_op_available(),
                     "CUDA reshape_and_cache_mla op not available")
class TestReshapeAndCacheMLAKernel(unittest.TestCase):
    """CUDA reshape_and_cache_mla round-trip + parity with Python write."""

    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch
        cls.block_size = 16
        cls.kv_lora_rank = 512
        cls.qk_rope_head_dim = 64
        cls.latent_dim = cls.kv_lora_rank + cls.qk_rope_head_dim
        cls.num_blocks = 32

    def _fresh_cache(self, dtype):
        from tnd.kv_cache import MLAPagedKVCache
        return MLAPagedKVCache(
            num_layers=2, num_blocks=self.num_blocks, block_size=self.block_size,
            kv_lora_rank=self.kv_lora_rank,
            qk_rope_head_dim=self.qk_rope_head_dim,
            dtype=dtype, device="cuda",
        )

    def _roundtrip(self, dtype):
        torch = self.torch
        torch.manual_seed(0xD00D)
        num_tokens = 40
        cache = self._fresh_cache(dtype)
        latent = (torch.randn(
            num_tokens, self.latent_dim, dtype=dtype, device="cuda",
        ) * 0.1)
        # Scatter across blocks, mixing in a couple of -1 sentinels.
        slots = torch.arange(num_tokens, dtype=torch.int32, device="cuda")
        slots = (slots * 7) % (self.num_blocks * self.block_size)
        slots[3] = -1
        slots[17] = -1
        slot_mapping = slots.to(torch.int32)

        torch.ops.tnd_paged.reshape_and_cache_mla(
            latent, cache.latent_cache(0), slot_mapping,
        )

        for i in range(num_tokens):
            slot = int(slot_mapping[i].item())
            if slot < 0:
                continue
            b = slot // self.block_size
            off = slot % self.block_size
            diff = (cache.cache[0, b, off, :].float()
                    - latent[i].float()).abs().max().item()
            self.assertLess(
                diff, 1e-4,
                f"reshape_and_cache_mla mismatch token {i} slot {slot} "
                f"dtype {dtype}: max abs diff {diff}",
            )

    def test_roundtrip_fp16(self):
        self._roundtrip(self.torch.float16)

    def test_roundtrip_bf16(self):
        self._roundtrip(self.torch.bfloat16)

    def test_kernel_matches_python_write(self):
        """The CUDA kernel and the Python fallback produce the same cache."""
        torch = self.torch
        torch.manual_seed(0x1234)
        num_tokens = 24
        dtype = torch.float16
        latent = (torch.randn(
            num_tokens, self.latent_dim, dtype=dtype, device="cuda",
        ) * 0.1)
        slot_mapping = ((torch.arange(num_tokens, device="cuda") * 5)
                        % (self.num_blocks * self.block_size)).to(torch.int32)

        cache_kernel = self._fresh_cache(dtype)
        torch.ops.tnd_paged.reshape_and_cache_mla(
            latent, cache_kernel.latent_cache(0), slot_mapping,
        )
        cache_py = self._fresh_cache(dtype)
        cache_py.write(0, slot_mapping, latent)

        torch.testing.assert_close(
            cache_kernel.cache[0], cache_py.cache[0], atol=1e-4, rtol=1e-3,
        )

    def test_derives_block_size_from_cache(self):
        """The op derives block_size from latent_cache.size(1); a cache with a
        different block_size still round-trips (proves the .size(1) derivation,
        not a hardcoded constant)."""
        torch = self.torch
        from tnd.kv_cache import MLAPagedKVCache
        for bs in (8, 16, 32):
            cache = MLAPagedKVCache(
                num_layers=1, num_blocks=16, block_size=bs,
                kv_lora_rank=self.kv_lora_rank,
                qk_rope_head_dim=self.qk_rope_head_dim,
                dtype=torch.float16, device="cuda",
            )
            self.assertEqual(cache.latent_cache(0).size(1), bs)
            n = 10
            latent = (torch.randn(
                n, self.latent_dim, dtype=torch.float16, device="cuda") * 0.1)
            slot_mapping = (torch.arange(n, device="cuda") * 3 % (16 * bs)).to(
                torch.int32)
            torch.ops.tnd_paged.reshape_and_cache_mla(
                latent, cache.latent_cache(0), slot_mapping,
            )
            for i in range(n):
                slot = int(slot_mapping[i].item())
                b, off = slot // bs, slot % bs
                diff = (cache.cache[0, b, off, :].float()
                        - latent[i].float()).abs().max().item()
                self.assertLess(diff, 1e-4, f"block_size={bs} token {i}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
