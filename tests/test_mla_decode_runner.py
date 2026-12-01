"""FlashInferMLADecodeRunner — GPU prepare()/run_only() lifecycle (plan item #4).

Proves:
  * ``mla_available()`` gates the test (skip when ``flashinfer.mla`` /
    ``BatchMLAPagedAttentionWrapper`` is absent).
  * ``FlashInferMLADecodeRunner.prepare(block_table, seq_lens)`` builds the plan,
    sets ``_plan_valid = True``, and returns the (unpadded) batch size.
  * ``run_only(q_nope, q_pe, mla_cache, layer_idx)`` returns a finite tensor of
    shape ``[bs, num_heads, kv_lora_rank]`` — the latent-space output the model
    layer then absorbs through ``W_UV`` + ``o_proj``.
  * The ``_plan_valid`` lifecycle: ``run_only`` before ``prepare`` trips the
    assert; ``prepare`` flips it true; the model_runner contract resets it to
    false after the forward.

Pinned support set: ``FLASHINFER_MLA_SUPPORTED = {(512, 64)}`` ((kv_lora_rank,
qk_rope_head_dim)). The runner is eager-only in v1.

Skipped automatically when there is no GPU, FlashInfer-MLA is unavailable, or
the runner/cache classes are not importable. Imports guarded for a torch-less
host (darwin editing box).

    python -m unittest tests.test_mla_decode_runner -v
    pytest tests/test_mla_decode_runner.py -v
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
        from tnd.flashinfer_attention import (  # noqa: F401
            FlashInferMLADecodeRunner,
            FLASHINFER_MLA_SUPPORTED,
            mla_available,
        )
        from tnd.kv_cache import MLAPagedKVCache  # noqa: F401
        if not mla_available():
            return False, "flashinfer.mla.BatchMLAPagedAttentionWrapper unavailable"
        return True, ""
    except Exception as e:
        return False, f"setup error: {e}"


_OK, _SKIP_REASON = _capabilities()


@unittest.skipUnless(_OK, _SKIP_REASON)
class TestFlashInferMLADecodeRunner(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch
        cls.device = "cuda"
        cls.dtype = torch.float16
        cls.page_size = 16
        cls.num_heads = 16
        cls.kv_lora_rank = 512    # Lkv — must be in FLASHINFER_MLA_SUPPORTED
        cls.qk_rope_head_dim = 64  # R
        cls.latent_dim = cls.kv_lora_rank + cls.qk_rope_head_dim
        cls.max_num_seqs = 8
        cls.max_blocks_per_seq = 16

        # Sanity: the (Lkv, R) we test is the pinned supported pair.
        from tnd.flashinfer_attention import FLASHINFER_MLA_SUPPORTED
        assert (cls.kv_lora_rank, cls.qk_rope_head_dim) in FLASHINFER_MLA_SUPPORTED

        from tnd.kv_cache import MLAPagedKVCache
        cls.num_blocks = cls.max_num_seqs * cls.max_blocks_per_seq + 8
        torch.manual_seed(0xBEEF)
        cls.cache = MLAPagedKVCache(
            num_layers=1, num_blocks=cls.num_blocks, block_size=cls.page_size,
            kv_lora_rank=cls.kv_lora_rank, qk_rope_head_dim=cls.qk_rope_head_dim,
            dtype=cls.dtype, device=cls.device,
        )
        # Fill the cache with small random latents so attention has signal.
        cls.cache.cache.copy_(torch.randn_like(cls.cache.cache) * 0.1)

    def _make_runner(self):
        from tnd.flashinfer_attention import FlashInferMLADecodeRunner
        return FlashInferMLADecodeRunner(
            max_num_seqs=self.max_num_seqs,
            max_blocks_per_seq=self.max_blocks_per_seq,
            page_size=self.page_size,
            num_heads=self.num_heads,
            kv_lora_rank=self.kv_lora_rank,
            qk_rope_head_dim=self.qk_rope_head_dim,
            dtype=self.dtype,
            device=self.device,
        )

    def _build_decode_inputs(self, bs: int, seq_len: int):
        torch = self.torch
        blocks_per_seq = (seq_len + self.page_size - 1) // self.page_size
        seq_lens = torch.full(
            (bs,), seq_len, dtype=torch.int32, device=self.device,
        )
        block_ids = torch.arange(
            bs * blocks_per_seq, dtype=torch.int32, device=self.device,
        )
        block_table = torch.zeros(
            bs, self.max_blocks_per_seq, dtype=torch.int32, device=self.device,
        )
        block_table[:, :blocks_per_seq] = block_ids.view(bs, blocks_per_seq)
        # Absorbed query nope (Lkv-wide) + rotary q_pe (R-wide), per decode contract.
        q_nope = (torch.randn(
            bs, self.num_heads, self.kv_lora_rank,
            dtype=self.dtype, device=self.device) * 0.1)
        q_pe = (torch.randn(
            bs, self.num_heads, self.qk_rope_head_dim,
            dtype=self.dtype, device=self.device) * 0.1)
        return q_nope, q_pe, block_table, seq_lens

    def test_supported_pair_pinned(self):
        from tnd.flashinfer_attention import FLASHINFER_MLA_SUPPORTED
        self.assertIn((512, 64), FLASHINFER_MLA_SUPPORTED)

    def test_run_only_before_prepare_asserts(self):
        runner = self._make_runner()
        q_nope, q_pe, _bt, _sl = self._build_decode_inputs(bs=2, seq_len=48)
        # _plan_valid defaults False — run_only must refuse.
        self.assertFalse(getattr(runner, "_plan_valid", False))
        with self.assertRaises(AssertionError):
            runner.run_only(q_nope, q_pe, self.cache, 0)

    def test_prepare_sets_plan_valid_and_returns_bs(self):
        runner = self._make_runner()
        bs = 4
        q_nope, q_pe, bt, sl = self._build_decode_inputs(bs=bs, seq_len=64)
        n = runner.prepare(bt, sl)
        self.assertEqual(n, bs)
        self.assertTrue(runner._plan_valid)

    def test_run_only_shape_and_finite(self):
        torch = self.torch
        for bs in (1, 2, 4):
            with self.subTest(bs=bs):
                runner = self._make_runner()
                q_nope, q_pe, bt, sl = self._build_decode_inputs(bs=bs, seq_len=96)
                runner.prepare(bt, sl)
                out = runner.run_only(q_nope, q_pe, self.cache, 0)
                self.assertEqual(
                    tuple(out.shape),
                    (bs, self.num_heads, self.kv_lora_rank),
                    f"MLA decode output must be [bs,H,Lkv] (bs={bs})",
                )
                self.assertTrue(
                    torch.isfinite(out.float()).all().item(),
                    f"MLA decode output has non-finite values at bs={bs}",
                )

    def test_run_only_asserts_on_wrong_q_nope_width(self):
        """run_only asserts q_nope.shape[-1] == kv_lora_rank — the
        missed-absorption guard from the binding contract."""
        torch = self.torch
        runner = self._make_runner()
        bs = 2
        _qn, q_pe, bt, sl = self._build_decode_inputs(bs=bs, seq_len=48)
        runner.prepare(bt, sl)
        # q_nope with the WRONG width (P=128 instead of Lkv) — simulates feeding
        # un-absorbed q_nope. Must trip the assert.
        bad_q_nope = torch.randn(
            bs, self.num_heads, 128, dtype=self.dtype, device=self.device)
        with self.assertRaises(AssertionError):
            runner.run_only(bad_q_nope, q_pe, self.cache, 0)

    def test_plan_valid_lifecycle_reset(self):
        """The model_runner contract resets _plan_valid=False after the forward;
        a subsequent run_only must refuse until prepare() runs again."""
        runner = self._make_runner()
        q_nope, q_pe, bt, sl = self._build_decode_inputs(bs=2, seq_len=48)
        runner.prepare(bt, sl)
        self.assertTrue(runner._plan_valid)
        out = runner.run_only(q_nope, q_pe, self.cache, 0)
        self.assertEqual(out.shape[-1], self.kv_lora_rank)
        # Simulate model_runner's post-forward invalidation.
        runner._plan_valid = False
        with self.assertRaises(AssertionError):
            runner.run_only(q_nope, q_pe, self.cache, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
