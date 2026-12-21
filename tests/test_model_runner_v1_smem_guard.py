"""ARCH-1: the engine refuses at start, or routes decode to FlashInfer, when
`paged_attention_v1` cannot fit the GPU's shared memory at the engine's context.

v1 needs ``(head_dim + block_size * max_blocks_per_seq) * 4`` bytes of shared memory per
thread block. Two device limits are mocked, so this runs on CPU:

- 101,376 B: the opt-in limit of sm_86, sm_89 and sm_120 (L4, RTX 4090, RTX 5090, RTX PRO 6000);
- 166,912 B: A100 (sm_80).

Two model shapes: a Qwen3-8B-like one (head_dim 128, 40,960 tokens, block 16: 2,560 blocks,
164,352 B) and a Llama-3.1-8B-like one (head_dim 128, 131,072 tokens: 8,192 blocks, 524,800 B).
paged_attention_v2 is not a fallback (no fp8 KV kernel, no block_size 8, 65,536-token cap,
and no GPU run has checked it as the decode fallback), so "does not fit" means FlashInfer
serves every decode step, or the start is refused.
"""
import types
import unittest
from unittest import mock

import torch

import tnd.attention as attn
from tnd.model_runner import standard_flashinfer_active
from tnd.model_runner_base import BaseModelRunner

SMALL_OPTIN = 101_376   # sm_86 / sm_89 / sm_120
A100_OPTIN = 166_912    # sm_80

QWEN3_8B = dict(head_dim=128, block_size=16, max_blocks=40_960 // 16)
LLAMA_8B = dict(head_dim=128, block_size=16, max_blocks=131_072 // 16)


def _optin(value):
    return mock.patch.object(attn, "device_smem_optin_bytes", lambda idx: value)


def _kv(shape, *, fi=False, dtype=torch.bfloat16):
    return types.SimpleNamespace(
        head_dim=shape["head_dim"], block_size=shape["block_size"], dtype=dtype,
        _flashinfer_runner=object() if fi else None)


def _runner(shape, *, fi=False, dtype=torch.bfloat16, device="cuda:0"):
    return types.SimpleNamespace(
        kv_cache=_kv(shape, fi=fi, dtype=dtype), model=torch.nn.Identity(),
        device=device, max_blocks_per_seq=shape["max_blocks"])


def _fi_supported():
    # The two shapes are (128, 16); keep the test independent of whether flashinfer imports.
    return mock.patch.object(attn, "_FLASHINFER_SUPPORTED", {(128, 16)})


class RefusalTest(unittest.TestCase):
    def test_qwen3_8b_without_flashinfer_is_refused_on_a_101kb_card(self):
        with _optin(SMALL_OPTIN), _fi_supported():
            msg = attn.v1_decode_refusal(_kv(QWEN3_8B), QWEN3_8B["max_blocks"], 0)
        self.assertIsNotNone(msg)
        for part in ("max_model_len=40960", "164352 B", "allows 101376 B",
                     "No FlashInfer decode runner is attached", "flashinfer-python",
                     "--max-blocks-per-seq 1576", "25216 tokens"):
            self.assertIn(part, msg)
        # The suggested width really fits, and one block more does not.
        with _optin(SMALL_OPTIN):
            self.assertTrue(attn.paged_attention_v1_fits(128, 16, 1576))
            self.assertFalse(attn.paged_attention_v1_fits(128, 16, 1577))

    def test_qwen3_8b_fits_an_a100(self):
        with _optin(A100_OPTIN), _fi_supported():
            self.assertIsNone(attn.v1_decode_refusal(_kv(QWEN3_8B), QWEN3_8B["max_blocks"], 0))

    def test_llama_8b_without_flashinfer_is_refused_on_both_cards(self):
        for cap in (SMALL_OPTIN, A100_OPTIN):
            with self.subTest(cap=cap), _optin(cap), _fi_supported():
                msg = attn.v1_decode_refusal(_kv(LLAMA_8B), LLAMA_8B["max_blocks"], 0)
                self.assertIn("max_model_len=131072", msg)
                self.assertIn("524800 B", msg)
                self.assertIn(f"allows {cap} B", msg)

    def test_flashinfer_serving_decode_is_never_refused(self):
        for shape in (QWEN3_8B, LLAMA_8B):
            with self.subTest(shape=shape), _optin(SMALL_OPTIN), _fi_supported():
                self.assertIsNone(attn.v1_decode_refusal(
                    _kv(shape, fi=True), shape["max_blocks"], 0))
                self.assertIsNone(attn.v1_decode_refusal(
                    _kv(shape, fi=True, dtype=torch.float8_e4m3fn), shape["max_blocks"], 0))

    def test_fp8_refusal_says_v2_has_no_fp8_kernel(self):
        with _optin(SMALL_OPTIN), _fi_supported():
            msg = attn.v1_decode_refusal(_kv(QWEN3_8B, dtype=torch.float8_e4m3fn),
                                         QWEN3_8B["max_blocks"], 0)
        self.assertIn("paged_attention_v2 has no fp8 KV kernel", msg)

    def test_disabled_flashinfer_counts_as_not_serving(self):
        with _optin(SMALL_OPTIN), mock.patch.object(attn, "_FLASHINFER_SUPPORTED", set()):
            msg = attn.v1_decode_refusal(_kv(QWEN3_8B, fi=True), QWEN3_8B["max_blocks"], 0)
        self.assertIn("TND_DISABLE_FLASHINFER=1", msg)

    def test_unknown_device_limit_refuses_nothing(self):
        with _optin(None), _fi_supported():
            self.assertIsNone(attn.v1_decode_refusal(_kv(LLAMA_8B), LLAMA_8B["max_blocks"], 0))


class StartCheckTest(unittest.TestCase):
    def test_start_raises_without_flashinfer(self):
        r = _runner(QWEN3_8B)
        with _optin(SMALL_OPTIN), _fi_supported():
            with self.assertRaisesRegex(RuntimeError, "max_model_len=40960"):
                BaseModelRunner._check_v1_decode_fits(r)

    def test_start_with_flashinfer_marks_v1_unfit(self):
        r = _runner(LLAMA_8B, fi=True)
        with _optin(SMALL_OPTIN), _fi_supported():
            BaseModelRunner._check_v1_decode_fits(r)
        self.assertFalse(r.kv_cache._v1_decode_fits)

    def test_fitting_context_is_unchanged(self):
        r = _runner(QWEN3_8B)
        with _optin(A100_OPTIN), _fi_supported():
            BaseModelRunner._check_v1_decode_fits(r)
        self.assertTrue(r.kv_cache._v1_decode_fits)

    def test_model_that_plans_its_own_attention_is_skipped(self):
        r = _runner(LLAMA_8B)
        r.model = types.SimpleNamespace(plans_own_attention=True)
        with _optin(SMALL_OPTIN), _fi_supported():
            BaseModelRunner._check_v1_decode_fits(r)
        self.assertTrue(r.kv_cache._v1_decode_fits)

    def test_embedding_runner_is_never_refused(self):
        # Qwen3-Embedding-8B-like: 40,960 tokens, no FlashInfer, a 101,376 B card. Embedding
        # batches are prefill-only, so the start check must not refuse the embedder.
        from tnd.embedding.runner import EmbeddingModelRunner
        self.assertFalse(EmbeddingModelRunner._serves_decode)
        r = _runner(QWEN3_8B)
        r._serves_decode = EmbeddingModelRunner._serves_decode
        with _optin(SMALL_OPTIN), _fi_supported():
            EmbeddingModelRunner._check_v1_decode_fits(r)
        self.assertTrue(r.kv_cache._v1_decode_fits)


class FlashInferEveryStepTest(unittest.TestCase):
    """fp8 KV below `TND_FP8_FI_MIN_SEQ_LEN` with no FlashInfer graph used to take v1."""

    def _active(self, v1_fits):
        kv = _kv(QWEN3_8B, fi=True, dtype=torch.float8_e4m3fn)
        kv._v1_decode_fits = v1_fits
        return standard_flashinfer_active(
            torch.nn.Identity(), kv, max_seq_len=100,
            fi_min_seq_len=attn._FP8_FLASHINFER_MIN_SEQ_LEN, is_fp8_kv=True,
            fi_graph_available=False)

    def test_v1_unfit_forces_flashinfer(self):
        self.assertTrue(self._active(False))

    def test_v1_fit_keeps_the_short_context_floor(self):
        self.assertFalse(self._active(True))


if __name__ == "__main__":
    unittest.main()
