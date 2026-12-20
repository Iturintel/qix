"""Tests for max_blocks_per_seq auto-derive and submission-time validation.

Regression for the second bug found in the 2026-05-25 audit
(``docs/performance/v25_8_regression_audit_2026-05-25.md`` §4.4): the C++
scheduler silently truncates ``block_table`` rows past ``max_blocks_per_seq``,
so a request whose total context exceeds ``max_blocks_per_seq * block_size``
reads OOB in the attention kernel and crashes with ``CUDA error: an illegal
memory access was encountered``. The fix derives the per-seq cap from the
model's context window and validates every submission against it.
"""

import os
import sys
import unittest
from unittest.mock import MagicMock, patch

build_dir = os.path.join(os.path.dirname(__file__), '..', 'build')
if os.path.isdir(build_dir):
    sys.path.insert(0, build_dir)
python_dir = os.path.join(os.path.dirname(__file__), '..', 'python')
sys.path.insert(0, python_dir)


class TestDefaultMaxBlocksPerSeq(unittest.TestCase):
    """``_default_max_blocks_per_seq`` turns the model's context window into a
    block count: ceil(max_position_embeddings / block_size). Falls back when
    the attribute is missing. Capped by a ceiling so 1M-context models don't
    blow up workspace silently."""

    def test_typical_model(self):
        from tnd.config import _default_max_blocks_per_seq
        cfg = MagicMock(spec=["max_position_embeddings"])
        cfg.max_position_embeddings = 32768
        # ceil(32768 / 16) = 2048
        self.assertEqual(_default_max_blocks_per_seq(cfg, block_size=16), 2048)

    def test_block_size_rounds_up(self):
        from tnd.config import _default_max_blocks_per_seq
        cfg = MagicMock(spec=["max_position_embeddings"])
        cfg.max_position_embeddings = 1000
        # ceil(1000 / 16) = 63
        self.assertEqual(_default_max_blocks_per_seq(cfg, block_size=16), 63)

    def test_missing_max_position_embeddings_falls_back(self):
        from tnd.config import _default_max_blocks_per_seq
        cfg = object()  # no max_position_embeddings attribute
        # Fallback must be a non-zero positive int. Concrete value pinned for
        # regression: 128 matches the prior hardcoded default for unknown
        # architectures (documented).
        self.assertEqual(_default_max_blocks_per_seq(cfg, block_size=16), 128)

    def test_wrapper_config_reads_its_text_config_window(self):
        # Qwen3.6's wrapper config holds no max_position_embeddings; text_config holds 262144.
        # Before 2026-12-14 this fell back to 128 blocks (2,048 tokens) and the server
        # rejected every prompt longer than that.
        from tnd.config import _default_max_blocks_per_seq
        text = MagicMock(spec=["max_position_embeddings"])
        text.max_position_embeddings = 262144
        wrapper = MagicMock(spec=["text_config"])
        wrapper.text_config = text
        self.assertEqual(_default_max_blocks_per_seq(wrapper, block_size=16), 16384)
        # A wrapper that states the window itself keeps it (the outer value wins).
        outer = MagicMock(spec=["max_position_embeddings", "text_config"])
        outer.max_position_embeddings = 32768
        outer.text_config = text
        self.assertEqual(_default_max_blocks_per_seq(outer, block_size=16), 2048)

    def test_ceiling_caps_huge_context(self):
        from tnd.config import _default_max_blocks_per_seq
        cfg = MagicMock(spec=["max_position_embeddings"])
        cfg.max_position_embeddings = 2_000_000  # 2M-context model
        # Ceiling defaults to 16384 blocks; helper must cap there so the
        # captured FlashInfer plan workspace stays bounded.
        result = _default_max_blocks_per_seq(cfg, block_size=16)
        self.assertEqual(result, 16384)

    def test_ceiling_override(self):
        from tnd.config import _default_max_blocks_per_seq
        cfg = MagicMock(spec=["max_position_embeddings"])
        cfg.max_position_embeddings = 2_000_000
        self.assertEqual(
            _default_max_blocks_per_seq(cfg, block_size=16, ceiling=4096),
            4096,
        )

    def test_the_kv_pool_bounds_the_cap(self):
        """A sequence longer than the whole pool can never be served, so the pool
        bounds the cap even when the checkpoint declares more."""
        from tnd.config import _default_max_blocks_per_seq
        cfg = MagicMock(spec=["max_position_embeddings"])
        cfg.max_position_embeddings = 1_048_576          # DeepSeek-V4-Flash's own figure
        # No pool given: the declared window alone. ceil(1048576 / 128) = 8192.
        self.assertEqual(_default_max_blocks_per_seq(cfg, block_size=128), 8192)
        # A pool of 262,144 tokens holds 2,048 blocks of 128, so the cap is 2,048.
        self.assertEqual(
            _default_max_blocks_per_seq(cfg, block_size=128, pool_tokens=262_144), 2048)

    def test_a_pool_larger_than_the_window_does_not_raise_the_cap(self):
        """The declared window stays the upper bound: a roomy pool never widens it."""
        from tnd.config import _default_max_blocks_per_seq
        cfg = MagicMock(spec=["max_position_embeddings"])
        cfg.max_position_embeddings = 1_048_576
        # The pool measured on 2x B300 in 9,925,120 tokens per GPU.
        self.assertEqual(
            _default_max_blocks_per_seq(cfg, block_size=128, pool_tokens=9_925_120), 8192)

    def test_an_unknown_or_empty_pool_is_ignored(self):
        """`None`, 0 and a negative figure mean "the caller did not price a pool"."""
        from tnd.config import _default_max_blocks_per_seq
        cfg = MagicMock(spec=["max_position_embeddings"])
        cfg.max_position_embeddings = 32768
        for pool in (None, 0, -1):
            self.assertEqual(
                _default_max_blocks_per_seq(cfg, block_size=16, pool_tokens=pool), 2048,
                msg=f"pool_tokens={pool!r}")

    def test_a_pool_smaller_than_one_block_still_leaves_one(self):
        """The cap is never 0: a 0-wide block_table has no legal shape."""
        from tnd.config import _default_max_blocks_per_seq
        cfg = MagicMock(spec=["max_position_embeddings"])
        cfg.max_position_embeddings = 32768
        self.assertEqual(
            _default_max_blocks_per_seq(cfg, block_size=128, pool_tokens=64), 1)


class TestValidateRequestSize(unittest.TestCase):
    """``_validate_request_size`` raises ``ValueError`` when
    ``num_prompt_tokens + max_new_tokens`` exceeds the engine's per-seq cap
    (``max_blocks_per_seq * block_size``)."""

    def test_accepts_under_cap(self):
        from tnd.config import _validate_request_size
        # cap = 128 * 16 = 2048; request = 1000 + 500 = 1500 — fits.
        _validate_request_size(
            num_prompt_tokens=1000, max_new_tokens=500,
            max_blocks_per_seq=128, block_size=16,
        )  # no exception

    def test_accepts_at_cap(self):
        from tnd.config import _validate_request_size
        # cap = 2048; request = 1048 + 1000 = 2048 — exactly fits.
        _validate_request_size(
            num_prompt_tokens=1048, max_new_tokens=1000,
            max_blocks_per_seq=128, block_size=16,
        )  # no exception

    def test_rejects_over_cap(self):
        from tnd.config import _validate_request_size
        # cap = 2048; request = 1191 + 1000 = 2191 — overflows by 143.
        # This is the exact configuration that crashed at c=16 in the audit.
        with self.assertRaises(ValueError) as ctx:
            _validate_request_size(
                num_prompt_tokens=1191, max_new_tokens=1000,
                max_blocks_per_seq=128, block_size=16,
            )
        msg = str(ctx.exception)
        # The message must surface every number the user needs to fix this.
        self.assertIn("2191", msg)              # total
        self.assertIn("2048", msg)              # cap
        self.assertIn("max_blocks_per_seq", msg)  # the knob to turn
        self.assertIn("1191", msg)              # prompt
        self.assertIn("1000", msg)              # max_new_tokens

    def test_zero_max_new_allowed(self):
        """Embedding requests pass ``max_new_tokens=0``. The full prompt is
        allowed to equal the cap."""
        from tnd.config import _validate_request_size
        _validate_request_size(
            num_prompt_tokens=2048, max_new_tokens=0,
            max_blocks_per_seq=128, block_size=16,
        )  # no exception


class TestLLMAutoDerive(unittest.TestCase):
    """``LLM(..., max_blocks_per_seq=None)`` auto-derives from the model's
    config; ``LLM(..., max_blocks_per_seq=N)`` keeps the caller's value.
    Inspected via the ``EngineConfig`` handed to ``PagedAttentionEngine``."""

    def _stub_llm_init(self, max_position_embeddings, max_blocks_per_seq):
        from tnd import llm as llm_mod

        captured = {}

        def capture_engine(cfg):
            captured["max_blocks_per_seq"] = cfg.max_blocks_per_seq
            return MagicMock()

        with patch.object(llm_mod, "AutoConfig") as MockAutoConfig, \
             patch.object(llm_mod, "Tokenizer") as MockTok, \
             patch.object(llm_mod, "PagedAttentionEngine",
                          side_effect=capture_engine), \
             patch.object(llm_mod, "GenerationModelRunner",
                          return_value=MagicMock()), \
             patch.object(llm_mod, "InferenceWorker", MagicMock()), \
             patch.object(llm_mod, "worker_disabled",
                          return_value=True):
            MockAutoConfig.from_pretrained.return_value = MagicMock(
                max_position_embeddings=max_position_embeddings,
            )
            MockTok.return_value = MagicMock(vocab_size=151665, eos_token_id=2)
            llm_mod.LLM(model="dummy", max_blocks_per_seq=max_blocks_per_seq)
        return captured["max_blocks_per_seq"]

    def test_auto_derive_when_none(self):
        # Qwen2.5-1.5B-Instruct: max_pos=32768, block_size=16 -> 2048 blocks.
        result = self._stub_llm_init(max_position_embeddings=32768,
                                     max_blocks_per_seq=None)
        self.assertEqual(result, 2048)

    def test_explicit_value_respected(self):
        # Caller-supplied value must pass through untouched.
        result = self._stub_llm_init(max_position_embeddings=32768,
                                     max_blocks_per_seq=256)
        self.assertEqual(result, 256)


class TestLLMGenerateValidates(unittest.TestCase):
    """``LLM.generate`` rejects oversized requests before submitting them to
    the engine. The ``ValueError`` propagates so the caller sees the failure
    inline (no silent crash, no swallowed-into-future)."""

    def test_generate_rejects_oversized_request(self):
        from tnd import llm as llm_mod
        from tnd import SamplingParams

        # Disable the inference worker so generate() takes the
        # _generate_impl path (the worker has its own test in Task 6).
        engine_mock = MagicMock()
        engine_mock.add_request = MagicMock()

        with patch.object(llm_mod, "AutoConfig") as MockAutoConfig, \
             patch.object(llm_mod, "Tokenizer") as MockTok, \
             patch.object(llm_mod, "PagedAttentionEngine",
                          return_value=engine_mock), \
             patch.object(llm_mod, "GenerationModelRunner",
                          return_value=MagicMock()), \
             patch.object(llm_mod, "worker_disabled", return_value=True), \
             patch.object(llm_mod, "InferenceWorker", MagicMock()):
            MockAutoConfig.from_pretrained.return_value = MagicMock(
                max_position_embeddings=2048,  # tiny on purpose
            )
            tok = MagicMock(vocab_size=151665, eos_token_id=2,
                            stop_token_ids=[])
            # encode() returns one int per character — easy way to control
            # prompt token count from the test.
            tok.encode.side_effect = lambda s: list(range(len(s)))
            MockTok.return_value = tok

            llm = llm_mod.LLM(model="dummy")
            # cap = (2048//16=128) * 16 = 2048 tokens.
            # 1500-char prompt -> 1500 tokens; max_new_tokens=1000.
            # 1500 + 1000 = 2500 > 2048 cap.
            with self.assertRaises(ValueError) as ctx:
                llm.generate(
                    "x" * 1500,
                    SamplingParams(temperature=0.0, max_new_tokens=1000),
                )
            self.assertIn("per-sequence capacity", str(ctx.exception))
            # And the engine must NOT have been called.
            engine_mock.add_request.assert_not_called()


class TestEmbedderValidates(unittest.TestCase):
    """``Embedder.embed`` rejects prompts longer than the per-seq cap.
    ``max_new_tokens`` is 0 for embeddings, so the failure is purely on
    prompt length. (Was on LLM.embed before the Embedder split.)"""

    def test_embed_rejects_oversized_prompt(self):
        from tnd import embedder as embedder_mod

        engine_mock = MagicMock()
        engine_mock.add_request = MagicMock()
        pool_cfg = MagicMock(strategy="cls", normalize=True, embed_dim=768,
                             projection_path=None, dtype="fp16")

        with patch.object(embedder_mod, "AutoConfig") as MockAutoConfig, \
             patch.object(embedder_mod, "Tokenizer") as MockTok, \
             patch.object(embedder_mod, "PagedAttentionEngine",
                          return_value=engine_mock), \
             patch.object(embedder_mod, "EmbeddingModelRunner") as MockRunner, \
             patch.object(embedder_mod, "resolve_pooling_config",
                          return_value=pool_cfg), \
             patch.object(embedder_mod, "Pooler") as MockPooler:
            MockAutoConfig.from_pretrained.return_value = MagicMock(
                max_position_embeddings=512,
            )
            tok = MagicMock(vocab_size=30522)
            tok.encode.side_effect = lambda s: list(range(len(s)))
            MockTok.return_value = tok
            runner = MagicMock()
            runner.config = MagicMock(hidden_size=768)
            runner.device = "cpu"
            runner.model = MagicMock()
            runner.model.parameters.return_value = iter([
                MagicMock(dtype="float16"),
            ])
            runner.model.__class__.__name__ = "TndBertModel"
            runner.pooler = MagicMock(embed_dim=768)
            MockRunner.return_value = runner
            pooler_inst = MagicMock(embed_dim=768)
            MockPooler.return_value = pooler_inst
            pooler_inst.to.return_value = pooler_inst
            pooler_inst.eval.return_value = pooler_inst

            emb = embedder_mod.Embedder(model="dummy")
            # cap = (512 // 16) * 16 = 512. 600-char prompt -> 600 tokens.
            # Force engine path (skip BERT fast path) by disabling it.
            with patch.dict(os.environ, {"TND_DISABLE_BERT_FAST": "1"}):
                with self.assertRaises(ValueError) as ctx:
                    emb.embed(["x" * 600])
            self.assertIn("per-sequence capacity", str(ctx.exception))
            engine_mock.add_request.assert_not_called()


class TestFlashInferWorkspaceBytes(unittest.TestCase):
    """``_fi_workspace_bytes`` returns the FlashInfer plan workspace size in
    bytes for a given (max_batch_size, max_blocks_per_seq). It must scale
    with the (seq, page) product — the prefill scratch (`batch_prefill_tmp_v`)
    inside FlashInfer's plan needs ~66 bytes per (seq, page) — and floor at
    64 MB for small configs.

    Regression: at the team's config (max_num_seqs=512, max_blocks_per_seq=2048
    via auto-derive) the old hardcoded 64 MB workspace overflowed mid-replay
    ("aligned_alloc: Buffer overflow ... size 69107712, only 67108864
    available"). The 8× lift from 256 → 2048 caused by the auto-derive
    multiplied workspace demand 8×."""

    def test_small_config_floors_at_64mb(self):
        from tnd.config import _fi_workspace_bytes
        # 64 reqs × 128 blocks → 8K (seq, page) slots → small workspace
        # need; the 64 MB floor dominates.
        result = _fi_workspace_bytes(max_batch_size=64, max_blocks_per_seq=128)
        self.assertEqual(result, 64 * 1024 * 1024)

    def test_team_config_scales_past_floor(self):
        from tnd.config import _fi_workspace_bytes
        # 512 × 2048 = 1 048 576 (seq, page) slots. Empirically FlashInfer
        # asks for ~66 bytes per slot; we use 128 for safety headroom.
        # Expected: 1 048 576 × 128 = 134 217 728 (128 MB).
        result = _fi_workspace_bytes(max_batch_size=512, max_blocks_per_seq=2048)
        self.assertGreaterEqual(result, 69_107_712,
            f"workspace {result} too small for the team's config — "
            "FlashInfer demanded 69 107 712 bytes empirically")
        self.assertEqual(result, 128 * 1024 * 1024)

    def test_scales_linearly_with_product(self):
        from tnd.config import _fi_workspace_bytes
        # 256 × 1024 = 262 144 slots × 128 bytes = 32 MB → floor at 64 MB.
        small = _fi_workspace_bytes(max_batch_size=256, max_blocks_per_seq=1024)
        # 512 × 2048 = 1 048 576 slots × 128 bytes = 128 MB → past floor.
        big = _fi_workspace_bytes(max_batch_size=512, max_blocks_per_seq=2048)
        self.assertEqual(big, small * 2)  # 4× slots, but small floors → 2× big.
        # Sanity: explicit values
        self.assertEqual(small, 64 * 1024 * 1024)
        self.assertEqual(big, 128 * 1024 * 1024)


class TestWorkerValidates(unittest.TestCase):
    """``InferenceWorker._admit_submission`` re-validates at admission so
    direct callers (HTTP serving stack, etc.) can't bypass LLM-level
    guards. Failure must fail the submission's future cleanly without
    partially admitting any requests to the engine."""

    def test_worker_admit_rejects_oversized(self):
        from tnd import worker as worker_mod

        # Construct a minimally-stubbed worker. __new__ skips __init__ so
        # we can stash exactly the attributes _admit_submission reads.
        w = worker_mod.InferenceWorker.__new__(worker_mod.InferenceWorker)
        w._max_blocks_per_seq = 128
        w._block_size = 16
        w._engine = MagicMock()
        w._active = {}
        w._next_req_id = 1
        w._current_cohort_subs = []

        # Submission with a 1 500-token prompt + max_new_tokens=1000.
        # cap = 128 * 16 = 2048; total = 2500 -> reject.
        sub = MagicMock()
        sub._tokenized = [list(range(1500))]
        sub.effective_params = MagicMock(max_new_tokens=1000)
        sub.future = MagicMock()
        sub.future.set_running_or_notify_cancel.return_value = True
        sub.future.done.return_value = False

        worker_mod.InferenceWorker._admit_submission(w, sub)

        # Future failed with our ValueError, engine never touched, request
        # never made it into the cohort.
        self.assertTrue(sub.future.set_exception.called)
        exc = sub.future.set_exception.call_args[0][0]
        self.assertIsInstance(exc, ValueError)
        self.assertIn("per-sequence capacity", str(exc))
        w._engine.add_request.assert_not_called()
        self.assertEqual(w._current_cohort_subs, [])


if __name__ == "__main__":
    unittest.main()
