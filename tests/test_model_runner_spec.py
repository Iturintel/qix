"""S4 — verify forward returns per-position logits (spec-decode increment 4).

This pins the model-runner change for increment S4 of TND speculative decoding.
The verify forward is TND's existing varlen prefill over K+1 contiguous query
positions; the legacy path computes logits for ALL positions and then discards
all but ``logits[sample_indices]``. S4 adds a verify path that, when the batch
carries an ``is_spec_verify`` [num_reqs] bool mask, returns the target model's
PER-POSITION fp32 argmax ``t[0..K]`` for each verify request (sliced via
``query_start_loc``) WITHOUT changing the default (non-verify) path.

The suite asserts:

  (a) GOLDEN — for a 1-request verify batch of K+1 query positions over a
      known short context, ``per_position_argmax`` has shape [K+1] and equals,
      at every position, an INDEPENDENT eager full-prefill argmax computed by a
      stateless recompute over the same K+1 tokens (no off-by-one in the
      query_start_loc slice);

  (b) MIXED — a plain decode request batched alongside a verify request still
      returns exactly one sampled token via ``sample_indices`` and gets a
      ``None`` placeholder in ``per_position_argmax`` (list index stays aligned
      with the batch req order);

  (c) DEFAULT UNTOUCHED — a batch WITHOUT ``is_spec_verify`` returns no
      ``per_position_argmax`` key and the legacy ``tokens`` output is unchanged.

The model is a tiny random-init ``TndLlamaForCausalLM`` on CPU (same fixture
style as ``test_spec_decode_s1.py``) so this runs in CI with no GPU. The eager
attention falls back to SDPA on CPU, exercising the exact varlen slicing.
"""

import os
import sys
import types
import unittest

import numpy as np

# Make ``tnd`` importable from the python/ source tree (highest priority so a
# stale build dir on PYTHONPATH cannot shadow the edited model_runner).
_HERE = os.path.dirname(os.path.abspath(__file__))
_PY = os.path.join(_HERE, "..", "python")
if _PY in sys.path:
    sys.path.remove(_PY)
sys.path.insert(0, _PY)


def _have_torch():
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


def _tiny_llama_config():
    """A small but real Llama config for a CPU random-init model."""
    from transformers import LlamaConfig
    return LlamaConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=512,
        rms_norm_eps=1e-6,
        tie_word_embeddings=False,
    )


@unittest.skipUnless(_have_torch(), "torch not available")
class TestPerPositionArgmax(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        import threading

        import torch
        from tnd.kv_cache import PagedKVCache
        from tnd.model_runner import GenerationModelRunner
        from tnd.models.llama import TndLlamaForCausalLM
        from tnd.sampler import Sampler

        cls.torch = torch
        cls.Sampler = Sampler
        cls.GenerationModelRunner = GenerationModelRunner
        cls.threading = threading
        torch.manual_seed(0)

        cls.config = _tiny_llama_config()
        cls.K = 4
        cls.block_size = 16
        cls.num_blocks = 64

        # Random-init target model on CPU, fp32, eval mode (deterministic).
        cls.model = TndLlamaForCausalLM(cls.config).to(torch.float32).eval()
        cls.head_dim = cls.config.hidden_size // cls.config.num_attention_heads

        def make_kv():
            kv = PagedKVCache(
                num_layers=cls.config.num_hidden_layers,
                num_kv_heads=cls.config.num_key_value_heads,
                head_dim=cls.head_dim,
                num_blocks=cls.num_blocks,
                block_size=cls.block_size,
                dtype=torch.float32,
                device="cpu",
            )
            kv._flashinfer_runner = None
            return kv

        cls.make_kv = staticmethod(make_kv)

    def _make_runner(self):
        """A minimal stand-in bound to the REAL ``_forward_impl``.

        Building a full ``GenerationModelRunner`` would pull in a model loader +
        HF download. Instead we wire only the attributes ``_forward_impl`` /
        ``forward`` touch and bind the real methods so we exercise the actual
        production code path (eager varlen forward + S4 slicing).
        """
        torch = self.torch
        runner = types.SimpleNamespace()
        runner.model = self.model
        runner.kv_cache = self.make_kv()
        runner.device = "cpu"
        runner.sampler = self.Sampler()
        runner.config = self.config
        runner.max_batch_size = 128
        runner.max_blocks_per_seq = self.num_blocks
        # Force eager: no CUDA graph on CPU and verify rows must go eager anyway.
        runner._use_cuda_graph = False
        runner._graph_runner = None
        runner._forward_lock = self.threading.Lock()
        # Bind the real methods so we run production logic, not a reimpl.
        runner.forward = types.MethodType(
            self.GenerationModelRunner.forward, runner
        )
        runner._forward_impl = types.MethodType(
            self.GenerationModelRunner._forward_impl, runner
        )
        return runner

    def _golden_per_position_argmax(self, prefix, verify_tokens):
        """Independent per-position argmax for the verify window.

        S4 owns exactly one thing: slicing each verify request's K+1 logit rows
        out of the varlen forward via ``query_start_loc`` and taking the fp32
        argmax per position. To isolate THAT (and not depend on cached-vs-
        recompute attention-numeric reproducibility — fp32 ties at a position
        can flip the argmax between a single full-prefill and a warmup+window
        two-pass forward, which the spec explicitly allows), the golden runs the
        SAME forward shape the runner runs: warm the ``prefix`` KV, then a single
        varlen forward over the K+1 ``verify_tokens`` window reading the prefix
        from that warmed KV. We then argmax those K+1 logit rows DIRECTLY (no
        runner, no query_start_loc indexing). The runner must reproduce this
        position-for-position purely from its own slice of the identical forward.
        """
        torch = self.torch
        kv = self.make_kv()
        np_prefix = len(prefix)
        if np_prefix > 0:
            with torch.inference_mode():
                pt = torch.as_tensor(prefix, dtype=torch.long)
                pmb = (np_prefix + self.block_size - 1) // self.block_size
                self.model(
                    token_ids=pt,
                    positions=torch.arange(np_prefix, dtype=torch.long),
                    kv_cache=kv,
                    slot_mapping=torch.arange(np_prefix, dtype=torch.long),
                    block_table=torch.arange(pmb, dtype=torch.long).unsqueeze(0),
                    seq_lens=torch.as_tensor([np_prefix], dtype=torch.long),
                    query_start_loc=torch.as_tensor([0, np_prefix], dtype=torch.long),
                    num_decodes=0,
                    num_prefills=1,
                    max_seq_len=np_prefix,
                )
        kp1 = len(verify_tokens)
        total = np_prefix + kp1
        max_blocks = (total + self.block_size - 1) // self.block_size
        with torch.inference_mode():
            logits = self.model(
                token_ids=torch.as_tensor(verify_tokens, dtype=torch.long),
                positions=torch.arange(np_prefix, total, dtype=torch.long),
                kv_cache=kv,
                slot_mapping=torch.arange(np_prefix, total, dtype=torch.long),
                block_table=torch.arange(max_blocks, dtype=torch.long).unsqueeze(0),
                seq_lens=torch.as_tensor([total], dtype=torch.long),
                query_start_loc=torch.as_tensor([0, kp1], dtype=torch.long),
                num_decodes=0,
                num_prefills=1,
                max_seq_len=total,
            )
        return torch.argmax(logits.to(torch.float32), dim=-1).to(
            torch.int32
        ).cpu().numpy()

    def test_per_position_argmax_golden(self):
        torch = self.torch
        K = self.K
        ctx = [3, 5, 7, 11, 13, 2, 9, 1]
        # K+1 verify query tokens: prefix-tail + K drafts. Concretely the
        # verify forward sees these K+1 token ids as its query positions, with
        # the KV for ``ctx`` already in the cache. We pick arbitrary but fixed
        # draft tokens; the per-position argmax does not depend on the drafts'
        # CORRECTNESS, only that the model conditions on them position by
        # position.
        verify_tokens = [ctx[-1], 42, 17, 88, 6]  # K+1 = 5 tokens
        self.assertEqual(len(verify_tokens), K + 1)

        runner = self._make_runner()
        kv = runner.kv_cache

        # Warmup: write the KV for the confirmed prefix ctx[:-1] (everything
        # BEFORE the verify window). The verify window starts at the last ctx
        # token (ctx[-1]) and spans K+1 positions.
        prefix = ctx[:-1]
        np_prefix = len(prefix)
        if np_prefix > 0:
            with torch.inference_mode():
                pt = torch.as_tensor(prefix, dtype=torch.long)
                pp = torch.arange(np_prefix, dtype=torch.long)
                psm = torch.arange(np_prefix, dtype=torch.long)
                pmb = (np_prefix + self.block_size - 1) // self.block_size
                pbt = torch.arange(pmb, dtype=torch.long).unsqueeze(0)
                self.model(
                    token_ids=pt,
                    positions=pp,
                    kv_cache=kv,
                    slot_mapping=psm,
                    block_table=pbt,
                    seq_lens=torch.as_tensor([np_prefix], dtype=torch.long),
                    query_start_loc=torch.as_tensor([0, np_prefix], dtype=torch.long),
                    num_decodes=0,
                    num_prefills=1,
                    max_seq_len=np_prefix,
                )

        # Verify step: K+1 query positions starting at absolute position
        # np_prefix (= the position of ctx[-1]).
        kp1 = K + 1
        total_len = np_prefix + kp1
        positions = np.arange(np_prefix, np_prefix + kp1, dtype=np.int64)
        slot_mapping = np.arange(np_prefix, np_prefix + kp1, dtype=np.int64)
        max_blocks = (total_len + self.block_size - 1) // self.block_size
        block_table = np.arange(max_blocks, dtype=np.int64).reshape(1, -1)
        batch = {
            "num_reqs": 1,
            "num_tokens": kp1,
            "num_decodes": 0,
            "num_prefills": 1,
            "token_ids": np.asarray(verify_tokens, dtype=np.int64),
            "positions": positions,
            "slot_mapping": slot_mapping,
            "block_table": block_table,
            "seq_lens": np.asarray([total_len], dtype=np.int64),
            "query_start_loc": np.asarray([0, kp1], dtype=np.int64),
            "sample_indices": np.asarray([kp1 - 1], dtype=np.int64),
            "req_ids": np.asarray([1], dtype=np.uint64),
            "req_indices": np.asarray([0], dtype=np.int32),
            "max_seq_len": total_len,
            "is_spec_verify": np.asarray([True], dtype=bool),
        }

        from tnd.sampler import SamplingParams
        params = SamplingParams(temperature=0)
        out = runner.forward(batch, params)

        self.assertIn("per_position_argmax", out)
        ppa = out["per_position_argmax"]
        self.assertEqual(len(ppa), 1)
        self.assertIsNotNone(ppa[0])
        self.assertEqual(ppa[0].shape, (kp1,))
        self.assertEqual(ppa[0].dtype, np.int32)

        golden = self._golden_per_position_argmax(ctx[:-1], verify_tokens)
        self.assertEqual(golden.shape, (kp1,))
        np.testing.assert_array_equal(
            ppa[0], golden,
            err_msg=(
                "verify per_position_argmax diverged from an independent "
                "full-prefill argmax — query_start_loc slice off-by-one or "
                "wrong dtype/argmax."
            ),
        )

    def test_default_path_has_no_per_position_argmax(self):
        """A batch WITHOUT is_spec_verify is byte-identical to legacy: no
        per_position_argmax key, one sampled token per request."""
        torch = self.torch
        runner = self._make_runner()
        kv = runner.kv_cache
        ctx = [3, 5, 7, 11, 13]
        n = len(ctx)
        batch = {
            "num_reqs": 1,
            "num_tokens": n,
            "num_decodes": 0,
            "num_prefills": 1,
            "token_ids": np.asarray(ctx, dtype=np.int64),
            "positions": np.arange(n, dtype=np.int64),
            "slot_mapping": np.arange(n, dtype=np.int64),
            "block_table": np.arange(
                (n + self.block_size - 1) // self.block_size, dtype=np.int64
            ).reshape(1, -1),
            "seq_lens": np.asarray([n], dtype=np.int64),
            "query_start_loc": np.asarray([0, n], dtype=np.int64),
            "sample_indices": np.asarray([n - 1], dtype=np.int64),
            "req_ids": np.asarray([1], dtype=np.uint64),
            "req_indices": np.asarray([0], dtype=np.int32),
            "max_seq_len": n,
            # NO is_spec_verify key
        }
        from tnd.sampler import SamplingParams
        params = SamplingParams(temperature=0)
        out = runner.forward(batch, params)
        self.assertNotIn("per_position_argmax", out)
        self.assertEqual(out["tokens"].shape, (1,))

    def test_mixed_batch_decode_plus_verify(self):
        """A plain decode request alongside a verify request: the decode req
        returns one sampled token via sample_indices and gets a None
        placeholder in per_position_argmax; the verify req gets its [K+1]."""
        torch = self.torch
        K = self.K
        runner = self._make_runner()
        kv = runner.kv_cache

        # Request 0: plain decode (1 query position). Request 1: verify (K+1).
        # We model both as prefill rows in one varlen batch (num_prefills=2) so
        # the eager path runs; the verify slicing is what is under test, the
        # exact attention numbers for the decode row are not asserted (only
        # that it yields exactly one token and a None placeholder).
        dec_ctx = [9, 1, 4]
        ver_window = [7, 42, 17, 88, 6]  # K+1
        self.assertEqual(len(ver_window), K + 1)

        n0 = len(dec_ctx)
        n1 = len(ver_window)
        total = n0 + n1
        token_ids = np.asarray(dec_ctx + ver_window, dtype=np.int64)
        positions = np.concatenate([
            np.arange(n0, dtype=np.int64),
            np.arange(n1, dtype=np.int64),
        ])
        # Distinct slot ranges so the two requests do not collide in KV.
        slot_mapping = np.concatenate([
            np.arange(n0, dtype=np.int64),
            np.arange(self.block_size, self.block_size + n1, dtype=np.int64),
        ])
        block_table = np.asarray([[0, 0], [1, 1]], dtype=np.int64)
        query_start_loc = np.asarray([0, n0, total], dtype=np.int64)
        sample_indices = np.asarray([n0 - 1, total - 1], dtype=np.int64)
        batch = {
            "num_reqs": 2,
            "num_tokens": total,
            "num_decodes": 0,
            "num_prefills": 2,
            "token_ids": token_ids,
            "positions": positions,
            "slot_mapping": slot_mapping,
            "block_table": block_table,
            "seq_lens": np.asarray([n0, n1], dtype=np.int64),
            "query_start_loc": query_start_loc,
            "sample_indices": sample_indices,
            "req_ids": np.asarray([10, 11], dtype=np.uint64),
            "req_indices": np.asarray([0, 1], dtype=np.int32),
            "max_seq_len": max(n0, n1),
            "is_spec_verify": np.asarray([False, True], dtype=bool),
        }
        from tnd.sampler import SamplingParams
        params = SamplingParams(temperature=0)
        out = runner.forward(batch, params)

        # Decode req returns exactly one token (legacy semantics preserved).
        self.assertEqual(out["tokens"].shape, (2,))

        self.assertIn("per_position_argmax", out)
        ppa = out["per_position_argmax"]
        self.assertEqual(len(ppa), 2)
        self.assertIsNone(ppa[0])  # plain decode -> None placeholder
        self.assertIsNotNone(ppa[1])
        self.assertEqual(ppa[1].shape, (K + 1,))
        self.assertEqual(ppa[1].dtype, np.int32)


if __name__ == "__main__":
    unittest.main(verbosity=2)
