"""S1 — SpeculativeProposer (draft proposer) unit tests.

This is the test suite for increment S1 of TND speculative decoding. It pins
the proposer against the draft model ALONE — no target model, no scheduler,
no worker. The proposer drives a tiny random-init ``TndLlamaForCausalLM`` and
the suite asserts:

  (a) ``propose()`` returns shape ``[num_reqs, K]`` int32;
  (b) GOLDEN: the K tokens returned by the KV-cached proposer EQUAL the K
      tokens you get by running the draft model autoregressively with plain
      greedy generate (fresh full-prefill recompute each step). This catches
      slot_mapping / position / seq_len bugs — the cached loop must be
      numerically identical to a stateless K-step recompute;
  (c) IDEMPOTENT resync: calling ``propose()`` twice with the SAME ctx returns
      identical drafts (catches stale-KV / double-advance bugs);
  (d) DETERMINISM: greedy => no RNG dependence across repeated calls;
  (e) ``verify_greedy`` unit table: all-accept -> emit K+1 with bonus;
      mismatch at j -> emit j+1 ending in target argmax[j]; 0-accept -> emit
      ``[t[0]]``; EOS truncation.

A real-model (TinyLlama/Qwen) case would be GPU-gated; this CPU tiny-random
case runs in CI with no GPU. The proposer's prefill+decode paths fall back to
SDPA on CPU (see ``tnd/attention.py``), exercising the exact KV bookkeeping.
"""

import os
import sys
import unittest

import numpy as np

# Make ``tnd`` importable from the python/ source tree. S1 is pure Python
# (the proposer + model + kv_cache need no compiled extension on CPU), so the
# source tree at ``python/`` is the authoritative import root. Insert it LAST
# (highest priority) so a stale build dir already on ``sys.path`` /
# ``PYTHONPATH`` cannot shadow ``tnd.speculative``.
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


class _FakeRunner:
    """Minimal stand-in for ``GenerationModelRunner`` for S1.

    The proposer only touches: ``.model``, ``.kv_cache``, ``.device``, and
    ``.max_blocks_per_seq``. Building a real ``GenerationModelRunner`` would
    pull in a model loader + HF download; instead we wire a tiny random-init
    ``TndLlamaForCausalLM`` and a CPU ``PagedKVCache`` by hand.
    """

    def __init__(self, model, kv_cache, device, max_blocks_per_seq):
        self.model = model
        self.kv_cache = kv_cache
        self.device = device
        self.max_blocks_per_seq = max_blocks_per_seq


@unittest.skipUnless(_have_torch(), "torch not available")
class TestSpeculativeProposer(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        import torch
        from tnd.kv_cache import PagedKVCache
        from tnd.models.llama import TndLlamaForCausalLM

        cls.torch = torch
        torch.manual_seed(0)

        cls.config = _tiny_llama_config()
        cls.K = 4
        cls.block_size = 16
        cls.num_blocks = 64
        cls.max_blocks_per_seq = cls.num_blocks

        # Random-init draft model on CPU, fp32, eval mode (deterministic).
        model = TndLlamaForCausalLM(cls.config).to(torch.float32).eval()
        cls.model = model

        head_dim = cls.config.hidden_size // cls.config.num_attention_heads
        cls.head_dim = head_dim

        def make_kv():
            return PagedKVCache(
                num_layers=cls.config.num_hidden_layers,
                num_kv_heads=cls.config.num_key_value_heads,
                head_dim=head_dim,
                num_blocks=cls.num_blocks,
                block_size=cls.block_size,
                dtype=torch.float32,
                device="cpu",
            )

        cls.make_kv = staticmethod(make_kv)

    def _make_proposer(self):
        from tnd.speculative import SpeculativeProposer

        kv = self.make_kv()
        kv._flashinfer_runner = None
        runner = _FakeRunner(
            model=self.model,
            kv_cache=kv,
            device="cpu",
            max_blocks_per_seq=self.max_blocks_per_seq,
        )
        return SpeculativeProposer(runner, num_spec_tokens=self.K)

    def _serial_greedy_draft(self, ctx, k):
        """Golden reference: K greedy tokens via stateless full-prefill recompute.

        Runs the draft model from scratch (a fresh prefill over the WHOLE
        growing context) each step and takes the argmax of the last position,
        feeding it back. Uses a fresh KV cache each forward so there is zero
        reuse — this is the ground truth the proposer's cached loop must match.
        """
        torch = self.torch
        out = []
        seq = list(ctx)
        for _ in range(k):
            kv = self.make_kv()
            kv._flashinfer_runner = None
            n = len(seq)
            token_ids = torch.as_tensor(seq, dtype=torch.long)
            positions = torch.arange(n, dtype=torch.long)
            slot_mapping = torch.arange(n, dtype=torch.long)  # block 0..., contiguous
            # Single-request varlen prefill over the whole sequence.
            max_blocks = (n + self.block_size - 1) // self.block_size
            block_row = torch.arange(max_blocks, dtype=torch.long)
            block_table = block_row.unsqueeze(0)
            seq_lens = torch.as_tensor([n], dtype=torch.long)
            query_start_loc = torch.as_tensor([0, n], dtype=torch.long)
            with torch.inference_mode():
                logits = self.model(
                    token_ids=token_ids,
                    positions=positions,
                    kv_cache=kv,
                    slot_mapping=slot_mapping,
                    block_table=block_table,
                    seq_lens=seq_lens,
                    query_start_loc=query_start_loc,
                    num_decodes=0,
                    num_prefills=1,
                    max_seq_len=n,
                )
            tok = int(torch.argmax(logits[-1]).item())
            out.append(tok)
            seq.append(tok)
        return np.asarray(out, dtype=np.int32)

    # -- (a) shape -----------------------------------------------------------
    def test_propose_shape_and_dtype(self):
        proposer = self._make_proposer()
        ctx = [3, 5, 7, 11, 13]
        drafts = proposer.propose([ctx], np.array([1], dtype=np.int64))
        self.assertEqual(drafts.shape, (1, self.K))
        self.assertEqual(drafts.dtype, np.int32)

    def test_propose_shape_multi_req(self):
        proposer = self._make_proposer()
        ctxs = [[3, 5, 7], [9, 1, 4, 2, 8, 6]]
        drafts = proposer.propose(ctxs, np.array([1, 2], dtype=np.int64))
        self.assertEqual(drafts.shape, (2, self.K))
        self.assertEqual(drafts.dtype, np.int32)

    # -- (b) GOLDEN: cached K-step == stateless recompute --------------------
    def test_golden_matches_serial_greedy(self):
        proposer = self._make_proposer()
        ctx = [3, 5, 7, 11, 13, 2, 9, 1]
        cached = proposer.propose([ctx], np.array([1], dtype=np.int64))[0]
        golden = self._serial_greedy_draft(ctx, self.K)
        np.testing.assert_array_equal(
            cached, golden,
            err_msg=(
                "KV-cached proposer drafts diverged from stateless full-prefill "
                "recompute — slot_mapping / positions / seq_len bug."
            ),
        )

    def test_golden_short_ctx(self):
        proposer = self._make_proposer()
        ctx = [42]
        cached = proposer.propose([ctx], np.array([7], dtype=np.int64))[0]
        golden = self._serial_greedy_draft(ctx, self.K)
        np.testing.assert_array_equal(cached, golden)

    def test_golden_crosses_block_boundary(self):
        # ctx length 15 + K(4) draft positions crosses the block_size=16
        # boundary, exercising multi-block slot_mapping in the decode loop.
        proposer = self._make_proposer()
        ctx = list(range(2, 17))  # 15 tokens
        self.assertEqual(len(ctx), 15)
        cached = proposer.propose([ctx], np.array([3], dtype=np.int64))[0]
        golden = self._serial_greedy_draft(ctx, self.K)
        np.testing.assert_array_equal(
            cached, golden,
            err_msg="block-boundary crossing broke the cached decode loop",
        )

    # -- (c) IDEMPOTENT resync ----------------------------------------------
    def test_idempotent_resync_same_ctx(self):
        proposer = self._make_proposer()
        ctx = [3, 5, 7, 11, 13]
        rid = np.array([1], dtype=np.int64)
        first = proposer.propose([ctx], rid)[0]
        # Same ctx again: must re-sync the draft KV to the same prefix and
        # return identical drafts (no double-advance / stale-KV).
        second = proposer.propose([ctx], rid)[0]
        np.testing.assert_array_equal(
            first, second,
            err_msg="re-propose with identical ctx changed the drafts — "
                    "stale-KV or double-advance bug.",
        )

    def test_growing_ctx_catchup(self):
        # Round 1 drafts from ctx; then "accept" one token and re-propose with
        # the grown context. The grown-context drafts must match a fresh
        # proposer (catch-up forward == cold prefill) AND the stateless golden.
        proposer = self._make_proposer()
        ctx = [3, 5, 7, 11, 13]
        rid = np.array([1], dtype=np.int64)
        d1 = proposer.propose([ctx], rid)[0]
        # Accept the first drafted token into the confirmed context.
        ctx2 = ctx + [int(d1[0])]
        d2 = proposer.propose([ctx2], rid)[0]

        fresh = self._make_proposer()
        d2_cold = fresh.propose([ctx2], rid)[0]
        np.testing.assert_array_equal(
            d2, d2_cold,
            err_msg="catch-up resync diverged from a cold prefill of the same ctx",
        )
        golden = self._serial_greedy_draft(ctx2, self.K)
        np.testing.assert_array_equal(d2, golden)

    # -- (d) DETERMINISM -----------------------------------------------------
    def test_determinism_repeated_fresh_proposers(self):
        ctx = [3, 5, 7, 11, 13, 2, 9]
        rid = np.array([1], dtype=np.int64)
        a = self._make_proposer().propose([ctx], rid)[0]
        b = self._make_proposer().propose([ctx], rid)[0]
        np.testing.assert_array_equal(
            a, b, err_msg="greedy drafts are non-deterministic across runs"
        )

    # -- (e) verify_greedy unit table ---------------------------------------
    def test_verify_all_accept_emits_bonus(self):
        from tnd.speculative import verify_greedy
        # d == t[:K] for all positions -> emit K drafts + bonus t[K].
        K = 4
        draft = np.array([[10, 11, 12, 13]], dtype=np.int32)
        t = [np.array([10, 11, 12, 13, 99], dtype=np.int32)]
        counts, emitted, finished = verify_greedy(t, draft)
        self.assertEqual(emitted[0], [10, 11, 12, 13, 99])
        self.assertEqual(int(counts[0]), 5)  # K+1
        self.assertFalse(bool(finished[0]))

    def test_verify_mismatch_emits_recovered_target(self):
        from tnd.speculative import verify_greedy
        # accept d[0],d[1]; mismatch at j=2 -> emit d[:2] + [t[2]] (the TARGET
        # argmax, NOT the draft token).
        draft = np.array([[10, 11, 12, 13]], dtype=np.int32)
        t = [np.array([10, 11, 77, 88, 99], dtype=np.int32)]
        counts, emitted, finished = verify_greedy(t, draft)
        self.assertEqual(emitted[0], [10, 11, 77])
        self.assertEqual(int(counts[0]), 3)  # accepted(2)+1
        self.assertNotIn(12, emitted[0])  # the rejected draft is NOT emitted
        self.assertFalse(bool(finished[0]))

    def test_verify_zero_accept_emits_target0(self):
        from tnd.speculative import verify_greedy
        # mismatch at j=0 -> emit just [t[0]] (degrade to plain greedy decode).
        draft = np.array([[10, 11, 12, 13]], dtype=np.int32)
        t = [np.array([55, 11, 12, 13, 99], dtype=np.int32)]
        counts, emitted, finished = verify_greedy(t, draft)
        self.assertEqual(emitted[0], [55])
        self.assertEqual(int(counts[0]), 1)
        self.assertFalse(bool(finished[0]))

    def test_verify_eos_truncation(self):
        from tnd.speculative import verify_greedy
        # eos appears mid-accept: truncate at and including the first eos.
        draft = np.array([[10, 2, 12, 13]], dtype=np.int32)
        t = [np.array([10, 2, 12, 13, 99], dtype=np.int32)]
        counts, emitted, finished = verify_greedy(t, draft, eos_ids=2)
        self.assertEqual(emitted[0], [10, 2])  # cut at the eos
        self.assertEqual(int(counts[0]), 2)
        self.assertTrue(bool(finished[0]))

    def test_verify_eos_in_bonus(self):
        from tnd.speculative import verify_greedy
        # all drafts accepted, bonus token is eos -> finished, bonus included.
        draft = np.array([[10, 11, 12, 13]], dtype=np.int32)
        t = [np.array([10, 11, 12, 13, 2], dtype=np.int32)]
        counts, emitted, finished = verify_greedy(t, draft, eos_ids=[2, 3])
        self.assertEqual(emitted[0], [10, 11, 12, 13, 2])
        self.assertEqual(int(counts[0]), 5)
        self.assertTrue(bool(finished[0]))

    def test_verify_multi_request(self):
        from tnd.speculative import verify_greedy
        draft = np.array([[10, 11, 12, 13], [20, 21, 22, 23]], dtype=np.int32)
        t = [
            np.array([10, 11, 12, 13, 99], dtype=np.int32),  # all accept
            np.array([20, 50, 22, 23, 88], dtype=np.int32),  # mismatch j=1
        ]
        counts, emitted, finished = verify_greedy(t, draft)
        self.assertEqual(emitted[0], [10, 11, 12, 13, 99])
        self.assertEqual(emitted[1], [20, 50])
        np.testing.assert_array_equal(counts, np.array([5, 2], dtype=np.int32))


if __name__ == "__main__":
    unittest.main(verbosity=2)
