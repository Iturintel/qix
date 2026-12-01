"""V1 unit gate: FlashInferPrefillRunner skeleton + csr/qo helpers.

The V1 step of the verify-attention design. Host-only (a Linux CUDA host:
torch-2.8 / FlashInfer 0.6.12). Asserts:
  1. build_verify_qo_indptr produces the right shape/values
     (single verify req → qo_indptr == [0, K+1]; multi-req → cumulative K+1).
  2. block_table_to_csr produces the right CSR for a hand-built
     (block_table, seq_lens) with one verify req of seq_len = prefix + K + 1
     (the FULL paged length — the causal-end-alignment requirement).
  3. The FlashInferPrefillRunner constructs, its wrapper is the PREFILL type,
     and plan() accepts the real 0.6.12 args (qo_indptr first, causal=True,
     pos_encoding_mode="NONE") without error on a tiny synthetic batch.

Gated on flashinfer_available() + CUDA; skipped on darwin (local is
AST/import-only per project workflow — run on a Linux CUDA host).
"""

from __future__ import annotations

import os
import sys
import unittest

python_dir = os.path.join(os.path.dirname(__file__), "..", "python")
sys.path.insert(0, python_dir)
# Resolve `tnd` from the active build dir (TND_BUILD_DIR, else build_t28, else build)
# — NOT a hardcoded "build", which would load a stale-ABI package missing the V1 code.
_here = os.path.dirname(__file__)
for _cand in (os.environ.get("TND_BUILD_DIR"), "build_t28", "build"):
    if not _cand:
        continue
    _p = os.path.join(_here, "..", _cand)
    if os.path.isdir(_p):
        sys.path.insert(0, _p)
        break


def _capabilities() -> tuple[bool, str]:
    if sys.platform == "darwin":
        return False, "darwin host is AST/import-only; run on a Linux CUDA host"
    try:
        import torch
        if not torch.cuda.is_available():
            return False, "no CUDA"
        from tnd.flashinfer_attention import flashinfer_available
        if not flashinfer_available():
            return False, "flashinfer not installed"
        return True, ""
    except Exception as e:  # pragma: no cover - setup guard
        return False, f"setup error: {e}"


_OK, _SKIP_REASON = _capabilities()


@unittest.skipUnless(_OK, _SKIP_REASON)
class TestBuildVerifyQoIndptr(unittest.TestCase):
    """build_verify_qo_indptr shapes/values."""

    def test_single_request_K(self):
        import torch
        from tnd.flashinfer_attention import build_verify_qo_indptr

        for K in (1, 2, 4):
            qo = build_verify_qo_indptr(num_verify=1, K=K, device="cuda")
            self.assertEqual(tuple(qo.shape), (2,))
            self.assertEqual(qo.dtype, torch.int32)
            self.assertEqual(qo.tolist(), [0, K + 1])

    def test_multi_request_cumulative(self):
        import torch
        from tnd.flashinfer_attention import build_verify_qo_indptr

        K = 3
        nv = 4
        qo = build_verify_qo_indptr(num_verify=nv, K=K, device="cuda")
        self.assertEqual(tuple(qo.shape), (nv + 1,))
        self.assertEqual(qo.dtype, torch.int32)
        self.assertEqual(qo.tolist(), [0, 4, 8, 12, 16])
        # total query tokens == num_verify * (K+1)
        self.assertEqual(int(qo[-1].item()), nv * (K + 1))


@unittest.skipUnless(_OK, _SKIP_REASON)
class TestBlockTableToCsrForVerify(unittest.TestCase):
    """block_table_to_csr on a verify req whose seq_len is the FULL paged length.

    Causal end-alignment requires seq_len = prefix_len + K + 1 (positions[K]+1),
    so last_page_len + block count cover the just-written window.
    """

    PAGE = 16

    def _csr(self, seq_len, max_blocks):
        import torch
        from tnd.flashinfer_attention import block_table_to_csr

        # Single verify request; block ids are an arbitrary contiguous run.
        n_blocks = (seq_len + self.PAGE - 1) // self.PAGE
        bt = torch.full((1, max_blocks), -1, dtype=torch.int32, device="cuda")
        bt[0, :n_blocks] = torch.arange(
            100, 100 + n_blocks, dtype=torch.int32, device="cuda"
        )
        sl = torch.tensor([seq_len], dtype=torch.int32, device="cuda")
        return block_table_to_csr(bt, sl, self.PAGE), n_blocks

    def test_prefix_crossing_page_boundary(self):
        import torch

        # prefix in {8,15,16,17,31,32}; verify window K+1 (use K=2 -> +3).
        for prefix in (8, 15, 16, 17, 31, 32):
            for K in (1, 2, 4):
                seq_len = prefix + K + 1  # FULL paged length
                (indptr, indices, last), n_blocks = self._csr(seq_len, max_blocks=8)

                # indptr: [0, n_blocks]
                self.assertEqual(indptr.tolist(), [0, n_blocks],
                                 msg=f"prefix={prefix} K={K}")
                self.assertEqual(indptr.dtype, torch.int32)

                # indices: the n_blocks real block ids, no -1 padding leaked.
                self.assertEqual(indices.shape[0], n_blocks)
                self.assertEqual(
                    indices.tolist(),
                    list(range(100, 100 + n_blocks)),
                    msg=f"prefix={prefix} K={K}",
                )

                # last_page_len: tokens in final block = ((seq_len-1)%PAGE)+1.
                expected_last = ((seq_len - 1) % self.PAGE) + 1
                self.assertEqual(int(last.item()), expected_last,
                                 msg=f"prefix={prefix} K={K}")
                self.assertEqual(last.dtype, torch.int32)


@unittest.skipUnless(_OK, _SKIP_REASON)
class TestPrefillRunnerConstructAndPlan(unittest.TestCase):
    """Runner constructs, wrapper is the PREFILL type, plan() accepts args."""

    def test_construct_wrapper_type(self):
        import flashinfer
        import torch
        from tnd.flashinfer_attention import FlashInferPrefillRunner

        runner = FlashInferPrefillRunner(
            max_num_seqs=8,
            max_blocks_per_seq=8,
            page_size=16,
            num_qo_heads=12,   # GQA 6:1 (Qwen2.5-1.5B-like; exercises tensor cores)
            num_kv_heads=2,
            head_dim=128,
            dtype=torch.float16,
            device="cuda",
        )
        self.assertIsInstance(
            runner._wrapper,
            flashinfer.BatchPrefillWithPagedKVCacheWrapper,
        )
        # Verify is eager-only regardless of the passed flag.
        self.assertFalse(runner.enable_cuda_graph)
        self.assertFalse(runner._plan_valid)

    def test_plan_accepts_args_tiny_batch(self):
        import torch
        from tnd.flashinfer_attention import (
            FlashInferPrefillRunner,
            build_verify_qo_indptr,
        )

        page_size = 16
        head_dim = 128
        num_qo_heads = 12
        num_kv_heads = 2
        K = 2
        prefix = 17
        seq_len = prefix + K + 1  # full paged length -> 20 -> 2 blocks

        runner = FlashInferPrefillRunner(
            max_num_seqs=8,
            max_blocks_per_seq=8,
            page_size=page_size,
            num_qo_heads=num_qo_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            dtype=torch.float16,
            device="cuda",
        )

        n_blocks = (seq_len + page_size - 1) // page_size
        block_table = torch.full((1, 8), -1, dtype=torch.int32, device="cuda")
        block_table[0, :n_blocks] = torch.arange(
            0, n_blocks, dtype=torch.int32, device="cuda"
        )
        seq_lens = torch.tensor([seq_len], dtype=torch.int32, device="cuda")
        qo_indptr = build_verify_qo_indptr(num_verify=1, K=K, device="cuda")
        self.assertEqual(qo_indptr.tolist(), [0, K + 1])

        # plan() must accept the real 0.6.12 prefill args (qo_indptr first,
        # causal=True, pos_encoding_mode="NONE") without raising.
        actual_n = runner.prepare(block_table, seq_lens, qo_indptr, scale=None)
        self.assertEqual(actual_n, 1)
        self.assertTrue(runner._plan_valid)
        # Latched tensors survive for the async kernel.
        self.assertIsNotNone(runner._eager_qo_indptr)
        self.assertEqual(runner._eager_qo_indptr.tolist(), [0, K + 1])
        self.assertEqual(runner._eager_indptr.tolist(), [0, n_blocks])


if __name__ == "__main__":
    unittest.main(verbosity=2)
