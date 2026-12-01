"""sm_90 GPU parity: FlashInfer paged prefill over an fp8 (e4m3) KV cache, Qwen3-30B-A3B shape.

NOT run in CI and NOT run where this was written (no GPU). It skips unless a CUDA device
with compute capability 9.x and flashinfer-python are present. It is the check
`--kv-cache-dtype fp8_e4m3fn` needs on an H100/H200 before the one-cell A/B in
plan-2026-11-15 section 0.2.10.

Shape: bf16 query, GQA 32:4 (8:1), head_dim 128, page 16 (the Qwen3-30B-A3B attention).
Three rows share one paged-prefill call, the mix a session workload produces:

  * row A: 64 cached tokens + 24 new (a prefix hit, kv_len > q_len),
  * row B: 16 cached tokens + 24 new (chunk 2 of a chunked prompt),
  * row C: 0 cached + 32 new (a cold prompt, kv_len == q_len).

The fp8 cache holds the bf16 K/V divided by one per-tensor scale (max / 448). The reference
is the same call over the bf16 cache. Tolerance: max |diff| < 0.05, the plan gate
`tests/test_fp8_flashinfer_decode.py` uses. bf16 q with e4m3 KV resolves to FlashInfer fa2
(FA3 needs an fp8 query: flashinfer/utils.py `is_fa3_backend_supported`).
"""
import os
import sys
import unittest

python_dir = os.path.join(os.path.dirname(__file__), '..', 'python')
sys.path.insert(0, python_dir)


def _skip_reason():
    try:
        import torch
    except ImportError:
        return "torch not available"
    if not torch.cuda.is_available():
        return "CUDA not available"
    if torch.cuda.get_device_capability()[0] != 9:
        return "needs an sm_90 device (H100/H200)"
    if not hasattr(torch, "float8_e4m3fn"):
        return "torch.float8_e4m3fn not available"
    try:
        from tnd.flashinfer_attention import flashinfer_available
    except ImportError as e:
        return f"tnd.flashinfer_attention import failed: {e}"
    if not flashinfer_available():
        return "flashinfer-python not installed"
    return None


_SKIP = _skip_reason()

NUM_QO, NUM_KV, HEAD_DIM, PAGE = 32, 4, 128, 16
# (cached tokens, new tokens, blocks of this row)
ROWS = [(64, 24, [0, 1, 2, 3, 4, 5]), (16, 24, [6, 7, 8]), (0, 32, [9, 10])]
NUM_BLOCKS = 11


@unittest.skipUnless(_SKIP is None, _SKIP or "")
class Fp8PagedPrefillSm90(unittest.TestCase):
    def test_paged_prefill_over_fp8_cache_matches_bf16_cache(self):
        import torch
        from tnd.flashinfer_attention import FlashInferPrefillRunner
        from tnd.kv_cache import PagedKVCache

        dev, dt = "cuda", torch.bfloat16
        torch.manual_seed(1234)
        k = torch.randn(NUM_BLOCKS, NUM_KV, PAGE, HEAD_DIM, device=dev, dtype=dt) * 0.5
        v = torch.randn(NUM_BLOCKS, NUM_KV, PAGE, HEAD_DIM, device=dev, dtype=dt) * 0.5
        k_scale = float(k.abs().max()) / 448.0
        v_scale = float(v.abs().max()) / 448.0

        ref = PagedKVCache(num_layers=1, num_kv_heads=NUM_KV, head_dim=HEAD_DIM,
                           num_blocks=NUM_BLOCKS, block_size=PAGE, dtype=dt, device=dev)
        ref.cache[0, 0].copy_(k)
        ref.cache[0, 1].copy_(v)
        q8 = PagedKVCache(num_layers=1, num_kv_heads=NUM_KV, head_dim=HEAD_DIM,
                          num_blocks=NUM_BLOCKS, block_size=PAGE,
                          dtype=torch.float8_e4m3fn, device=dev)
        q8.cache[0, 0].copy_((k.float() / k_scale).to(torch.float8_e4m3fn))
        q8.cache[0, 1].copy_((v.float() / v_scale).to(torch.float8_e4m3fn))
        q8.update_scales([k_scale], [v_scale])

        width = max(len(b) for _, _, b in ROWS)
        block_table = torch.tensor([b + [0] * (width - len(b)) for _, _, b in ROWS],
                                   dtype=torch.int32, device=dev)
        seq_lens = torch.tensor([c + n for c, n, _ in ROWS], dtype=torch.int32, device=dev)
        qo = [0]
        for _, n, _ in ROWS:
            qo.append(qo[-1] + n)
        qo_indptr = torch.tensor(qo, dtype=torch.int32, device=dev)
        query = torch.randn(qo[-1], NUM_QO, HEAD_DIM, device=dev, dtype=dt) * 0.5

        def run(cache, kv_dtype):
            runner = FlashInferPrefillRunner(
                max_num_seqs=len(ROWS), max_blocks_per_seq=width, page_size=PAGE,
                num_qo_heads=NUM_QO, num_kv_heads=NUM_KV, head_dim=HEAD_DIM, dtype=dt,
                device=dev, enable_cuda_graph=False, kv_dtype=kv_dtype)
            runner.prepare(block_table, seq_lens, qo_indptr)
            out = runner.run_only(query, cache, layer_idx=0)
            torch.cuda.synchronize()
            return out

        out_ref = run(ref, None)
        out_fp8 = run(q8, torch.float8_e4m3fn)
        self.assertEqual(out_ref.shape, out_fp8.shape)
        self.assertTrue(torch.isfinite(out_fp8).all())
        worst = float((out_ref.float() - out_fp8.float()).abs().max())
        print(f"\n[sm_90 fp8 paged prefill, GQA 8:1, hd128] max_abs={worst:.4f} "
              f"k_scale={k_scale:.6f} v_scale={v_scale:.6f}")
        self.assertLess(worst, 0.05, f"fp8 paged prefill vs bf16 max-abs {worst} exceeds 0.05")

    def test_startup_probe_passes_on_this_card(self):
        import torch
        from tnd.model_runner_base import _probe_fp8_paged_prefill
        self.assertIsNone(_probe_fp8_paged_prefill(
            num_qo_heads=NUM_QO, num_kv_heads=NUM_KV, head_dim=HEAD_DIM, block_size=PAGE,
            model_dtype=torch.bfloat16, device="cuda"))


if __name__ == "__main__":
    unittest.main()
