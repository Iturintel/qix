"""End-to-end test for CUDA-graph-captured decode.

Requires a built libtnd_paged_cuda.so with Torch bindings. Skips if unavailable.
Run from the build/ directory or with PYTHONPATH pointing to the tnd package.
"""

from __future__ import annotations

import os
import sys
import unittest

# Allow running as a script
_HERE = os.path.dirname(os.path.abspath(__file__))
_PKG = os.path.join(_HERE, "..", "python")
if _PKG not in sys.path:
    sys.path.insert(0, _PKG)


def _try_load_cuda_lib() -> bool:
    """Attempt to load libtnd_paged_cuda.so so torch ops + classes are registered."""
    try:
        import torch
    except ImportError:
        return False

    build_lib = os.path.join(_HERE, "..", "build", "libtnd_paged_cuda.so")
    installed_lib = os.path.join(_HERE, "..", "python", "tnd", "libtnd_paged_cuda.so")
    for path in (build_lib, installed_lib):
        if os.path.exists(path):
            try:
                torch.ops.load_library(path)
                return True
            except Exception:
                continue
    return False


@unittest.skipUnless(_try_load_cuda_lib(), "libtnd_paged_cuda.so with Torch not available")
class CUDAGraphDecodeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA not available")

    def test_reshape_and_cache_op(self):
        """reshape_and_cache round-trips values into the expected layout."""
        import torch

        num_tokens, num_kv_heads, head_size = 4, 2, 64
        num_blocks, block_size = 8, 16

        key = torch.arange(num_tokens * num_kv_heads * head_size, dtype=torch.float16,
                           device="cuda").reshape(num_tokens, num_kv_heads, head_size) * 0.01
        value = key * 2.0
        key_cache = torch.zeros(num_blocks, num_kv_heads, block_size, head_size,
                                dtype=torch.float16, device="cuda")
        value_cache = torch.zeros_like(key_cache)

        # Token i -> block 0, slot i
        slot_mapping = torch.arange(num_tokens, dtype=torch.int32, device="cuda")

        torch.ops.tnd_paged.reshape_and_cache(
            key, value, key_cache, value_cache, slot_mapping)
        torch.cuda.synchronize()

        # Verify: for each token, head, dim → cache[0, head, token, :] == key[token, head, :]
        for t in range(num_tokens):
            for h in range(num_kv_heads):
                self.assertTrue(torch.allclose(key_cache[0, h, t, :], key[t, h, :]),
                                f"key mismatch t={t} h={h}")
                self.assertTrue(torch.allclose(value_cache[0, h, t, :], value[t, h, :]),
                                f"value mismatch t={t} h={h}")

    def test_paged_attention_v1_op(self):
        """paged_attention_v1 produces correct output vs. manual softmax(QK)V."""
        import torch
        import torch.nn.functional as F

        num_seqs, num_heads, head_size = 2, 4, 64
        num_kv_heads = 2
        num_blocks, block_size = 8, 16
        max_blocks_per_seq = 4

        torch.manual_seed(0)
        query = torch.randn(num_seqs, num_heads, head_size, dtype=torch.float16, device="cuda")
        key_cache = torch.randn(num_blocks, num_kv_heads, block_size, head_size,
                                dtype=torch.float16, device="cuda") * 0.1
        value_cache = torch.randn_like(key_cache) * 0.1
        block_tables = torch.tensor(
            [[0, 1, 2, -1], [3, 4, 5, -1]], dtype=torch.int32, device="cuda")
        seq_lens = torch.tensor([20, 25], dtype=torch.int32, device="cuda")
        out = torch.empty_like(query)

        scale = 1.0 / (head_size ** 0.5)
        torch.ops.tnd_paged.paged_attention_v1(
            out, query, key_cache, value_cache, block_tables, seq_lens,
            scale, block_size)
        torch.cuda.synchronize()

        # Reference: manually gather + attend
        for s in range(num_seqs):
            slen = int(seq_lens[s].item())
            num_blocks_needed = (slen + block_size - 1) // block_size
            k_list = []
            v_list = []
            for b in range(num_blocks_needed):
                blk = int(block_tables[s, b].item())
                k_list.append(key_cache[blk])   # [kv_heads, block_size, head_size]
                v_list.append(value_cache[blk])
            # Concat along token dim → [kv_heads, total_tokens, head_size]
            k = torch.cat([x.unsqueeze(0) for x in k_list], dim=0)  # [n_blocks, kv_heads, block_size, hd]
            v = torch.cat([x.unsqueeze(0) for x in v_list], dim=0)
            k = k.permute(1, 0, 2, 3).reshape(num_kv_heads, -1, head_size)  # [kv_heads, tokens, hd]
            v = v.permute(1, 0, 2, 3).reshape(num_kv_heads, -1, head_size)
            k = k[:, :slen]
            v = v[:, :slen]
            # GQA: repeat kv to match num_heads
            nrep = num_heads // num_kv_heads
            k = k.repeat_interleave(nrep, dim=0)  # [num_heads, slen, hd]
            v = v.repeat_interleave(nrep, dim=0)
            q = query[s].float()  # [num_heads, hd]
            # qk: [num_heads, slen] = q · k^T
            qk = torch.einsum("hd,htd->ht", q, k.float()) * scale
            probs = F.softmax(qk, dim=-1)
            ref_out = torch.einsum("ht,htd->hd", probs, v.float())
            # Compare
            self.assertTrue(
                torch.allclose(out[s].float(), ref_out, atol=1e-2, rtol=1e-2),
                f"attention mismatch at seq {s}: "
                f"max abs err = {(out[s].float() - ref_out).abs().max().item()}",
            )

    def test_graph_buffers_roundtrip(self):
        """CUDAGraphBuffers populate + tensor views read back correct values."""
        import numpy as np
        import torch

        max_bs, max_blocks, block_size = 16, 8, 16
        buffers = torch.classes.tnd_paged.CUDAGraphBuffers(max_bs, max_blocks, block_size)

        num_reqs = 4
        token_ids = np.array([10, 20, 30, 40], dtype=np.int32)
        positions = np.array([1, 2, 3, 4], dtype=np.int32)
        slot_mapping = np.array([5, 6, 7, 8], dtype=np.int32)
        block_table = np.zeros((num_reqs, max_blocks), dtype=np.int32)
        block_table[:, 0] = np.array([1, 2, 3, 4], dtype=np.int32)
        seq_lens = np.array([10, 20, 30, 40], dtype=np.int32)
        query_start_loc = np.array([0, 1, 2, 3, 4], dtype=np.int32)
        sample_indices = np.array([0, 1, 2, 3], dtype=np.int32)

        buffers.populate(
            torch.from_numpy(token_ids),
            torch.from_numpy(positions),
            torch.from_numpy(slot_mapping),
            torch.from_numpy(block_table),
            torch.from_numpy(seq_lens),
            torch.from_numpy(query_start_loc),
            torch.from_numpy(sample_indices),
            num_reqs,
        )
        torch.cuda.synchronize()

        gpu_token_ids = buffers.token_ids()[:num_reqs].cpu().numpy()
        self.assertTrue(np.array_equal(gpu_token_ids, token_ids))
        gpu_seq_lens = buffers.seq_lens()[:num_reqs].cpu().numpy()
        self.assertTrue(np.array_equal(gpu_seq_lens, seq_lens))
        gpu_bt = buffers.block_table()[:num_reqs].cpu().numpy()
        self.assertTrue(np.array_equal(gpu_bt, block_table))

        # Tail beyond num_reqs should be zeroed for seq_lens
        gpu_tail = buffers.seq_lens()[num_reqs:].cpu().numpy()
        self.assertTrue(np.all(gpu_tail == 0))


if __name__ == "__main__":
    unittest.main()
