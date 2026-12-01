"""Paged-cache kernels must reach blocks whose offset is past 2^31 elements.

On 1xB300, Qwen2.5-1.5B gets a pool of 553,746 blocks. One block of one layer
holds 2 KV heads x 16 slots x head size 128 = 4,096 elements, so one layer's K
cache holds more than 2^31 elements. An `int` offset `block_id * 4096` wraps
once block_id >= 524,288, and the kernel touches an illegal address.

This test builds a pool just past that line (540,000 blocks, bf16, 4.4 GB each
for K and V) and uses its last two blocks:
  * reshape_and_cache writes one token into the last block; torch reads it back.
  * paged_attention_v1, paged_attention_v2 (the TMA kernel on SM90+) and
    paged_attention_cascade run one decode over both blocks; a torch reference
    checks the output.
  * reshape_and_cache_mla writes one latent row into the last block of a
    [240,000, 16, 576] view of the same memory (offset also past 2^31).

Needs a GPU with 12 GB free; skips otherwise.
Run: python -m pytest tests/test_kv_cache_int64_offsets.py -v
"""

from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
_build = os.path.join(os.path.dirname(__file__), "..", "build")
if os.path.isdir(_build):
    sys.path.insert(0, _build)

NUM_BLOCKS = 540_000
NUM_KV_HEADS, BLOCK_SIZE, HEAD_SIZE, NUM_HEADS = 2, 16, 128, 12  # Qwen2.5-1.5B
BLOCK_ELEMS = NUM_KV_HEADS * BLOCK_SIZE * HEAD_SIZE
PREFIX, LAST = NUM_BLOCKS - 2, NUM_BLOCKS - 1  # both start past 2^31 elements
POS = 5  # slot inside LAST that receives the new token


def _skip_reason():
    try:
        import torch
        if not torch.cuda.is_available():
            return "no CUDA device"
        free, _ = torch.cuda.mem_get_info()
        if free < 12 * 2**30:
            return f"needs 12 GB free GPU memory, have {free / 2**30:.1f} GB"
        import tnd.sampler  # noqa: F401  loads libtnd_paged_cuda
        if not hasattr(torch.ops.tnd_paged, "reshape_and_cache"):
            return "tnd_paged ops not built"
    except Exception as e:  # import or driver failure
        return f"{type(e).__name__}: {e}"
    return None


_REASON = _skip_reason()


@unittest.skipIf(_REASON is not None, _REASON or "")
class TestKVCacheInt64Offsets(unittest.TestCase):
    def test_blocks_past_int32_offset(self):
        import torch
        ops = torch.ops.tnd_paged
        dev, dt = "cuda", torch.bfloat16
        self.assertGreaterEqual(PREFIX * BLOCK_ELEMS, 2**31)
        torch.manual_seed(0)

        shape = (NUM_BLOCKS, NUM_KV_HEADS, BLOCK_SIZE, HEAD_SIZE)
        kc = torch.zeros(shape, dtype=dt, device=dev)
        vc = torch.zeros(shape, dtype=dt, device=dev)
        for b in (PREFIX, LAST):  # torch indexing is 64-bit
            kc[b].normal_()
            vc[b].normal_()

        # 1. Write one token into LAST at slot POS, read it back.
        key = torch.randn(1, NUM_KV_HEADS, HEAD_SIZE, dtype=dt, device=dev)
        val = torch.randn(1, NUM_KV_HEADS, HEAD_SIZE, dtype=dt, device=dev)
        slot = torch.tensor([LAST * BLOCK_SIZE + POS], dtype=torch.int32, device=dev)
        ops.reshape_and_cache(key, val, kc, vc, slot)
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(kc[LAST, :, POS], key[0]))
        self.assertTrue(torch.equal(vc[LAST, :, POS], val[0]))

        # 2. Decode one query over PREFIX (16 tokens) + LAST[0..POS].
        seq_len = BLOCK_SIZE + POS + 1
        q = torch.randn(1, NUM_HEADS, HEAD_SIZE, dtype=dt, device=dev)
        scale = HEAD_SIZE ** -0.5
        group = NUM_HEADS // NUM_KV_HEADS
        k = torch.cat([kc[PREFIX], kc[LAST, :, :POS + 1]], dim=1).float()
        v = torch.cat([vc[PREFIX], vc[LAST, :, :POS + 1]], dim=1).float()
        k = k.repeat_interleave(group, dim=0)  # [H, T, D]
        v = v.repeat_interleave(group, dim=0)
        p = torch.softmax(torch.einsum("hd,htd->ht", q[0].float(), k) * scale, -1)
        ref = torch.einsum("ht,htd->hd", p, v)

        bt = torch.tensor([[PREFIX, LAST]], dtype=torch.int32, device=dev)
        sl = torch.tensor([seq_len], dtype=torch.int32, device=dev)
        common = torch.tensor([PREFIX], dtype=torch.int32, device=dev)
        runs = {
            "v1": lambda o: ops.paged_attention_v1(o, q, kc, vc, bt, sl, scale, BLOCK_SIZE),
            "v2": lambda o: ops.paged_attention_v2(o, q, kc, vc, bt, sl, scale, BLOCK_SIZE, seq_len),
            "cascade": lambda o: ops.paged_attention_cascade(
                o, q, kc, vc, bt, sl, common, 1, scale, BLOCK_SIZE),
        }
        for name, run in runs.items():
            out = torch.zeros_like(q)
            run(out)
            torch.cuda.synchronize()
            err = (out[0].float() - ref).abs().max().item()
            self.assertLess(err, 3e-2, f"{name}: max abs error {err:.4g}")

        # 3. MLA latent write into the last block of a [240,000, 16, 576]
        # view of the K memory; that block starts at 239,999 * 9,216 > 2^31.
        latent_dim = 576
        n_lat = kc.numel() // (BLOCK_SIZE * latent_dim)
        lat_cache = kc.view(-1)[: n_lat * BLOCK_SIZE * latent_dim].view(
            n_lat, BLOCK_SIZE, latent_dim)
        self.assertGreaterEqual((n_lat - 1) * BLOCK_SIZE * latent_dim, 2**31)
        latent = torch.randn(1, latent_dim, dtype=dt, device=dev)
        lslot = torch.tensor([(n_lat - 1) * BLOCK_SIZE + 3], dtype=torch.int32, device=dev)
        ops.reshape_and_cache_mla(latent, lat_cache, lslot)
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(lat_cache[n_lat - 1, 3], latent[0]))


if __name__ == "__main__":
    unittest.main()
