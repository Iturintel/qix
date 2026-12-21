"""Regression test for SM90+ TMA mbarrier phase continuity in paged_attention_tma.

Covers two layers:
1. CPU-runnable static contract checks on ``csrc/attention/paged_attention_tma.cu``
   verifying that Phase 4 initializes ``v_phase`` from ``k_phase`` instead of
   resetting to ``0`` on the reused ``smem.tma_barrier``, that both phases flip
   their parity bit per block iteration, and that ``__syncthreads()`` guards
   every tile load and tile reuse.
2. CUDA parity checks (skipped when CUDA/ops are unavailable, compute
   capability < 9.0, or ``TND_ENABLE_TMA=0``) comparing ``paged_attention_v2``
   (TMA path) against ``paged_attention_v1`` and an FP32 reference across odd
   and even per-partition block counts in fp16 and bf16.

Uses uniform-length batches (all rows in a batch share length ``L`` with
``max_seq_len=L``) so the TMA ``v_phase`` fix is isolated cleanly without
exercising mixed-length batch handling.
"""

from __future__ import annotations

import os
import re
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TMA_CU = REPO_ROOT / "csrc" / "attention" / "paged_attention_tma.cu"

python_dir = str(REPO_ROOT / "python")
build_dir = str(REPO_ROOT / "build")
if python_dir not in sys.path:
    sys.path.insert(0, python_dir)
if os.path.isdir(build_dir) and build_dir not in sys.path:
    sys.path.insert(0, build_dir)


def _strip_cpp_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    src = re.sub(r"//.*", "", src)
    return src


def _extract_kernel_body(src: str) -> str:
    marker = "paged_attention_tma_kernel("
    start = src.find(marker)
    if start == -1:
        raise AssertionError(f"Could not locate {marker!r} in {TMA_CU}")
    body_open = src.find(") {", start)
    if body_open == -1:
        raise AssertionError("Could not locate opening brace of paged_attention_tma_kernel")
    brace_start = body_open + 2
    depth = 0
    for idx in range(brace_start, len(src)):
        ch = src[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[brace_start : idx + 1]
    raise AssertionError("Unbalanced braces in paged_attention_tma_kernel")


def _extract_phase_loop(body: str, phase_var: str) -> str:
    pat = re.compile(
        rf"int\s+{phase_var}\s*=\s*[^;]+;\s*"
        r"(for\s*\(\s*int\s+block_offset\s*=\s*start_block\s*;\s*"
        r"block_offset\s*<\s*end_block\s*;\s*\+\+block_offset\s*\)\s*\{)",
    )
    m = pat.search(body)
    if not m:
        raise AssertionError(f"Could not locate {phase_var} block loop")
    brace_start = m.end(1) - 1
    depth = 0
    for idx in range(brace_start, len(body)):
        ch = body[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return body[m.start() : idx + 1]
    raise AssertionError(f"Unbalanced braces in {phase_var} block loop")


class TestTmaBarrierPhaseContract(unittest.TestCase):
    """Static CPU-runnable contract checks on paged_attention_tma_kernel."""

    @classmethod
    def setUpClass(cls):
        cls.raw_src = TMA_CU.read_text(encoding="utf-8")
        cls.kernel_body = _strip_cpp_comments(_extract_kernel_body(cls.raw_src))

    def test_barrier_initialized_once_with_fence_before_loops(self):
        inits = re.findall(r"smem\.tma_barrier\.init\s*\([^)]*\)\s*;", self.kernel_body)
        self.assertEqual(inits, ["smem.tma_barrier.init(1);"])

        init_idx = self.kernel_body.find("smem.tma_barrier.init(1);")
        fence_idx = self.kernel_body.find("cutlass::arch::fence_barrier_init();", init_idx)
        sync_idx = self.kernel_body.find("__syncthreads();", fence_idx)
        k_idx = self.kernel_body.find("int k_phase = 0;")

        self.assertNotEqual(fence_idx, -1, "Missing fence_barrier_init() after barrier init")
        self.assertNotEqual(sync_idx, -1, "Missing __syncthreads() after fence_barrier_init()")
        self.assertNotEqual(k_idx, -1, "Missing k_phase declaration")
        self.assertLess(init_idx, fence_idx)
        self.assertLess(fence_idx, sync_idx)
        self.assertLess(sync_idx, k_idx)

    def test_v_phase_continues_from_k_phase_without_reset(self):
        self.assertIsNone(
            re.search(r"\bint\s+v_phase\s*=\s*0\s*;", self.kernel_body),
            "v_phase must not reset to 0 on reused smem.tma_barrier",
        )
        self.assertIsNone(
            re.search(r"\bv_phase\s*=\s*0\s*;", self.kernel_body),
            "v_phase must not be assigned 0 on reused smem.tma_barrier",
        )
        self.assertIsNotNone(
            re.search(r"\bint\s+v_phase\s*=\s*k_phase\s*;", self.kernel_body),
            "Phase 4 must initialize v_phase from k_phase",
        )

        # k_phase must stay in scope and not be mutated between the Phase 2 loop
        # and Phase 4 initialization.
        k_loop = _extract_phase_loop(self.kernel_body, "k_phase")
        k_loop_end = self.kernel_body.find(k_loop) + len(k_loop)
        v_decl = self.kernel_body.find("int v_phase = k_phase;", k_loop_end)
        self.assertGreater(v_decl, k_loop_end)
        between = self.kernel_body[k_loop_end:v_decl]
        self.assertIsNone(
            re.search(r"\bk_phase\b", between),
            "k_phase must not be modified between Phase 2 and Phase 4",
        )

    def test_both_loops_wait_flip_and_guard_tile_reuse(self):
        for phase_var, tile_expr in (
            ("k_phase", "smem.phase_a.k_tile"),
            ("v_phase", "smem.phase_b.v_tile"),
        ):
            with self.subTest(phase_var=phase_var):
                loop = _extract_phase_loop(self.kernel_body, phase_var)

                # Wait happens inside threadIdx.x == 0 right after tma_load_tile.
                tma_idx = loop.find("tma_load_tile<")
                wait_idx = loop.find(f"smem.tma_barrier.wait({phase_var});")
                self.assertNotEqual(tma_idx, -1)
                self.assertNotEqual(wait_idx, -1)
                self.assertLess(tma_idx, wait_idx)

                # Close of the threadIdx.x == 0 block is immediately followed by
                # __syncthreads() and a single parity flip.
                wait_block_end = loop.find("}", wait_idx)
                after_wait = loop[wait_block_end + 1 :]
                self.assertRegex(
                    after_wait,
                    rf"^\s*__syncthreads\s*\(\s*\)\s*;\s*{phase_var}\s*\^=\s*1\s*;",
                    f"{phase_var} must sync all threads after wait() and flip parity once",
                )

                # Only one parity flip per iteration.
                flips = re.findall(rf"\b{phase_var}\s*\^=\s*1\s*;", loop)
                self.assertEqual(len(flips), 1)

                # Tile reads happen after the post-wait barrier, and the loop
                # ends with __syncthreads() before the next TMA load overwrites
                # the same smem slot.
                tile_read_idx = loop.find(tile_expr, wait_block_end)
                self.assertNotEqual(tile_read_idx, -1)
                loop_tail = loop.rstrip()
                self.assertRegex(
                    loop_tail,
                    r"__syncthreads\s*\(\s*\)\s*;\s*\}\s*$",
                    f"{phase_var} loop must end with __syncthreads() to guard tile reuse",
                )


def _tma_cuda_skip_reason() -> str | None:
    if os.environ.get("TND_ENABLE_TMA") == "0":
        return "TND_ENABLE_TMA=0 disables SM90+ TMA paged attention"
    try:
        import torch
    except Exception as exc:
        return f"torch unavailable: {exc}"
    if not torch.cuda.is_available():
        return "CUDA unavailable"
    major, minor = torch.cuda.get_device_capability()
    if (major, minor) < (9, 0):
        return f"SM90+ required for TMA paged attention (got sm_{major}{minor})"
    try:
        import tnd.sampler  # noqa: F401
    except Exception as exc:
        return f"tnd CUDA extension unavailable: {exc}"
    if not (
        hasattr(torch.ops.tnd_paged, "paged_attention_v1")
        and hasattr(torch.ops.tnd_paged, "paged_attention_v2")
    ):
        return "torch.ops.tnd_paged paged_attention_v1/v2 unavailable"
    return None


_GPU_SKIP = _tma_cuda_skip_reason()


@unittest.skipIf(_GPU_SKIP is not None, _GPU_SKIP or "")
class TestTmaBarrierPhaseGpu(unittest.TestCase):
    """SM90+ parity across odd and even per-partition block counts."""

    @staticmethod
    def _reference_attention(
        query, key_cache, value_cache, block_tables, seq_len: int, block_size: int, scale: float
    ):
        import torch

        num_seqs, num_heads, head_size = query.shape
        num_kv_heads = key_cache.shape[1]
        q_per_kv = num_heads // num_kv_heads
        num_blocks = (seq_len + block_size - 1) // block_size
        out = torch.empty((num_seqs, num_heads, head_size), dtype=torch.float32, device=query.device)
        for s in range(num_seqs):
            bids = block_tables[s, :num_blocks].long()
            k = key_cache[bids].permute(1, 0, 2, 3).reshape(num_kv_heads, num_blocks * block_size, head_size)
            v = value_cache[bids].permute(1, 0, 2, 3).reshape(num_kv_heads, num_blocks * block_size, head_size)
            k = k[:, :seq_len, :].repeat_interleave(q_per_kv, dim=0).float()
            v = v[:, :seq_len, :].repeat_interleave(q_per_kv, dim=0).float()
            q = query[s].float().unsqueeze(1)
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale
            probs = torch.softmax(scores, dim=-1)
            out[s] = torch.matmul(probs, v).squeeze(1)
        return out

    def _check_case(
        self,
        *,
        dtype,
        block_size: int,
        seq_len: int,
        num_seqs: int = 4,
        head_size: int = 128,
        num_heads: int = 16,
        num_kv_heads: int = 4,
        v1_atol: float,
        ref_atol: float,
    ):
        import torch

        torch.manual_seed(0x51A0_0000 + block_size * 10000 + seq_len)
        max_blocks = (seq_len + block_size - 1) // block_size
        total_blocks = num_seqs * max_blocks
        # Allocate extra spare blocks initialized with a high-magnitude poison
        # so stale/mis-addressed tile loads stand out immediately.
        key_cache = torch.randn(
            total_blocks + 8, num_kv_heads, block_size, head_size, dtype=dtype, device="cuda"
        ) * 0.1
        value_cache = torch.randn(
            total_blocks + 8, num_kv_heads, block_size, head_size, dtype=dtype, device="cuda"
        ) * 0.1
        key_cache[total_blocks:].fill_(80.0)
        value_cache[total_blocks:].fill_(80.0)

        # Reverse block ids across the pool so physical block order is non-trivial.
        block_ids = torch.arange(total_blocks, dtype=torch.int32, device="cuda").flip(0)
        block_tables = block_ids.view(num_seqs, max_blocks).contiguous()

        # Poison unused trailing slots in each sequence's actual last physical block.
        rem = seq_len % block_size
        if rem != 0:
            for s in range(num_seqs):
                last_blk = int(block_tables[s, -1].item())
                key_cache[last_blk, :, rem:, :].fill_(80.0)
                value_cache[last_blk, :, rem:, :].fill_(80.0)
        seq_lens = torch.full((num_seqs,), seq_len, dtype=torch.int32, device="cuda")
        query = torch.randn(num_seqs, num_heads, head_size, dtype=dtype, device="cuda") * 0.1
        scale = 1.0 / (head_size ** 0.5)

        out_v1 = torch.empty_like(query)
        out_v2 = torch.empty_like(query)
        torch.ops.tnd_paged.paged_attention_v1(
            out_v1, query, key_cache, value_cache, block_tables, seq_lens, scale, block_size
        )
        torch.ops.tnd_paged.paged_attention_v2(
            out_v2, query, key_cache, value_cache, block_tables, seq_lens, scale, block_size, seq_len
        )
        ref = self._reference_attention(query, key_cache, value_cache, block_tables, seq_len, block_size, scale)

        self.assertFalse(torch.isnan(out_v2).any().item(), f"NaN in v2 output at bs={block_size}, L={seq_len}, {dtype}")
        self.assertGreater(out_v2.float().abs().max().item(), 0.0)

        diff_v1 = (out_v2.float() - out_v1.float()).abs().max().item()
        diff_ref = (out_v2.float() - ref).abs().max().item()
        self.assertLessEqual(
            diff_v1,
            v1_atol,
            f"v2 vs v1 mismatch at bs={block_size}, L={seq_len}, {dtype}: {diff_v1:.6f} > {v1_atol}",
        )
        self.assertLessEqual(
            diff_ref,
            ref_atol,
            f"v2 vs fp32 ref mismatch at bs={block_size}, L={seq_len}, {dtype}: {diff_ref:.6f} > {ref_atol}",
        )

    def test_block_size_16_odd_and_even_partition_blocks(self):
        import torch

        lengths = (1, 16, 17, 33, 129, 300, 512, 513, 529, 1000, 1024, 1536, 2047, 2048)
        for dtype, v1_atol, ref_atol in (
            (torch.float16, 5e-4, 1e-3),
            (torch.bfloat16, 2e-3, 5e-3),
        ):
            for seq_len in lengths:
                with self.subTest(dtype=dtype, block_size=16, seq_len=seq_len):
                    self._check_case(
                        dtype=dtype,
                        block_size=16,
                        seq_len=seq_len,
                        v1_atol=v1_atol,
                        ref_atol=ref_atol,
                    )

    def test_block_size_32_odd_and_even_partition_blocks(self):
        import torch

        lengths = (32, 33, 96, 544)
        for dtype, v1_atol, ref_atol in (
            (torch.float16, 5e-4, 1e-3),
            (torch.bfloat16, 2e-3, 5e-3),
        ):
            for seq_len in lengths:
                with self.subTest(dtype=dtype, block_size=32, seq_len=seq_len):
                    self._check_case(
                        dtype=dtype,
                        block_size=32,
                        seq_len=seq_len,
                        v1_atol=v1_atol,
                        ref_atol=ref_atol,
                    )


if __name__ == "__main__":
    unittest.main(verbosity=2)
