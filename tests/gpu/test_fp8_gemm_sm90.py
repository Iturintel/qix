import os
import sys
import argparse
import time
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

def check_cuda_and_sm90():
    if not torch.cuda.is_available():
        print("[SKIP] CUDA not available")
        sys.exit(0)
    prop = torch.cuda.get_device_properties(0)
    if prop.major < 9:
        print(f"[SKIP] Compute capability {prop.major}.{prop.minor} is not >= 9.0 (SM90 Hopper required)")
        sys.exit(0)

def load_tnd_ops():
    try:
        import tnd
    except ImportError:
        try:
            # Try importing plugin package if standalone tnd isn't on path
            import vllm_tnd_decoder._ops
        except ImportError:
            pass
    
    if not hasattr(torch.ops, "tnd_paged") or not hasattr(torch.ops.tnd_paged, "fp8_w8a8_linear_sm90"):
        print("[SKIP] torch.ops.tnd_paged.fp8_w8a8_linear_sm90 not loaded")
        sys.exit(0)

def run_tests():
    print("=== Running FP8 W8A8 GEMM (SM90 CUTLASS 3.x) Correctness Tests ===")
    torch.manual_seed(42)
    device = "cuda"

    shapes = [
        (1, 4096, 4096),
        (8, 4096, 4096),
        (64, 4096, 14336),
        (512, 14336, 4096),
    ]

    for dtype in [torch.float16, torch.bfloat16]:
        print(f"\n--- Testing dtype: {dtype} ---")
        for M, K, N in shapes:
            x = torch.randn((M, K), dtype=dtype, device=device)
            w = torch.randn((N, K), dtype=dtype, device=device)
            bias = torch.randn((N,), dtype=dtype, device=device)

            # Quantize weight to fp8 e4m3fn using TND quantize op
            w_fp8, w_scale = torch.ops.tnd_paged.fp8_quantize_rows(w)

            # Dequantize weight for reference calculation: w_dq = w_fp8 * w_scale[:, None]
            w_dq = w_fp8.to(dtype) * w_scale.unsqueeze(1)
            ref_out = torch.matmul(x, w_dq.t()) + bias

            # Run SM90 FP8 op
            sm90_out = torch.ops.tnd_paged.fp8_w8a8_linear_sm90(x, w_fp8, w_scale, bias)

            # Compare within FP8 precision tolerance
            diff = (sm90_out.float() - ref_out.float()).abs()
            max_diff = diff.max().item()
            rel_diff = (diff / (ref_out.float().abs() + 1e-5)).mean().item()

            print(f"Shape (M={M:3d}, K={K:5d}, N={N:5d}): max_abs_err={max_diff:.4f}, mean_rel_err={rel_diff:.4f}")
            assert max_diff < 0.1, f"Accuracy check failed for M={M}, K={K}, N={N}: max_diff={max_diff}"

    print("\nAll correctness tests passed successfully!")

def run_bench():
    print("\n=== Running FP8 W8A8 GEMM (SM90 CUTLASS 3.x) Microbenchmarks ===")
    torch.manual_seed(42)
    device = "cuda"

    shapes = [
        (1, 4096, 4096),
        (8, 4096, 4096),
        (64, 4096, 14336),
        (512, 14336, 4096),
        (1024, 14336, 4096),
    ]

    warmup = 10
    iters = 100

    print(f"{'M':>5} | {'K':>5} | {'N':>5} | {'SM90 FP8 (ms)':>15} | {'SM90 TFLOPS':>12} | {'FP16 (ms)':>12} | {'Speedup':>10}")
    print("-" * 80)

    for M, K, N in shapes:
        x = torch.randn((M, K), dtype=torch.bfloat16, device=device)
        w = torch.randn((N, K), dtype=torch.bfloat16, device=device)
        bias = torch.randn((N,), dtype=torch.bfloat16, device=device)
        w_fp8, w_scale = torch.ops.tnd_paged.fp8_quantize_rows(w)

        # Warmup
        for _ in range(warmup):
            _ = torch.ops.tnd_paged.fp8_w8a8_linear_sm90(x, w_fp8, w_scale, bias)
            _ = torch.matmul(x, w.t()) + bias
        torch.cuda.synchronize()

        # Measure SM90 FP8
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        
        start_event.record()
        for _ in range(iters):
            _ = torch.ops.tnd_paged.fp8_w8a8_linear_sm90(x, w_fp8, w_scale, bias)
        end_event.record()
        torch.cuda.synchronize()
        sm90_ms = start_event.elapsed_time(end_event) / iters

        # Measure FP16 cuBLAS
        start_event.record()
        for _ in range(iters):
            _ = torch.matmul(x, w.t()) + bias
        end_event.record()
        torch.cuda.synchronize()
        fp16_ms = start_event.elapsed_time(end_event) / iters

        flops = 2 * M * N * K
        sm90_tflops = (flops / (sm90_ms * 1e-3)) / 1e12
        speedup = fp16_ms / sm90_ms if sm90_ms > 0 else 0.0

        print(f"{M:5d} | {K:5d} | {N:5d} | {sm90_ms:15.3f} | {sm90_tflops:12.2f} | {fp16_ms:12.3f} | {speedup:9.2f}x")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test & Benchmark FP8 W8A8 GEMM (SM90 CUTLASS 3.x)")
    parser.add_argument("--bench", action="store_true", help="Run throughput benchmark after correctness check")
    args = parser.parse_args()

    check_cuda_and_sm90()
    load_tnd_ops()
    run_tests()
    if args.bench:
        run_bench()
