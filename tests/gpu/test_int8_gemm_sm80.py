import torch
import torch.utils.cpp_extension
import os
import sys
import argparse
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))

def check_cuda():
    if not torch.cuda.is_available():
        print("CUDA not available")
        sys.exit(1)
    prop = torch.cuda.get_device_properties(0)
    if prop.major < 8:
        print(f"Warning: Compute capability {prop.major}.{prop.minor} is not >= 8.0", file=sys.stderr)

def build_ext():
    cutlass_home = os.environ.get('CUTLASS_HOME', os.path.expanduser('~/cutlass/include'))
    print("Building INT8 GEMM extension...")
    build_dir = os.path.join(HERE, '.build_int8_gemm_ext')
    os.makedirs(build_dir, exist_ok=True)
    try:
        ext = torch.utils.cpp_extension.load(
            name='int8_gemm_ext',
            sources=[
                os.path.join(REPO, 'csrc/quant/int8_gemm_cutlass.cu'),
                os.path.join(REPO, 'csrc/quant/int8_quant_kernels.cu'),
                os.path.join(HERE, '_shim_int8.cpp')
            ],
            extra_include_paths=[cutlass_home],
            extra_cuda_cflags=['-arch=sm_80', '-std=c++17', '-O2', '-DTND_ENABLE_INT8_GEMM'],
            build_directory=build_dir,
            verbose=True
        )
        return ext
    except Exception as e:
        print(f"Build failed. Build logs can be found in {build_dir}", file=sys.stderr)
        sys.exit(1)

def run_tests(ext):
    # Deterministic draws: unseeded randoms made marginal tolerance breaches
    # appear/disappear between invocations of the same binary.
    torch.manual_seed(0)
    M_shapes = [1, 8, 16, 64, 120]
    KN_shapes = [(3584, 4608), (3584, 3584), (3584, 18944), (18944, 3584), (1536, 1536), (1536, 4096), (4096, 1536)]
    
    for M in M_shapes:
        for K, N in KN_shapes:
            x = torch.randn(M, K, dtype=torch.float16, device='cuda')
            w = torch.randn(N, K, dtype=torch.float16, device='cuda')
            bias = torch.randn(N, dtype=torch.float16, device='cuda')

            w_s8, w_scale = ext.int8_quantize_rows(w)

            # Dequantize weight for reference
            w_dq = w_s8.to(torch.float32) * w_scale.unsqueeze(1)
            w_dq = w_dq.to(torch.float16)
            
            ref_out = torch.matmul(x, w_dq.t()) + bias
            ref_out_nobias = torch.matmul(x, w_dq.t())

            out = ext.int8_w8a8_linear(x, w_s8, w_scale, bias)
            out_nobias = ext.int8_w8a8_linear(x, w_s8, w_scale, None)
            
            def check_tensors(a, b, name):
                err = torch.norm(a.float() - b.float()) / torch.norm(b.float())
                cos = torch.nn.functional.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0)
                # Bound rationale: the reference uses DEQUANTIZED weights but
                # full-precision activations, while the kernel quantizes
                # activations per-token internally (W8A8). The residual is
                # therefore act-quant noise, ~0.5-1.5% relative for randn
                # inputs (worst at M=1 where the Frobenius norm covers one
                # row). 2e-2 comfortably brackets that noise floor while
                # still catching real kernel bugs (which produce err ~O(1)).
                if err >= 2e-2 or cos <= 0.999:
                    print(f"Failed {name} M={M} K={K} N={N}: err={err.item():.4f}, cos={cos.item():.4f}")
                    sys.exit(1)

            check_tensors(out, ref_out, "with bias")
            check_tensors(out_nobias, ref_out_nobias, "no bias")
            
            out2 = ext.int8_w8a8_linear(x, w_s8, w_scale, bias)
            if not torch.equal(out, out2):
                print(f"Failed determinism M={M} K={K} N={N}")
                sys.exit(1)

    print("All correctness tests passed.")

def run_bench(ext):
    M_shapes = [1, 8, 16, 64, 120]
    KN_shapes = [(3584, 4608), (3584, 3584), (3584, 18944), (18944, 3584)]
    
    print(f"{'Shape (M, K, N)':<25} | {'INT8 TFLOP/s':<15} | {'FP16 TFLOP/s':<15} | {'Speedup':<10}")
    print("-" * 75)
    
    for M in M_shapes:
        for K, N in KN_shapes:
            x = torch.randn(M, K, dtype=torch.float16, device='cuda')
            w = torch.randn(N, K, dtype=torch.float16, device='cuda')
            bias = torch.randn(N, dtype=torch.float16, device='cuda')
            w_s8, w_scale = ext.int8_quantize_rows(w)

            for _ in range(20):
                ext.int8_w8a8_linear(x, w_s8, w_scale, bias)
                torch.matmul(x, w.t())
            
            torch.cuda.synchronize()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            
            start.record()
            for _ in range(100):
                ext.int8_w8a8_linear(x, w_s8, w_scale, bias)
            end.record()
            torch.cuda.synchronize()
            int8_ms = start.elapsed_time(end) / 100
            
            start.record()
            for _ in range(100):
                torch.matmul(x, w.t())
            end.record()
            torch.cuda.synchronize()
            fp16_ms = start.elapsed_time(end) / 100
            
            ops = 2.0 * M * N * K
            int8_tflops = (ops / (int8_ms * 1e-3)) / 1e12
            fp16_tflops = (ops / (fp16_ms * 1e-3)) / 1e12
            speedup = int8_tflops / fp16_tflops
            
            print(f"({M:3d}, {K:5d}, {N:5d}){str(' ' * 6)} | {int8_tflops:13.2f} | {fp16_tflops:13.2f} | {speedup:9.2f}x")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--bench', action='store_true', help='Run microbenchmark')
    args = parser.parse_args()
    
    check_cuda()
    ext = build_ext()
    run_tests(ext)
    if args.bench:
        run_bench(ext)
