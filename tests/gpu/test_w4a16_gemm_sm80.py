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
    print("Building W4A16 GEMM extension...")
    build_dir = os.path.join(HERE, '.build_w4a16_gemm_ext')
    os.makedirs(build_dir, exist_ok=True)
    try:
        ext = torch.utils.cpp_extension.load(
            name='w4a16_gemm_ext',
            sources=[
                os.path.join(REPO, 'csrc/quant/w4a16_gemm.cu'),
                os.path.join(HERE, '_shim_w4a16.cpp')
            ],
            extra_include_paths=[cutlass_home],
            extra_cuda_cflags=['-arch=sm_80', '-std=c++17', '-O2', '-DTND_ENABLE_W4A16_GEMM'],
            build_directory=build_dir,
            verbose=True
        )
        return ext
    except Exception as e:
        print(f"Build failed. Build logs can be found in {build_dir}", file=sys.stderr)
        sys.exit(1)

def run_tests(ext):
    # Deterministic draws (same rationale as the int8 twin).
    torch.manual_seed(0)
    M_shapes = [1, 8, 16, 64, 120]
    KN_shapes = [(3584, 4608), (3584, 3584), (3584, 18944), (18944, 3584), (1536, 1536), (1536, 4096), (4096, 1536)]
    group_size = 128
    
    for M in M_shapes:
        for K, N in KN_shapes:
            if K % group_size != 0:
                continue
                
            x = torch.randn(M, K, dtype=torch.float16, device='cuda')
            w = torch.randn(N, K, dtype=torch.float16, device='cuda')
            bias = torch.randn(N, dtype=torch.float16, device='cuda')

            w_packed, scales = ext.w4a16_quantize(w, group_size)

            # Dequantize weight for reference
            # For each group of `group_size` in K, scale the packed 4-bit elements
            # W4A16 packs 8 elements into an int32
            # w_packed: [N, K/8], scales: [N, K/group_size]
            
            # Simple reference using torch.matmul without the actual W4A16 dequantizer:
            # We dequantize w directly in Python for the reference.
            
            w_packed_i32 = w_packed.view(torch.int32)
            
            # Dequantization: unpack each int32 to 8 int4 values, then apply scale.
            # But the exact packing format is in the quantize kernel. Let's do a simple unpacking
            # based on how we expect standard 4-bit packing (assumed 4 bits per value, 8 per 32-bit word).
            # It's safer to just implement the dequantize logic in python
            
            w_unpacked = torch.zeros(N, K, dtype=torch.float16, device='cuda')
            
            # Since w_packed is int32, shape is [N, K // 8]
            # Each int32 has 8 x 4-bit values. Let's unpack:
            for shift in range(8):
                w_4bit = (w_packed_i32 >> (shift * 4)) & 0xF
                # map 0-15 to -8 to 7 ?
                w_4bit_signed = w_4bit.to(torch.int16)
                w_4bit_signed[w_4bit_signed >= 8] -= 16
                w_unpacked[:, shift::8] = w_4bit_signed.to(torch.float16)

            # Apply scales. scales is [N, K // group_size]. We repeat interleave it to match K
            scales_expanded = scales.repeat_interleave(group_size, dim=1)
            w_dq = w_unpacked * scales_expanded

            ref_out = torch.matmul(x, w_dq.t()) + bias
            ref_out_nobias = torch.matmul(x, w_dq.t())

            out = ext.w4a16_linear(x, w_packed, scales, bias, group_size)
            out_nobias = ext.w4a16_linear(x, w_packed, scales, None, group_size)
            
            def check_tensors(a, b, name):
                err = torch.norm(a.float() - b.float()) / torch.norm(b.float())
                cos = torch.nn.functional.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0)
                if err >= 1e-2 or cos <= 0.999:
                    print(f"Failed {name} M={M} K={K} N={N}: err={err.item():.4f}, cos={cos.item():.4f}")
                    sys.exit(1)

            check_tensors(out, ref_out, "with bias")
            check_tensors(out_nobias, ref_out_nobias, "no bias")
            
            out2 = ext.w4a16_linear(x, w_packed, scales, bias, group_size)
            if not torch.equal(out, out2):
                print(f"Failed determinism M={M} K={K} N={N}")
                sys.exit(1)

    print("All correctness tests passed.")

def run_bench(ext):
    M_shapes = [1, 8, 16, 64, 120]
    KN_shapes = [(3584, 4608), (3584, 3584), (3584, 18944), (18944, 3584)]
    group_size = 128
    
    print(f"{'Shape (M, K, N)':<25} | {'W4A16 TFLOP/s':<15} | {'FP16 TFLOP/s':<15} | {'Speedup':<10}")
    print("-" * 75)
    
    for M in M_shapes:
        for K, N in KN_shapes:
            if K % group_size != 0:
                continue
            x = torch.randn(M, K, dtype=torch.float16, device='cuda')
            w = torch.randn(N, K, dtype=torch.float16, device='cuda')
            bias = torch.randn(N, dtype=torch.float16, device='cuda')
            w_packed, scales = ext.w4a16_quantize(w, group_size)

            for _ in range(20):
                ext.w4a16_linear(x, w_packed, scales, bias, group_size)
                torch.matmul(x, w.t())
            
            torch.cuda.synchronize()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            
            start.record()
            for _ in range(100):
                ext.w4a16_linear(x, w_packed, scales, bias, group_size)
            end.record()
            torch.cuda.synchronize()
            w4a16_ms = start.elapsed_time(end) / 100
            
            start.record()
            for _ in range(100):
                torch.matmul(x, w.t())
            end.record()
            torch.cuda.synchronize()
            fp16_ms = start.elapsed_time(end) / 100
            
            ops = 2.0 * M * N * K
            w4a16_tflops = (ops / (w4a16_ms * 1e-3)) / 1e12
            fp16_tflops = (ops / (fp16_ms * 1e-3)) / 1e12
            speedup = w4a16_tflops / fp16_tflops
            
            print(f"({M:3d}, {K:5d}, {N:5d}){str(' ' * 6)} | {w4a16_tflops:13.2f} | {fp16_tflops:13.2f} | {speedup:9.2f}x")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--bench', action='store_true', help='Run microbenchmark')
    args = parser.parse_args()
    
    check_cuda()
    ext = build_ext()
    run_tests(ext)
    if args.bench:
        run_bench(ext)
