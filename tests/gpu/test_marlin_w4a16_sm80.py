"""GPU gate for the Marlin-class W4A16 tensor-core GEMM (specs/DESIGN_MARLIN_W4A16.md).

Gate 2 (numerics): marlin_w4a16_linear must match an fp16 reference matmul over
dequantized weights (rel-err < 1e-2, cos > 0.999) across decode shapes + be
deterministic. Gate 1 (perf, --bench): decode-M-small speedup vs cuBLAS fp16.

Consumes the SAME packed format as the reference w4a16_linear (w4a16_quantize
output), so this mirrors tests/gpu/test_w4a16_gemm_sm80.py. Run on an A100 (SM80+):
    CUTLASS_HOME=~/cutlass/include python tests/gpu/test_marlin_w4a16_sm80.py
    CUTLASS_HOME=~/cutlass/include python tests/gpu/test_marlin_w4a16_sm80.py --bench
"""
import torch
import torch.utils.cpp_extension
import os
import sys
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))


def check_cuda():
    if not torch.cuda.is_available():
        print("CUDA not available")
        sys.exit(1)
    prop = torch.cuda.get_device_properties(0)
    if prop.major < 8:
        print(f"Warning: compute capability {prop.major}.{prop.minor} < 8.0 "
              "-- marlin_w4a16_linear will fall back to the reference kernel", file=sys.stderr)


def build_ext():
    # w4a16_gemm.cu (the fallback) pulls CUTLASS; marlin_w4a16.cu does not, but
    # it is co-compiled so the include path is still needed.
    cutlass_home = os.environ.get('CUTLASS_HOME', os.path.expanduser('~/cutlass/include'))
    print("Building Marlin W4A16 GEMM extension...")
    build_dir = os.path.join(HERE, '.build_marlin_w4a16_ext')
    os.makedirs(build_dir, exist_ok=True)
    try:
        ext = torch.utils.cpp_extension.load(
            name='marlin_w4a16_ext',
            sources=[
                os.path.join(REPO, 'csrc/quant/marlin_w4a16.cu'),
                os.path.join(REPO, 'csrc/quant/w4a16_gemm.cu'),
                os.path.join(HERE, '_shim_marlin_w4a16.cpp'),
            ],
            extra_include_paths=[cutlass_home],
            extra_cuda_cflags=['-arch=sm_80', '-std=c++17', '-O2',
                               '-DTND_ENABLE_W4A16_GEMM', '-DTND_ENABLE_MARLIN_W4A16'],
            build_directory=build_dir,
            verbose=True,
        )
        return ext
    except Exception:
        print(f"Build failed. Build logs can be found in {build_dir}", file=sys.stderr)
        sys.exit(1)


def _dequant_ref(w_packed, scales, N, K, group_size):
    """Python reference dequant of the two's-complement [N,K/8] packed format."""
    w_packed_i32 = w_packed.view(torch.int32)
    w_unpacked = torch.zeros(N, K, dtype=torch.float16, device='cuda')
    for shift in range(8):
        w_4bit = (w_packed_i32 >> (shift * 4)) & 0xF
        w_signed = w_4bit.to(torch.int16)
        w_signed[w_signed >= 8] -= 16
        w_unpacked[:, shift::8] = w_signed.to(torch.float16)
    scales_expanded = scales.repeat_interleave(group_size, dim=1)
    return w_unpacked * scales_expanded


def run_tests(ext):
    torch.manual_seed(0)
    M_shapes = [1, 8, 16, 64, 120]
    # Qwen2.5-7B-ish projection dims; all K divisible by BK(32) and group_size(128).
    KN_shapes = [(3584, 4608), (3584, 3584), (3584, 18944), (18944, 3584),
                 (1536, 1536), (1536, 4096), (4096, 1536)]
    group_size = 128

    for M in M_shapes:
        for K, N in KN_shapes:
            if K % group_size != 0:
                continue
            x = torch.randn(M, K, dtype=torch.float16, device='cuda')
            w = torch.randn(N, K, dtype=torch.float16, device='cuda')
            bias = torch.randn(N, dtype=torch.float16, device='cuda')

            w_packed, scales = ext.w4a16_quantize(w, group_size)
            w_dq = _dequant_ref(w_packed, scales, N, K, group_size)

            ref_out = torch.matmul(x, w_dq.t()) + bias
            ref_out_nobias = torch.matmul(x, w_dq.t())

            out = ext.marlin_w4a16_linear(x, w_packed, scales, bias, group_size)
            out_nobias = ext.marlin_w4a16_linear(x, w_packed, scales, None, group_size)

            def check(a, b, name):
                err = torch.norm(a.float() - b.float()) / torch.norm(b.float())
                cos = torch.nn.functional.cosine_similarity(
                    a.float().flatten(), b.float().flatten(), dim=0)
                if err >= 1e-2 or cos <= 0.999:
                    print(f"FAIL {name} M={M} K={K} N={N}: err={err.item():.4f}, cos={cos.item():.4f}")
                    sys.exit(1)

            check(out, ref_out, "with bias")
            check(out_nobias, ref_out_nobias, "no bias")

            out2 = ext.marlin_w4a16_linear(x, w_packed, scales, bias, group_size)
            if not torch.equal(out, out2):
                print(f"FAIL determinism M={M} K={K} N={N}")
                sys.exit(1)

    print("All correctness tests passed.")


def run_bench(ext, metrics_path=None):
    torch.manual_seed(0)
    M_shapes = [1, 8, 16, 32, 64, 128]
    KN_shapes = [(3584, 18944), (18944, 3584), (3584, 4608)]
    group_size = 128
    iters = 100
    print(f"{'(M, K, N)':>22} | {'marlin ms':>10} | {'fp16 ms':>10} | {'speedup':>9}")
    metrics_lines = []
    timestamp = __import__('datetime').datetime.now().strftime('%Y%m%dT%H%M%S')
    if metrics_path is None:
        metrics_path = os.path.join(HERE, f'marlin_bench_metrics_{timestamp}.tsv')
    metrics_lines.append(
        '# timestamp=' + timestamp +
        ' git=' + __import__('subprocess').run(
            ['git', 'rev-parse', '--short', 'HEAD'],
            capture_output=True, text=True, cwd=REPO).stdout.strip() + '\n'
    )
    # kernel column reflects the host dispatch in marlin_w4a16_linear:
    #   M==1 && K%128==0  -> decode_m1_kernel (scalar FMA, owns the G1 >1.3x M=1 gate)
    #   otherwise         -> marlin_w4a16_kernel (mma + ldmatrix, Gate 1 M>=8 lines)
    # group_size is locked at 128, so every quantizable K is a multiple of 128 and
    # M==1 ALWAYS routes to decode_m1. Phase 4 (B-side ldmatrix) only affects the
    # mma kernel (M>=8 rows).
    metrics_lines.append('M\tK\tN\tkernel\tmarlin_ms\tfp16_ms\tspeedup\n')
    for M in M_shapes:
        for K, N in KN_shapes:
            kernel = 'decode_m1' if (M == 1 and K % 128 == 0) else 'mma'
            x = torch.randn(M, K, dtype=torch.float16, device='cuda')
            w = torch.randn(N, K, dtype=torch.float16, device='cuda')
            w_packed, scales = ext.w4a16_quantize(w, group_size)
            w_fp16 = w  # cuBLAS fp16 baseline uses the full-precision weight

            def timed(fn):
                for _ in range(20):
                    fn()
                torch.cuda.synchronize()
                started = torch.cuda.Event(enable_timing=True)
                stopped = torch.cuda.Event(enable_timing=True)
                started.record()
                for _ in range(iters):
                    fn()
                stopped.record()
                stopped.synchronize()
                return started.elapsed_time(stopped) / iters

            marlin_ms = timed(lambda: ext.marlin_w4a16_linear(x, w_packed, scales, None, group_size))
            fp16_ms = timed(lambda: torch.matmul(x, w_fp16.t()))
            spd = fp16_ms / marlin_ms if marlin_ms > 0 else 0.0
            print(f"({M:3d}, {K:5d}, {N:5d}){'':6} | {marlin_ms:10.4f} | {fp16_ms:10.4f} | {spd:8.2f}x")
            print(
                f"SHAPE_METRIC M={M} K={K} N={N} kernel={kernel} "
                f"marlin_ms={marlin_ms:.6f} fp16_ms={fp16_ms:.6f} "
                f"speedup={spd:.6f}"
            )
            metrics_lines.append(
                f"{M}\t{K}\t{N}\t{kernel}\t{marlin_ms:.6f}\t{fp16_ms:.6f}\t{spd:.6f}\n"
            )
    with open(metrics_path, 'w') as f:
        f.writelines(metrics_lines)
    print(f"METRICS_FILE {metrics_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--bench', action='store_true')
    args = parser.parse_args()
    check_cuda()
    ext = build_ext()
    run_tests(ext)
    if args.bench:
        run_bench(ext)
