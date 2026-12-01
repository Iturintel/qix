"""Minimal profiling harness for ncu WarpStateStats on the mma kernel.

Launches EXACTLY ONE marlin_w4a16_linear call at M=64/K=3584/N=18944
(the worst speedup shape at 0.43x vs cuBLAS). weight_fp16=nullopt forces
the mma kernel path (not the at::linear fallback).

Usage on A100:
    sudo /usr/local/cuda/bin/ncu --section WarpStateStats \
        --kernel-name regex:marlin_w4a16_kernel \
        --launch-count 1 --launch-skip 1 \
        python3 profile_marlin_mma.py
"""
import torch
import torch.utils.cpp_extension
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))


def build_ext():
    cutlass_home = os.environ.get('CUTLASS_HOME', os.path.expanduser('~/cutlass/include'))
    print("Building Marlin W4A16 GEMM extension...")
    build_dir = os.path.join(HERE, '.build_marlin_w4a16_ext')
    os.makedirs(build_dir, exist_ok=True)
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


if __name__ == '__main__':
    assert torch.cuda.is_available(), "CUDA not available"
    ext = build_ext()

    M, K, N, group_size = 64, 3584, 18944, 128
    torch.manual_seed(0)
    x = torch.randn(M, K, dtype=torch.float16, device='cuda')
    w = torch.randn(N, K, dtype=torch.float16, device='cuda')
    w_packed, scales = ext.w4a16_quantize(w, group_size)

    # Warmup (launch-skip=1 skips this)
    for _ in range(5):
        out = ext.marlin_w4a16_linear(x, w_packed, scales, None, group_size)
    torch.cuda.synchronize()

    # Single profiled launch (ncu captures this with --launch-skip 1 --launch-count 1)
    print("=== PROFILING LAUNCH: M=64 K=3584 N=18944 mma kernel ===")
    out = ext.marlin_w4a16_linear(x, w_packed, scales, None, group_size)
    torch.cuda.synchronize()
    print(f"output shape={tuple(out.shape)} dtype={out.dtype}")
    print("=== DONE ===")