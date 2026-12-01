// ATen-only (no torch/extension.h|torch/torch.h): this .cu compiles into the
// pure-CUDA tnd_paged_cuda target which has NO Python include dirs; a torch/
// umbrella pulls Python.h and breaks nvcc. at:: (ATen/ATen.h) covers all uses.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <vector>
#include <optional>
#include <cstdio>
#include <stdexcept>
#include <cmath>

#include "cutlass/cutlass.h"
#include "cutlass/numeric_types.h"
#include "cutlass/arch/arch.h"
#include "cutlass/arch/mma.h"
#include "cutlass/gemm/device/gemm.h"

// [T-TRT-QUANT-GAP] Follow-on: replace this reference fp16/bf16 kernel with a Marlin-style
// async mma.sync.aligned engine (W4A16) to saturate memory bandwidth at low concurrency.

namespace {

// Explicit scalar<->float conversions. Torch-driven builds (CI cmake via
// find_package(Torch), torch.utils.cpp_extension) define
// __CUDA_NO_HALF_CONVERSIONS__ / __CUDA_NO_BFLOAT16_CONVERSIONS__, which BAN
// implicit/static_cast conversions between __half/__nv_bfloat16 and float.
// Intrinsics are the only portable path (same pattern as the int8/fp8 kernels).
template <typename T> __device__ __forceinline__ float tnd_to_float(T v);
template <> __device__ __forceinline__ float tnd_to_float<__half>(__half v) { return __half2float(v); }
template <> __device__ __forceinline__ float tnd_to_float<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }
template <typename T> __device__ __forceinline__ T tnd_from_float(float v);
template <> __device__ __forceinline__ __half tnd_from_float<__half>(float v) { return __float2half(v); }
template <> __device__ __forceinline__ __nv_bfloat16 tnd_from_float<__nv_bfloat16>(float v) { return __float2bfloat16(v); }

struct ThreadLocalWorkspace {
  void* p = nullptr;
  size_t cap = 0;

  ~ThreadLocalWorkspace() {
    if (p) cudaFree(p);
  }

  void* get(size_t n, cudaStream_t stream) {
    if (n > cap) {
      cudaStreamCaptureStatus capture_status;
      cudaStreamGetCaptureInfo(stream, &capture_status, nullptr);
      if (capture_status != cudaStreamCaptureStatusNone) {
        throw std::runtime_error("w4a16_gemm: workspace reallocation during CUDA graph capture");
      }
      if (p) cudaFree(p);
      if (cudaMalloc(&p, n) != cudaSuccess) throw std::runtime_error("w4a16_gemm workspace cudaMalloc failed");
      cap = n;
    }
    return p;
  }
};

void* get_gemm_workspace(size_t n, cudaStream_t stream) {
  thread_local ThreadLocalWorkspace ws;
  return ws.get(n, stream);
}

void* get_weight_workspace(size_t n, cudaStream_t stream) {
  thread_local ThreadLocalWorkspace ws;
  return ws.get(n, stream);
}

const void* get_zero_bias(size_t n, size_t element_size, cudaStream_t stream) {
  size_t bytes = n * element_size;
  thread_local ThreadLocalWorkspace ws;
  bool grown = (bytes > ws.cap);
  void* p = ws.get(bytes, stream);
  if (grown) {
    cudaMemsetAsync(p, 0, bytes, stream);
  }
  return p;
}

bool tnd_w4a16_tc_supported() {
  static int cached_supported = -1;
  if (cached_supported != -1) {
    return cached_supported == 1;
  }
  int dev;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    cached_supported = 0;
    return false;
  }
  cudaDeviceProp prop;
  if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
    cached_supported = 0;
    return false;
  }
  cached_supported = (prop.major >= 8) ? 1 : 0;
  return cached_supported == 1;
}

// ----------------------------------------------------------------------------
// Quantize / Pack Kernel
// ----------------------------------------------------------------------------

template <typename scalar_t>
__global__ void w4a16_quantize_kernel(
    const scalar_t* __restrict__ w,
    int32_t* __restrict__ w_packed,
    __half* __restrict__ scales,
    int N, int K, int group_size) {
    
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    int g = blockIdx.y;
    
    if (n >= N) return;
    
    int k_start = g * group_size;
    
    // 1. Find max abs
    float max_val = 0.0f;
    for (int i = 0; i < group_size; ++i) {
        float val = tnd_to_float<scalar_t>(w[n * K + k_start + i]);
        max_val = fmaxf(max_val, fabsf(val));
    }
    
    float scale = max_val / 7.0f;
    // Avoid division by zero
    float inv_scale = scale > 1e-9f ? 1.0f / scale : 0.0f;
    
    scales[n * (K / group_size) + g] = __float2half(scale);
    
    // 2. Quantize and pack (8 values per int32)
    // K must be divisible by 8 (and group_size divisible by 8)
    for (int i = 0; i < group_size; i += 8) {
        int32_t packed = 0;
        for (int j = 0; j < 8; ++j) {
            float val = tnd_to_float<scalar_t>(w[n * K + k_start + i + j]);
            int q = roundf(val * inv_scale);
            q = max(-8, min(7, q));
            // 4-bit two's complement, mask to 4 bits
            uint32_t q_u = static_cast<uint32_t>(q) & 0xF;
            packed |= (q_u << (j * 4));
        }
        w_packed[n * (K / 8) + (k_start + i) / 8] = packed;
    }
}

// ----------------------------------------------------------------------------
// Dequantize Kernel (For fallback)
// ----------------------------------------------------------------------------

template <typename scalar_t>
__global__ void w4a16_dequantize_kernel(
    const int32_t* __restrict__ w_packed,
    const __half* __restrict__ scales,
    scalar_t* __restrict__ w,
    int N, int K, int group_size) {
    
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    
    for (int k_g = 0; k_g < K / group_size; ++k_g) {
        float scale = __half2float(scales[n * (K / group_size) + k_g]);
        for (int i = 0; i < group_size / 8; ++i) {
            int k_base = k_g * group_size + i * 8;
            int32_t packed = w_packed[n * (K / 8) + k_base / 8];
            for (int j = 0; j < 8; ++j) {
                int q = (packed >> (j * 4)) & 0xF;
                if (q >= 8) q -= 16;
                w[n * K + k_base + j] = tnd_from_float<scalar_t>(q * scale);
            }
        }
    }
}



template <typename ElementD_t, typename ElementD_cutlass>
static void launch_cutlass_gemm(
    const ElementD_cutlass* A,
    const ElementD_cutlass* B, // w_hp
    const ElementD_cutlass* bias,
    ElementD_cutlass* C,
    int64_t M, int64_t N, int64_t K, cudaStream_t stream) {
    
    using ElementAB = ElementD_cutlass;
    using LayoutA = cutlass::layout::RowMajor;
    using LayoutB = cutlass::layout::ColumnMajor;
    using LayoutC = cutlass::layout::RowMajor;
    using ElementAcc = float;

    using Gemm = cutlass::gemm::device::Gemm<
        ElementAB, LayoutA,
        ElementAB, LayoutB,
        ElementAB, LayoutC,
        ElementAcc,
        cutlass::arch::OpClassTensorOp,
        cutlass::arch::Sm80,
        cutlass::gemm::GemmShape<128, 128, 32>,
        cutlass::gemm::GemmShape<64, 64, 32>,
        cutlass::gemm::GemmShape<16, 8, 16>,
        cutlass::epilogue::thread::LinearCombination<ElementAB, 128 / cutlass::sizeof_bits<ElementAB>::value, ElementAcc, ElementAcc>,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
        3
    >;

    cutlass::gemm::GemmCoord problem_size(static_cast<int>(M), static_cast<int>(N), static_cast<int>(K));
    const int64_t lda = K, ldb = K, ldc = N;
    
    typename Gemm::Arguments args(
        problem_size,
        {A, lda},
        {B, ldb},
        {bias, 0}, // bias broadcast
        {C, ldc},
        {1.0f, 1.0f}
    );

    Gemm gemm_op;
    cutlass::Status status = gemm_op.can_implement(args);
    if (status != cutlass::Status::kSuccess) {
        throw std::runtime_error("CUTLASS W4A16 GEMM cannot implement this problem");
    }
    const size_t ws = gemm_op.get_workspace_size(args);
    void* wsp = ws ? get_gemm_workspace(ws, stream) : nullptr;
    status = gemm_op(args, wsp, stream);
    if (status != cutlass::Status::kSuccess) {
        throw std::runtime_error("CUTLASS W4A16 GEMM launch failed");
    }
}

} // namespace

extern "C" void engage_mark_w4a16();

// Host wrappers MUST live in namespace tnd: see the matching note in
// int8_gemm_cutlass.cu (torch_bindings.cpp links tnd:: symbols; global-scope
// definitions only explode at dlopen).
namespace tnd {

std::vector<at::Tensor> w4a16_quantize_torch(at::Tensor w, int64_t group_size) {
    TORCH_CHECK(w.is_cuda(), "w4a16_quantize: w must be CUDA");
    auto s = w.contiguous();
    int64_t N = s.size(0);
    int64_t K = s.size(1);
    
    TORCH_CHECK(K % group_size == 0, "w4a16_quantize: K must be divisible by group_size");
    TORCH_CHECK(K % 8 == 0, "w4a16_quantize: K must be divisible by 8");
    TORCH_CHECK(group_size % 8 == 0, "w4a16_quantize: group_size must be divisible by 8");
    
    auto w_packed = at::empty({N, K / 8}, at::dtype(at::kInt).device(s.device()));
    auto scales = at::empty({N, K / group_size}, at::dtype(at::kHalf).device(s.device()));
    
    auto stream = at::cuda::getCurrentCUDAStream();
    
    dim3 block(256);
    dim3 grid((N + block.x - 1) / block.x, K / group_size);
    
    if (s.scalar_type() == at::kHalf) {
        w4a16_quantize_kernel<__half><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __half*>(s.data_ptr<at::Half>()),
            w_packed.data_ptr<int32_t>(),
            reinterpret_cast<__half*>(scales.data_ptr<at::Half>()),
            N, K, group_size);
    } else if (s.scalar_type() == at::kBFloat16) {
        w4a16_quantize_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(s.data_ptr<at::BFloat16>()),
            w_packed.data_ptr<int32_t>(),
            reinterpret_cast<__half*>(scales.data_ptr<at::Half>()),
            N, K, group_size);
    } else {
        TORCH_CHECK(false, "w4a16_quantize: w must be fp16 or bf16");
    }
    
    return {w_packed, scales};
}

at::Tensor w4a16_linear_torch(
    at::Tensor x,
    at::Tensor w_packed,
    at::Tensor scales,
    std::optional<at::Tensor> bias,
    int64_t group_size) {
    
    engage_mark_w4a16();
    
    TORCH_CHECK(x.is_cuda(), "w4a16_linear: x must be CUDA");
    TORCH_CHECK(w_packed.is_cuda(), "w4a16_linear: w_packed must be CUDA");
    TORCH_CHECK(scales.is_cuda(), "w4a16_linear: scales must be CUDA");
    TORCH_CHECK(x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16,
                "w4a16_linear: x must be fp16/bf16");
                
    const at::cuda::OptionalCUDAGuard device_guard(device_of(x));
    const int64_t N = w_packed.size(0);
    const int64_t K = w_packed.size(1) * 8;
    auto x_c = x.contiguous();
    const int64_t M = x_c.numel() / K;
    
    std::vector<int64_t> out_shape(x_c.sizes().vec());
    out_shape.back() = N;
    
    auto stream = at::cuda::getCurrentCUDAStream();
    
    bool sm80_supported = tnd_w4a16_tc_supported();
    if (!sm80_supported) {
        static bool warned = false;
        if (!warned) {
            std::fprintf(stderr, "[w4a16_linear] WARNING: SM80+ required for optimal W4A16 GEMM. Falling back to cuBLAS.\n");
            warned = true;
        }
    }
    
    // Persistent thread-local workspace for dequantized weights to avoid per-call alloc
    size_t w_hp_bytes = N * K * x_c.element_size();
    void* w_hp_ptr = get_weight_workspace(w_hp_bytes, stream);
    
    dim3 block(256);
    dim3 grid((N + block.x - 1) / block.x);
    
    if (x.scalar_type() == at::kHalf) {
        w4a16_dequantize_kernel<__half><<<grid, block, 0, stream>>>(
            w_packed.data_ptr<int32_t>(),
            reinterpret_cast<const __half*>(scales.data_ptr<at::Half>()),
            reinterpret_cast<__half*>(w_hp_ptr),
            N, K, group_size);
    } else {
        w4a16_dequantize_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
            w_packed.data_ptr<int32_t>(),
            reinterpret_cast<const __half*>(scales.data_ptr<at::Half>()),
            reinterpret_cast<__nv_bfloat16*>(w_hp_ptr),
            N, K, group_size);
    }
    
    if (!sm80_supported) {
        // Must use the same strides as a typical contiguous tensor since we treat it as row-major
        auto w_hp = at::from_blob(w_hp_ptr, {N, K}, x.options());
        return at::linear(x_c, w_hp, bias.has_value() ? bias.value() : at::Tensor());
    }
    
    const void* bias_ptr = nullptr;
    at::Tensor bias_converted;
    if (bias.has_value()) {
        if (bias.value().scalar_type() == x_c.scalar_type() && bias.value().is_contiguous()) {
            bias_ptr = bias.value().data_ptr();
        } else {
            bias_converted = bias.value().to(x_c.scalar_type()).contiguous();
            bias_ptr = bias_converted.data_ptr();
        }
    } else {
        bias_ptr = get_zero_bias(N, x_c.element_size(), stream);
    }
    
    auto out = at::empty({M, N}, x.options());
    
    if (x.scalar_type() == at::kHalf) {
        launch_cutlass_gemm<__half, cutlass::half_t>(
            reinterpret_cast<const cutlass::half_t*>(x_c.data_ptr<at::Half>()),
            reinterpret_cast<const cutlass::half_t*>(w_hp_ptr),
            reinterpret_cast<const cutlass::half_t*>(bias_ptr),
            reinterpret_cast<cutlass::half_t*>(out.data_ptr<at::Half>()),
            M, N, K, stream);
    } else {
        launch_cutlass_gemm<__nv_bfloat16, cutlass::bfloat16_t>(
            reinterpret_cast<const cutlass::bfloat16_t*>(x_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const cutlass::bfloat16_t*>(w_hp_ptr),
            reinterpret_cast<const cutlass::bfloat16_t*>(bias_ptr),
            reinterpret_cast<cutlass::bfloat16_t*>(out.data_ptr<at::BFloat16>()),
            M, N, K, stream);
    }
    
    return out.view(out_shape);
}

} // namespace tnd
