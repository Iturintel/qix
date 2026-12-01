// CUTLASS-1: fused (Linear + GELU) kernel for the BERT FFN intermediate.
//
// Math: y = GELU(x @ W^T + bias)
//   x:    [M, K] fp16  (input activations, K = hidden_size = 768 for BGE-base)
//   W:    [N, K] fp16  (nn.Linear.weight, N = intermediate_size = 3072)
//   bias: [N]   fp16
//   y:    [M, N] fp16
//
// Implementation: one CUTLASS GEMM with a `LinearCombinationGELU` epilogue
// so the GELU runs inside the kernel — no separate elementwise pass, no
// [M, N] HBM round-trip between matmul and activation.
//
// This is the smallest end-to-end CUTLASS kernel in TND. Target: prove the
// build/integration works AND that the fused kernel is at least competitive
// with cuBLAS+F.gelu on BGE-base shapes. If even this can't win, the larger
// CUTLASS plan (fused attention, fused LN+dense+residual, etc.) is doomed.
#include <torch/library.h>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>

#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm.h"
#include "cutlass/epilogue/thread/linear_combination_gelu.h"
#include "cutlass/layout/matrix.h"

namespace tnd {

namespace {

// SM 80+ shape for Ada (8.9). The (128,128,32) threadblock / (64,64,32) warp /
// (16,8,16) mma instruction is a standard high-throughput config for fp16 GEMM
// on Ampere/Ada. We can autotune per (M, N, K) cell later.
using ElementInputA  = cutlass::half_t;
using ElementInputB  = cutlass::half_t;
using ElementOutput  = cutlass::half_t;
using ElementAccum   = float;
using ElementCompute = float;

using LayoutA = cutlass::layout::RowMajor;        // x: [M, K] row-major
using LayoutB = cutlass::layout::RowMajor;        // W: [N, K] row-major
                                                  //   we'll pass W^T via .stride; CUTLASS expects
                                                  //   B as [K, N] for standard GEMM. Easier:
                                                  //   compute (x @ W^T) by transposing W in CUTLASS
                                                  //   via ColumnMajor layout for B.
using LayoutC = cutlass::layout::RowMajor;

// We want y = x @ W^T + bias, where x is [M, K] and W is [N, K].
// Treat B as W with LayoutB=ColumnMajor: that means CUTLASS reads W as
// if it were [K, N] in column-major order, which is exactly W^T in row-major.
using LayoutB_actual = cutlass::layout::ColumnMajor;

using EpilogueOp = cutlass::epilogue::thread::LinearCombinationGELU<
    ElementOutput,
    /* ElementsPerAccess */ 8,
    ElementAccum,
    ElementCompute>;

using Gemm = cutlass::gemm::device::Gemm<
    ElementInputA, LayoutA,
    ElementInputB, LayoutB_actual,
    ElementOutput, LayoutC,
    ElementAccum,
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<128, 128, 32>,
    cutlass::gemm::GemmShape<64, 64, 32>,
    cutlass::gemm::GemmShape<16, 8, 16>,
    EpilogueOp,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
    /* Stages */ 3>;

}  // anonymous namespace


// torch op: y = GELU(x @ W^T + bias)
at::Tensor cutlass_linear_gelu(
    const at::Tensor& x,        // [M, K] fp16 cuda
    const at::Tensor& weight,   // [N, K] fp16 cuda (nn.Linear.weight)
    const at::Tensor& bias)     // [N]   fp16 cuda
{
    TORCH_CHECK(x.is_cuda() && weight.is_cuda() && bias.is_cuda(),
                "cutlass_linear_gelu: all inputs must be CUDA");
    TORCH_CHECK(x.scalar_type() == at::kHalf,
                "cutlass_linear_gelu: x must be fp16");
    TORCH_CHECK(weight.scalar_type() == at::kHalf,
                "cutlass_linear_gelu: weight must be fp16");
    TORCH_CHECK(bias.scalar_type() == at::kHalf,
                "cutlass_linear_gelu: bias must be fp16");
    TORCH_CHECK(x.dim() == 2, "cutlass_linear_gelu: x must be 2D [M, K]");
    TORCH_CHECK(weight.dim() == 2, "cutlass_linear_gelu: weight must be 2D [N, K]");
    TORCH_CHECK(bias.dim() == 1, "cutlass_linear_gelu: bias must be 1D [N]");

    const auto x_c = x.contiguous();
    const auto w_c = weight.contiguous();
    const auto b_c = bias.contiguous();

    const int M = static_cast<int>(x_c.size(0));
    const int K = static_cast<int>(x_c.size(1));
    const int N = static_cast<int>(w_c.size(0));
    TORCH_CHECK(w_c.size(1) == K,
                "cutlass_linear_gelu: weight K-dim must match x K-dim");
    TORCH_CHECK(b_c.size(0) == N,
                "cutlass_linear_gelu: bias size must match weight N-dim");

    auto y = at::empty({M, N}, x_c.options());

    // CUTLASS expects strides. With LayoutB=ColumnMajor + B as [N, K] row-major,
    // the leading dimension is K (stride of one "column").
    const int lda = K;
    const int ldb = K;
    const int ldc = N;

    typename Gemm::Arguments args(
        {M, N, K},                                                       // problem size
        {reinterpret_cast<const cutlass::half_t*>(x_c.data_ptr()), lda}, // A
        {reinterpret_cast<const cutlass::half_t*>(w_c.data_ptr()), ldb}, // B (W treated as col-major)
        {reinterpret_cast<const cutlass::half_t*>(b_c.data_ptr()), 0},   // C: broadcast bias [N] over M rows
        {reinterpret_cast<cutlass::half_t*>(y.data_ptr()), ldc},         // D (output)
        {ElementCompute(1.0f), ElementCompute(1.0f)});                   // alpha, beta — beta=1 so bias is added

    Gemm gemm_op;
    cutlass::Status status = gemm_op.can_implement(args);
    TORCH_CHECK(status == cutlass::Status::kSuccess,
                "cutlass_linear_gelu: Gemm::can_implement failed (incompatible shape/alignment)");

    auto stream = at::cuda::getCurrentCUDAStream();
    status = gemm_op(args, /*workspace=*/nullptr, stream);
    TORCH_CHECK(status == cutlass::Status::kSuccess,
                "cutlass_linear_gelu: Gemm() launch failed");
    return y;
}

TORCH_LIBRARY_FRAGMENT(tnd_paged, m) {
    m.def("cutlass_linear_gelu(Tensor x, Tensor weight, Tensor bias) -> Tensor");
}
TORCH_LIBRARY_IMPL(tnd_paged, CUDA, m) {
    m.impl("cutlass_linear_gelu", &cutlass_linear_gelu);
}

}  // namespace tnd
