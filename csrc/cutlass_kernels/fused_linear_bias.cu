// CUTLASS-3: fused Linear + bias kernel (no activation).
//
// Math: y = x @ W^T + bias
//   x:    [M, K] fp16  (M = num_tokens = B*S)
//   W:    [N, K] fp16  (nn.Linear.weight)
//   bias: [N]   fp16
//   y:    [M, N] fp16
//
// Same template + tile config as CUTLASS-1 (fused_linear_gelu.cu) — the only
// difference is `LinearCombination` (identity activation) instead of
// `LinearCombinationGELU`. Bias is broadcast via stride-0 C, same pattern as
// CUTLASS-1.
//
// Primary use: packed QKV projection in `BertSelfAttention` — 3 separate
// 768->768 cuBLAS GEMMs are replaced by 1 fused 768->2304 CUTLASS GEMM.
// CUTLASS-1 demonstrated CUTLASS beats cuBLAS at FFN-intermediate shapes
// (1.83-1.96x at small M, 1.38x at large M); this kernel tests whether
// that win extends to the QKV shape (K=768, N=2304).
//
// Also reusable for BertSelfOutput / BertOutput's "Linear+bias" portion,
// with residual+LN handled by the existing Triton `fused_add_layernorm`.
#include <torch/library.h>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>

#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/layout/matrix.h"

namespace tnd {

namespace {

using ElementInputA  = cutlass::half_t;
using ElementInputB  = cutlass::half_t;
using ElementOutput  = cutlass::half_t;
using ElementAccum   = float;
using ElementCompute = float;

using LayoutA = cutlass::layout::RowMajor;            // x: [M, K]
using LayoutB = cutlass::layout::ColumnMajor;         // W [N,K] row-major == W^T [K,N] col-major
using LayoutC = cutlass::layout::RowMajor;

using EpilogueOp = cutlass::epilogue::thread::LinearCombination<
    ElementOutput,
    /* ElementsPerAccess */ 8,
    ElementAccum,
    ElementCompute>;

using Gemm = cutlass::gemm::device::Gemm<
    ElementInputA, LayoutA,
    ElementInputB, LayoutB,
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


at::Tensor cutlass_linear_bias(
    const at::Tensor& x,        // [M, K] fp16 cuda
    const at::Tensor& weight,   // [N, K] fp16 cuda
    const at::Tensor& bias)     // [N]   fp16 cuda
{
    TORCH_CHECK(x.is_cuda() && weight.is_cuda() && bias.is_cuda(),
                "cutlass_linear_bias: all inputs must be CUDA");
    TORCH_CHECK(x.scalar_type() == at::kHalf, "x must be fp16");
    TORCH_CHECK(weight.scalar_type() == at::kHalf, "weight must be fp16");
    TORCH_CHECK(bias.scalar_type() == at::kHalf, "bias must be fp16");
    TORCH_CHECK(x.dim() == 2, "x must be 2D");
    TORCH_CHECK(weight.dim() == 2, "weight must be 2D");
    TORCH_CHECK(bias.dim() == 1, "bias must be 1D");

    const auto x_c = x.contiguous();
    const auto w_c = weight.contiguous();
    const auto b_c = bias.contiguous();

    const int M = static_cast<int>(x_c.size(0));
    const int K = static_cast<int>(x_c.size(1));
    const int N = static_cast<int>(w_c.size(0));
    TORCH_CHECK(w_c.size(1) == K, "weight K-dim must match x K-dim");
    TORCH_CHECK(b_c.size(0) == N, "bias size must match weight N-dim");

    auto y = at::empty({M, N}, x_c.options());

    const int lda = K;
    const int ldb = K;
    const int ldc = N;

    typename Gemm::Arguments args(
        {M, N, K},
        {reinterpret_cast<const cutlass::half_t*>(x_c.data_ptr()), lda},
        {reinterpret_cast<const cutlass::half_t*>(w_c.data_ptr()), ldb},
        {reinterpret_cast<const cutlass::half_t*>(b_c.data_ptr()), 0},  // C: bias broadcast (ldc=0 over M rows)
        {reinterpret_cast<cutlass::half_t*>(y.data_ptr()), ldc},
        {ElementCompute(1.0f), ElementCompute(1.0f)});                  // alpha, beta — beta=1 adds bias

    Gemm gemm_op;
    cutlass::Status status = gemm_op.can_implement(args);
    TORCH_CHECK(status == cutlass::Status::kSuccess,
                "cutlass_linear_bias: Gemm::can_implement failed (incompatible shape/alignment)");

    auto stream = at::cuda::getCurrentCUDAStream();
    status = gemm_op(args, /*workspace=*/nullptr, stream);
    TORCH_CHECK(status == cutlass::Status::kSuccess,
                "cutlass_linear_bias: Gemm() launch failed");
    return y;
}

TORCH_LIBRARY_FRAGMENT(tnd_paged, m) {
    m.def("cutlass_linear_bias(Tensor x, Tensor weight, Tensor bias) -> Tensor");
}
TORCH_LIBRARY_IMPL(tnd_paged, CUDA, m) {
    m.impl("cutlass_linear_bias", &cutlass_linear_bias);
}

}  // namespace tnd
