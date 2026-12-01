// CUTLASS-2: fused Linear + bias + residual.
//
// Math: y = x @ W^T + bias + residual    (LayerNorm runs separately afterwards)
//   x:        [M, K] fp16
//   W:        [N, K] fp16
//   bias:     [N]    fp16
//   residual: [M, N] fp16
//   y:        [M, N] fp16
//
// Used by BertSelfOutput (K=N=768) and BertOutput (K=3072, N=768). Replaces
// the cuBLAS Linear+bias half of the current Frame B Phase 2 path; the
// `fused_add_layernorm` Triton kernel is replaced by a residual-free
// LayerNorm-only Triton kernel (since residual is now folded into this GEMM).
//
// Z-scratch approach: CUTLASS's `LinearCombinationBiasElementwise` epilogue
// has `kStoreZ = true` hardcoded — it always stores the intermediate
// `Z = AB + bias_broadcast` to `ptr_D` before producing the final
// `T = Identity(Z) + residual_source` at `ptr_Tensor`. We allocate a scratch
// `[M, N]` tensor for Z and discard it on return. This costs one extra [M, N]
// HBM write (vs the cuBLAS path's separate dense_out write), so the net win
// must come from (a) CUTLASS-vs-cuBLAS GEMM speedup and (b) the residual-read
// saving in the downstream LayerNorm (it no longer needs to add residual).
#include <torch/library.h>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>

#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm_universal_with_broadcast.h"
#include "cutlass/epilogue/thread/linear_combination_bias_elementwise.h"
#include "cutlass/epilogue/thread/activation.h"
#include "cutlass/layout/matrix.h"

namespace tnd {

namespace {

using ElementInputA  = cutlass::half_t;
using ElementInputB  = cutlass::half_t;
using ElementOutput  = cutlass::half_t;
using ElementAccum   = float;
using ElementCompute = float;

using LayoutA = cutlass::layout::RowMajor;            // x: [M, K]
using LayoutB = cutlass::layout::ColumnMajor;         // W treated as col-major to get x @ W^T
using LayoutC = cutlass::layout::RowMajor;            // residual + outputs

// LinearCombinationBiasElementwise template:
//   <ElementC_, ElementAccum_, ElementCompute_, ElementZ_, ElementT_,
//    ElementsPerAccess, ElementwiseOp_, BinaryOp_, StoreT_, ElementVector_>
//
// Computes:
//   Z = alpha * AB + bias_broadcast               (stored to ptr_D)
//   T = activation(Z) [BinaryOp] (beta * source)  (stored to ptr_Tensor)
//
// With Identity + plus + beta=1:  T = Z + source = AB + bias + residual.
using EpilogueOp = cutlass::epilogue::thread::LinearCombinationBiasElementwise<
    ElementOutput,                                       // ElementC_ (== Z output type)
    ElementAccum,                                        // ElementAccumulator_
    ElementCompute,                                      // ElementCompute_
    ElementOutput,                                       // ElementZ_
    ElementOutput,                                       // ElementT_
    /* ElementsPerAccess */ 8,
    cutlass::epilogue::thread::Identity<ElementCompute>, // ElementwiseOp_
    cutlass::plus<ElementCompute>,                       // BinaryOp_
    /* StoreT_ */ true,
    ElementOutput                                        // ElementVector_ (bias dtype)
>;

using Gemm = cutlass::gemm::device::GemmUniversalWithBroadcast<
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


at::Tensor cutlass_linear_bias_residual(
    const at::Tensor& x,         // [M, K] fp16 cuda
    const at::Tensor& weight,    // [N, K] fp16 cuda
    const at::Tensor& bias,      // [N]   fp16 cuda
    const at::Tensor& residual)  // [M, N] fp16 cuda
{
    TORCH_CHECK(x.is_cuda() && weight.is_cuda() && bias.is_cuda() && residual.is_cuda(),
                "cutlass_linear_bias_residual: all inputs must be CUDA");
    TORCH_CHECK(x.scalar_type() == at::kHalf && weight.scalar_type() == at::kHalf &&
                bias.scalar_type() == at::kHalf && residual.scalar_type() == at::kHalf,
                "all inputs must be fp16");
    TORCH_CHECK(x.dim() == 2, "x must be 2D [M, K]");
    TORCH_CHECK(weight.dim() == 2, "weight must be 2D [N, K]");
    TORCH_CHECK(bias.dim() == 1, "bias must be 1D [N]");
    TORCH_CHECK(residual.dim() == 2, "residual must be 2D [M, N]");

    const auto x_c = x.contiguous();
    const auto w_c = weight.contiguous();
    const auto b_c = bias.contiguous();
    const auto r_c = residual.contiguous();

    const int M = static_cast<int>(x_c.size(0));
    const int K = static_cast<int>(x_c.size(1));
    const int N = static_cast<int>(w_c.size(0));
    TORCH_CHECK(w_c.size(1) == K, "weight K-dim must match x K-dim");
    TORCH_CHECK(b_c.size(0) == N, "bias size must match weight N-dim");
    TORCH_CHECK(r_c.size(0) == M && r_c.size(1) == N, "residual must be [M, N]");

    // T = final output (AB + bias + residual).
    auto y = at::empty({M, N}, x_c.options());
    // Z = AB + bias_broadcast intermediate; kStoreZ=true forces this write
    // even though we only care about T. The scratch tensor is freed when this
    // function returns.
    auto z_scratch = at::empty({M, N}, x_c.options());

    const int lda = K;
    const int ldb = K;
    const int ldc = N;
    const int ldd = N;
    const int ldr = 0;  // bias is broadcast over M rows -> 0 stride.
    const int ldt = N;

    // ptr_Vector (bias broadcast) is `void *` non-const in the Arguments
    // constructor — drop const here. CUTLASS does not write to it.
    auto* bias_nonconst = const_cast<cutlass::half_t*>(
        reinterpret_cast<const cutlass::half_t*>(b_c.data_ptr()));

    typename Gemm::Arguments args(
        cutlass::gemm::GemmUniversalMode::kGemm,
        {M, N, K},
        /* batch_count */ 1,
        {ElementCompute(1.0f), ElementCompute(1.0f)},                       // {alpha, beta}
        reinterpret_cast<const cutlass::half_t*>(x_c.data_ptr()),           // ptr_A
        reinterpret_cast<const cutlass::half_t*>(w_c.data_ptr()),           // ptr_B
        reinterpret_cast<const cutlass::half_t*>(r_c.data_ptr()),           // ptr_C = residual (source for T)
        reinterpret_cast<cutlass::half_t*>(z_scratch.data_ptr()),           // ptr_D = Z scratch
        bias_nonconst,                                                      // ptr_Vector = bias broadcast
        reinterpret_cast<cutlass::half_t*>(y.data_ptr()),                   // ptr_Tensor = T final
        /* batch_stride_A */ 0,
        /* batch_stride_B */ 0,
        /* batch_stride_C */ 0,
        /* batch_stride_D */ 0,
        /* batch_stride_Vector */ 0,
        /* batch_stride_Tensor */ 0,
        lda, ldb, ldc, ldd, ldr, ldt);

    Gemm gemm_op;
    cutlass::Status status = gemm_op.can_implement(args);
    TORCH_CHECK(status == cutlass::Status::kSuccess,
                "cutlass_linear_bias_residual: can_implement failed");

    auto stream = at::cuda::getCurrentCUDAStream();
    status = gemm_op(args, /*workspace=*/nullptr, stream);
    TORCH_CHECK(status == cutlass::Status::kSuccess,
                "cutlass_linear_bias_residual: gemm launch failed");
    return y;
}

TORCH_LIBRARY_FRAGMENT(tnd_paged, m) {
    m.def("cutlass_linear_bias_residual(Tensor x, Tensor weight, Tensor bias, Tensor residual) -> Tensor");
}
TORCH_LIBRARY_IMPL(tnd_paged, CUDA, m) {
    m.impl("cutlass_linear_bias_residual", &cutlass_linear_bias_residual);
}

}  // namespace tnd
