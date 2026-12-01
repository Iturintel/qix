// CUTLASS-2-NoZ: fused Linear+bias+residual without the Z-scratch HBM write.
//
// Math: y = x @ W^T + bias + residual    (same as cutlass_linear_bias_residual)
//   x:        [M, K] fp16
//   W:        [N, K] fp16
//   bias:     [N]    fp16
//   residual: [M, N] fp16
//   y:        [M, N] fp16
//
// Difference from `cutlass_linear_bias_residual` (v29): swaps the stock
// `LinearCombinationBiasElementwise` epilogue (kStoreZ=true) for our custom
// `LinearCombinationBiasElementwiseNoStoreZ` (kStoreZ=false). The kernel
// computes Z=AB+bias_broadcast in registers and writes only the final
// T=Z+residual to HBM — no [M,N] scratch tensor allocated, no extra HBM
// write per call.
//
// Hypothesis test: the v29 standalone-vs-e2e gap (1.89x microbench → 1.6%
// e2e) is dominated by the Z-scratch HBM cost. With kStoreZ=false this
// gap should close to ~3-4% e2e (back-of-envelope: Z-scratch wrote
// M*N*2 bytes/call across 12 sites/forward = ~6 MB at M=4096, eating
// ~20-30us of L4 HBM bandwidth per call).
#include <torch/library.h>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>

#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm_universal_with_broadcast.h"
#include "cutlass/epilogue/thread/activation.h"
#include "cutlass/layout/matrix.h"

#include "epilogue/linear_combination_bias_elementwise_no_store_z.h"

namespace tnd {

namespace {

using ElementInputA  = cutlass::half_t;
using ElementInputB  = cutlass::half_t;
using ElementOutput  = cutlass::half_t;
using ElementAccum   = float;
using ElementCompute = float;

using LayoutA = cutlass::layout::RowMajor;
using LayoutB = cutlass::layout::ColumnMajor;
using LayoutC = cutlass::layout::RowMajor;

// Same template parameters as the stock class, but kStoreZ=false (via our
// subclass) so the kernel's destination_iterator.store(frag_Z) is elided.
using EpilogueOp = tnd::LinearCombinationBiasElementwiseNoStoreZ<
    ElementOutput,
    ElementAccum,
    ElementCompute,
    ElementOutput,
    ElementOutput,
    /* ElementsPerAccess */ 8,
    cutlass::epilogue::thread::Identity<ElementCompute>,
    cutlass::plus<ElementCompute>,
    /* StoreT_ */ true,
    ElementOutput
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


at::Tensor cutlass_linear_bias_residual_no_z(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& bias,
    const at::Tensor& residual)
{
    TORCH_CHECK(x.is_cuda() && weight.is_cuda() && bias.is_cuda() && residual.is_cuda(),
                "cutlass_linear_bias_residual_no_z: all inputs must be CUDA");
    TORCH_CHECK(x.scalar_type() == at::kHalf && weight.scalar_type() == at::kHalf &&
                bias.scalar_type() == at::kHalf && residual.scalar_type() == at::kHalf,
                "all inputs must be fp16");
    TORCH_CHECK(x.dim() == 2, "x must be 2D");
    TORCH_CHECK(weight.dim() == 2, "weight must be 2D");
    TORCH_CHECK(bias.dim() == 1, "bias must be 1D");
    TORCH_CHECK(residual.dim() == 2, "residual must be 2D");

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

    auto y = at::empty({M, N}, x_c.options());

    const int lda = K;
    const int ldb = K;
    const int ldc = N;
    const int ldd = N;
    const int ldr = 0;  // bias broadcast
    const int ldt = N;

    auto* bias_nonconst = const_cast<cutlass::half_t*>(
        reinterpret_cast<const cutlass::half_t*>(b_c.data_ptr()));

    // ptr_D is required by the Arguments struct but the kernel never stores
    // through it when kStoreZ=false. Pass the output's data_ptr to avoid
    // any pointer-arithmetic edge cases on nullptr while costing nothing
    // (no writes happen through this pointer in the no-Z path).
    typename Gemm::Arguments args(
        cutlass::gemm::GemmUniversalMode::kGemm,
        {M, N, K},
        /* batch_count */ 1,
        {ElementCompute(1.0f), ElementCompute(1.0f)},
        reinterpret_cast<const cutlass::half_t*>(x_c.data_ptr()),       // ptr_A
        reinterpret_cast<const cutlass::half_t*>(w_c.data_ptr()),       // ptr_B
        reinterpret_cast<const cutlass::half_t*>(r_c.data_ptr()),       // ptr_C (residual source)
        reinterpret_cast<cutlass::half_t*>(y.data_ptr()),               // ptr_D (Z output -- elided by kStoreZ=false)
        bias_nonconst,                                                  // ptr_Vector (bias broadcast)
        reinterpret_cast<cutlass::half_t*>(y.data_ptr()),               // ptr_Tensor (T final output)
        0, 0, 0, 0, 0, 0,
        lda, ldb, ldc, ldd, ldr, ldt);

    Gemm gemm_op;
    cutlass::Status status = gemm_op.can_implement(args);
    TORCH_CHECK(status == cutlass::Status::kSuccess,
                "cutlass_linear_bias_residual_no_z: can_implement failed");

    auto stream = at::cuda::getCurrentCUDAStream();
    status = gemm_op(args, /*workspace=*/nullptr, stream);
    TORCH_CHECK(status == cutlass::Status::kSuccess,
                "cutlass_linear_bias_residual_no_z: gemm launch failed");
    return y;
}

TORCH_LIBRARY_FRAGMENT(tnd_paged, m) {
    m.def("cutlass_linear_bias_residual_no_z(Tensor x, Tensor weight, Tensor bias, Tensor residual) -> Tensor");
}
TORCH_LIBRARY_IMPL(tnd_paged, CUDA, m) {
    m.impl("cutlass_linear_bias_residual_no_z", &cutlass_linear_bias_residual_no_z);
}

}  // namespace tnd
