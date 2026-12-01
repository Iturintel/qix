// Custom CUTLASS epilogue: LinearCombinationBiasElementwise variant with
// `kStoreZ = false`. The stock class in
// `cutlass/epilogue/thread/linear_combination_bias_elementwise.h` hardcodes
// `kStoreZ = true`, forcing the kernel to write the intermediate
// `Z = AB + bias_broadcast` to a scratch [M, N] tensor in HBM even when only
// the final `T = activation(Z) + residual` output is needed.
//
// This subclass inherits everything (Params, operator() overloads, type
// aliases) and shadows `kStoreZ = false`. The `EpilogueWithBroadcast` kernel
// dispatches on `OutputOp::kStoreZ` (see
// `cutlass/epilogue/threadblock/epilogue_with_broadcast.h` line 633), so the
// flip is sufficient: the Z store call is compiled out, frag_Z is computed in
// registers and discarded.
//
// Used by `csrc/cutlass_kernels/fused_linear_bias_residual_no_z.cu` to drop
// the Z-scratch HBM write entirely — the main remaining gap between
// CUTLASS-2's standalone win (1.89x) and its e2e gain (~1.6%).
#pragma once

#include "cutlass/epilogue/thread/linear_combination_bias_elementwise.h"

namespace tnd {

template <
    typename ElementC_,
    typename ElementAccumulator_,
    typename ElementCompute_,
    typename ElementZ_,
    typename ElementT_,
    int ElementsPerAccess,
    typename ElementwiseOp_ = cutlass::epilogue::thread::Identity<ElementCompute_>,
    typename BinaryOp_ = cutlass::plus<ElementCompute_>,
    bool StoreT_ = true,
    typename ElementVector_ = ElementC_>
class LinearCombinationBiasElementwiseNoStoreZ
    : public cutlass::epilogue::thread::LinearCombinationBiasElementwise<
          ElementC_, ElementAccumulator_, ElementCompute_, ElementZ_,
          ElementT_, ElementsPerAccess, ElementwiseOp_, BinaryOp_, StoreT_,
          ElementVector_> {
public:
    using Base = cutlass::epilogue::thread::LinearCombinationBiasElementwise<
        ElementC_, ElementAccumulator_, ElementCompute_, ElementZ_,
        ElementT_, ElementsPerAccess, ElementwiseOp_, BinaryOp_, StoreT_,
        ElementVector_>;

    // Inherit every base constructor (Params-based and otherwise) so this
    // class is drop-in constructible where the base is.
    using Base::Base;

    // Shadow: skip the Z store. The kernel reads OutputOp::kStoreZ at
    // compile time and elides the `destination_iterator.store(frag_Z)` call
    // entirely when this is false.
    static bool const kStoreZ = false;
};

}  // namespace tnd
