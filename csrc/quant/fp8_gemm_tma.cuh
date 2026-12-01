// ============================================================================
// FP8 W8A8 GEMM on TMA tensor cores, ONE SOURCE for Hopper and Blackwell.
//
//   D[M,N] = a_scale[M] * w_scale[N] * (A_fp8[M,K] @ W_fp8[N,K]^T) + bias[N]
//
// Two thin translation units include this header and pick the GPU generation:
//
//   fp8_gemm_sm90.cu   cutlass::arch::Sm90,  WGMMA,   built for sm_90a
//                      (csrc/quant/sm90/CMakeLists.txt)
//   fp8_gemm_sm100.cu  cutlass::arch::Sm100, tcgen05, built for sm_100f
//                      (csrc/quant/sm100/CMakeLists.txt)
//
// Before 2026-11-13 each TU carried its own copy of everything below: 158 of the
// Hopper file's 192 code lines were identical to the Blackwell file. The Hopper
// copy stayed on CUTLASS v3.5.1 while the Blackwell copy moved to 4.x, so the
// build needed two CUTLASS versions.
// (docs/adrs/) decided one source per kernel. Both TUs now compile against the
// same CUTLASS 4.x checkout.
//
// What a TU chooses, and nothing else:
//   * Arch           -- the builders' architecture tag (Sm90 or Sm100).
//   * TileShape      -- the MMA tile the builders take.
//   * ClusterShape   -- the thread-block cluster.
//   * KernelSchedule -- the mainloop schedule.
//   * EpilogueSchedule -- the epilogue schedule.
//   * CtaTileShape   -- the tile ONE CTA's epilogue visits. Equal to TileShape
//                       except on a Blackwell 2-SM schedule, where the pair of
//                       CTAs splits the MMA tile's M.
//
// The epilogue visitor tree (EVT) is the same for every generation. The
// Sm90*-named fusion nodes name the visitor generation, not the target GPU:
// CUTLASS's SM100 collective epilogue consumes the same nodes, and vLLM's
// Blackwell scaled_mm builds from them too.
//
// Everything here sits in an unnamed namespace on purpose. Each TU gets its own
// copy, so two TUs built for two different GPU targets never share a symbol the
// linker could merge.
//
// No <torch/extension.h>: nothing here touches a torch type. The torch op
// wrapper lives in csrc/torch_bindings.cpp. Including torch pulls in Python.h,
// which these object libraries have no include path for.
// ============================================================================
#pragma once

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/numeric_types.h"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/epilogue/fusion/operations.hpp"
#include "cutlass/epilogue/fusion/sm90_callbacks_tma_warpspecialized.hpp"
#include "cutlass/kernel_hardware_info.h"
#include "cutlass/util/packed_stride.hpp"

#include "csrc/quant/cutlass_hw_info.cuh"

namespace {
namespace fp8_tma {

using ElementAB = cutlass::float_e4m3_t;
using ElementAcc = float;
using ElementScale = float;
using ElementBias = float;

// Alignment in ELEMENTS: a 128-bit access divided by the element width. A
// literal 128 here once asked for 128-element alignment and blew the builders'
// static asserts.
constexpr int AlignmentAB = 128 / cutlass::sizeof_bits<ElementAB>::value;

// Broadcast strides. a_scale is per-token: a column vector varying along M.
// w_scale and bias are per-channel: row vectors varying along N.
// Sm90ColBroadcast asserts take<0,2>(Stride) == Stride<_1,_0>;
// Sm90RowBroadcast asserts Stride<_0,_1>.
using StrideCol = cute::Stride<cute::_1, cute::_0, cute::_0>;
using StrideRow = cute::Stride<cute::_0, cute::_1, cute::_0>;

// ----------------------------------------------------------------------------
// One GEMM configuration with the fused per-token x per-channel scale + bias
// epilogue.
// ----------------------------------------------------------------------------
template <class Arch, class ElementD, class TileShape, class ClusterShape,
          class KernelSchedule, class EpilogueSchedule,
          class CtaTileShape = TileShape>
struct Fp8GemmTma {
  static constexpr int AlignmentD = 128 / cutlass::sizeof_bits<ElementD>::value;

  // EVT: D = a_scale[M] * (w_scale[N] * acc) + bias[N]
  //
  // CUTLASS 4.x spelling of the broadcast nodes:
  //   Sm90ColBroadcast<Stages, CtaTileShapeMNK, ElementInput, ElementCompute,
  //                    StrideMNL, Alignment, EnableNullptr>
  // v3.5.1 had no ElementCompute slot. Leaving it out under 4.x moves the stride
  // into the ElementCompute slot and CUTLASS then tries to build
  // NumericConverter<Stride<_1,_0,_0>, float>. ElementCompute
  // is fp32 for all three nodes: the scales and the bias arrive fp32 and are
  // applied in fp32.
  //
  // The nodes take the CTA tile, not the MMA tile. On a 2-SM schedule one CTA's
  // epilogue visits an M/2-tall block.
  using ScaleA = cutlass::epilogue::fusion::Sm90ColBroadcast<
      0, CtaTileShape, ElementScale, ElementAcc, StrideCol>;
  using ScaleB = cutlass::epilogue::fusion::Sm90RowBroadcast<
      0, CtaTileShape, ElementScale, ElementAcc, StrideRow>;
  using Bias = cutlass::epilogue::fusion::Sm90RowBroadcast<
      0, CtaTileShape, ElementBias, ElementAcc, StrideRow>;

  using Compute0 = cutlass::epilogue::fusion::Sm90Compute<
      cutlass::multiplies, ElementAcc, ElementAcc,
      cutlass::FloatRoundStyle::round_to_nearest>;
  using EVTCompute0 = cutlass::epilogue::fusion::Sm90EVT<
      Compute0, ScaleB, cutlass::epilogue::fusion::Sm90AccFetch>;

  using Compute1 = cutlass::epilogue::fusion::Sm90Compute<
      cutlass::multiply_add, ElementD, ElementAcc,
      cutlass::FloatRoundStyle::round_to_nearest>;
  using EVTCompute = cutlass::epilogue::fusion::Sm90EVT<
      Compute1, ScaleA, EVTCompute0, Bias>;

  // ElementC = void. The tree has no source-fetch node, so there is no C tensor
  // to read. Naming ElementD here would make the epilogue TMA-load the
  // uninitialised output buffer every tile for a value nothing uses.
  using CollectiveEpilogue =
      typename cutlass::epilogue::collective::CollectiveBuilder<
          Arch, cutlass::arch::OpClassTensorOp,
          TileShape, ClusterShape,
          cutlass::epilogue::collective::EpilogueTileAuto,
          ElementAcc, ElementAcc,
          void, cutlass::layout::RowMajor, AlignmentD,
          ElementD, cutlass::layout::RowMajor, AlignmentD,
          EpilogueSchedule, EVTCompute>::CollectiveOp;

  // Mainloop: TMA loads of A and B, then the generation's MMA. Built AFTER the
  // epilogue so its stage count comes out of the shared memory the epilogue
  // left. Plain StageCountAuto ignores the epilogue and over-subscribes shared
  // memory at this tile size.
  using CollectiveMainloop =
      typename cutlass::gemm::collective::CollectiveBuilder<
          Arch, cutlass::arch::OpClassTensorOp,
          ElementAB, cutlass::layout::RowMajor, AlignmentAB,
          ElementAB, cutlass::layout::ColumnMajor, AlignmentAB,
          ElementAcc, TileShape, ClusterShape,
          cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
              sizeof(typename CollectiveEpilogue::SharedStorage))>,
          KernelSchedule>::CollectiveOp;

  // TileScheduler defaulted (void): the selector picks the persistent
  // scheduler for these warp-specialized kernels.
  using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
      cute::Shape<int, int, int, int>,
      CollectiveMainloop, CollectiveEpilogue>;

  using Op = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
};

// SM count for the persistent scheduler: csrc/quant/cutlass_hw_info.cuh (shared
// with the grouped expert GEMM).
using tnd_cutlass_hw::sm_count_for_current_device;

// ----------------------------------------------------------------------------
// Workspace: one buffer per host thread, grown on demand.
// ----------------------------------------------------------------------------
inline void* get_workspace(size_t n, const char* tag) {
  thread_local void* p = nullptr;
  thread_local size_t cap = 0;
  if (n > cap) {
    if (p) {
      cudaFree(p);
      p = nullptr;
      cap = 0;
    }
    if (cudaMalloc(&p, n) != cudaSuccess) {
      p = nullptr;
      throw std::runtime_error(std::string(tag) + " workspace cudaMalloc failed");
    }
    cap = n;
  }
  return p;
}

// ----------------------------------------------------------------------------
// Host launcher for ONE configuration.
//   a_fp8[M,K] e4m3 row-major
//   w_fp8[N,K] e4m3 row-major (== B[K,N] column-major)
//   a_scale[M] fp32, w_scale[N] fp32, bias[N] fp32 (zeros when no bias)
//   d_ptr[M,N] row-major, cutlass::half_t or cutlass::bfloat16_t
//
// Returns kSuccess when the kernel ran. When can_implement() rejects the
// problem and reject_is_fatal is false, it returns that status having launched
// nothing and written nothing, so the caller may try another configuration.
// Every other failure prints and throws. `tag` names the TU in those messages.
//
// A `run` failure is never retried on another configuration: the launch itself
// was refused or failed, and the output buffer may already be written.
// ----------------------------------------------------------------------------
template <class G, class ElementD_cutlass>
cutlass::Status launch_config(const uint8_t* a_fp8, const uint8_t* w_fp8,
                              const float* a_scale, const float* w_scale,
                              const float* bias_f32, ElementD_cutlass* d_ptr,
                              int64_t M, int64_t N, int64_t K,
                              cudaStream_t stream, const char* tag,
                              bool reject_is_fatal) {
  using GemmKernel = typename G::GemmKernel;

  // make_cute_packed_stride takes cute::Shape<int,int,int>. int64_t extents or
  // a static Int<1> batch are a deduction failure, not a narrowing warning.
  const int m = static_cast<int>(M);
  const int n = static_cast<int>(N);
  const int k = static_cast<int>(K);

  cute::Shape<int, int, int, int> prob_shape{m, n, k, 1};

  // The strides live on the kernel, not on the device adapter.
  using StrideA = typename GemmKernel::StrideA;
  using StrideB = typename GemmKernel::StrideB;
  using StrideC = typename GemmKernel::StrideC;
  using StrideD = typename GemmKernel::StrideD;

  StrideA a_stride =
      cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(m, k, 1));
  StrideB b_stride =
      cutlass::make_cute_packed_stride(StrideB{}, cute::make_shape(n, k, 1));
  StrideD d_stride =
      cutlass::make_cute_packed_stride(StrideD{}, cute::make_shape(m, n, 1));

  auto a_ptr = reinterpret_cast<const ElementAB*>(a_fp8);
  auto b_ptr = reinterpret_cast<const ElementAB*>(w_fp8);

  typename GemmKernel::MainloopArguments mainloop_args{
      a_ptr, a_stride, b_ptr, b_stride};

  // Sm90EVT<NodeOp, ChildOps...>::Arguments is
  // cute::tuple<ChildOps::Arguments..., NodeOp::Arguments>: children first, node
  // last. Each broadcast's Arguments is {ptr, null_default, stride}. The strides
  // are fully static, so `{}` is the whole value.
  typename G::EVTCompute::Arguments fusion_args{
      {a_scale, ElementScale(0), {}},            // ScaleA (per-token)
      {{w_scale, ElementScale(0), {}}, {}, {}},  // w_scale * acc
      {bias_f32, ElementBias(0), {}},            // Bias (per-channel)
      {}                                         // multiply_add
  };

  // ElementC is void, so ptr_C is `void const*` and dC is unused.
  typename GemmKernel::EpilogueArguments epilogue_args{
      fusion_args, nullptr, StrideC{}, d_ptr, d_stride};

  cutlass::KernelHardwareInfo hw_info;
  hw_info.sm_count = sm_count_for_current_device(&hw_info.device_id);

  typename G::Op::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm,
      prob_shape,
      mainloop_args,
      epilogue_args,
      hw_info,
      {}  // TileSchedulerArguments
  };

  typename G::Op gemm_op;
  cutlass::Status status = gemm_op.can_implement(args);
  if (status != cutlass::Status::kSuccess) {
    if (!reject_is_fatal) return status;
    std::fprintf(stderr,
                 "[tnd %s] can_implement failed: %s (M=%lld N=%lld K=%lld)\n",
                 tag, cutlassGetStatusString(status), (long long)M,
                 (long long)N, (long long)K);
    throw std::runtime_error(std::string(tag) +
                             ": CUTLASS cannot implement this FP8 GEMM problem");
  }

  size_t ws = gemm_op.get_workspace_size(args);
  void* wsp = ws ? get_workspace(ws, tag) : nullptr;
  status = gemm_op.run(args, wsp, stream);
  if (status != cutlass::Status::kSuccess) {
    std::fprintf(stderr, "[tnd %s] launch failed: %s\n", tag,
                 cutlassGetStatusString(status));
    throw std::runtime_error(std::string(tag) + ": FP8 GEMM launch failed");
  }
  return cutlass::Status::kSuccess;
}

}  // namespace fp8_tma
}  // namespace
