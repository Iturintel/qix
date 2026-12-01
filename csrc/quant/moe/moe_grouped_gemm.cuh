// ============================================================================
// Grouped expert GEMM with a narrow weight type, ONE SOURCE for every weight
// element type (plan G2a).
//
//   out[r, :] = x[r, :] @ dequant(w[e])^T   for every row r that offsets give to expert e
//   dequant(w[e])[n, k] = convert<bf16>(w[e][n, k]) * scale[e][k / group][n]
//
// One launch runs every expert's GEMM. The per-expert row counts stay on the
// GPU: a small kernel (fill_group_args) turns `offsets` into CUTLASS's per-group
// problem shapes, pointers and strides, and CUTLASS reads them from device
// memory. There is no host sync, so the call can sit inside a CUDA graph.
//
// The mainloop is TensorRT-LLM's Hopper mixed-input ptr-array collective,
// vendored under trtllm/ (see its README for the source commit and the licence).
// It is the kernel SGLang serves gpt-oss with on sm_90, through FlashInfer's
// cutlass_fused_moe(use_w4_group_scaling=True).
//
// WHY NOT CUTLASS'S OWN. CUTLASS 4.5.0 ships the collective behind its example
// 69, and TND built against it first (33ed83dc). Two of its rules cannot both
// hold for MXFP4: `can_implement` wants the scale group to be a multiple of the
// K tile, and the mainloop asserts K_BLOCK_MAX >= 4, i.e. a K tile of at least
// 64 for a bf16 MMA. A scale every 32 values forces a K tile of 32, and the
// 2026-11-15 /kernel-preflight run failed on exactly that assert
// ("Consider increasing TileShapeK"). The vendored collective fixes the scale
// group at 32 for e2m1 (DefaultWeightScaleGroupSize), splits the K tile into
// 32-wide chunks with one accumulator each, and applies each chunk's scale
// after its MMAs. So the K tile is 128 (its fold-block static_assert) and the
// group stays 32.
//
// What a TU chooses (csrc/quant/moe/moe_gemm_sm90.cu): the weight element
// (cutlass::float_e2m1_t for gpt-oss MXFP4; INT4 is the other element the
// vendored collective implements), the tile, the cluster and the schedules.
//
// The weight is the narrow operand and goes FIRST, paired with its scale, so
// the collective swaps the operands internally: the problem it sees per expert
// is (N, rows, K) and the output comes back as out[rows, N] row-major. The
// scale is MN-major, so it is stored [K/32, N] and stays a raw E8M0 byte --
// nothing converts it at load.
//
// The kernel around the mainloop is CUTLASS's stock GemmUniversal. The
// collective reuses CUTLASS's own dispatch-policy tag, so the stock grouped
// kernel accepts it; TensorRT-LLM's precomputed-scheduler kernel is not
// vendored (trtllm/README.md, "What TND does NOT take").
//
// No torch here; the op wrapper is in csrc/torch_bindings.cpp.
// ============================================================================
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/numeric_types.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/group_array_problem_shape.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"

// The vendored TensorRT-LLM mainloop. Its own include paths start with
// "cutlass_extensions/", so csrc/quant/moe/trtllm/ is on the include path
// (csrc/quant/sm90/CMakeLists.txt).
#include "cutlass_extensions/gemm/collective/collective_builder_mixed_input.hpp"

#include "csrc/quant/cutlass_hw_info.cuh"
#include "csrc/quant/moe/moe_group_args.h"

namespace {
namespace moe_gemm {

using ElementX = cutlass::bfloat16_t;     // activations
using ElementD = cutlass::bfloat16_t;     // output
// One scale per 32 K values, kept as the checkpoint's raw E8M0 byte: the
// collective reads the exponent itself, so the loader only transposes.
using ElementScale = cutlass::float_ue8m0_t;
using ElementAcc = float;

using ProblemShape = cutlass::gemm::GroupProblemShape<cute::Shape<int, int, int>>;

// ----------------------------------------------------------------------------
// One configuration. The layouts are the caller's: x and out row-major, each
// expert's weight [N, K] with K contiguous (CUTLASS "ColumnMajor" B).
// ----------------------------------------------------------------------------
template <class Arch, class ElementW, class TileShape, class ClusterShape,
          class KernelSchedule, class EpilogueSchedule>
struct MoeGroupedGemm {
  using LayoutX = cutlass::layout::RowMajor;
  using LayoutW = cutlass::layout::ColumnMajor;
  using LayoutD = cutlass::layout::RowMajor;
  using LayoutX_T = typename cutlass::layout::LayoutTranspose<LayoutX>::type;
  using LayoutW_T = typename cutlass::layout::LayoutTranspose<LayoutW>::type;
  using LayoutD_T = typename cutlass::layout::LayoutTranspose<LayoutD>::type;

  static constexpr int AlignmentX = 128 / cutlass::sizeof_bits<ElementX>::value;
  static constexpr int AlignmentW = 128 / cutlass::sizeof_bits<ElementW>::value;
  static constexpr int AlignmentD = 128 / cutlass::sizeof_bits<ElementD>::value;
  static constexpr int WeightBits = cutlass::sizeof_bits<ElementW>::value;
  static constexpr int TileK = cute::size<2>(TileShape{});

  // The collective fixes the scale group per weight element: 32 for MXFP4
  // (e2m1), 128 for INT4. The caller passes it as `chunk_size`, and a caller
  // that disagrees with the checkpoint would scale by the wrong exponents, so
  // the launcher checks the value it was given against this one.
  static constexpr int ScaleGroup =
      cutlass::gemm::collective::detail::DefaultWeightScaleGroupSize<ElementW>::value;

  static constexpr int TileM = cute::size<0>(TileShape{});

  // The collective reads its scales in 64 x 128 "fold blocks" (64 weight rows,
  // 128 values of K, 4 scale groups each; see mxfp4_fold_scales_for_sm90 in
  // python/tnd/kernels/moe_gemm.py), so its own static_asserts want the K tile
  // a multiple of 128 and the M tile a multiple of 64. Its can_implement then
  // wants K % 128 == 0 and the weight's N % TileM == 0 at run time: the loader
  // pads gpt-oss's 2880 to 2944 (2026-11-20, 2x H100: unpadded, every shape
  // was refused).
  static_assert(TileK % 128 == 0, "the K tile must be a multiple of 128 (fold blocks)");
  static_assert(TileM % 64 == 0, "the M tile must be a multiple of 64 (fold blocks)");
  static_assert(TileK % ScaleGroup == 0,
                "the K tile must cover whole scale groups (32 for MXFP4)");

  // ElementC = void: out = acc, nothing is read back.
  using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
      Arch, cutlass::arch::OpClassTensorOp, TileShape, ClusterShape,
      cutlass::epilogue::collective::EpilogueTileAuto,
      ElementAcc, ElementAcc,
      void, LayoutD_T*, AlignmentD,
      ElementD, LayoutD_T*, AlignmentD,
      EpilogueSchedule>::CollectiveOp;

  // The narrow weight goes first, paired with its scale: the collective
  // converts it to the activation type in registers, runs the MMAs of one
  // 32-wide chunk into that chunk's accumulator, then applies the chunk's
  // scale (kPostMma). kPreMmaE8M0, its other mode, folds the scale before the
  // MMA and is MXFP4 x FP8 only, so it does not serve bf16 activations.
  using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilderMixedInput<
      Arch, cutlass::arch::OpClassTensorOp,
      cute::tuple<ElementW, ElementScale>, LayoutW_T*, AlignmentW,
      ElementX, LayoutX_T*, AlignmentX,
      ElementAcc, TileShape, ClusterShape,
      cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
          sizeof(typename CollectiveEpilogue::SharedStorage))>,
      KernelSchedule,
      cutlass::gemm::collective::MixedInputScaleMode::kPostMma>::CollectiveOp;

  using GemmKernel =
      cutlass::gemm::kernel::GemmUniversal<ProblemShape, CollectiveMainloop, CollectiveEpilogue>;
  using Op = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

  // Per-group stride types: the builders were given pointer layouts, so the
  // kernel's strides are pointer types; these are the pointees.
  using StrideW = cute::remove_pointer_t<cutlass::detail::TagToStrideB_t<LayoutW*>>;
  using StrideX = cute::remove_pointer_t<cutlass::detail::TagToStrideA_t<LayoutX*>>;
  using StrideD = typename GemmKernel::InternalStrideD;
  using StrideS = typename CollectiveMainloop::StrideScale;
  using UnderlyingShape = typename ProblemShape::UnderlyingProblemShape;
};

// ----------------------------------------------------------------------------
// Scratch: the per-group argument arrays, then CUTLASS's workspace.
// ----------------------------------------------------------------------------
template <class G>
struct GroupArrays {
  // The vendored collective takes its TMA descriptors prebuilt
  // (can_implement refuses null pointers): one 3D descriptor over all experts'
  // weights, which it indexes by the group, and one per expert over that
  // expert's rows of x. build_tma_descriptors writes both on the device.
  cute::TmaDescriptor* desc_w;  // [1]
  cute::TmaDescriptor* desc_x;  // [E]
  typename G::UnderlyingShape* shapes;
  const typename G::CollectiveMainloop::ElementA** ptr_w;  // narrow weight (swapped to operand A)
  const ElementX** ptr_x;
  const ElementScale** ptr_s;
  ElementD** ptr_d;
  typename G::StrideW* stride_w;
  typename G::StrideX* stride_x;
  typename G::StrideS* stride_s;
  typename G::StrideD* stride_d;
};

inline size_t align16(size_t n) { return (n + 15) & ~size_t(15); }
// A TMA descriptor must sit on a 64-byte boundary; the descriptors go first in
// the scratch (a torch allocation, 512-byte aligned) and each region is
// rounded to 128 bytes.
inline size_t align128(size_t n) { return (n + 127) & ~size_t(127); }

template <class G>
size_t group_arrays_bytes(int E) {
  return align128(sizeof(cute::TmaDescriptor)) + align128(sizeof(cute::TmaDescriptor) * E) +
         align16(sizeof(typename G::UnderlyingShape) * E) + 4 * align16(sizeof(void*) * E) +
         align16(sizeof(typename G::StrideW) * E) + align16(sizeof(typename G::StrideX) * E) +
         align16(sizeof(typename G::StrideS) * E) + align16(sizeof(typename G::StrideD) * E);
}

template <class G>
GroupArrays<G> carve(void* base, int E) {
  char* p = static_cast<char*>(base);
  auto take = [&](size_t bytes) {
    char* q = p;
    p += align16(bytes);
    return q;
  };
  GroupArrays<G> a;
  a.desc_w = reinterpret_cast<cute::TmaDescriptor*>(p);
  p += align128(sizeof(cute::TmaDescriptor));
  a.desc_x = reinterpret_cast<cute::TmaDescriptor*>(p);
  p += align128(sizeof(cute::TmaDescriptor) * E);
  a.shapes = reinterpret_cast<typename G::UnderlyingShape*>(take(sizeof(*a.shapes) * E));
  a.ptr_w = reinterpret_cast<decltype(a.ptr_w)>(take(sizeof(void*) * E));
  a.ptr_x = reinterpret_cast<decltype(a.ptr_x)>(take(sizeof(void*) * E));
  a.ptr_s = reinterpret_cast<decltype(a.ptr_s)>(take(sizeof(void*) * E));
  a.ptr_d = reinterpret_cast<decltype(a.ptr_d)>(take(sizeof(void*) * E));
  a.stride_w = reinterpret_cast<decltype(a.stride_w)>(take(sizeof(*a.stride_w) * E));
  a.stride_x = reinterpret_cast<decltype(a.stride_x)>(take(sizeof(*a.stride_x) * E));
  a.stride_s = reinterpret_cast<decltype(a.stride_s)>(take(sizeof(*a.stride_s) * E));
  a.stride_d = reinterpret_cast<decltype(a.stride_d)>(take(sizeof(*a.stride_d) * E));
  return a;
}

// One thread per expert. The strides do not depend on the row count (each is
// fixed by N, K and the group), so the host computes them once and they arrive
// by value; only the shapes and pointers change per call.
template <class G>
__global__ void fill_group_args(GroupArrays<G> a, const int64_t* offsets, int E, int N, int K,
                                int x_row, int group, const uint8_t* w, const ElementX* x,
                                const ElementScale* s, ElementD* out,
                                typename G::StrideW sw, typename G::StrideX sx,
                                typename G::StrideS ss, typename G::StrideD sd) {
  const int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= E) return;
  const tnd::moe::GroupView v =
      tnd::moe::group_view(offsets, e, N, K, G::WeightBits, group, x_row);
  // Swapped problem: (N, rows, K).
  a.shapes[e] = typename G::UnderlyingShape{N, static_cast<int>(v.rows), K};
  a.ptr_w[e] = reinterpret_cast<const typename G::CollectiveMainloop::ElementA*>(w + v.w_byte);
  a.ptr_x[e] = x + v.x_elem;
  a.ptr_s[e] = s + v.scale_elem;
  a.ptr_d[e] = out + v.out_elem;
  a.stride_w[e] = sw;
  a.stride_x[e] = sx;
  a.stride_s[e] = ss;
  a.stride_d[e] = sd;
}

// One warp per expert. Each block copies the collective's template descriptor
// for x into shared memory, points it at this expert's rows and gives it this
// expert's row count, then publishes it with a release fence; block 0 does the
// same for the one weight descriptor, with all E experts as its third mode.
// The templates come from the adapter's Params (built on the host from
// placeholder shapes), so the encoding (element type, box, swizzle) is the one
// the kernel was compiled against. This mirrors CUTLASS's own
// tensormaps_replace_global_tensor_properties for grouped GEMM.
//
// x is [R, x_row] with x_row <= K: the descriptor keeps x's real width, and
// TMA fills the K columns past it with zeros, which meet the zero-padded
// weights. No per-step copy pads x.
template <class G, class TmaA, class TmaB>
__global__ void __launch_bounds__(32)
build_tma_descriptors(GroupArrays<G> a, TmaA tma_w, TmaB tma_x, int E, int N, int K, int x_row,
                      const uint8_t* w) {
  using Mainloop = typename G::CollectiveMainloop;
  using ElemW = typename Mainloop::SwappedElementA;
  using ElemX = typename Mainloop::SwappedElementB;
  constexpr int kRank = 5;
  __shared__ alignas(128) cute::TmaDescriptor smem_desc;
  const int e = blockIdx.x;
  if (e >= E) return;

  if (threadIdx.x == 0) {
    cute::array<uint32_t, kRank> shape = {1, 1, 1, 1, 1};
    cute::array<uint64_t, kRank> stride = {0, 0, 0, 0, 0};
    const int rows = cute::max(1, cute::get<1>(a.shapes[e]));  // a TMA extent is >= 1
    auto tensor_x = cute::make_tensor(
        static_cast<ElemX const*>(nullptr),
        cute::make_layout(cute::make_shape(rows, x_row, cute::Int<1>{}), a.stride_x[e]));
    cute::detail::fill_tma_gmem_shape_stride(tma_x, tensor_x, shape, stride);
    for (uint64_t& st : stride) st = (st * cute::sizeof_bits_v<ElemX>) / 8;
    smem_desc = *tma_x.get_tma_descriptor();
    cute::tma_descriptor_replace_addr_in_shared_mem(smem_desc, a.ptr_x[e]);
    cute::tma_descriptor_replace_dims_strides_in_shared_mem(smem_desc, shape, stride);
  }
  __syncwarp();
  cute::tma_descriptor_cp_fence_release(a.desc_x + e, smem_desc);
  __syncwarp();

  if (e == 0) {
    if (threadIdx.x == 0) {
      cute::array<uint32_t, kRank> shape = {1, 1, 1, 1, 1};
      cute::array<uint64_t, kRank> stride = {0, 0, 0, 0, 0};
      // [E, N, K] weights, K contiguous; the third mode walks the experts. The
      // host encodes a 4-bit operand after recasting it to its TMA element
      // (uint8_t, two values per byte: make_tma_copy_desc's recast), so the
      // extents and strides here are in that element too, and the descriptor
      // matches what the host would have built for the real tensor.
      using TmaW = typename Mainloop::TmaElementA;
      constexpr int kPerTma = cute::sizeof_bits_v<TmaW> / cute::sizeof_bits_v<ElemW>;
      static_assert(kPerTma >= 1 && cute::sizeof_bits_v<TmaW> % cute::sizeof_bits_v<ElemW> == 0,
                    "the TMA element must hold whole weight values");
      const int k_tma = K / kPerTma;
      auto tensor_w = cute::make_tensor(
          static_cast<TmaW const*>(nullptr),
          cute::make_layout(cute::make_shape(N, k_tma, E),
                            cute::make_stride(static_cast<int64_t>(k_tma), cute::Int<1>{},
                                              static_cast<int64_t>(N) * k_tma)));
      cute::detail::fill_tma_gmem_shape_stride(tma_w, tensor_w, shape, stride);
      for (uint64_t& st : stride) st = (st * cute::sizeof_bits_v<TmaW>) / 8;
      smem_desc = *tma_w.get_tma_descriptor();
      cute::tma_descriptor_replace_addr_in_shared_mem(smem_desc, w);
      cute::tma_descriptor_replace_dims_strides_in_shared_mem(smem_desc, shape, stride);
    }
    __syncwarp();
    cute::tma_descriptor_cp_fence_release(a.desc_w, smem_desc);
  }
}

template <class G>
typename G::Op::Arguments make_arguments(const GroupArrays<G>& a, int E, int group) {
  typename G::Op::Arguments args;
  decltype(args.epilogue.thread) fusion;
  fusion.alpha = 1.0f;
  fusion.beta = 0.0f;
  fusion.alpha_ptr = nullptr;
  fusion.beta_ptr = nullptr;
  fusion.alpha_ptr_array = nullptr;
  fusion.beta_ptr_array = nullptr;
  fusion.dAlpha = {cute::_0{}, cute::_0{}, 0};
  fusion.dBeta = {cute::_0{}, cute::_0{}, 0};

  cutlass::KernelHardwareInfo hw;
  hw.sm_count = tnd_cutlass_hw::sm_count_for_current_device(&hw.device_id);

  args = typename G::Op::Arguments{
      cutlass::gemm::GemmUniversalMode::kGrouped,
      {E, a.shapes, nullptr},  // shapes on the device only: no host copy, no sync
      {a.ptr_w, a.stride_w, a.ptr_x, a.stride_x, a.ptr_s, a.stride_s, group, a.desc_w,
       a.desc_x},
      {fusion, nullptr, nullptr, a.ptr_d, a.stride_d},
      hw};
  return args;
}

// ----------------------------------------------------------------------------
// The host plan: built once per (configuration, device, expert count) and kept
// per host thread.
//
// CUTLASS's Params here hold the expert count, the SM count and pointers into
// `scratch` (the per-group arrays, the prebuilt descriptors, the workspace).
// Every per-call value -- the row counts, N, K, x's width, the operand
// addresses -- reaches the kernel through those device arrays, which
// fill_group_args and build_tma_descriptors rewrite on the stream every call;
// the TMA templates in Params are built from placeholder 1x1x1 shapes. So:
//   * can_implement depends only on the expert count and non-null pointers
//     (the host shapes are absent): checked once per plan.
//   * get_workspace_size depends only on the expert count and the SM count:
//     computed once per plan.
//   * initialize() runs once per plan: it is the call that sets the kernel's
//     dynamic shared memory attribute (cudaFuncSetAttribute, a driver call).
//   * after that Params are a pure function of the scratch address. They are
//     reused when the caching allocator hands back the same scratch block, and
//     rebuilt with update() -- to_underlying_arguments only -- when it does not.
//     update() skips initialize_workspace, which writes nothing for this kernel:
//     the collective, the group tile scheduler and the epilogue return
//     kSuccess, and the epilogue's fusion workspace (alpha/beta scalars) is
//     0 bytes. The epilogue's per-SM descriptors in the workspace are written
//     by the kernel itself on every launch.
// The row count never enters Params, so a change of M needs no new plan.
// Thread-local: two host threads driving two GPUs never share a plan, and no
// lock sits on the call path.
// ----------------------------------------------------------------------------
template <class G>
struct Plan {
  int device = -1;
  int E = 0;
  size_t workspace = 0;                  // CUTLASS workspace bytes
  bool checked = false;                  // can_implement passed once
  bool initialized = false;              // initialize() ran once on this device
  const void* params_scratch = nullptr;  // the scratch address op's Params point into
  typename G::Op op;
};

// A process uses one or two expert counts per device (the local experts of each
// MoE layer), so 16 plans per thread per configuration is never reached in
// serving; past it the cache starts over rather than grow.
constexpr size_t kMaxPlansPerThread = 16;

template <class G>
Plan<G>& plan_for(int E, const char* tag) {
  thread_local std::vector<std::unique_ptr<Plan<G>>> plans;
  int device = 0;
  const cudaError_t err = cudaGetDevice(&device);
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string(tag) + ": cudaGetDevice failed: " +
                             cudaGetErrorString(err));
  }
  for (const auto& p : plans) {
    if (p->device == device && p->E == E) return *p;
  }
  if (plans.size() >= kMaxPlansPerThread) plans.clear();
  auto p = std::make_unique<Plan<G>>();
  p->device = device;
  p->E = E;
  GroupArrays<G> none = carve<G>(nullptr, E);
  typename G::Op::Arguments args = make_arguments<G>(none, E, G::ScaleGroup);
  p->workspace = G::Op::get_workspace_size(args);
  plans.push_back(std::move(p));
  return *plans.back();
}

// Bytes the caller must provide as `scratch` for E experts.
template <class G>
size_t scratch_bytes(int E) {
  if (E <= 0) throw std::runtime_error("moe grouped GEMM: expert count must be positive");
  return group_arrays_bytes<G>(E) + align16(plan_for<G>(E, "moe grouped GEMM").workspace);
}

// ----------------------------------------------------------------------------
// Launch. `scratch` holds at least scratch_bytes<G>(E) bytes of device memory
// the caller owns (a torch tensor in the op wrapper, so a CUDA graph can capture
// it). Throws when CUTLASS refuses the problem or the launch fails.
// ----------------------------------------------------------------------------
template <class G>
//
// N and K are the weight's padded extents (multiples of TileM and 128); x_row
// is x's real width (<= K). out is [rows, N].
void run(const ElementX* x, const uint8_t* w, const ElementScale* s, const int64_t* offsets,
         ElementD* out, int E, int N, int K, int x_row, int group, void* scratch,
         size_t scratch_size, cudaStream_t stream, const char* tag) {
  // The collective's scale group is fixed per weight element (32 for MXFP4), so
  // a caller asking for another value would scale by the wrong exponents.
  if (group != G::ScaleGroup) {
    throw std::runtime_error(std::string(tag) + ": scale group " + std::to_string(group) +
                             " but this weight element is scaled every " +
                             std::to_string(G::ScaleGroup) + " values");
  }
  // With the shapes on the device only, CUTLASS's can_implement skips its
  // alignment checks (they read host shapes). They hold for every expert because
  // N and K do not depend on the expert, so they are checked here, every call.
  if (E <= 0 || N <= 0 || K <= 0 || group <= 0 || K % 128 != 0 || N % G::TileM != 0 ||
      x_row <= 0 || x_row > K || x_row % G::AlignmentX != 0 || N % G::AlignmentD != 0) {
    throw std::runtime_error(std::string(tag) + ": bad shape (E=" + std::to_string(E) +
                             " N=" + std::to_string(N) + " K=" + std::to_string(K) +
                             " x_row=" + std::to_string(x_row) + "): need K % 128 == 0, N % " +
                             std::to_string(G::TileM) + " == 0 (pad the weights at load), 0 < " +
                             "x_row <= K, x_row % " + std::to_string(G::AlignmentX) + " == 0");
  }
  if (scratch == nullptr) throw std::runtime_error(std::string(tag) + ": scratch is null");
  Plan<G>& plan = plan_for<G>(E, tag);
  const size_t arrays = group_arrays_bytes<G>(E);
  if (scratch_size < arrays + align16(plan.workspace)) {
    throw std::runtime_error(std::string(tag) + ": scratch too small (" +
                             std::to_string(scratch_size) + " < " +
                             std::to_string(arrays + align16(plan.workspace)) + " bytes)");
  }
  GroupArrays<G> a = carve<G>(scratch, E);

  const typename G::StrideW sw = cutlass::make_cute_packed_stride(typename G::StrideW{}, {N, K, 1});
  const typename G::StrideX sx =
      cutlass::make_cute_packed_stride(typename G::StrideX{}, {1, x_row, 1});
  const typename G::StrideS ss = cutlass::make_cute_packed_stride(typename G::StrideS{}, {N, K / group, 1});
  // The output stride is per row of out and independent of the row count; the
  // row extent passed here only fills the batch stride, which a group never uses.
  const typename G::StrideD sd = cutlass::make_cute_packed_stride(typename G::StrideD{}, {N, 1, 1});

  constexpr int kThreads = 128;
  fill_group_args<G><<<(E + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
      a, offsets, E, N, K, x_row, group, w, x, s, out, sw, sx, ss, sd);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string(tag) + ": fill_group_args launch failed: " +
                             cudaGetErrorString(err));
  }

  void* wsp = plan.workspace ? static_cast<void*>(static_cast<char*>(scratch) + arrays) : nullptr;
  if (!plan.checked || plan.params_scratch != scratch) {
    typename G::Op::Arguments args = make_arguments<G>(a, E, group);
    if (!plan.checked) {
      const cutlass::Status ok = plan.op.can_implement(args);
      if (ok != cutlass::Status::kSuccess) {
        std::fprintf(stderr, "[tnd %s] can_implement failed: %s (E=%d N=%d K=%d group=%d)\n", tag,
                     cutlassGetStatusString(ok), E, N, K, group);
        throw std::runtime_error(std::string(tag) + ": CUTLASS cannot implement this grouped GEMM");
      }
      plan.checked = true;
    }
    // Invalidate first: a failed rebuild must not leave Params that point into
    // the previous scratch marked as current.
    plan.params_scratch = nullptr;
    const cutlass::Status st = plan.initialized ? plan.op.update(args, wsp)
                                                : plan.op.initialize(args, wsp, stream);
    if (st != cutlass::Status::kSuccess) {
      std::fprintf(stderr, "[tnd %s] %s failed: %s\n", tag,
                   plan.initialized ? "update" : "initialize", cutlassGetStatusString(st));
      throw std::runtime_error(std::string(tag) + ": grouped GEMM setup failed");
    }
    plan.initialized = true;
    plan.params_scratch = scratch;
  }

  // The descriptors are written on the stream after fill_group_args (which
  // they read) and before the GEMM (which reads them): no host sync, so a
  // CUDA graph captures all three launches.
  build_tma_descriptors<G><<<E, 32, 0, stream>>>(a, plan.op.params().mainloop.tma_load_a,
                                                   plan.op.params().mainloop.tma_load_b, E, N, K,
                                                   x_row, w);
  err = cudaGetLastError();
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string(tag) + ": build_tma_descriptors launch failed: " +
                             cudaGetErrorString(err));
  }
  const cutlass::Status st = plan.op.run(stream);
  if (st != cutlass::Status::kSuccess) {
    std::fprintf(stderr, "[tnd %s] launch failed: %s\n", tag, cutlassGetStatusString(st));
    throw std::runtime_error(std::string(tag) + ": grouped GEMM launch failed");
  }
}

}  // namespace moe_gemm
}  // namespace
