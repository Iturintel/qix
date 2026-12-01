// ============================================================================
// FP8 W8A8 GEMM for SM90 (Hopper: H100, H200) ONLY.
//
//   D[M,N] = a_scale[M] * w_scale[N] * (A_fp8[M,K] @ W_fp8[N,K]^T) + bias[N]
//
// This TU is compiled for sm_90a exclusively (csrc/quant/sm90/CMakeLists.txt).
// sm_90a is architecture-conditional: its WGMMA code does NOT run on Blackwell
// (sm_100). Blackwell has its own TU, fp8_gemm_sm100.cu.
//
// The kernel body lives in fp8_gemm_tma.cuh, shared with the Blackwell TU. This
// file chooses only the Hopper configuration:
//   * cutlass::arch::Sm90: TMA loads + WGMMA.
//   * Tile 128x128x128 on a 1x2x1 cluster.
//   * KernelTmaWarpSpecializedCooperative + TmaWarpSpecializedCooperative.
//     Cooperative needs tile M >= 128: two warpgroups cover 64 rows each.
//     This is the configuration CUTLASS's Hopper FP8 examples and vLLM's
//     scaled_mm_c3x use. H100 tuning may change it; no tuning run exists.
//   * The epilogue schedule is named, not Auto. CUTLASS 3.5.1 rejected an EVT
//     under EpilogueScheduleAuto on Sm90 (sm90_builder.inl:546-547). Whether 4.x
//     still does is unchecked, and naming it costs nothing.
//
// CUTLASS 4.x since 2026-11-13. Before that this TU had its own copy of the
// epilogue tree written against v3.5.1, and the build kept a second CUTLASS
// version alive for it alone. Plan:
// phase H1.
//
// NOT YET EXECUTED. No H100 or H200 has run this kernel, under either CUTLASS
// version. Whether this configuration compiles under 4.5.0 is known only once
// the build-fp8-sm90-probe CI job builds it. Correctness and speed are H3.
//
// The torch op `tnd_paged::fp8_w8a8_linear_sm90` wraps this launcher in
// csrc/torch_bindings.cpp, which also checks for compute capability 9.x.
// ============================================================================

#include "csrc/quant/fp8_gemm_tma.cuh"

namespace {

using Sm90Tile = cute::Shape<cute::_128, cute::_128, cute::_128>;
using Sm90Cluster = cute::Shape<cute::_1, cute::_2, cute::_1>;

template <class ElementD>
using Fp8GemmSm90 = fp8_tma::Fp8GemmTma<
    cutlass::arch::Sm90, ElementD, Sm90Tile, Sm90Cluster,
    cutlass::gemm::KernelTmaWarpSpecializedCooperative,
    cutlass::epilogue::TmaWarpSpecializedCooperative>;

template <class ElementD_t, class ElementD_cutlass>
void launch_impl(const uint8_t* a_fp8, const uint8_t* w_fp8,
                 const float* a_scale, const float* w_scale,
                 const float* bias_f32, ElementD_t* out, int64_t M, int64_t N,
                 int64_t K, cudaStream_t stream) {
  fp8_tma::launch_config<Fp8GemmSm90<ElementD_cutlass>>(
      a_fp8, w_fp8, a_scale, w_scale, bias_f32,
      reinterpret_cast<ElementD_cutlass*>(out), M, N, K, stream,
      "fp8_gemm_sm90", /*reject_is_fatal=*/true);
}

}  // namespace

namespace tnd {

template <typename scalar_t>
void launch_fp8_w8a8_gemm_sm90_impl(
    const uint8_t* a_fp8, const uint8_t* w_fp8,
    const float* a_scale, const float* w_scale,
    const float* bias_f32, scalar_t* out,
    int64_t M, int64_t N, int64_t K, cudaStream_t stream);

template <>
void launch_fp8_w8a8_gemm_sm90_impl<__half>(
    const uint8_t* a_fp8, const uint8_t* w_fp8,
    const float* a_scale, const float* w_scale,
    const float* bias_f32, __half* out,
    int64_t M, int64_t N, int64_t K, cudaStream_t stream) {
  launch_impl<__half, cutlass::half_t>(
      a_fp8, w_fp8, a_scale, w_scale, bias_f32, out, M, N, K, stream);
}

template <>
void launch_fp8_w8a8_gemm_sm90_impl<__nv_bfloat16>(
    const uint8_t* a_fp8, const uint8_t* w_fp8,
    const float* a_scale, const float* w_scale,
    const float* bias_f32, __nv_bfloat16* out,
    int64_t M, int64_t N, int64_t K, cudaStream_t stream) {
  launch_impl<__nv_bfloat16, cutlass::bfloat16_t>(
      a_fp8, w_fp8, a_scale, w_scale, bias_f32, out, M, N, K, stream);
}

}  // namespace tnd
