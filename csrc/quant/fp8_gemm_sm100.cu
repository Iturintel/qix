// ============================================================================
// FP8 W8A8 GEMM for SM100 (Blackwell) ONLY.
//
//   D[M,N] = a_scale[M] * w_scale[N] * (A_fp8[M,K] @ W_fp8[N,K]^T) + bias[N]
//
// The kernel body lives in fp8_gemm_tma.cuh, shared with the Hopper TU
// fp8_gemm_sm90.cu (one source per kernel
// placement). This file chooses only the Blackwell configuration and the
// choice between its two configurations. The Hopper TU is compiled for sm_90a,
// which is architecture-conditional: it does NOT run here.
//
// SCOPE IS THE WHOLE BLACKWELL FAMILY, VIA compute_100f/sm_100f -- AND THAT WAS
// MEASURED, NOT ASSUMED. Compiled and run on a real B300 SXM6 (sm_103,
// 2026-08-19, Nebius uk-south1), one cubin per target, same verifiable input
// (every A and W element e4m3 1.0, unit scales, zero bias, so out must equal K
// exactly):
//
//   sm_100f  -> emits .sm_100.cubin  -> RAN, all 131072 elements == 4096  CORRECT
//   sm_103a  -> emits .sm_103a.cubin -> RAN, all 131072 elements == 4096  CORRECT
//   sm_100a  -> emits .sm_100a.cubin -> LAUNCH FAILED ("Error Internal")
//
// So the `a` suffix refuses to forward-run inside the family: an sm_100a binary
// cannot execute on sm_103. This TU therefore targets sm_100f, which covers
// B100/B200/GB200 (sm_100) and B300/GB300 NVL72 (sm_103) from ONE cubin.
//
// THE COST IS A TOOLCHAIN FLOOR: `compute_100f` needs nvcc >= 12.9, where
// `compute_100a` needed only 12.8. See tnd_fp8_sm100_buildable.
//
// WHAT THIS FILE CHOOSES.
//   * cutlass::arch::Sm100: a tcgen05 MMA mainloop instead of Hopper's WGMMA.
//   * KernelScheduleAuto / EpilogueScheduleAuto for the default 1-SM kernel.
//     The named SM100 schedules were renamed between CUTLASS 3.8, 4.0 and 4.5;
//     the Auto selectors are stable across all three and pick the 1-SM
//     warp-specialized pair for this tile and cluster.
//   * TND_FP8_SM100_2SM (BUILD FLAG, DEFAULT OFF) adds a second configuration:
//     MMA tile <128,256,128> on a <2,1,1> cluster with the named paired-CTA
//     mainloop cutlass::gemm::KernelTmaWarpSpecialized2SmSm100 (CUTLASS v4.5.0,
//     include/cutlass/gemm/dispatch_policy.hpp:717). Its epilogue stays
//     EpilogueScheduleAuto: the SM100 epilogue builder's Auto already resolves to
//     TmaWarpSpecialized2Sm for an even cluster M and an MMA tile M of 128 or 256
//     (v4.5.0 include/cutlass/epilogue/collective/builders/
//     sm100_builder.inl:1680-1697).
//
//     WITH THE FLAG OFF THIS TU EMITS ONLY THE 1-SM KERNEL. NOTHING ABOUT THE
//     2-SM ARM IS MEASURED. The M at which it is preferred (kFp8Sm100TwoSmMinM)
//     is a guess and the first thing an autotune sweep must replace. The
//     2.03x-vs-cuBLASLt number on record belongs to the 1-SM configuration.
//
// MEASURED: B300 SXM6 ran the 1-SM kernel at 2.03x cuBLASLt; a B200 passed the
// numerics self-check (max rel dev 0.00039 vs cuBLASLt, 2026-08-24). Those runs
// used this TU's own copy of the epilogue tree; the shared header in
// fp8_gemm_tma.cuh is that same tree with the arch tag and schedules lifted into
// template parameters. The Blackwell kernel is the same type list as before
// (Sm100, the same tile, cluster and Auto schedules), so no number is claimed
// for the header itself until a Blackwell run repeats the self-check.
// ============================================================================

#include "csrc/quant/fp8_gemm_tma.cuh"

namespace {

// 128x128x128, 1x1x1 cluster, 1-SM warp-specialized. THE DEFAULT, AND THE ONLY
// CONFIGURATION THIS TU EMITS UNLESS TND_FP8_SM100_2SM IS DEFINED.
//
// One variable at a time: the 1-SM kernel compiled, ran and is correct. The 2-SM
// arm below is the first tuning move and stays opt-in until a B200/B300 run
// compares the two.
using Sm100Tile = cute::Shape<cute::_128, cute::_128, cute::_128>;
using Sm100Cluster = cute::Shape<cute::_1, cute::_1, cute::_1>;

template <class ElementD>
using Fp8GemmSm100 = fp8_tma::Fp8GemmTma<
    cutlass::arch::Sm100, ElementD, Sm100Tile, Sm100Cluster,
    cutlass::gemm::collective::KernelScheduleAuto,
    cutlass::epilogue::collective::EpilogueScheduleAuto>;

#ifdef TND_FP8_SM100_2SM
// ----------------------------------------------------------------------------
// THE OPTIONAL SECOND CONFIGURATION: 2-SM (paired-CTA) cluster, MMA tile
// <128,256,128>. The per-CTA tile is therefore <64,256,128>.
//
// THE MAINLOOP SCHEDULE IS NAMED HERE, unlike the 1-SM config's
// KernelScheduleAuto. Auto WOULD pick the 2-SM MMA for this tile and cluster
// (sm100_make_trivial_tiled_mma falls to the 2-SM maker whenever
// ClusterShape_M % 2 == 0 and TileShape_M % 128 == 0), but its valid wrong
// answer is 1-SM. Naming KernelTmaWarpSpecialized2SmSm100 turns "no paired-CTA
// mainloop here" into a compile error instead of a silent fall back.
// ----------------------------------------------------------------------------
using Sm100Tile2Sm = cute::Shape<cute::_128, cute::_256, cute::_128>;
using Sm100Cluster2Sm = cute::Shape<cute::_2, cute::_1, cute::_1>;
using Sm100Schedule2Sm = cutlass::gemm::KernelTmaWarpSpecialized2SmSm100;

// The paired-CTA UMMA's own shape constraints, restated so that a bad edit to
// the lines above fails HERE rather than inside a CUTLASS template. From
// sm100_make_2sm_trivial_tiled_mma in CUTLASS v4.5.0
// include/cutlass/gemm/collective/builders/sm100_common.inl, plus the cluster
// parity that sm100_cluster_shape_to_tma_atom_{A,B} assert in the same file.
constexpr int kTwoSmTileM = cute::size<0>(Sm100Tile2Sm{});
constexpr int kTwoSmTileN = cute::size<1>(Sm100Tile2Sm{});
constexpr int kTwoSmClusterM = cute::size<0>(Sm100Cluster2Sm{});
static_assert(kTwoSmTileM == 128 || kTwoSmTileM == 256,
              "2-SM UMMA accepts an MMA tile M of 128 or 256 only");
static_assert(kTwoSmTileN % 8 == 0 && kTwoSmTileN <= 256,
              "2-SM UMMA accepts an MMA tile N that is a multiple of 8 and <= 256");
static_assert(kTwoSmClusterM % 2 == 0,
              "a 2-SM schedule needs an even cluster M");
static_assert(kTwoSmTileM % kTwoSmClusterM == 0,
              "the MMA tile's M must divide across the CTA pair");
static_assert(cute::is_base_of_v<cutlass::gemm::KernelSchedule2Sm,
                                 Sm100Schedule2Sm>,
              "the 2-SM arm must use a paired-CTA mainloop schedule");

// THE TILE THE BUILDERS TAKE IS THE *MMA* TILE; THE TILE THE EVT NODES DESCRIBE
// IS THE *CTA* TILE. A paired-CTA UMMA splits the MMA tile's M across the two
// CTAs. This mirrors the collective builder's own derivation
// (CtaTileShape_MNK = shape_div(TileShape_MNK, AtomThrShapeMNK) in CUTLASS v4.5.0
// include/cutlass/gemm/collective/builders/sm100_umma_builder.inl), so the
// broadcast nodes cannot disagree with the collective about tile height.
using Sm100CtaTile2Sm = decltype(cute::shape_div(
    Sm100Tile2Sm{}, cute::Shape<cute::_2, cute::_1, cute::_1>{}));

template <class ElementD>
using Fp8GemmSm100TwoSm = fp8_tma::Fp8GemmTma<
    cutlass::arch::Sm100, ElementD, Sm100Tile2Sm, Sm100Cluster2Sm,
    Sm100Schedule2Sm, cutlass::epilogue::collective::EpilogueScheduleAuto,
    Sm100CtaTile2Sm>;

// THE M AT OR ABOVE WHICH THE 2-SM CONFIGURATION IS TRIED. UNMEASURED. 512 was
// picked only because it is a prefill-sized chunk and keeps every decode-shaped
// call (M in the tens) on the configuration that has a measured number. There is
// no measured crossover point.
constexpr int64_t kFp8Sm100TwoSmMinM = 512;

// Host-side legality pre-check for the 2-SM configuration. can_implement() is
// the authority on alignment and divisibility, and launch_impl() falls back to
// the 1-SM configuration when it says no. This is the cheap subset: A[M,K] and
// W[N,K] are both K-major, so K is the innermost extent of both TMA
// descriptors; D[M,N] is row-major, so N is D's. A shape that fails these fails
// for the 1-SM configuration too, which then reports it once.
bool fp8_sm100_two_sm_shape_ok(int64_t M, int64_t N, int64_t K,
                               int alignment_d) {
  if (M <= 0 || N <= 0 || K <= 0) return false;
  if (K % fp8_tma::AlignmentAB != 0) return false;
  if (alignment_d <= 0 || N % alignment_d != 0) return false;
  return true;
}
#endif  // TND_FP8_SM100_2SM

// ----------------------------------------------------------------------------
// Configuration choice. With TND_FP8_SM100_2SM undefined this is the 1-SM call
// and nothing else.
//
// out[M,N] ElementD_t row-major. ElementD_t in {__half, __nv_bfloat16}.
// ----------------------------------------------------------------------------
template <class ElementD_t, class ElementD_cutlass>
void launch_impl(const uint8_t* a_fp8, const uint8_t* w_fp8,
                 const float* a_scale, const float* w_scale,
                 const float* bias_f32, ElementD_t* out, int64_t M, int64_t N,
                 int64_t K, cudaStream_t stream) {
  auto d_ptr = reinterpret_cast<ElementD_cutlass*>(out);

#ifdef TND_FP8_SM100_2SM
  using TwoSm = Fp8GemmSm100TwoSm<ElementD_cutlass>;
  if (M >= kFp8Sm100TwoSmMinM &&
      fp8_sm100_two_sm_shape_ok(M, N, K, TwoSm::AlignmentD)) {
    if (fp8_tma::launch_config<TwoSm>(
            a_fp8, w_fp8, a_scale, w_scale, bias_f32, d_ptr, M, N, K, stream,
            "fp8_gemm_sm100", /*reject_is_fatal=*/false) ==
        cutlass::Status::kSuccess) {
      return;
    }
    // can_implement said no, so nothing launched and `out` is untouched. The
    // 1-SM configuration below owns this call and reports a shape bad for both.
  }
#endif

  fp8_tma::launch_config<Fp8GemmSm100<ElementD_cutlass>>(
      a_fp8, w_fp8, a_scale, w_scale, bias_f32, d_ptr, M, N, K, stream,
      "fp8_gemm_sm100", /*reject_is_fatal=*/true);
}

}  // namespace

namespace tnd {

template <typename scalar_t>
void launch_fp8_w8a8_gemm_sm100_impl(
    const uint8_t* a_fp8, const uint8_t* w_fp8,
    const float* a_scale, const float* w_scale,
    const float* bias_f32, scalar_t* out,
    int64_t M, int64_t N, int64_t K, cudaStream_t stream);

template <>
void launch_fp8_w8a8_gemm_sm100_impl<__half>(
    const uint8_t* a_fp8, const uint8_t* w_fp8,
    const float* a_scale, const float* w_scale,
    const float* bias_f32, __half* out,
    int64_t M, int64_t N, int64_t K, cudaStream_t stream) {
  launch_impl<__half, cutlass::half_t>(
      a_fp8, w_fp8, a_scale, w_scale, bias_f32, out, M, N, K, stream);
}

template <>
void launch_fp8_w8a8_gemm_sm100_impl<__nv_bfloat16>(
    const uint8_t* a_fp8, const uint8_t* w_fp8,
    const float* a_scale, const float* w_scale,
    const float* bias_f32, __nv_bfloat16* out,
    int64_t M, int64_t N, int64_t K, cudaStream_t stream) {
  launch_impl<__nv_bfloat16, cutlass::bfloat16_t>(
      a_fp8, w_fp8, a_scale, w_scale, bias_f32, out, M, N, K, stream);
}

}  // namespace tnd
