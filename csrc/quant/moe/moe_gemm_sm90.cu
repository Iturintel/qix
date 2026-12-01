// ============================================================================
// Grouped expert GEMM for SM90 (Hopper: H100, H200) ONLY: MXFP4 weights x bf16
// activations (W4A16), the gpt-oss expert layers. Plan G2a,
//.
//
// Compiled for sm_90a only, in the same directory scope as the Hopper FP8 GEMM
// (csrc/quant/sm90/CMakeLists.txt). The body is moe_grouped_gemm.cuh, over the
// vendored TensorRT-LLM collective (csrc/quant/moe/trtllm/). This file chooses
// only the configurations and which one a call runs:
//   * weight element cutlass::float_e2m1_t, low nibble first (gpt-oss's layout).
//     Its scale group is fixed at 32 by the collective, whatever the tile is.
//   * two tiles, both 128 weight rows (N) x T tokens x 128 K, cluster 1x1x1,
//     ptr-array Cooperative schedules:
//       - decode, T = 16 (Sm90MoeTile): an expert sees a few rows.
//       - prefill, T = 64 (Sm90MoePrefillTile): an expert sees tens to
//         thousands of rows. The kernel re-reads and re-decodes each 128-row
//         weight block once per token tile, so at 16 tokens per tile the FP4
//         decode costs 1/16 of the MACs at any row count, and the MMA is only
//         16 wide on the token side. A 64-token tile cuts both by 4x.
//     K 128 is the smallest tile the collective's 64 x 128 scale fold blocks
//     allow (static_assert "TileShapeK to be a multiple of 128",
//     trtllm/.../sm90_mma_array_tma_gmma_rs_warpspecialized_mixed_input_.hpp:235).
//     The weight-row tile stays 128: the Cooperative kernel splits it over two
//     consumer warpgroups of 64 rows (CUTLASS 4.5.0
//     sm90_gemm_array_tma_warpspecialized_cooperative.hpp, static_assert
//     "Tile Size ... greater than or equal to 128 along the M-dimension"; the
//     builder's AtomLayoutMNK 2x1x1, trtllm/.../sm90_gmma_builder_mixed_input.inl:204-207),
//     and keeping it keeps the scale fold layout and the N padding the loader
//     already writes. Both tiles take the collective's register-scale path:
//     its UseDirectSmemWeightScale list (mixed_input_.hpp:265-288) names neither.
//     A 128-token tile is legal for the same asserts but holds 64 fp32
//     accumulators per thread per 32-wide K chunk (up to 5 live copies:
//     intermediate_array, mixed_input_.hpp:1069) against the Cooperative
//     consumer budget of 232 registers, so it is not built until a preflight
//     spill report says it fits.
//   * the weights' N and K are padded at load to multiples of 128 (gpt-oss:
//     2880 -> 2944), and the scales are reordered into fold blocks
//     (python/tnd/kernels/moe_gemm.py, prepare_mxfp4_for_sm90). x keeps its
//     real width; TMA zero-fills the K columns past it.
//
// FIRST GPU RUN 2026-11-20 (2x H100): refused by can_implement before these
// fixes (no prebuilt TMA descriptors; K 2880 not a multiple of 128). Correctness
// gate: tests/test_moe_gemm_sm90_gpu.py (its 512-rows-per-expert case runs the
// prefill tile, the others the decode tile); speed gate: G2b.
// ============================================================================

#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "csrc/quant/moe/moe_grouped_gemm.cuh"

namespace {

using Sm90MoeTile = cute::Shape<cute::_128, cute::_16, cute::_128>;
using Sm90MoePrefillTile = cute::Shape<cute::_128, cute::_64, cute::_128>;
using Sm90MoeCluster = cute::Shape<cute::_1, cute::_1, cute::_1>;

using MoeW4A16Sm90 = moe_gemm::MoeGroupedGemm<
    cutlass::arch::Sm90, cutlass::float_e2m1_t, Sm90MoeTile, Sm90MoeCluster,
    cutlass::gemm::KernelPtrArrayTmaWarpSpecializedCooperative,
    cutlass::epilogue::PtrArrayTmaWarpSpecializedCooperative>;

using MoeW4A16Sm90Prefill = moe_gemm::MoeGroupedGemm<
    cutlass::arch::Sm90, cutlass::float_e2m1_t, Sm90MoePrefillTile, Sm90MoeCluster,
    cutlass::gemm::KernelPtrArrayTmaWarpSpecializedCooperative,
    cutlass::epilogue::PtrArrayTmaWarpSpecializedCooperative>;

// Tokens per tile: the tile's N in the swapped problem (weight rows, tokens, K).
constexpr int kDecodeTokenTile = cute::size<1>(Sm90MoeTile{});
constexpr int kPrefillTokenTile = cute::size<1>(Sm90MoePrefillTile{});
static_assert(kDecodeTokenTile < kPrefillTokenTile, "the prefill tile is the wider one");

// TND_MOE_SM90_TOKEN_TILE forces one tile, for an A/B of the two kernels only.
// Unset or empty: 0, the derived rule below decides. Any other value is refused.
int token_tile_override() {
  static const int forced = [] {
    const char* s = std::getenv("TND_MOE_SM90_TOKEN_TILE");
    if (s == nullptr || *s == '\0') return 0;
    const std::string v(s);
    if (v == std::to_string(kDecodeTokenTile)) return kDecodeTokenTile;
    if (v == std::to_string(kPrefillTokenTile)) return kPrefillTokenTile;
    throw std::runtime_error("TND_MOE_SM90_TOKEN_TILE=" + v + ": must be " +
                             std::to_string(kDecodeTokenTile) + " or " +
                             std::to_string(kPrefillTokenTile) + " (or unset for the derived rule)");
  }();
  return forced;
}

}  // namespace

namespace tnd {

// Which tile a call runs, from the rows the call holds (tokens x top_k, sorted
// by expert) and the experts it spans. The rows per expert stay on the GPU, so
// the rule uses their mean, rows / num_experts. An expert with r rows fills
// ceil(r / T) token tiles. The prefill tile is chosen once it is at least half
// full on average: r >= T_prefill / 2. Below that a prefill tile is mostly
// padding and the decode tile does the same work with less MMA waste. At that
// point the decode tile needs 2 tiles per expert where the prefill tile needs
// 1, so the weight decode work halves.
//
// gpt-oss-120b (128 experts, top-4): 32 rows per expert = 1,024 tokens, so every
// decode batch up to 1,023 tokens keeps today's kernel. gpt-oss-20b (32
// experts, top-4): 256 tokens.
//
// R is fixed per captured CUDA graph, so a graph always replays the kernel it
// captured.
//
// UNMEASURED. The half-full point is derived, not timed: the mean hides routing
// skew, and the MMA cost of a 64-wide tile against two 16-wide ones on an H100
// is not known. The measurement that fixes it: kernel time of both tiles
// (TND_MOE_SM90_TOKEN_TILE=16 vs 64) at gpt-oss-120b's shapes, R = 1k, 4k and
// 8k rows x 128 experts, plus the crossover rows on 1x H100.
int moe_w4a16_mxfp4_sm90_token_tile(int64_t rows, int num_experts) {
  const int forced = token_tile_override();
  if (forced != 0) return forced;
  if (rows <= 0 || num_experts <= 0) return kDecodeTokenTile;
  return 2 * rows >= static_cast<int64_t>(kPrefillTokenTile) * num_experts ? kPrefillTokenTile
                                                                            : kDecodeTokenTile;
}

size_t moe_w4a16_mxfp4_sm90_scratch_bytes(int num_experts, int token_tile) {
  if (token_tile == kDecodeTokenTile) return moe_gemm::scratch_bytes<MoeW4A16Sm90>(num_experts);
  if (token_tile == kPrefillTokenTile) {
    return moe_gemm::scratch_bytes<MoeW4A16Sm90Prefill>(num_experts);
  }
  throw std::runtime_error("moe_w4a16_mxfp4_sm90: no kernel for token tile " +
                           std::to_string(token_tile));
}

// x [R, K] bf16; w [E, N, K/2] packed e2m1 (low nibble first); w_scale
// [E, K/32, N] raw E8M0 bytes (transposed at load, not converted); offsets
// [E+1] int64 on the device; out [R, N] bf16. Rows of out outside
// offsets[0]..offsets[E] are not written. token_tile comes from
// moe_w4a16_mxfp4_sm90_token_tile, and scratch holds
// moe_w4a16_mxfp4_sm90_scratch_bytes(E, token_tile) bytes.
void launch_moe_w4a16_mxfp4_sm90(const __nv_bfloat16* x, const uint8_t* w,
                                 const uint8_t* w_scale, const int64_t* offsets,
                                 __nv_bfloat16* out, int num_experts, int N, int K, int x_row,
                                 int token_tile, void* scratch, size_t scratch_bytes,
                                 cudaStream_t stream) {
  const auto* xx = reinterpret_cast<const moe_gemm::ElementX*>(x);
  const auto* ss = reinterpret_cast<const moe_gemm::ElementScale*>(w_scale);
  auto* oo = reinterpret_cast<moe_gemm::ElementD*>(out);
  if (token_tile == kDecodeTokenTile) {
    moe_gemm::run<MoeW4A16Sm90>(xx, w, ss, offsets, oo, num_experts, N, K, x_row, /*group=*/32,
                                scratch, scratch_bytes, stream, "moe_w4a16_mxfp4_sm90");
  } else if (token_tile == kPrefillTokenTile) {
    moe_gemm::run<MoeW4A16Sm90Prefill>(xx, w, ss, offsets, oo, num_experts, N, K, x_row,
                                       /*group=*/32, scratch, scratch_bytes, stream,
                                       "moe_w4a16_mxfp4_sm90_prefill");
  } else {
    throw std::runtime_error("moe_w4a16_mxfp4_sm90: no kernel for token tile " +
                             std::to_string(token_tile));
  }
}

}  // namespace tnd
