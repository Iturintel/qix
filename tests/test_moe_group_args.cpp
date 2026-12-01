// tnd::moe::group_view: where one expert's slice of the grouped expert GEMM lives
// (csrc/quant/moe/moe_group_args.h, step G2a). The device kernel that
// fills CUTLASS's per-group arguments calls this same function, so a wrong
// offset here is a wrong expert on the GPU. CPU only.

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "csrc/quant/moe/moe_group_args.h"

using tnd::moe::group_view;

namespace {
// gpt-oss-120b gate_up: N = 2 * 2880, K = 2880, MXFP4 (4 bits, one scale per 32).
constexpr int64_t kN = 5760, kK = 2880;
constexpr int kBits = 4, kGroup = 32;
}  // namespace

// The case the kernel exists for: each expert's rows, weights and scales start
// where the packed layouts put them.
TEST(MoeGroupArgs, EachExpertPointsAtItsOwnRowsWeightsAndScales) {
  const std::vector<int64_t> offsets = {0, 3, 3, 10};  // expert 1 gets no rows
  const auto e2 = group_view(offsets.data(), 2, kN, kK, kBits, kGroup);
  EXPECT_EQ(e2.rows, 7);
  EXPECT_EQ(e2.x_elem, 3 * kK);
  EXPECT_EQ(e2.out_elem, 3 * kN);
  EXPECT_EQ(e2.w_byte, 2 * kN * kK / 2);          // two 4-bit values per byte
  EXPECT_EQ(e2.scale_elem, 2 * (kK / kGroup) * kN);  // scales stored [E, K/32, N]
  const auto e0 = group_view(offsets.data(), 0, kN, kK, kBits, kGroup);
  EXPECT_EQ(e0.rows, 3);
  EXPECT_EQ(e0.x_elem, 0);
  EXPECT_EQ(e0.w_byte, 0);
}

// Boundary: an expert with no rows is an empty group, and a decreasing pair (a
// caller bug) is also empty, never a negative extent handed to CUTLASS.
TEST(MoeGroupArgs, EmptyAndDecreasingSlicesHaveZeroRows) {
  const std::vector<int64_t> offsets = {0, 3, 3, 2};
  EXPECT_EQ(group_view(offsets.data(), 1, kN, kK, kBits, kGroup).rows, 0);
  EXPECT_EQ(group_view(offsets.data(), 2, kN, kK, kBits, kGroup).rows, 0);
}

// The last of 128 experts must not overflow 32-bit arithmetic: its weight offset
// is 127 * 5760 * 2880 / 2 = 1.05e9 bytes and the next layout is past 2^31.
TEST(MoeGroupArgs, OffsetsAre64BitForTheLastOf128Experts) {
  std::vector<int64_t> offsets(129, 0);
  offsets[128] = 1;
  const auto last = group_view(offsets.data(), 127, kN, kK, kBits, kGroup);
  EXPECT_EQ(last.rows, 1);
  EXPECT_EQ(last.w_byte, int64_t{127} * kN * kK / 2);
  // bf16 weights (16 bits) for the same expert pass 2^31 bytes.
  const auto wide = group_view(offsets.data(), 127, kN, kK, 16, kGroup);
  EXPECT_GT(wide.w_byte, int64_t{1} << 31);
  EXPECT_EQ(wide.w_byte, int64_t{127} * kN * kK * 2);
}
