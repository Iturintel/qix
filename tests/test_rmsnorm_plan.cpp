// Block-size rule of the CUDA RMSNorm (csrc/norm/rmsnorm_plan.h).
//
// The kernels in csrc/norm/rmsnorm.cu need a CUDA device. The rule that picks
// their block size does not, so a wrong rule is caught here, on a CPU, instead
// of as a bad launch on a node. The block reduce sums whole warps, so every
// returned size MUST be a multiple of 32 in [32, 1024].

#include <gtest/gtest.h>

#include <cstdint>
#include <initializer_list>

#include "csrc/norm/rmsnorm_plan.h"

namespace {

using tnd::norm::kMaxThreads;
using tnd::norm::kMinThreads;
using tnd::norm::rmsnorm_block_threads;

TEST(RmsnormPlan, AQwen3HeadGetsOneWarpAndALargeHiddenGetsTheCap) {
  EXPECT_EQ(rmsnorm_block_threads(128), 32);    // head_dim of Qwen3: 4 values per thread
  EXPECT_EQ(rmsnorm_block_threads(129), 64);    // one value over: next power of two
  EXPECT_EQ(rmsnorm_block_threads(4096), 1024); // Llama-7B hidden size
  EXPECT_EQ(rmsnorm_block_threads(5120), 1024); // past 4 per thread: capped, threads loop
}

TEST(RmsnormPlan, ARowOfOneValueStillGetsAWholeWarp) {
  EXPECT_EQ(rmsnorm_block_threads(1), kMinThreads);
  EXPECT_EQ(rmsnorm_block_threads(4), kMinThreads);
}

TEST(RmsnormPlan, NoRowSizeIsLaunchableWhenItIsEmptyOrNegative) {
  EXPECT_EQ(rmsnorm_block_threads(0), 0);
  EXPECT_EQ(rmsnorm_block_threads(-1), 0);
}

TEST(RmsnormPlan, EveryRowSizeGetsAWarpMultipleInsideTheBlockLimits) {
  for (int64_t n_cols : std::initializer_list<int64_t>{
           1, 2, 3, 31, 32, 33, 127, 128, 129, 1000, 4095, 4096, 4097, 8192,
           16384, 16385, 131072, int64_t{1} << 31}) {
    const int threads = rmsnorm_block_threads(n_cols);
    EXPECT_GE(threads, kMinThreads) << "n_cols=" << n_cols;
    EXPECT_LE(threads, kMaxThreads) << "n_cols=" << n_cols;
    EXPECT_EQ(threads % 32, 0) << "n_cols=" << n_cols;
  }
}

}  // namespace
