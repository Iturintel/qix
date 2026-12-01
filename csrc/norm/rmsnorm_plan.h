// Host-only pieces of the CUDA RMSNorm: the dtype enum and the block-size rule.
//
// This header includes no CUDA header, so `tnd_paged_core_tests` (a CPU binary)
// can test the block-size rule. The kernels are in csrc/norm/rmsnorm.cu.
#pragma once

#include <cstdint>

namespace tnd {
namespace norm {

// Element types a norm input, weight or output can have.
enum class DType : int { kF32 = 0, kF16 = 1, kBF16 = 2 };

// One block reduces one row. The block reduce sums whole warps, so a block has
// a multiple of 32 threads. Each thread owns about kColsPerThread values of the
// row, up to kMaxThreads threads.
constexpr int kMinThreads = 32;
constexpr int kMaxThreads = 1024;
constexpr int kColsPerThread = 4;

// Threads per block for a row of n_cols values: the smallest power of two in
// [kMinThreads, kMaxThreads] that gives each thread at most kColsPerThread
// values. Returns 0 when n_cols <= 0 (no valid launch).
//
// Examples: 128 (a Qwen3 head) -> 32; 4096 -> 1024; 5120 -> 1024 (capped, so a
// thread loops over several values).
inline int rmsnorm_block_threads(int64_t n_cols) {
  if (n_cols <= 0) {
    return 0;
  }
  const int64_t wanted = (n_cols + kColsPerThread - 1) / kColsPerThread;
  int threads = kMinThreads;
  while (threads < wanted && threads < kMaxThreads) {
    threads <<= 1;
  }
  return threads;
}

}  // namespace norm
}  // namespace tnd
