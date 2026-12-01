// ============================================================================
// Where one expert's slice of a grouped expert GEMM lives, from the expert
// offsets alone. No CUTLASS, no CUDA runtime: the same function runs in the
// device kernel that fills CUTLASS's per-group argument arrays
// (moe_grouped_gemm.cuh) and in the CPU unit test (tests/test_moe_group_args.cpp).
//
// Layouts (the Hopper grouped expert GEMM, csrc/quant/moe/moe_gemm_sm90.cu):
//   x        [R, K]                 activations, rows sorted by expert
//   offsets  [E + 1]                expert e owns rows offsets[e] .. offsets[e+1]
//   w        [E, N, K]              weights, `weight_bits` per value, K contiguous
//   scale    [E, N*K/group]         one byte per `group` values of K; the sm_90 kernel
//                                  reads them in 64 x 128 fold blocks, the offset is the same
//   out      [R, N]                 output rows in the same order as x
// ============================================================================
#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define TND_MOE_HD __host__ __device__
#else
#define TND_MOE_HD
#endif

namespace tnd::moe {

struct GroupView {
  int64_t rows;         // rows routed to this expert (0 when none, never negative)
  int64_t x_elem;       // element offset of the first row in x
  int64_t out_elem;     // element offset of the first row in out
  int64_t w_byte;       // byte offset of this expert's weights
  int64_t scale_elem;   // element offset of this expert's scales
};

// `offsets` is read at e and e + 1. A decreasing pair (a caller bug) gives 0 rows,
// so CUTLASS sees an empty group instead of a negative extent.
// `x_row` is x's row length in elements; -1 (the default) means K. It differs
// from K when the weights are padded to the kernel's K granularity and x is not
// (the sm_90 MXFP4 path: K = 2944, x_row = 2880 for gpt-oss).
TND_MOE_HD inline GroupView group_view(const int64_t* offsets, int e, int64_t N,
                                       int64_t K, int weight_bits, int group,
                                       int64_t x_row = -1) {
  GroupView v;
  const int64_t begin = offsets[e];
  const int64_t end = offsets[e + 1];
  v.rows = end > begin ? end - begin : 0;
  v.x_elem = begin * (x_row < 0 ? K : x_row);
  v.out_elem = begin * N;
  v.w_byte = static_cast<int64_t>(e) * N * K * weight_bits / 8;
  v.scale_elem = static_cast<int64_t>(e) * (K / group) * N;
  return v;
}

}  // namespace tnd::moe
