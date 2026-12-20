#pragma once

// Lossless GPU speculative verification (greedy + one-hot rejection sampling)
// and shared stateless Philox-4x32-10 PRNG for TND sampling kernels.
//
// Packed output contract (width = k_max + 3 int32 values per row):
//   col 0              : accepted_count in [1, spec_k[row] + 1]
//   col 1 .. k_max + 1 : emitted tokens[0 .. k_max] (tail zeroed past count)
//   col k_max + 2      : hit_eos (0 or 1)
//
// Header stays torch-free and CUTLASS-free so host C++ bindings
// (csrc/torch_bindings.cpp, csrc/_paged_cuda.cpp) and CUDA TUs
// (csrc/sampling/spec_verify.cu, csrc/sampling/fused_sample.cu) share one ABI.

#include <cuda_runtime.h>
#include <cstdint>

namespace tnd {

constexpr int kSpecVerifyColAccepted = 0;
constexpr int kSpecVerifyColTokensStart = 1;

#ifdef __CUDACC__
__host__ __device__
#endif
inline constexpr int spec_verify_packed_cols(int k_max) { return k_max + 3; }

namespace sampling_rng {

#ifdef __CUDACC__
#define TND_SAMPLING_HD __host__ __device__ __forceinline__
#else
#define TND_SAMPLING_HD inline
#endif

// Standard Philox-4x32-10 round (Salmon et al., SC11 / Random123).
// Stateless and capture-safe: output depends purely on (seed, offset, counter)
// with zero persistent RNG state or local-memory register spills.
TND_SAMPLING_HD void philox4x32_round(
    uint32_t& c0, uint32_t& c1, uint32_t& c2, uint32_t& c3,
    uint32_t k0, uint32_t k1) {
  constexpr uint32_t kMul0 = 0xD2511F53u;
  constexpr uint32_t kMul1 = 0xCD9E8D57u;
  const uint64_t p0 = static_cast<uint64_t>(kMul0) * static_cast<uint64_t>(c0);
  const uint64_t p1 = static_cast<uint64_t>(kMul1) * static_cast<uint64_t>(c2);
  const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
  const uint32_t lo0 = static_cast<uint32_t>(p0);
  const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
  const uint32_t lo1 = static_cast<uint32_t>(p1);
  c0 = hi1 ^ c1 ^ k0;
  c1 = lo1;
  c2 = hi0 ^ c3 ^ k1;
  c3 = lo0;
}

// Evaluate 10 rounds of Philox-4x32 on (seed, offset, subseq, ctr) and map
// the primary 32-bit lane to a uniform float32 strictly in [0.0f, 1.0f)
// (2^24 exact dyadic grid points: k / 2^24 for k in [0, 2^24 - 1]).
// Strictly < 1.0f avoids curand_uniform's 1.0f endpoint edge case.
TND_SAMPLING_HD float philox_uniform_f32(
    uint64_t seed, uint64_t offset, uint32_t subseq, uint32_t ctr = 0u) {
  constexpr uint32_t kWeyl0 = 0x9E3779B9u;
  constexpr uint32_t kWeyl1 = 0xBB67AE85u;
  uint32_t c0 = static_cast<uint32_t>(offset);
  uint32_t c1 = static_cast<uint32_t>(offset >> 32);
  uint32_t c2 = subseq;
  uint32_t c3 = ctr;
  uint32_t k0 = static_cast<uint32_t>(seed);
  uint32_t k1 = static_cast<uint32_t>(seed >> 32);

#pragma unroll
  for (int r = 0; r < 10; ++r) {
    philox4x32_round(c0, c1, c2, c3, k0, k1);
    k0 += kWeyl0;
    k1 += kWeyl1;
  }
  return static_cast<float>(c0 >> 8) * (1.0f / 16777216.0f);
}

#undef TND_SAMPLING_HD

}  // namespace sampling_rng

// Single-launch GPU speculative verification kernel launcher.
// Instantiated in csrc/sampling/spec_verify.cu for float, __half, __nv_bfloat16.
template <typename T>
void launch_spec_verify_T(
    const T* logits,               // [total_rows, vocab_size]
    const int32_t* logit_offsets,  // [batch_size] start row in logits per req
    const int32_t* draft_tokens,   // [batch_size, k_max]
    const int32_t* spec_k,         // [batch_size] per-row drafts in [0, k_max]
    const float* temperatures,     // [batch_size] (== 0 => greedy argmax; < 0 => unscaled T=1.0)
    const int32_t* top_ks,         // [batch_size] (<= 0 or >= V => disabled)
    const float* top_ps,           // [batch_size] (>= 1.0 => disabled)
    const float* min_ps,           // [batch_size] (<= 0 => disabled)
    const uint64_t* seeds,         // [batch_size]
    const uint64_t* offsets,       // [batch_size]
    const int32_t* ignore_eos,     // [batch_size] (nullable => all 0)
    const int32_t* eos_ids,        // [num_eos] (nullable when num_eos == 0)
    int32_t* packed_out,           // [batch_size, k_max + 3]
    int batch_size,
    int total_rows,
    int vocab_size,
    int k_max,
    int num_eos,
    cudaStream_t stream);

}  // namespace tnd
