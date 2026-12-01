#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define TND_MARLIN_HD __host__ __device__ __forceinline__
#else
#if defined(__GNUC__) || defined(__clang__)
#define TND_MARLIN_HD inline __attribute__((always_inline))
#else
#define TND_MARLIN_HD inline
#endif
#endif

namespace tnd {
namespace marlin {

// Decode a two's-complement INT4 nibble to the exact [-8, 7] domain used by
// w4a16_quantize_torch. This helper is shared by the offline deterministic
// layout benchmark and the CUDA v2 register-dequant path.
TND_MARLIN_HD constexpr std::int8_t sign_extend_s4(std::uint32_t nibble) {
  const std::int32_t value = static_cast<std::int32_t>(nibble & 0x0FU);
  return static_cast<std::int8_t>(value - ((value & 0x08) << 1));
}

TND_MARLIN_HD void unpack_s4x8(std::uint32_t packed, std::int8_t* output) {
#pragma unroll
  for (int index = 0; index < 8; ++index) {
    output[index] = sign_extend_s4(packed >> (index * 4));
  }
}

TND_MARLIN_HD std::uint32_t pack_s4x8(const std::int8_t* input) {
  std::uint32_t packed = 0;
#pragma unroll
  for (int index = 0; index < 8; ++index) {
    packed |= (static_cast<std::uint32_t>(input[index]) & 0x0FU)
              << (index * 4);
  }
  return packed;
}

}  // namespace marlin
}  // namespace tnd

#undef TND_MARLIN_HD
