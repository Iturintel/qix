// SM count for CUTLASS's persistent tile schedulers, queried once per device.
//
// Left at 0 in KernelHardwareInfo, CUTLASS calls cudaGetDeviceProperties on
// every launch, which copies a large struct and costs more than a small GEMM.
// Shared by the FP8 TMA GEMM (fp8_gemm_tma.cuh) and the grouped expert GEMM
// (moe/moe_grouped_gemm.cuh). Unnamed namespace: each TU keeps its own copy, so
// TUs built for different GPU targets never share a symbol.
#pragma once

#include <cuda_runtime.h>

#include "cutlass/kernel_hardware_info.h"

namespace {
namespace tnd_cutlass_hw {

constexpr int kMaxCachedDevices = 16;

inline int sm_count_for_current_device(int* device_id_out) {
  static int cached[kMaxCachedDevices] = {};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
  *device_id_out = dev;
  if (dev < 0 || dev >= kMaxCachedDevices) {
    return cutlass::KernelHardwareInfo::query_device_multiprocessor_count(dev);
  }
  if (cached[dev] == 0) {
    cached[dev] = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(dev);
  }
  return cached[dev];
}

}  // namespace tnd_cutlass_hw
}  // namespace
