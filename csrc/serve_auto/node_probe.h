#pragma once

// Node probe for `tnd-serve`: the GPUs this process will hand out and the host
// memory. GPUs come from NVML, loaded with dlopen so the binary builds and runs
// on a machine without the driver (it then sees no GPU). No CUDA context is
// created: the ranks it starts own their GPUs.

#include <optional>
#include <string>
#include <vector>

#include "csrc/serve_auto/serve_plan.h"

namespace tnd::serve_auto {

// The system-wide NVML facts that are not per GPU. A field stays nullopt when NVML lacks the call
// or the call fails: unknown is never an error.
struct NvmlSystemInfo {
  std::optional<std::string> driver_version;  // nvmlSystemGetDriverVersion
  std::optional<int> cuda_driver_version;     // nvmlSystemGetCudaDriverVersion_v2, else the v1 name
};

// Every GPU on the machine in NVML index order (the order `nvidia-smi` and
// CUDA_VISIBLE_DEVICES indices use), or nullopt when NVML cannot be loaded or
// initialised (no driver). Each GpuInfo carries its active NVLink link count.
// `system`, when given, receives the driver and CUDA driver versions.
std::optional<std::vector<GpuInfo>> enumerate_nvml(NvmlSystemInfo *system = nullptr);

// The GPUs a process with this CUDA_VISIBLE_DEVICES value gets.
//   unset          every machine GPU.
//   "2,3"          those indices, in that order; unknown indices are dropped.
//   UUIDs or MIG   the count is kept, each described by the first machine GPU.
//   ""             none.
std::vector<GpuInfo> select_visible(const std::vector<GpuInfo> &machine,
                                    const char *cuda_visible_devices);

// The GPU indices (as strings) a launcher may hand to its ranks, one per GPU:
// the CUDA_VISIBLE_DEVICES entries when set, else "0".."count-1".
std::vector<std::string> visible_gpu_ids(const char *cuda_visible_devices, int machine_count);

// MemAvailable from a /proc/meminfo-format file, in bytes; nullopt when absent.
std::optional<uint64_t> probe_host_memory(const std::string &path = "/proc/meminfo");

// enumerate_nvml + select_visible($CUDA_VISIBLE_DEVICES) + probe_host_memory, plus the driver and CUDA
// driver versions. `machine`, when given, receives every GPU on the machine (what enumerate_nvml
// returned), which a launcher needs to hand out GPU ids.
NodeProbe probe_node(std::optional<std::vector<GpuInfo>> *machine = nullptr);

// A node this machine is not: `<family>x<count>`, for `tnd-serve --dry-run --assume-node`. It lets a CPU box
// run the real planner for a GPU node that has not been bought yet (the benchmark harness checks a contract's TND
// arm this way, before `buy`). Families are the ones the serving profiles know, with the GPU name, memory and
// compute capability the planner's own tests use: b300, b200, h200, h100, and the small-GPU cards rtx5090,
// rtx5080, rtx5060ti8, rtx4090, l4, a100-40, a100-80. Count is 1 to 16. The host memory
// is left unset: no plan decision reads it. nullopt, with `*error` set, for anything else.
std::optional<NodeProbe> assumed_node(const std::string &spec, std::string *error);

}  // namespace tnd::serve_auto
