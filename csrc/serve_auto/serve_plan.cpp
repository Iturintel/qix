#include "csrc/serve_auto/serve_plan.h"

#include <algorithm>
#include <cctype>
#include <cstdio>

namespace tnd::serve_auto {

namespace {
// Memory at or above this reads as an H200. See NodeProbe::gpu_family().
constexpr uint64_t kH200MinMemoryBytes = 100ull << 30;
}  // namespace

namespace {

std::string family_of(const GpuInfo &g) {
  std::string name = g.name;
  std::transform(name.begin(), name.end(), name.begin(),
                 [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
  const int maj = g.cc_major, min = g.cc_minor;
  // GH200 is a Hopper die on a Grace host with its own memory layout, and its
  // name contains "H200". It has no profile row yet, so it must not borrow the
  // H200 one. This test runs before the H200 name match for that reason.
  if (name.find("GH200") != std::string::npos || name.find("GRACE") != std::string::npos) {
    return "other";
  }
  if (name.find("B300") != std::string::npos || (maj == 10 && min == 3)) return "b300";
  if (name.find("B200") != std::string::npos || (maj == 10 && min == 0)) return "b200";
  if (name.find("H200") != std::string::npos) return "h200";
  if (name.find("H100") != std::string::npos) return "h100";
  // A Hopper card whose name carries neither "H100" nor "H200" (a driver that
  // reports a bare "NVIDIA GPU", or a variant such as H800). Split by memory:
  // H100 is 80 GiB and H100 NVL 94 GiB, H200 is 141 GiB, so 100 GiB separates
  // them with margin on both sides. An unknown memory (0) reads as h100.
  if (maj == 9) return g.memory_bytes >= kH200MinMemoryBytes ? "h200" : "h100";
  return "other";
}

}  // namespace

std::string NodeProbe::gpu_family() const {
  if (gpus.empty()) return "none";
  const std::string first = family_of(gpus.front());
  for (const auto &g : gpus)
    if (family_of(g) != first) return "other";
  return first;
}

bool NodeProbe::every_gpu_family_in(const std::vector<std::string> &families) const {
  if (gpus.empty()) return false;
  for (const auto &g : gpus)
    if (std::find(families.begin(), families.end(), family_of(g)) == families.end()) return false;
  return true;
}

const GpuInfo *NodeProbe::smallest_gpu() const {
  const GpuInfo *best = nullptr;
  for (const auto &g : gpus)
    if (best == nullptr || g.memory_bytes < best->memory_bytes) best = &g;
  return best;
}

uint64_t NodeProbe::min_gpu_memory_bytes() const {
  const GpuInfo *g = smallest_gpu();
  return g == nullptr ? 0 : g->memory_bytes;
}

bool NodeProbe::gpus_differ() const {
  for (const auto &g : gpus)
    if (g.name != gpus.front().name || g.memory_bytes != gpus.front().memory_bytes) return true;
  return false;
}

std::string NodeProbe::describe() const {
  if (gpus.empty()) return "no GPU visible";
  const GpuInfo &g = gpus.front();
  char buf[256];
  const std::string cc = (g.cc_major || g.cc_minor)
                             ? "sm_" + std::to_string(g.cc_major) + std::to_string(g.cc_minor)
                             : "sm_?";
  std::snprintf(buf, sizeof(buf), "%dx %s (%s, %.0f GiB", gpu_count(), g.name.c_str(), cc.c_str(),
                static_cast<double>(g.memory_bytes) / (1ull << 30));
  std::string out = buf;
  if (g.nvlink_active_links >= 0) out += ", NVLink " + std::to_string(g.nvlink_active_links) + " links";
  out += ")";
  if (gpus_differ()) {
    const GpuInfo &s = *smallest_gpu();
    std::snprintf(buf, sizeof(buf), "; smallest %s (%.0f GiB)", s.name.c_str(),
                  static_cast<double>(s.memory_bytes) / (1ull << 30));
    out += buf;
  }
  if (host_mem_available_bytes) {
    std::snprintf(buf, sizeof(buf), ", host %.0f GiB available",
                  static_cast<double>(*host_mem_available_bytes) / (1ull << 30));
    out += buf;
  }
  if (driver_version && !driver_version->empty()) out += ", driver " + *driver_version;
  if (cuda_driver_version) out += ", CUDA " + cuda_version_text(*cuda_driver_version);
  return out;
}

std::string cuda_version_text(int version) {
  if (version <= 0) return "unknown";
  return std::to_string(version / 1000) + "." + std::to_string((version % 1000) / 10);
}

}  // namespace tnd::serve_auto
