#include "csrc/serve_auto/node_probe.h"

#include <dlfcn.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <utility>

namespace tnd::serve_auto {

namespace {

// The NVML entry points this probe uses, declared here so the build needs no
// nvml.h. Signatures follow the NVML API (all return nvmlReturn_t, 0 = success).
struct NvmlMemory {
  unsigned long long total;
  unsigned long long free;
  unsigned long long used;
};
using NvmlDevice = void *;
using FnInit = int (*)();
using FnShutdown = int (*)();
using FnCount = int (*)(unsigned int *);
using FnHandle = int (*)(unsigned int, NvmlDevice *);
using FnName = int (*)(NvmlDevice, char *, unsigned int);
using FnMemory = int (*)(NvmlDevice, NvmlMemory *);
using FnCc = int (*)(NvmlDevice, int *, int *);
using FnDriverVersion = int (*)(char *, unsigned int);
using FnCudaDriverVersion = int (*)(int *);
using FnNvLinkState = int (*)(NvmlDevice, unsigned int, int *);

// NVML_NVLINK_MAX_LINKS in nvml.h: the highest link count any GPU reports (18 on Hopper and Blackwell).
// Copied here because this file has no nvml.h.
constexpr unsigned int kNvmlNvLinkMaxLinks = 18;
// nvmlReturn_t NVML_ERROR_NOT_SUPPORTED: what a GPU with no NVLink (a PCIe part) answers.
constexpr int kNvmlErrorNotSupported = 3;
// nvmlEnableState_t NVML_FEATURE_ENABLED: a link in the active state.
constexpr int kNvmlFeatureEnabled = 1;

// Links in the active state on one GPU, or -1 when that cannot be told. Walks link indices 0.. and
// stops at the first call that does not succeed (an index past the GPU's last link, or no NVLink at all).
// A first call answering "not supported" means the GPU has no NVLink: 0. Any other first failure
// (not initialised, no permission) says nothing about the GPU, so it stays unknown.
int count_active_nvlinks(FnNvLinkState state_fn, NvmlDevice dev) {
  if (!state_fn) return -1;
  int active = 0;
  for (unsigned int link = 0; link < kNvmlNvLinkMaxLinks; ++link) {
    int state = 0;
    const int rc = state_fn(dev, link, &state);
    if (rc != 0) return link == 0 && rc != kNvmlErrorNotSupported ? -1 : active;
    if (state == kNvmlFeatureEnabled) ++active;
  }
  return active;
}

std::vector<std::string> split_commas(const std::string &s) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string part;
  while (std::getline(ss, part, ',')) {
    const auto b = part.find_first_not_of(" \t");
    const auto e = part.find_last_not_of(" \t");
    if (b == std::string::npos) continue;
    out.push_back(part.substr(b, e - b + 1));
  }
  return out;
}

bool all_digits(const std::string &s) {
  return !s.empty() && std::all_of(s.begin(), s.end(), [](unsigned char c) { return std::isdigit(c); });
}

}  // namespace

std::optional<std::vector<GpuInfo>> enumerate_nvml(NvmlSystemInfo *system) {
  void *lib = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
  if (!lib) lib = dlopen("libnvidia-ml.so", RTLD_NOW | RTLD_LOCAL);
  if (!lib) return std::nullopt;
  auto sym = [&](const char *a, const char *b = nullptr) -> void * {
    void *p = dlsym(lib, a);
    return (p || !b) ? p : dlsym(lib, b);
  };
  auto init = reinterpret_cast<FnInit>(sym("nvmlInit_v2", "nvmlInit"));
  auto shutdown = reinterpret_cast<FnShutdown>(sym("nvmlShutdown"));
  auto count = reinterpret_cast<FnCount>(sym("nvmlDeviceGetCount_v2", "nvmlDeviceGetCount"));
  auto handle = reinterpret_cast<FnHandle>(sym("nvmlDeviceGetHandleByIndex_v2", "nvmlDeviceGetHandleByIndex"));
  auto name = reinterpret_cast<FnName>(sym("nvmlDeviceGetName"));
  auto memory = reinterpret_cast<FnMemory>(sym("nvmlDeviceGetMemoryInfo"));
  auto cc = reinterpret_cast<FnCc>(sym("nvmlDeviceGetCudaComputeCapability"));
  // Optional: a driver without these leaves the field unknown.
  auto driver_version = reinterpret_cast<FnDriverVersion>(sym("nvmlSystemGetDriverVersion"));
  auto cuda_driver_version =
      reinterpret_cast<FnCudaDriverVersion>(sym("nvmlSystemGetCudaDriverVersion_v2", "nvmlSystemGetCudaDriverVersion"));
  auto nvlink_state = reinterpret_cast<FnNvLinkState>(sym("nvmlDeviceGetNvLinkState"));
  if (!init || !shutdown || !count || !handle || !name || !memory) {
    dlclose(lib);
    return std::nullopt;
  }
  if (init() != 0) {
    dlclose(lib);
    return std::nullopt;
  }
  if (system) {
    char buf[96] = {0};
    if (driver_version && driver_version(buf, sizeof(buf)) == 0 && buf[0] != '\0') system->driver_version = std::string(buf);
    int cuda = 0;
    if (cuda_driver_version && cuda_driver_version(&cuda) == 0 && cuda > 0) system->cuda_driver_version = cuda;
  }
  std::vector<GpuInfo> out;
  unsigned int n = 0;
  if (count(&n) == 0) {
    for (unsigned int i = 0; i < n; ++i) {
      NvmlDevice dev = nullptr;
      GpuInfo g;
      if (handle(i, &dev) != 0) {
        g.name = "unknown";
        out.push_back(g);
        continue;
      }
      char buf[96] = {0};
      g.name = name(dev, buf, sizeof(buf)) == 0 ? std::string(buf) : "unknown";
      NvmlMemory mem{};
      if (memory(dev, &mem) == 0) g.memory_bytes = mem.total;
      if (cc) {
        int maj = 0, min = 0;
        if (cc(dev, &maj, &min) == 0) {
          g.cc_major = maj;
          g.cc_minor = min;
        }
      }
      g.nvlink_active_links = count_active_nvlinks(nvlink_state, dev);
      out.push_back(g);
    }
  }
  shutdown();
  dlclose(lib);
  return out;
}

std::vector<GpuInfo> select_visible(const std::vector<GpuInfo> &machine,
                                    const char *cuda_visible_devices) {
  if (cuda_visible_devices == nullptr) return machine;
  const auto vis = split_commas(cuda_visible_devices);
  std::vector<GpuInfo> out;
  if (std::all_of(vis.begin(), vis.end(), all_digits)) {
    for (const auto &v : vis) {
      const size_t idx = std::strtoul(v.c_str(), nullptr, 10);
      if (idx < machine.size()) out.push_back(machine[idx]);
    }
    return out;
  }
  // UUIDs or MIG names: keep the count, describe them by the first GPU.
  if (!machine.empty()) out.assign(vis.size(), machine.front());
  return out;
}

std::vector<std::string> visible_gpu_ids(const char *cuda_visible_devices, int machine_count) {
  if (cuda_visible_devices != nullptr && *cuda_visible_devices != '\0')
    return split_commas(cuda_visible_devices);
  std::vector<std::string> out;
  for (int i = 0; i < machine_count; ++i) out.push_back(std::to_string(i));
  return out;
}

std::optional<uint64_t> probe_host_memory(const std::string &path) {
  std::ifstream f(path);
  if (!f) return std::nullopt;
  std::string line;
  while (std::getline(f, line)) {
    if (line.rfind("MemAvailable:", 0) == 0) {
      std::istringstream ss(line.substr(13));
      uint64_t kb = 0;
      if (ss >> kb) return kb * 1024ull;
      return std::nullopt;
    }
  }
  return std::nullopt;
}

NodeProbe probe_node(std::optional<std::vector<GpuInfo>> *machine) {
  NodeProbe node;
  NvmlSystemInfo system;
  auto all = enumerate_nvml(&system);
  if (all) node.gpus = select_visible(*all, std::getenv("CUDA_VISIBLE_DEVICES"));
  node.host_mem_available_bytes = probe_host_memory();
  node.driver_version = system.driver_version;
  node.cuda_driver_version = system.cuda_driver_version;
  if (machine) *machine = std::move(all);
  return node;
}

std::optional<NodeProbe> assumed_node(const std::string &spec, std::string *error) {
  struct Family {
    const char *key;
    GpuInfo gpu;
  };
  static const Family kFamilies[] = {
      {"b300", {"NVIDIA B300 SXM6 AC", 268ull << 30, 10, 3}},
      {"b200", {"NVIDIA B200", 179ull << 30, 10, 0}},
      {"h200", {"NVIDIA H200", 141ull << 30, 9, 0}},
      {"h100", {"NVIDIA H100 80GB HBM3", 80ull << 30, 9, 0}},
      // The small-GPU nodes (audit 2026-12-16). Memory is the total nvidia-smi lists for the
      // card, in MiB; no probe of ours has recorded these, so a real node may differ by a few MiB.
      // The tests build the same GPUs by hand (tests/test_serve_auto.cpp, kRtx5090 ...).
      {"rtx5090", {"NVIDIA GeForce RTX 5090", 32607ull << 20, 12, 0}},
      {"rtx5080", {"NVIDIA GeForce RTX 5080", 16303ull << 20, 12, 0}},
      {"rtx5060ti8", {"NVIDIA GeForce RTX 5060 Ti", 8151ull << 20, 12, 0}},
      {"rtx4090", {"NVIDIA GeForce RTX 4090", 24564ull << 20, 8, 9}},
      {"l4", {"NVIDIA L4", 23034ull << 20, 8, 9}},
      {"a100-40", {"NVIDIA A100-SXM4-40GB", 40960ull << 20, 8, 0}},
      {"a100-80", {"NVIDIA A100-SXM4-80GB", 81920ull << 20, 8, 0}},
  };
  auto fail = [&](const std::string &why) -> std::optional<NodeProbe> {
    if (error) {
      std::string known;
      for (const auto &f : kFamilies) known += (known.empty() ? "" : ", ") + std::string(f.key);
      *error = "--assume-node '" + spec + "': " + why + " (form: <family>x<count>, family one of " + known +
               ", count 1 to 16, for example b200x4)";
    }
    return std::nullopt;
  };
  // The last 'x': a family name may hold one (rtx5090x2).
  const auto x = spec.rfind('x');
  if (x == std::string::npos || x == 0 || x + 1 >= spec.size()) return fail("no <family>x<count>");
  const std::string family = spec.substr(0, x), count_text = spec.substr(x + 1);
  if (count_text.find_first_not_of("0123456789") != std::string::npos || count_text.size() > 2) {
    return fail("the count is not a number from 1 to 16");
  }
  const int count = std::stoi(count_text);
  if (count < 1 || count > 16) return fail("the count is not a number from 1 to 16");
  for (const auto &f : kFamilies) {
    if (family == f.key) {
      NodeProbe node;
      node.gpus.assign(static_cast<size_t>(count), f.gpu);
      return node;
    }
  }
  return fail("unknown GPU family '" + family + "'");
}

}  // namespace tnd::serve_auto
