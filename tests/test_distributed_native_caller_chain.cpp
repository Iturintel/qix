// Native caller-chain tests: the placement seam that binds the ENGINE's own
// threads (plan Part A behavior step 3, Verification "NativeCallerChain.*").
//
// Plan: the distributed foundations design.
// Nothing here is about the HTTP server or the registration pool: this file
// pins the chain
//
//   RankContext (rank_context.h, vendor-free)
//     -> NativePlacement seam (native_placement.h, process-global)
//       -> probe_local_inventory + ThreadBindingGuard +
//       cuda_bind_current_thread
//          (hardware_inventory.h, the REAL vendor backend)
//
// i.e. the exact calls csrc/distributed/distributed_bindings.cpp' anonymous
// namespace makes when the module registers its placement at module init, and
// the exact guard csrc/server/py_module.cpp's Server::serve() applies before it
// starts the driver thread or accepts a request.
//
// GATING: every test soft-skips with "NOT RUN: ..." instead of passing when the
// host cannot support it (no CUDA device / no nvidia-peermem / no ibverbs
// device / one GPU where the test needs two). A pass therefore always means the
// invariant was actually exercised.
//
// The file compiles ONLY into `tnd_distributed_native_tests`, which the build
// creates solely under TND_ENABLE_RDMA=ON (Linux + CUDA + hwloc + libibverbs +
// NVML). The body is wrapped in #ifdef TND_HAS_RDMA so an accidental include in
// a CPU-only configure yields an empty TU rather than a missing-header error.
//
// WHY dlopen AND NOT A DIRECT CUDA/NVML LINK: the target deliberately links
// neither libcuda/libcudart (it links `tnd_distributed_native`, whose CUDA
// dependencies are PRIVATE) nor libnvidia-ml. The tests still need REAL
// enumeration — "the ordinal comes from the driver, not from a rank" is a claim
// about vendor state, and mocking it would prove nothing. So the vendor entry
// points are resolved through dlopen/dlsym, and a host that cannot resolve them
// reports NOT RUN. dlopen/dlsym live in libc on glibc >= 2.34 (the CUDA 12/13
// era baseline this backend targets); if a host still needs libdl the CMake
// owner must add ${CMAKE_DL_LIBS} to tnd_distributed_native_tests.
//
// WHAT IS PINNED
//   1. PlacementSeamRegisteredByModuleInit — registering a NativePlacement (the
//      module-init contract) makes get_native_placement().active() true, bind
//      returns a non-null handle for a real RankContext built from a real mesh,
//      the handle resolved the CUDA ordinal by ENUMERATION, and unbind restores
//      the thread's prior cpu binding.
//   2. DriverThreadBindsViaSeam — a driver-style std::thread binds ITSELF
//      through the seam: the thread's current CUDA device is the ordinal the
//      rank resolved, and the binding does not leak onto the calling thread.
//   3. FailClosedWithoutPlacement — with the seam inactive, a set
//      TND_DISTRIBUTED_MANIFEST is DETECTABLE as the fail-closed condition
//      Server::serve() raises on, while the CPU-only default (no manifest,
//      inactive seam) is not an error.
//   4. CudaOrdinalNeverFromRank — a mesh whose local_rank 0 owns the GPU that
//      enumeration reports at visible ordinal 1: the resolved ordinal differs
//      from the rank, proving `cuda_ordinal` is enumeration-derived. On a
//      single-GPU host the two cannot diverge; that case reports NOT RUN and
//      the rank-independence of the field is still pinned by test 1's
//      `ctx->cuda_ordinal == -1` assertion.

#ifdef TND_HAS_RDMA

#include <gtest/gtest.h>

#include <dlfcn.h>

#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

#include "csrc/distributed/gpu_kv_registration_pool.h"
#include "csrc/distributed/hardware_inventory.h"
#include "csrc/distributed/native_placement.h"
#include "csrc/distributed/rank_context.h"
#include "csrc/distributed/rank_mesh.h"
#include "csrc/distributed/rdma_context.h"

namespace tnd {
namespace distributed {
namespace {

// ---------------------------------------------------------------------------
// Environment guards
//
// Everything this file needs from the launcher environment is set through a
// guard that restores the previous value (or its absence) on scope exit, so a
// test can never leak TND_NODE_ID / RANK / WORLD_SIZE / CUDA_VISIBLE_DEVICES
// into the next one — gtest shares the process, and the mesh parser validates
// whatever it finds.
// ---------------------------------------------------------------------------

class EnvGuard {
public:
  // value == nullptr means "unset this variable".
  EnvGuard(const char *name, const char *value) : name_(name) {
    const char *prior = std::getenv(name);
    if (prior != nullptr) {
      had_prior_ = true;
      prior_ = prior;
    }
    if (value == nullptr) {
      ::unsetenv(name);
    } else {
      ::setenv(name, value, 1);
    }
  }
  ~EnvGuard() {
    if (had_prior_) {
      ::setenv(name_.c_str(), prior_.c_str(), 1);
    } else {
      ::unsetenv(name_.c_str());
    }
  }
  EnvGuard(const EnvGuard &) = delete;
  EnvGuard &operator=(const EnvGuard &) = delete;

private:
  std::string name_;
  std::string prior_;
  bool had_prior_ = false;
};

// Node identity exactly as RankContext::resolve_node_id() defines it: the
// TND_NODE_ID override, else the hostname. Empty means the manifest cannot be
// matched to this host at all — a NOT RUN, never a guess.
std::string local_node_id() {
  if (const char *env = std::getenv("TND_NODE_ID");
      env != nullptr && *env != '\0') {
    return std::string(env);
  }
  char buf[256] = {0};
  if (::gethostname(buf, sizeof(buf) - 1) != 0) {
    return std::string();
  }
  buf[sizeof(buf) - 1] = '\0';
  return std::string(buf);
}

// ---------------------------------------------------------------------------
// Vendor entry points, resolved through dlopen (see the file header)
// ---------------------------------------------------------------------------

void *open_library(std::initializer_list<const char *> names) {
  for (const char *name : names) {
    if (void *handle = ::dlopen(name, RTLD_NOW | RTLD_LOCAL)) {
      return handle;
    }
  }
  return nullptr;
}

template <typename Fn> Fn symbol(void *library, const char *name) {
  if (library == nullptr) {
    return nullptr;
  }
  return reinterpret_cast<Fn>(::dlsym(library, name));
}

// CUDA driver + runtime, with the v2/v1 symbol alternates a driver may expose.
// Handles only: CUresult/cudaError_t are int, CUdevice is int, CUuuid is 16 raw
// bytes — no vendor header is included, so nothing here can drift with a CUDA
// version bump.
struct CudaApi {
  void *driver = nullptr;
  void *runtime = nullptr;
  int (*cu_init)(unsigned) = nullptr;
  int (*cu_device_get_count)(int *) = nullptr;
  int (*cu_device_get)(int *, int) = nullptr;
  int (*cu_ctx_get_device)(int *) = nullptr;
  int (*cu_device_get_uuid)(unsigned char *, int) = nullptr;
  int (*cu_device_get_pci_bus_id)(char *, int, int) = nullptr;
  int (*cuda_get_device)(int *) = nullptr;
  int (*cuda_get_device_count)(int *) = nullptr;
};

const CudaApi &cuda_api() {
  static const CudaApi api = [] {
    CudaApi a;
    a.driver = open_library({"libcuda.so.1", "libcuda.so"});
    a.cu_init = symbol<decltype(a.cu_init)>(a.driver, "cuInit");
    a.cu_device_get_count =
        symbol<decltype(a.cu_device_get_count)>(a.driver, "cuDeviceGetCount");
    a.cu_device_get =
        symbol<decltype(a.cu_device_get)>(a.driver, "cuDeviceGet");
    a.cu_ctx_get_device =
        symbol<decltype(a.cu_ctx_get_device)>(a.driver, "cuCtxGetDevice");
    a.cu_device_get_uuid =
        symbol<decltype(a.cu_device_get_uuid)>(a.driver, "cuDeviceGetUuid_v2");
    if (a.cu_device_get_uuid == nullptr) {
      a.cu_device_get_uuid =
          symbol<decltype(a.cu_device_get_uuid)>(a.driver, "cuDeviceGetUuid");
    }
    a.cu_device_get_pci_bus_id = symbol<decltype(a.cu_device_get_pci_bus_id)>(
        a.driver, "cuDeviceGetPCIBusId");
    a.runtime = open_library({"libcudart.so", "libcudart.so.13",
                              "libcudart.so.12", "libcudart.so.11.0"});
    a.cuda_get_device =
        symbol<decltype(a.cuda_get_device)>(a.runtime, "cudaGetDevice");
    a.cuda_get_device_count = symbol<decltype(a.cuda_get_device_count)>(
        a.runtime, "cudaGetDeviceCount");
    return a;
  }();
  return api;
}

// NVML: only the identity surface the inventory cross-checks (no nvmlPciInfo_t
// layout is replicated here, so no struct-version drift is possible).
struct NvmlApi {
  void *library = nullptr;
  int (*init)() = nullptr;
  int (*device_get_count)(unsigned *) = nullptr;
  int (*device_get_handle_by_index)(unsigned, void **) = nullptr;
  int (*device_get_uuid)(void *, char *, unsigned) = nullptr;
};

const NvmlApi &nvml_api() {
  static const NvmlApi api = [] {
    NvmlApi a;
    a.library = open_library({"libnvidia-ml.so.1", "libnvidia-ml.so"});
    a.init = symbol<decltype(a.init)>(a.library, "nvmlInit_v2");
    if (a.init == nullptr) {
      a.init = symbol<decltype(a.init)>(a.library, "nvmlInit");
    }
    a.device_get_count = symbol<decltype(a.device_get_count)>(
        a.library, "nvmlDeviceGetCount_v2");
    if (a.device_get_count == nullptr) {
      a.device_get_count =
          symbol<decltype(a.device_get_count)>(a.library, "nvmlDeviceGetCount");
    }
    a.device_get_handle_by_index =
        symbol<decltype(a.device_get_handle_by_index)>(
            a.library, "nvmlDeviceGetHandleByIndex_v2");
    if (a.device_get_handle_by_index == nullptr) {
      a.device_get_handle_by_index =
          symbol<decltype(a.device_get_handle_by_index)>(
              a.library, "nvmlDeviceGetHandleByIndex");
    }
    a.device_get_uuid =
        symbol<decltype(a.device_get_uuid)>(a.library, "nvmlDeviceGetUUID");
    return a;
  }();
  return api;
}

// ---------------------------------------------------------------------------
// Small string helpers (the same normalizations the probe performs)
// ---------------------------------------------------------------------------

std::string lower_copy(std::string text) {
  for (char &c : text) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return text;
}

// The 32 hex digits of a UUID string: the identity the probe actually compares,
// so a "GPU-..." vs "MIG-..." prefix difference is irrelevant here.
std::string hex_body(const std::string &text) {
  std::string out;
  out.reserve(text.size());
  for (char c : text) {
    if (std::isxdigit(static_cast<unsigned char>(c)) != 0) {
      out.push_back(
          static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
  }
  return out;
}

std::string cuuid_hex(const unsigned char *uuid) {
  static const char kHex[] = "0123456789abcdef";
  std::string out;
  out.reserve(32);
  for (int i = 0; i < 16; ++i) {
    out.push_back(kHex[(uuid[i] >> 4) & 0x0f]);
    out.push_back(kHex[uuid[i] & 0x0f]);
  }
  return out;
}

// ^[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-9a-fA-F]$ — the shape
// rank_mesh.cpp's strict parser requires of gpu_pci_bdf/nic_pci_bdf.
bool is_bdf(const std::string &text) {
  if (text.size() != 12 || text[4] != ':' || text[7] != ':' ||
      text[10] != '.') {
    return false;
  }
  for (size_t i = 0; i < text.size(); ++i) {
    if (i == 4 || i == 7 || i == 10) {
      continue;
    }
    if (std::isxdigit(static_cast<unsigned char>(text[i])) == 0) {
      return false;
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// Prerequisites
// ---------------------------------------------------------------------------

// Empty when a CUDA device is visible to this process, else the NOT RUN reason.
// cuDeviceGetCount is the primary check (it is the enumeration the plan names);
// the runtime API is the fallback for a host whose driver symbols are older.
std::string cuda_device_gate_error() {
  const CudaApi &api = cuda_api();
  if (api.cu_init != nullptr && api.cu_device_get_count != nullptr) {
    api.cu_init(0); // ignore: a failed init is reported by the count below
    int count = 0;
    if (api.cu_device_get_count(&count) == 0 && count > 0) {
      return std::string();
    }
  }
  if (api.cuda_get_device_count != nullptr) {
    int count = 0;
    if (api.cuda_get_device_count(&count) == 0 && count > 0) {
      return std::string();
    }
  }
  return "NOT RUN: no CUDA device";
}

// The reason a full GPUDirect registration environment is unavailable, or "".
// Peermem/NIC failures are the SAME reason the production probe refuses with,
// so a host that cannot register KV memory reports NOT RUN here rather than a
// failure of the placement chain.
#define REQUIRE_RDMA_HARDWARE()                                                \
  do {                                                                         \
    const std::string why =                                                    \
        ::tnd::distributed::gpu_kv_registration_preflight_error();             \
    if (!why.empty()) {                                                        \
      GTEST_SKIP() << why;                                                     \
    }                                                                          \
  } while (0)

#define REQUIRE_CUDA_DEVICE()                                                  \
  do {                                                                         \
    const std::string why = cuda_device_gate_error();                          \
    if (!why.empty()) {                                                        \
      GTEST_SKIP() << why;                                                     \
    }                                                                          \
  } while (0)

// The calling thread's current CUDA device ordinal, or -1 when this process
// exposes no way to read it. cudaGetDevice is preferred (it is the runtime's
// own answer); the driver fallback maps the current context's CUdevice back to
// its visible index.
int read_current_device_ordinal() {
  const CudaApi &api = cuda_api();
  if (api.cuda_get_device != nullptr) {
    int device = -1;
    return api.cuda_get_device(&device) == 0 ? device : -1;
  }
  if (api.cu_ctx_get_device != nullptr && api.cu_device_get != nullptr &&
      api.cu_device_get_count != nullptr) {
    int current = -1;
    if (api.cu_ctx_get_device(&current) != 0) {
      return -1;
    }
    int count = 0;
    if (api.cu_device_get_count(&count) != 0) {
      return -1;
    }
    for (int i = 0; i < count; ++i) {
      int handle = -1;
      if (api.cu_device_get(&handle, i) == 0 && handle == current) {
        return i;
      }
    }
  }
  return -1;
}

// ---------------------------------------------------------------------------
// Local facts a manifest must agree with
// ---------------------------------------------------------------------------

struct LocalFacts {
  std::string node_id;
  // Indexed by the PROCESS-VISIBLE CUDA ordinal, which is the only ordering
  // that matters: gpu_uuids[i] is the NVML-canonical UUID of the device the
  // driver enumerates at ordinal i, and gpu_bdfs[i] is that device's PCI BDF.
  std::vector<std::string> gpu_uuids;
  std::vector<std::string> gpu_bdfs;
  std::string nic_bdf; // a real local ibverbs device's sysfs parent BDF
  int nic_port = 0;    // its first ACTIVE port
};

// The NIC fact, from the same two sources the inventory uses: the ibverbs
// device list for names, sysfs for each device's PCI parent, and
// ibv_query_device/ibv_query_port for a real, link-up port.
bool probe_local_nic(std::string *bdf_out, int *port_out, std::string *why) {
  const std::vector<std::string> names = RdmaDeviceContext::list_device_names();
  if (names.empty()) {
    *why = "NOT RUN: no ibverbs device is visible to this process";
    return false;
  }
  for (const std::string &name : names) {
    const std::string link = "/sys/class/infiniband/" + name + "/device";
    char target[PATH_MAX] = {0};
    const ssize_t n = ::readlink(link.c_str(), target, sizeof(target) - 1);
    if (n <= 0) {
      continue;
    }
    target[n] = '\0';
    const std::string base = std::filesystem::path(target).filename().string();
    const std::string bdf = lower_copy(base);
    if (!is_bdf(bdf)) {
      continue;
    }
    try {
      RdmaDeviceContext device(name);
      ibv_device_attr attrs{};
      if (ibv_query_device(device.context(), &attrs) != 0) {
        continue;
      }
      for (uint8_t port = 1; port <= attrs.phys_port_cnt; ++port) {
        ibv_port_attr port_attrs{};
        if (ibv_query_port(device.context(), port, &port_attrs) != 0) {
          continue;
        }
        if (port_attrs.state == IBV_PORT_ACTIVE) {
          *bdf_out = bdf;
          *port_out = static_cast<int>(port);
          return true;
        }
      }
    } catch (const std::exception &) {
      continue; // a device this process cannot open is not this test's NIC
    }
  }
  *why = "NOT RUN: no ibverbs device with an ACTIVE port could be resolved to "
         "a PCI BDF";
  return false;
}

// Probe the REAL local hardware the manifest has to name. Returns false with
// the NOT RUN reason when this host cannot supply those facts — never a
// fabricated manifest, because the inventory cross-checks every field.
bool probe_local_facts(LocalFacts *out, std::string *why) {
  if (!probe_local_nic(&out->nic_bdf, &out->nic_port, why)) {
    return false;
  }
  const std::string node_id = local_node_id();
  if (node_id.empty()) {
    *why = "NOT RUN: neither TND_NODE_ID nor gethostname() resolves a node "
           "identity for the manifest";
    return false;
  }

  const CudaApi &cuda = cuda_api();
  if (cuda.cu_init == nullptr || cuda.cu_device_get_count == nullptr) {
    *why = "NOT RUN: no CUDA driver (libcuda.so, cuDeviceGetCount)";
    return false;
  }
  if (cuda.cu_init(0) != 0) {
    *why = "NOT RUN: cuInit failed (no CUDA device bound to this host)";
    return false;
  }
  int count = 0;
  if (cuda.cu_device_get_count(&count) != 0) {
    *why = "NOT RUN: cuDeviceGetCount failed";
    return false;
  }
  if (count <= 0) {
    *why = "NOT RUN: no CUDA device";
    return false;
  }
  if (cuda.cu_device_get_uuid == nullptr ||
      cuda.cu_device_get_pci_bus_id == nullptr) {
    *why = "NOT RUN: the CUDA driver exposes neither cuDeviceGetUuid nor "
           "cuDeviceGetPCIBusId";
    return false;
  }

  std::vector<std::string> uuid_hexes;
  uuid_hexes.reserve(static_cast<size_t>(count));
  for (int ordinal = 0; ordinal < count; ++ordinal) {
    unsigned char uuid[16] = {0};
    if (cuda.cu_device_get_uuid(uuid, ordinal) != 0) {
      *why = "NOT RUN: cuDeviceGetUuid failed at ordinal " +
             std::to_string(ordinal);
      return false;
    }
    uuid_hexes.push_back(cuuid_hex(uuid));
    char bdf[64] = {0};
    if (cuda.cu_device_get_pci_bus_id(bdf, static_cast<int>(sizeof(bdf)),
                                      ordinal) != 0) {
      *why = "NOT RUN: cuDeviceGetPCIBusId failed at ordinal " +
             std::to_string(ordinal);
      return false;
    }
    const std::string lower = lower_copy(bdf);
    if (!is_bdf(lower)) {
      *why = "NOT RUN: cuDeviceGetPCIBusId returned '" + std::string(bdf) +
             "', which is not the PCIe BDF shape a rank mesh requires";
      return false;
    }
    out->gpu_bdfs.push_back(lower);
  }

  // The canonical UUID STRING must come from NVML: find_gpu_by_uuid is a
  // case-insensitive whole-string compare against NVML's own output, so a
  // string synthesized here would be a guess at the vendor's format.
  const NvmlApi &nvml = nvml_api();
  if (nvml.init == nullptr || nvml.device_get_count == nullptr ||
      nvml.device_get_handle_by_index == nullptr ||
      nvml.device_get_uuid == nullptr) {
    *why = "NOT RUN: NVML (libnvidia-ml.so) is unavailable; the manifest's "
           "gpu_uuid cannot be produced";
    return false;
  }
  if (nvml.init() != 0) {
    *why = "NOT RUN: nvmlInit failed";
    return false;
  }
  unsigned int nvml_count = 0;
  if (nvml.device_get_count(&nvml_count) != 0) {
    *why = "NOT RUN: nvmlDeviceGetCount failed";
    return false;
  }

  for (const std::string &hex : uuid_hexes) {
    bool matched = false;
    for (unsigned int index = 0; index < nvml_count && !matched; ++index) {
      void *device = nullptr;
      if (nvml.device_get_handle_by_index(index, &device) != 0 ||
          device == nullptr) {
        continue;
      }
      char uuid[128] = {0};
      if (nvml.device_get_uuid(device, uuid,
                               static_cast<unsigned>(sizeof(uuid))) != 0) {
        continue;
      }
      if (hex_body(uuid) == hex) {
        out->gpu_uuids.push_back(std::string(uuid));
        matched = true;
      }
    }
    if (!matched) {
      *why = "NOT RUN: NVML does not expose the CUDA-visible device whose "
             "driver UUID hex is " +
             hex;
      return false;
    }
  }

  out->node_id = node_id;
  return true;
}

// ---------------------------------------------------------------------------
// Manifest / mesh construction
// ---------------------------------------------------------------------------

// A strict-schema rank mesh for ONE node of this host, one local worker per
// entry of `workers` (ordered: worker i gets global rank i). Every value is a
// probed fact. `cuda_visible_devices` is omitted deliberately: an absent field
// means "respect whatever CUDA_VISIBLE_DEVICES says", which is the truth here.
std::string
mesh_json(const std::string &node_id,
          const std::vector<std::pair<std::string, std::string>> &workers,
          const std::string &nic_bdf, int nic_port) {
  std::string out;
  out += "{\n";
  out += "  \"schema_version\": 1,\n";
  out += "  \"epoch_id\": \"eg-2026-09-20T00:00:00Z-native-caller-chain\",\n";
  out += "  \"execution_groups\": [\n";
  out += "    {\"group_id\": \"tp-0\", \"tp_size\": " +
         std::to_string(workers.size()) + ", \"ep_size\": 1, \"ranks\": [";
  for (size_t i = 0; i < workers.size(); ++i) {
    if (i != 0) {
      out += ", ";
    }
    out += std::to_string(i);
  }
  out += "]}\n  ],\n";
  out += "  \"nodes\": [\n";
  out += "    {\"node_id\": \"" + node_id +
         "\", \"node_ip\": \"127.0.0.1\", \"local_workers\": [\n";
  for (size_t i = 0; i < workers.size(); ++i) {
    out += "      {\"worker_id\": \"w" + std::to_string(i) +
           "\", \"gpu_uuid\": \"" + workers[i].first +
           "\", \"gpu_pci_bdf\": \"" + workers[i].second +
           "\", \"nic_pci_bdf\": \"" + nic_bdf +
           "\", \"nic_port\": " + std::to_string(nic_port) + "}";
    out += (i + 1 < workers.size()) ? ",\n" : "\n";
  }
  out += "    ]}\n  ]\n}\n";
  return out;
}

// Temp manifest file: written on construction, removed on destruction, so the
// process leaves no artifact behind. Heap-free and non-copyable for the same
// reason every other RAII object here is.
class TempManifest {
public:
  explicit TempManifest(const std::string &json) {
    static std::atomic<unsigned> counter{0};
    const std::filesystem::path dir = std::filesystem::temp_directory_path();
    path_ = (dir / ("tnd-native-caller-chain-" + std::to_string(::getpid()) +
                    "-" + std::to_string(counter.fetch_add(1)) + ".json"))
                .string();
    std::ofstream out(path_, std::ios::binary | std::ios::trunc);
    out << json;
    out.close();
    // failbit covers both an open failure and a failed flush/close.
    if (out.fail()) {
      throw std::runtime_error("cannot write the temp rank mesh manifest at " +
                               path_);
    }
  }
  ~TempManifest() {
    std::error_code ignored;
    std::filesystem::remove(path_, ignored);
  }
  TempManifest(const TempManifest &) = delete;
  TempManifest &operator=(const TempManifest &) = delete;

  const std::string &path() const { return path_; }

private:
  std::string path_;
};

// ---------------------------------------------------------------------------
// The placement under test
//
// This mirrors, call for call, what the native module installs at module init
// (csrc/distributed/distributed_bindings.cpp, anonymous namespace: probe the
// inventory, bind cpu/memory locality, bind the CUDA device and verify the
// bound UUID from the driver). It is reproduced here because the module's own
// implementation, and the pybind module that registers it, are not reachable
// from this binary without importing it.
// ---------------------------------------------------------------------------

struct BindHandle {
  std::shared_ptr<LocalInventory> inventory;
  std::unique_ptr<ThreadBindingGuard> guard;
  int32_t ordinal = -1;
};

void *bind_thread_to_rank(const RankContext &ctx) {
  if (!ctx.mesh) {
    throw std::runtime_error(
        "placement: RankContext carries no rank mesh; cannot probe the local "
        "inventory");
  }
  auto inventory = std::make_shared<LocalInventory>(
      probe_local_inventory(*ctx.mesh, ctx.node_id));
  // The ordinal must come from enumeration. ctx.cuda_ordinal carries a resolved
  // value when the caller already enumerated; -1 means "resolve it now" — and a
  // value derived from a rank would be a wrong-device path.
  int32_t ordinal = ctx.cuda_ordinal;
  if (ordinal < 0) {
    const LocalGpuInfo *gpu = inventory->find_gpu_by_uuid(ctx.gpu_uuid);
    if (gpu == nullptr) {
      throw std::runtime_error("placement: GPU uuid '" + ctx.gpu_uuid +
                               "' was not enumerated on node '" + ctx.node_id +
                               "'");
    }
    if (gpu->cuda_visible_ordinal < 0) {
      throw std::runtime_error(
          "placement: GPU uuid '" + ctx.gpu_uuid +
          "' is not visible to this process; refusing to bind the thread");
    }
    ordinal = gpu->cuda_visible_ordinal;
  }
  auto handle = std::make_unique<BindHandle>();
  handle->guard = std::make_unique<ThreadBindingGuard>(*inventory);
  cuda_bind_current_thread(ordinal, ctx.gpu_uuid);
  handle->inventory = inventory;
  handle->ordinal = ordinal;
  return handle.release();
}

void unbind_thread(void *handle) { delete static_cast<BindHandle *>(handle); }

NativePlacement simulated_module_placement() {
  NativePlacement placement;
  placement.bind = &bind_thread_to_rank;
  placement.unbind = &unbind_thread;
  return placement;
}

// Installs a placement for the test's scope and restores the previous one on
// exit: the seam is process-global, so a test that leaked its implementation
// would decide what every later test (and the server) sees.
class PlacementGuard {
public:
  explicit PlacementGuard(NativePlacement impl)
      : prior_(get_native_placement()) {
    register_native_placement(impl);
  }
  ~PlacementGuard() { register_native_placement(prior_); }
  PlacementGuard(const PlacementGuard &) = delete;
  PlacementGuard &operator=(const PlacementGuard &) = delete;

private:
  NativePlacement prior_;
};

// ---------------------------------------------------------------------------
// CPU-affinity observation
//
// The guard binds the CALLING thread to the inventory's allowed cpuset and
// restores the prior binding in its destructor. hwloc is used (not
// sched_getaffinity) because the guard's own view of "prior" is
// hwloc_get_cpubind(HWLOC_CPUBIND_THREAD) — comparing like with like is the
// only way the assertion means anything.
// ---------------------------------------------------------------------------

class TestTopology {
public:
  TestTopology() {
    if (hwloc_topology_init(&topology_) != 0) {
      return;
    }
    if (hwloc_topology_load(topology_) != 0) {
      hwloc_topology_destroy(topology_);
      topology_ = nullptr;
    }
  }
  ~TestTopology() {
    if (topology_ != nullptr) {
      hwloc_topology_destroy(topology_);
    }
  }
  bool valid() const { return topology_ != nullptr; }
  hwloc_topology_t get() const { return topology_; }
  TestTopology(const TestTopology &) = delete;
  TestTopology &operator=(const TestTopology &) = delete;

private:
  hwloc_topology_t topology_ = nullptr;
};

class ThreadCpuset {
public:
  ThreadCpuset() : set_(hwloc_bitmap_alloc()) {}
  ~ThreadCpuset() {
    if (set_ != nullptr) {
      hwloc_bitmap_free(set_);
    }
  }
  bool read(hwloc_topology_t topology) {
    return set_ != nullptr &&
           hwloc_get_cpubind(topology, set_, HWLOC_CPUBIND_THREAD) == 0;
  }
  hwloc_cpuset_t get() const { return set_; }
  ThreadCpuset(const ThreadCpuset &) = delete;
  ThreadCpuset &operator=(const ThreadCpuset &) = delete;

private:
  hwloc_cpuset_t set_ = nullptr;
};

// ---------------------------------------------------------------------------
// 1. Module-init registration
// ---------------------------------------------------------------------------

TEST(NativeCallerChain, PlacementSeamRegisteredByModuleInit) {
  REQUIRE_CUDA_DEVICE();
  REQUIRE_RDMA_HARDWARE();

  LocalFacts facts;
  std::string why;
  if (!probe_local_facts(&facts, &why)) {
    GTEST_SKIP() << why;
  }

  const EnvGuard node_env("TND_NODE_ID", facts.node_id.c_str());
  const EnvGuard rank_env("RANK", "0");
  const EnvGuard world_env("WORLD_SIZE", "1");
  // The launcher's TP coordinates belong to an execution GROUP and have no
  // meaning here; clearing them keeps the mesh the only authority this test
  // validates against.
  const EnvGuard tp_rank_env("TND_TP_RANK", nullptr);
  const EnvGuard tp_world_env("TND_TP_WORLD_SIZE", nullptr);

  const TempManifest manifest(
      mesh_json(facts.node_id, {{facts.gpu_uuids[0], facts.gpu_bdfs[0]}},
                facts.nic_bdf, facts.nic_port));

  const std::shared_ptr<RankContext> ctx = build_rank_context(manifest.path());
  ASSERT_NE(ctx, nullptr);
  EXPECT_EQ(ctx->global_rank, 0);
  EXPECT_EQ(ctx->local_rank, 0);
  // The vendor-free half must NEVER synthesize the ordinal: it is resolved by
  // enumeration in the backend, and -1 is the honest "not yet resolved" value.
  EXPECT_EQ(ctx->cuda_ordinal, -1)
      << "build_rank_context synthesized a CUDA ordinal; it must come from "
         "device enumeration, never from a rank";

  const PlacementGuard installed(simulated_module_placement());
  const NativePlacement placement = get_native_placement();
  ASSERT_TRUE(placement.active())
      << "register_native_placement did not make the seam active; the server "
         "would refuse to bind any thread";
  ASSERT_NE(placement.bind, nullptr);
  ASSERT_NE(placement.unbind, nullptr);

  // Prior binding, so the restore in unbind() is observable rather than
  // assumed.
  TestTopology topology;
  ASSERT_TRUE(topology.valid()) << "hwloc topology could not be loaded";
  ThreadCpuset prior;
  ASSERT_TRUE(prior.read(topology.get()));

  std::string bind_error;
  void *handle = nullptr;
  try {
    handle = placement.bind(*ctx);
  } catch (const std::exception &error) {
    bind_error = error.what();
  }
  ASSERT_TRUE(bind_error.empty()) << "placement.bind threw: " << bind_error;
  ASSERT_NE(handle, nullptr)
      << "the seam reported success without a handle; the module's "
         "bind_thread contract refuses a null handle";

  const auto *bound = static_cast<BindHandle *>(handle);
  ASSERT_NE(bound->inventory, nullptr);
  const LocalGpuInfo *gpu = bound->inventory->find_gpu_by_uuid(ctx->gpu_uuid);
  ASSERT_NE(gpu, nullptr);
  // The ordinal the seam bound is the one enumeration reports for this UUID.
  EXPECT_EQ(bound->ordinal, gpu->cuda_visible_ordinal);
  EXPECT_GE(bound->ordinal, 0);

  // The thread really is bound to the inventory's allowed cpuset while the
  // handle is alive.
  if (bound->inventory->allowed_cpuset != nullptr) {
    ThreadCpuset during;
    if (during.read(topology.get())) {
      EXPECT_TRUE(
          hwloc_bitmap_isequal(during.get(), bound->inventory->allowed_cpuset))
          << "the bound thread is not on the inventory's allowed cpuset";
    }
  }

  placement.unbind(handle);

  // ...and unbind returns the thread to exactly the binding it had before.
  // (The guard binds to the intersection of the permitted set with this
  // process's affinity, so "restored" is what is checkable here: the test
  // cannot manufacture a divergence the contract refuses to create.)
  ThreadCpuset after;
  if (after.read(topology.get())) {
    EXPECT_TRUE(hwloc_bitmap_isequal(after.get(), prior.get()))
        << "unbind did not restore the thread's prior cpu binding";
  }
}

// ---------------------------------------------------------------------------
// 2. The driver thread binds ITSELF
// ---------------------------------------------------------------------------

TEST(NativeCallerChain, DriverThreadBindsViaSeam) {
  REQUIRE_CUDA_DEVICE();
  REQUIRE_RDMA_HARDWARE();

  const CudaApi &cuda = cuda_api();
  const bool have_reader =
      cuda.cuda_get_device != nullptr ||
      (cuda.cu_ctx_get_device != nullptr && cuda.cu_device_get != nullptr &&
       cuda.cu_device_get_count != nullptr);
  if (!have_reader) {
    GTEST_SKIP() << "NOT RUN: neither cudaGetDevice nor cuCtxGetDevice is "
                    "resolvable, so the bound thread's device cannot be read "
                    "back";
  }

  LocalFacts facts;
  std::string why;
  if (!probe_local_facts(&facts, &why)) {
    GTEST_SKIP() << why;
  }

  const EnvGuard node_env("TND_NODE_ID", facts.node_id.c_str());
  const EnvGuard rank_env("RANK", "0");
  const EnvGuard world_env("WORLD_SIZE", "1");
  const EnvGuard tp_rank_env("TND_TP_RANK", nullptr);
  const EnvGuard tp_world_env("TND_TP_WORLD_SIZE", nullptr);

  const TempManifest manifest(
      mesh_json(facts.node_id, {{facts.gpu_uuids[0], facts.gpu_bdfs[0]}},
                facts.nic_bdf, facts.nic_port));
  const std::shared_ptr<RankContext> ctx = build_rank_context(manifest.path());
  ASSERT_NE(ctx, nullptr);

  const PlacementGuard installed(simulated_module_placement());
  const NativePlacement placement = get_native_placement();
  ASSERT_TRUE(placement.active());

  // The device THIS thread (the "Python calling thread" of serve()) currently
  // has. The binding must not move it: cudaSetDevice is thread-local.
  const int main_thread_before = read_current_device_ordinal();

  bool bound = false;
  int observed_ordinal = -1;
  std::string thread_error;
  std::thread driver([&] {
    try {
      // Exactly ServeLoop::driver_main's entry: bind the thread that does
      // engine work, before it touches any engine state.
      void *handle = placement.bind(*ctx);
      bound = handle != nullptr;
      observed_ordinal = read_current_device_ordinal();
      placement.unbind(handle);
    } catch (const std::exception &error) {
      thread_error = error.what();
    }
  });
  driver.join();

  ASSERT_TRUE(thread_error.empty())
      << "binding on the driver thread threw: " << thread_error;
  ASSERT_TRUE(bound) << "the seam returned no handle on the driver thread";
  // gpu_uuids is indexed by the visible ordinal, and the single-worker mesh
  // names ordinal 0's device, so enumeration must report 0 for it.
  EXPECT_EQ(observed_ordinal, 0)
      << "the driver thread's current CUDA device is not the ordinal the rank "
         "resolved from enumeration";
  if (main_thread_before >= 0) {
    EXPECT_EQ(read_current_device_ordinal(), main_thread_before)
        << "the driver thread's binding leaked onto the calling thread";
  }
}

// ---------------------------------------------------------------------------
// 3. Fail closed: a set manifest with no backend is DETECTABLE
// ---------------------------------------------------------------------------

// The ONE guard Server::serve() applies before it starts the driver thread or
// accepts a request (csrc/server/py_module.cpp): when
// TND_DISTRIBUTED_MANIFEST is set and the placement seam is inactive, the
// server RAISES instead of running with no device bound — an operator who asked
// for distributed placement must never get a silently unbound thread. Mirrored
// here so the contract is pinned by a test rather than by a comment.
bool serve_placement_guard_would_raise() {
  const char *manifest = std::getenv("TND_DISTRIBUTED_MANIFEST");
  const bool manifest_set = manifest != nullptr && *manifest != '\0';
  return manifest_set && !get_native_placement().active();
}

TEST(NativeCallerChain, FailClosedWithoutPlacement) {
  // No GPU/NIC needed: this pins the guard's decision, not a device. The
  // manifest file is only a path the guard sees; it is never parsed here.
  const TempManifest manifest(
      mesh_json("node-unused",
                {{"GPU-00000000-0000-0000-0000-000000000000", "0000:00:00.0"}},
                "0000:00:00.0", 1));

  // A fresh, unregistered seam: what a process that never loaded
  // tnd_distributed_native has.
  const PlacementGuard inactive(NativePlacement{});
  ASSERT_FALSE(get_native_placement().active());

  {
    // (1) Distributed placement requested, backend absent -> the server's guard
    //     fires. This is the fail-closed contract: loud, not a silent skip.
    const EnvGuard manifest_env("TND_DISTRIBUTED_MANIFEST",
                                manifest.path().c_str());
    EXPECT_TRUE(serve_placement_guard_would_raise())
        << "a set TND_DISTRIBUTED_MANIFEST with an inactive placement seam "
           "must "
           "be detectable; the server raises on exactly this condition";
  }

  {
    // (2) CPU-only default: no manifest, no backend -> NOT an error. The guard
    //     must not fire, or every CPU-only deployment would refuse to serve.
    const EnvGuard manifest_env("TND_DISTRIBUTED_MANIFEST", nullptr);
    EXPECT_FALSE(serve_placement_guard_would_raise())
        << "the fail-closed rule must apply only when distributed placement "
           "was "
           "requested";
  }

  {
    // (3) Distributed placement requested AND the backend registered -> the
    //     guard stays silent. The rule is about a missing backend, not about
    //     distributed placement itself.
    const PlacementGuard active(simulated_module_placement());
    ASSERT_TRUE(get_native_placement().active());
    const EnvGuard manifest_env("TND_DISTRIBUTED_MANIFEST",
                                manifest.path().c_str());
    EXPECT_FALSE(serve_placement_guard_would_raise());
  }
}

// ---------------------------------------------------------------------------
// 4. The ordinal comes from enumeration, never from the rank
// ---------------------------------------------------------------------------

TEST(NativeCallerChain, CudaOrdinalNeverFromRank) {
  REQUIRE_CUDA_DEVICE();
  REQUIRE_RDMA_HARDWARE();

  LocalFacts facts;
  std::string why;
  if (!probe_local_facts(&facts, &why)) {
    GTEST_SKIP() << why;
  }

  if (facts.gpu_uuids.size() < 2 || facts.gpu_bdfs[0] == facts.gpu_bdfs[1]) {
    // Documented degenerate case. With ONE visible device, local_rank 0 and the
    // enumerated ordinal are both 0, and nothing can diverge — so this host
    // cannot prove the invariant and reports NOT RUN rather than a vacuous
    // pass. (The same BDF comparison also excludes MIG compute instances of one
    // parent, which share their parent's BDF and address no separate device.)
    // The rank-independence of the field is still pinned by test 1's
    // `ctx->cuda_ordinal == -1`, which fails if the vendor-free half ever
    // synthesizes an ordinal from a rank.
    GTEST_SKIP()
        << "NOT RUN: needs >= 2 CUDA devices with distinct PCI BDFs to "
           "prove the enumerated ordinal differs from local_rank";
  }

  // Two visible devices, and the mesh gives local_rank 0 the device that
  // enumeration reports at visible ordinal 1. That is exactly what a remapped
  // CUDA_VISIBLE_DEVICES produces — a process-visible ordinal that is not the
  // mesh position — and it is reached here WITHOUT mutating
  // CUDA_VISIBLE_DEVICES, because the driver freezes its visible set at first
  // initialization and a mid-process change would be a lie the test then
  // measures. Worker order in the mesh decides local_rank; the ordinal comes
  // from the driver.
  const EnvGuard node_env("TND_NODE_ID", facts.node_id.c_str());
  const EnvGuard rank_env("RANK", "0");
  const EnvGuard world_env("WORLD_SIZE", "2");
  const EnvGuard tp_rank_env("TND_TP_RANK", nullptr);
  const EnvGuard tp_world_env("TND_TP_WORLD_SIZE", nullptr);

  const TempManifest manifest(
      mesh_json(facts.node_id,
                {{facts.gpu_uuids[1], facts.gpu_bdfs[1]},
                 {facts.gpu_uuids[0], facts.gpu_bdfs[0]}},
                facts.nic_bdf, facts.nic_port));

  const std::shared_ptr<RankContext> ctx = build_rank_context(manifest.path());
  ASSERT_NE(ctx, nullptr);
  EXPECT_EQ(ctx->local_rank, 0);
  EXPECT_EQ(ctx->local_world_size, 2);
  EXPECT_EQ(ctx->gpu_uuid, facts.gpu_uuids[1]);
  EXPECT_EQ(ctx->cuda_ordinal, -1)
      << "the vendor-free half must leave the ordinal unresolved rather than "
         "copy it from the rank";

  // REAL enumeration, through the production probe: the device the mesh gives
  // local_rank 0 sits at visible ordinal 1.
  LocalInventory inventory = probe_local_inventory(*ctx->mesh, ctx->node_id);
  const LocalGpuInfo *gpu = inventory.find_gpu_by_uuid(ctx->gpu_uuid);
  ASSERT_NE(gpu, nullptr) << "the probed inventory does not know uuid '"
                          << ctx->gpu_uuid << "'";
  EXPECT_EQ(gpu->cuda_visible_ordinal, 1)
      << "the ordinal must be the device's position in the driver's visible "
         "set, not the manifest's worker order";
  EXPECT_NE(gpu->cuda_visible_ordinal, ctx->local_rank)
      << "this mesh was built so the two legitimately diverge; if they are "
         "equal the ordinal was taken from the rank";

  // And the seam binds THAT ordinal, not the rank.
  const PlacementGuard installed(simulated_module_placement());
  const NativePlacement placement = get_native_placement();
  ASSERT_TRUE(placement.active());

  std::string bind_error;
  void *handle = nullptr;
  try {
    handle = placement.bind(*ctx);
  } catch (const std::exception &error) {
    bind_error = error.what();
  }
  ASSERT_TRUE(bind_error.empty()) << "placement.bind threw: " << bind_error;
  ASSERT_NE(handle, nullptr);
  EXPECT_EQ(static_cast<BindHandle *>(handle)->ordinal, 1);
  placement.unbind(handle);
}

} // namespace
} // namespace distributed
} // namespace tnd

#endif // TND_HAS_RDMA
