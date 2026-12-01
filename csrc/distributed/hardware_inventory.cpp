// Local hardware inventory implementation — see hardware_inventory.h for the
// full contract. Compiled ONLY in tnd_distributed_native (TND_ENABLE_RDMA on
// Linux); the whole TU is empty otherwise, matching rdma_context.cpp.

#ifdef TND_HAS_RDMA

#include "csrc/distributed/hardware_inventory.h"

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <infiniband/verbs.h>
#include <nvml.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace tnd::distributed {
namespace {

// ---------------------------------------------------------------------------
// Error helpers. Every vendor failure carries the vendor's own diagnostic so a
// bootstrap abort is actionable without re-running under a tracer.
// ---------------------------------------------------------------------------

[[noreturn]] void throw_nvml(const std::string &what, nvmlReturn_t rc) {
  const char *msg = nvmlErrorString(rc);
  throw std::runtime_error(
      "hardware inventory: " + what +
      " failed: " + (msg != nullptr ? msg : "unknown NVML error") +
      " (nvmlReturn_t " + std::to_string(static_cast<int>(rc)) + ")");
}

[[noreturn]] void throw_cu(const std::string &what, CUresult rc) {
  const char *msg = nullptr;
  cuGetErrorString(rc, &msg);
  throw std::runtime_error(
      "hardware inventory: " + what +
      " failed: " + (msg != nullptr ? msg : "unknown CUDA driver error") +
      " (CUresult " + std::to_string(static_cast<int>(rc)) + ")");
}

[[noreturn]] void throw_cuda_rt(const std::string &what, cudaError_t rc) {
  const char *msg = cudaGetErrorString(rc);
  throw std::runtime_error(
      "hardware inventory: " + what +
      " failed: " + (msg != nullptr ? msg : "unknown CUDA runtime error") +
      " (cudaError_t " + std::to_string(static_cast<int>(rc)) + ")");
}

[[noreturn]] void throw_errno(const std::string &what) {
  const int saved = errno;
  throw std::runtime_error("hardware inventory: " + what +
                           " failed: " + std::strerror(saved) + " (errno " +
                           std::to_string(saved) + ")");
}

// ---------------------------------------------------------------------------
// String helpers.
// ---------------------------------------------------------------------------

std::string to_lower(const std::string &s) {
  std::string out(s);
  for (char &c : out) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return out;
}

bool iequals(const std::string &a, const std::string &b) {
  return a.size() == b.size() && to_lower(a) == to_lower(b);
}

bool is_mig_uuid(const std::string &uuid) {
  return uuid.size() >= 4 && to_lower(uuid.substr(0, 4)) == "mig-";
}

// NVML reports PCI identity as separate fields; the canonical BDF literal the
// manifest and sysfs both use is "dddd:bb:dd.f" in lowercase hex. NVML's
// nvmlPciInfo_t carries no function field because a GPU is always function 0;
// that 0 is stated here rather than guessed at the call site.
std::string format_bdf(unsigned int domain, unsigned int bus,
                       unsigned int device, unsigned int function) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%04x:%02x:%02x.%01x", domain & 0xffffu,
                bus & 0xffu, device & 0xffu, function & 0xfu);
  return std::string(buf);
}

// Strict "dddd:bb:dd.f" parse. Returns false (no throw) so callers can treat a
// non-PCI sysfs parent (soft-RoCE, virtual devices) as "no BDF" instead of a
// hard error.
bool parse_bdf(const std::string &bdf, unsigned int *domain, unsigned int *bus,
               unsigned int *device, unsigned int *function) {
  unsigned int d = 0, b = 0, dev = 0, fn = 0;
  int consumed = 0;
  if (std::sscanf(bdf.c_str(), "%4x:%2x:%2x.%1x%n", &d, &b, &dev, &fn,
                  &consumed) != 4) {
    return false;
  }
  if (consumed != static_cast<int>(bdf.size())) {
    return false;
  }
  *domain = d;
  *bus = b;
  *device = dev;
  *function = fn;
  return true;
}

// The first 32 hex digits of a UUID string, lowercased. NVML hands back a
// prefixed, dash-separated string ("GPU-..."/"MIG-...") while the CUDA driver
// hands back 16 raw bytes, so the only sound comparison is over the hex body.
// 'G', 'P', 'U', 'M' and 'I' are not hex digits, so the prefixes drop out
// naturally; the 32-digit cap drops the trailing "/gi/ci" of a legacy MIG
// string.
std::string uuid_hex_body(const std::string &uuid) {
  std::string out;
  out.reserve(32);
  for (char c : uuid) {
    const char lc =
        static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if ((lc >= '0' && lc <= '9') || (lc >= 'a' && lc <= 'f')) {
      out.push_back(lc);
      if (out.size() == 32) {
        break;
      }
    }
  }
  return out;
}

std::string cuuid_hex_body(const CUuuid &uuid) {
  static const char kHex[] = "0123456789abcdef";
  std::string out;
  out.reserve(32);
  for (int i = 0; i < 16; ++i) {
    const unsigned char byte = static_cast<unsigned char>(uuid.bytes[i]);
    out.push_back(kHex[(byte >> 4) & 0xf]);
    out.push_back(kHex[byte & 0xf]);
  }
  return out;
}

// ---------------------------------------------------------------------------
// nvidia-peermem gate. GPUDirect RDMA registration of device memory is
// impossible without the peer-memory client, and the plan forbids any
// TCP/host-staging fallback, so a missing module is a bootstrap abort.
// ---------------------------------------------------------------------------

bool path_exists(const char *path) {
  struct stat st{};
  return ::stat(path, &st) == 0;
}

bool proc_modules_has_peermem() {
  std::ifstream modules("/proc/modules");
  if (!modules.is_open()) {
    return false;
  }
  std::string line;
  while (std::getline(modules, line)) {
    const std::string lowered = to_lower(line);
    if (lowered.rfind("nvidia_peermem", 0) == 0 ||
        lowered.rfind("nv_peer_mem", 0) == 0) {
      return true;
    }
  }
  return false;
}

void require_nvidia_peermem() {
  // Either the legacy nv_peer_mem client or the in-tree nvidia_peermem module
  // registers itself under /sys/kernel/mm/memory_peers/.
  if (path_exists("/sys/kernel/mm/memory_peers/nv_peer_mem") ||
      path_exists("/sys/kernel/mm/memory_peers/nvidia-peermem") ||
      path_exists("/sys/kernel/mm/memory_peers/nvidia_peermem") ||
      proc_modules_has_peermem()) {
    return;
  }
  throw std::runtime_error(
      "nvidia-peermem not loaded; GPUDirect RDMA registration requires it — "
      "no TCP/host fallback (plan invariant)");
}

// ---------------------------------------------------------------------------
// RAII vendor sessions.
// ---------------------------------------------------------------------------

class NvmlSession {
public:
  NvmlSession() {
    const nvmlReturn_t rc = nvmlInit_v2();
    if (rc != NVML_SUCCESS) {
      throw_nvml("nvmlInit_v2", rc);
    }
    active_ = true;
  }
  ~NvmlSession() {
    if (active_) {
      nvmlShutdown();
    }
  }
  NvmlSession(const NvmlSession &) = delete;
  NvmlSession &operator=(const NvmlSession &) = delete;

private:
  bool active_ = false;
};

class IbvDeviceList {
public:
  IbvDeviceList() {
    list_ = ibv_get_device_list(&count_);
    if (list_ == nullptr) {
      throw_errno("ibv_get_device_list");
    }
  }
  ~IbvDeviceList() {
    if (list_ != nullptr) {
      ibv_free_device_list(list_);
    }
  }
  IbvDeviceList(const IbvDeviceList &) = delete;
  IbvDeviceList &operator=(const IbvDeviceList &) = delete;

  int count() const noexcept { return count_; }
  ibv_device *at(int i) const noexcept { return list_[i]; }

private:
  ibv_device **list_ = nullptr;
  int count_ = 0;
};

class IbvOpenDevice {
public:
  explicit IbvOpenDevice(ibv_device *dev) {
    ctx_ = ibv_open_device(dev);
    if (ctx_ == nullptr) {
      throw std::runtime_error(
          std::string("hardware inventory: ibv_open_device('") +
          (ibv_get_device_name(dev) != nullptr ? ibv_get_device_name(dev)
                                               : "?") +
          "') failed");
    }
  }
  ~IbvOpenDevice() {
    if (ctx_ != nullptr) {
      ibv_close_device(ctx_);
    }
  }
  IbvOpenDevice(const IbvOpenDevice &) = delete;
  IbvOpenDevice &operator=(const IbvOpenDevice &) = delete;

  ibv_context *get() const noexcept { return ctx_; }

private:
  ibv_context *ctx_ = nullptr;
};

// ---------------------------------------------------------------------------
// sysfs: libibverbs exposes no PCI address, so the BDF comes from the device's
// sysfs parent symlink (/sys/class/infiniband/<name>/device ->
// ../../../0000:81:00.0). This is the same source `ibv_devinfo -v` reports.
// ---------------------------------------------------------------------------

std::string ib_device_pci_bdf(const std::string &ib_device_name) {
  const std::string link =
      "/sys/class/infiniband/" + ib_device_name + "/device";
  char buf[PATH_MAX];
  const ssize_t n = ::readlink(link.c_str(), buf, sizeof(buf) - 1);
  if (n <= 0) {
    return std::string();
  }
  buf[n] = '\0';
  std::string target(buf);
  const std::string::size_type slash = target.find_last_of('/');
  const std::string base =
      (slash == std::string::npos) ? target : target.substr(slash + 1);
  const std::string lowered = to_lower(base);
  unsigned int d = 0, b = 0, dev = 0, fn = 0;
  if (!parse_bdf(lowered, &d, &b, &dev, &fn)) {
    // Not a PCI parent (virtual/soft-RoCE device): report "no BDF" rather than
    // inventing one.
    return std::string();
  }
  return lowered;
}

// ---------------------------------------------------------------------------
// hwloc locality.
// ---------------------------------------------------------------------------

std::string hwloc_ancestor_path(hwloc_topology_t topology,
                                const std::string &bdf) {
  unsigned int domain = 0, bus = 0, device = 0, function = 0;
  if (!parse_bdf(bdf, &domain, &bus, &device, &function)) {
    return std::string();
  }
  hwloc_obj_t pci =
      hwloc_get_pcidev_by_busid(topology, domain, bus, device, function);
  if (pci == nullptr) {
    return std::string();
  }

  std::vector<std::string> segments;
  segments.push_back("PCI:" + bdf);

  std::string numa_segment;
  for (hwloc_obj_t cur = pci->parent; cur != nullptr; cur = cur->parent) {
    const char *type_name = hwloc_obj_type_string(cur->type);
    std::string segment = (type_name != nullptr) ? type_name : "Obj";
    if (cur->os_index != static_cast<unsigned int>(-1)) {
      segment += ":" + std::to_string(cur->os_index);
    }
    segments.push_back(segment);

    // hwloc 2.x hangs NUMA nodes off a memory level rather than the ancestor
    // chain, so the NUMA identity is read from the first ancestor carrying a
    // non-empty nodeset; the bits of that nodeset ARE the NUMA os_indexes.
    if (numa_segment.empty() && cur->nodeset != nullptr &&
        !hwloc_bitmap_iszero(cur->nodeset)) {
      std::string nodes;
      int node_index = -1;
      hwloc_bitmap_foreach_begin(node_index, cur->nodeset) {
        if (!nodes.empty()) {
          nodes += ",";
        }
        nodes += std::to_string(node_index);
      }
      hwloc_bitmap_foreach_end();
      if (!nodes.empty()) {
        numa_segment = "numa:" + nodes;
      }
    }
  }

  std::reverse(segments.begin(), segments.end());
  std::string path = numa_segment;
  for (const std::string &segment : segments) {
    if (!path.empty()) {
      path += "/";
    }
    path += segment;
  }
  return path;
}

// ---------------------------------------------------------------------------
// NVML enumeration.
// ---------------------------------------------------------------------------

struct EnumeratedDevice {
  nvmlDevice_t handle{};
  std::string uuid;
  std::string bdf;
  int32_t nvml_index = -1;
  bool mig_enabled = false;
};

std::string nvml_uuid(nvmlDevice_t device, const std::string &what) {
  char buf[128] = {0};
  const nvmlReturn_t rc =
      nvmlDeviceGetUUID(device, buf, static_cast<unsigned int>(sizeof(buf)));
  if (rc != NVML_SUCCESS) {
    throw_nvml(what, rc);
  }
  buf[sizeof(buf) - 1] = '\0';
  return std::string(buf);
}

std::string nvml_bdf(nvmlDevice_t device, const std::string &what) {
  nvmlPciInfo_t pci{};
  const nvmlReturn_t rc = nvmlDeviceGetPciInfo_v2(device, &pci);
  if (rc != NVML_SUCCESS) {
    throw_nvml(what, rc);
  }
  return format_bdf(pci.domain, pci.bus, pci.device, 0u);
}

bool nvml_mig_active(nvmlDevice_t device, int32_t index) {
  unsigned int current = 0;
  unsigned int pending = 0;
  const nvmlReturn_t rc = nvmlDeviceGetMigMode(device, &current, &pending);
  if (rc == NVML_ERROR_NOT_SUPPORTED) {
    return false; // Pre-Ampere or MIG-incapable part.
  }
  if (rc != NVML_SUCCESS) {
    throw_nvml("nvmlDeviceGetMigMode(index " + std::to_string(index) + ")", rc);
  }
  return current == NVML_DEVICE_MIG_ENABLE;
}

// ACTIVE NVLink edges whose remote PCI address resolves to a GPU this probe
// enumerated. Everything else — an inactive link, an unsupported link index,
// an NVSwitch endpoint, a peer on another host — is skipped rather than
// fabricated into an edge.
std::vector<std::pair<std::string, std::string>>
nvlink_edges_for(nvmlDevice_t device,
                 const std::vector<EnumeratedDevice> &all) {
  std::vector<std::pair<std::string, std::string>> edges;
  for (unsigned int link = 0; link < NVML_NVLINK_MAX_LINKS; ++link) {
    nvmlEnableState_t state = NVML_FEATURE_DISABLED;
    if (nvmlDeviceGetNvLinkState(device, link, &state) != NVML_SUCCESS) {
      continue; // Link index not present on this part.
    }
    if (state != NVML_FEATURE_ENABLED) {
      continue;
    }
    nvmlPciInfo_t remote{};
    // The real NVML symbol is nvmlDeviceGetNvLinkRemotePciInfo_v2 (nvml.h
    // spells it "Pci", not "PCI"); the unversioned name is only a compat macro.
    if (nvmlDeviceGetNvLinkRemotePciInfo_v2(device, link, &remote) !=
        NVML_SUCCESS) {
      continue;
    }
    const std::string remote_bdf =
        format_bdf(remote.domain, remote.bus, remote.device, 0u);
    const EnumeratedDevice *peer = nullptr;
    for (const EnumeratedDevice &candidate : all) {
      if (candidate.bdf == remote_bdf) {
        peer = &candidate;
        break;
      }
    }
    if (peer == nullptr) {
      continue; // Unresolvable endpoint: never invent a peer UUID.
    }
    edges.emplace_back(peer->uuid, "nvlink:" + std::to_string(link));
  }
  return edges;
}

// MIG compute instances of a MIG-enabled parent, surfaced as their own
// inventory entries so a manifest that names an explicit slice UUID can match
// something real.
void append_mig_instances(const EnumeratedDevice &parent,
                          std::vector<LocalGpuInfo> *out) {
  unsigned int max_count = 0;
  const nvmlReturn_t count_rc =
      nvmlDeviceGetMaxMigDeviceCount(parent.handle, &max_count);
  if (count_rc == NVML_ERROR_NOT_SUPPORTED) {
    return;
  }
  if (count_rc != NVML_SUCCESS) {
    throw_nvml("nvmlDeviceGetMaxMigDeviceCount(" + parent.uuid + ")", count_rc);
  }
  for (unsigned int i = 0; i < max_count; ++i) {
    nvmlDevice_t mig{};
    const nvmlReturn_t rc =
        nvmlDeviceGetMigDeviceHandleByIndex(parent.handle, i, &mig);
    if (rc == NVML_ERROR_NOT_FOUND || rc == NVML_ERROR_INVALID_ARGUMENT) {
      continue; // Sparse instance index.
    }
    if (rc != NVML_SUCCESS) {
      throw_nvml("nvmlDeviceGetMigDeviceHandleByIndex(" + parent.uuid + ", " +
                     std::to_string(i) + ")",
                 rc);
    }
    LocalGpuInfo info;
    info.uuid =
        nvml_uuid(mig, "nvmlDeviceGetUUID(MIG instance " + std::to_string(i) +
                           " of " + parent.uuid + ")");
    info.pci_bdf = parent.bdf; // A slice has no PCI address of its own.
    info.nvml_device_index = parent.nvml_index;
    info.mig_enabled = true;
    out->push_back(std::move(info));
  }
}

// ---------------------------------------------------------------------------
// CUDA visible-set resolution. This is the ONLY source of cuda_visible_ordinal:
// NVML enumerates the whole machine, the CUDA driver enumerates exactly what
// CUDA_VISIBLE_DEVICES left visible to THIS process.
// ---------------------------------------------------------------------------

struct VisibleDevice {
  std::string uuid_hex;
  int32_t ordinal = -1;
};

std::vector<VisibleDevice> probe_cuda_visible_devices() {
  const CUresult init_rc = cuInit(0);
  if (init_rc != CUDA_SUCCESS) {
    throw_cu("cuInit", init_rc);
  }
  int count = 0;
  const CUresult count_rc = cuDeviceGetCount(&count);
  if (count_rc != CUDA_SUCCESS) {
    throw_cu("cuDeviceGetCount", count_rc);
  }
  std::vector<VisibleDevice> visible;
  visible.reserve(static_cast<size_t>(count > 0 ? count : 0));
  for (int i = 0; i < count; ++i) {
    CUdevice device = 0;
    const CUresult get_rc = cuDeviceGet(&device, i);
    if (get_rc != CUDA_SUCCESS) {
      throw_cu("cuDeviceGet(" + std::to_string(i) + ")", get_rc);
    }
    CUuuid uuid{};
    // _v2 is required: it reports the MIG instance UUID on a MIG device, while
    // the v1 entry point reports the parent GPU's.
    const CUresult uuid_rc = cuDeviceGetUuid_v2(&uuid, device);
    if (uuid_rc != CUDA_SUCCESS) {
      throw_cu("cuDeviceGetUuid_v2(ordinal " + std::to_string(i) + ")",
               uuid_rc);
    }
    VisibleDevice entry;
    entry.uuid_hex = cuuid_hex_body(uuid);
    entry.ordinal = static_cast<int32_t>(i);
    visible.push_back(std::move(entry));
  }
  return visible;
}

const NodeEntry &find_node(const RankMesh &mesh, const std::string &node_id) {
  for (const NodeEntry &node : mesh.nodes) {
    if (node.node_id == node_id) {
      return node;
    }
  }
  throw std::runtime_error("hardware inventory: node '" + node_id +
                           "' is not present in the rank mesh (epoch '" +
                           mesh.epoch_id + "')");
}

std::string describe_probed_nics(
    const std::vector<std::pair<std::string, std::string>> &probed) {
  std::string out;
  for (const auto &entry : probed) {
    if (!out.empty()) {
      out += ", ";
    }
    out +=
        entry.first + "@" +
        (entry.second.empty() ? std::string("<no-pci-parent>") : entry.second);
  }
  return out.empty() ? std::string("<none>") : out;
}

} // namespace

// ---------------------------------------------------------------------------
// LocalInventory
// ---------------------------------------------------------------------------

LocalInventory::~LocalInventory() { close(); }

LocalInventory::LocalInventory(LocalInventory &&other) noexcept
    : gpus(std::move(other.gpus)), nics(std::move(other.nics)),
      topology(other.topology), allowed_cpuset(other.allowed_cpuset),
      allowed_nodeset(other.allowed_nodeset) {
  other.topology = nullptr;
  other.allowed_cpuset = nullptr;
  other.allowed_nodeset = nullptr;
  other.gpus.clear();
  other.nics.clear();
}

LocalInventory &LocalInventory::operator=(LocalInventory &&other) noexcept {
  if (this != &other) {
    close();
    gpus = std::move(other.gpus);
    nics = std::move(other.nics);
    topology = other.topology;
    allowed_cpuset = other.allowed_cpuset;
    allowed_nodeset = other.allowed_nodeset;
    other.topology = nullptr;
    other.allowed_cpuset = nullptr;
    other.allowed_nodeset = nullptr;
    other.gpus.clear();
    other.nics.clear();
  }
  return *this;
}

void LocalInventory::close() noexcept {
  if (allowed_cpuset != nullptr) {
    hwloc_bitmap_free(allowed_cpuset);
    allowed_cpuset = nullptr;
  }
  if (allowed_nodeset != nullptr) {
    hwloc_bitmap_free(allowed_nodeset);
    allowed_nodeset = nullptr;
  }
  if (topology != nullptr) {
    hwloc_topology_destroy(topology);
    topology = nullptr;
  }
  gpus.clear();
  nics.clear();
}

const LocalGpuInfo *
LocalInventory::find_gpu_by_uuid(const std::string &uuid) const {
  for (const LocalGpuInfo &gpu : gpus) {
    if (iequals(gpu.uuid, uuid)) {
      return &gpu;
    }
  }
  return nullptr;
}

const LocalNicInfo *
LocalInventory::find_nic_by_bdf(const std::string &pci_bdf) const {
  for (const LocalNicInfo &nic : nics) {
    if (iequals(nic.pci_bdf, pci_bdf)) {
      return &nic;
    }
  }
  return nullptr;
}

// ---------------------------------------------------------------------------
// probe_local_inventory
// ---------------------------------------------------------------------------

LocalInventory probe_local_inventory(const RankMesh &mesh,
                                     const std::string &my_node_id) {
  const NodeEntry &node = find_node(mesh, my_node_id);
  if (node.local_workers.empty()) {
    throw std::runtime_error("hardware inventory: node '" + my_node_id +
                             "' declares no local_workers");
  }

  // Gate first: without the peer-memory client no device MR can ever be
  // registered, and the plan forbids a host-staging fallback, so probing the
  // rest of the machine would only produce a misleading inventory.
  require_nvidia_peermem();

  // `inv` owns the hwloc resources as soon as they exist, so any throw below
  // unwinds through ~LocalInventory and frees them.
  LocalInventory inv;

  NvmlSession nvml;

  unsigned int nvml_count = 0;
  if (const nvmlReturn_t rc = nvmlDeviceGetCount_v2(&nvml_count);
      rc != NVML_SUCCESS) {
    throw_nvml("nvmlDeviceGetCount_v2", rc);
  }
  if (nvml_count == 0) {
    throw std::runtime_error(
        "hardware inventory: NVML enumerated zero GPUs on node '" + my_node_id +
        "'");
  }

  // Pass 1: identity of every device on the machine. NVLink peers can only be
  // resolved once every BDF is known, so edges wait for pass 2.
  std::vector<EnumeratedDevice> enumerated;
  enumerated.reserve(nvml_count);
  for (unsigned int i = 0; i < nvml_count; ++i) {
    EnumeratedDevice entry;
    entry.nvml_index = static_cast<int32_t>(i);
    if (const nvmlReturn_t rc = nvmlDeviceGetHandleByIndex_v2(i, &entry.handle);
        rc != NVML_SUCCESS) {
      throw_nvml("nvmlDeviceGetHandleByIndex_v2(" + std::to_string(i) + ")",
                 rc);
    }
    entry.uuid = nvml_uuid(entry.handle, "nvmlDeviceGetUUID(index " +
                                             std::to_string(i) + ")");
    entry.bdf = nvml_bdf(entry.handle, "nvmlDeviceGetPciInfo_v2(index " +
                                           std::to_string(i) + ")");
    entry.mig_enabled = nvml_mig_active(entry.handle, entry.nvml_index);
    enumerated.push_back(std::move(entry));
  }

  // Pass 2: inventory entries, NVLink edges, and MIG compute instances.
  for (const EnumeratedDevice &device : enumerated) {
    LocalGpuInfo info;
    info.uuid = device.uuid;
    info.pci_bdf = device.bdf;
    info.nvml_device_index = device.nvml_index;
    info.mig_enabled = device.mig_enabled;
    info.nvlink_edges = nvlink_edges_for(device.handle, enumerated);
    inv.gpus.push_back(std::move(info));
    if (device.mig_enabled) {
      append_mig_instances(device, &inv.gpus);
    }
  }

  // Resolve the process-visible CUDA ordinal from the driver's VISIBLE set —
  // the single source of this value.
  const std::vector<VisibleDevice> visible = probe_cuda_visible_devices();
  for (LocalGpuInfo &gpu : inv.gpus) {
    const std::string hex = uuid_hex_body(gpu.uuid);
    for (const VisibleDevice &candidate : visible) {
      if (!hex.empty() && candidate.uuid_hex == hex) {
        gpu.cuda_visible_ordinal = candidate.ordinal;
        break;
      }
    }
  }

  // Cross-validate every manifest worker of THIS node against what was probed.
  const char *visible_env = std::getenv("CUDA_VISIBLE_DEVICES");
  std::vector<const LocalGpuInfo *> required_gpus;
  required_gpus.reserve(node.local_workers.size());
  for (const LocalWorkerEntry &worker : node.local_workers) {
    const LocalGpuInfo *gpu = inv.find_gpu_by_uuid(worker.gpu_uuid);
    if (gpu == nullptr) {
      throw std::runtime_error(
          "hardware inventory: manifest GPU uuid '" + worker.gpu_uuid +
          "' (node '" + my_node_id + "', worker '" + worker.worker_id +
          "') was not found among the " + std::to_string(inv.gpus.size()) +
          " enumerated devices");
    }
    // MIG is unsupported in this slice unless the manifest names an explicit
    // slice: a parent UUID on a MIG-enabled device addresses no compute
    // resource and would silently bind nothing.
    if (gpu->mig_enabled && !is_mig_uuid(gpu->uuid)) {
      throw std::runtime_error(
          "hardware inventory: MIG mode is ACTIVE on GPU '" + gpu->uuid +
          "' (" + gpu->pci_bdf + ") but the manifest for worker '" +
          worker.worker_id +
          "' names the parent device; declare the explicit MIG slice UUID "
          "(\"MIG-...\") instead");
    }
    if (!worker.gpu_pci_bdf.empty() &&
        !iequals(worker.gpu_pci_bdf, gpu->pci_bdf)) {
      throw std::runtime_error("hardware inventory: manifest GPU '" +
                               worker.gpu_uuid + "' declares pci bdf '" +
                               worker.gpu_pci_bdf + "' but NVML reports '" +
                               gpu->pci_bdf + "' on node '" + my_node_id + "'");
    }
    if (gpu->cuda_visible_ordinal < 0) {
      throw std::runtime_error(
          "hardware inventory: manifest GPU '" + worker.gpu_uuid +
          "' is present on node '" + my_node_id +
          "' but is NOT visible to this process; CUDA_VISIBLE_DEVICES=" +
          (visible_env != nullptr ? std::string(visible_env)
                                  : std::string("<unset>")) +
          " filtered it out");
    }
    // The manifest's declared filter must be the one the launcher applied;
    // otherwise the ordinal resolved above belongs to a different visible set.
    if (!worker.cuda_visible_devices.empty()) {
      if (visible_env == nullptr || *visible_env == '\0') {
        throw std::runtime_error(
            "hardware inventory: manifest worker '" + worker.worker_id +
            "' declares cuda_visible_devices='" + worker.cuda_visible_devices +
            "' but CUDA_VISIBLE_DEVICES is unset in this process");
      }
      if (worker.cuda_visible_devices != std::string(visible_env)) {
        throw std::runtime_error(
            "hardware inventory: manifest worker '" + worker.worker_id +
            "' declares cuda_visible_devices='" + worker.cuda_visible_devices +
            "' but this process has CUDA_VISIBLE_DEVICES='" +
            std::string(visible_env) + "'");
      }
    }
    required_gpus.push_back(gpu);
  }

  // NICs: libibverbs exposes no PCI address, so each device's BDF comes from
  // its sysfs parent. Every manifest NIC must resolve to a real local device
  // with a real, up port.
  {
    IbvDeviceList devices;
    std::vector<std::pair<std::string, std::string>> probed; // (name, bdf)
    probed.reserve(
        static_cast<size_t>(devices.count() > 0 ? devices.count() : 0));
    for (int i = 0; i < devices.count(); ++i) {
      const char *name = ibv_get_device_name(devices.at(i));
      if (name == nullptr) {
        continue;
      }
      probed.emplace_back(std::string(name), ib_device_pci_bdf(name));
    }

    for (const LocalWorkerEntry &worker : node.local_workers) {
      const std::string want_bdf = to_lower(worker.nic_pci_bdf);
      if (want_bdf.empty()) {
        throw std::runtime_error("hardware inventory: manifest worker '" +
                                 worker.worker_id + "' on node '" + my_node_id +
                                 "' declares an empty nic_pci_bdf");
      }
      const LocalNicInfo *already = inv.find_nic_by_bdf(want_bdf);
      if (already != nullptr && already->port == worker.nic_port) {
        continue; // Same NIC port shared by several workers: probe once.
      }

      int matched = -1;
      for (size_t i = 0; i < probed.size(); ++i) {
        if (probed[i].second == want_bdf) {
          matched = static_cast<int>(i);
          break;
        }
      }
      if (matched < 0) {
        throw std::runtime_error(
            "hardware inventory: manifest NIC '" + worker.nic_pci_bdf +
            "' (node '" + my_node_id + "', worker '" + worker.worker_id +
            "') matches no local ibverbs device; probed devices: " +
            describe_probed_nics(probed));
      }

      const std::string &device_name =
          probed[static_cast<size_t>(matched)].first;
      IbvOpenDevice opened(devices.at(matched));

      ibv_device_attr device_attr{};
      if (ibv_query_device(opened.get(), &device_attr) != 0) {
        throw_errno("ibv_query_device('" + device_name + "')");
      }
      if (worker.nic_port < 1 ||
          worker.nic_port > static_cast<int32_t>(device_attr.phys_port_cnt)) {
        throw std::runtime_error(
            "hardware inventory: manifest NIC port " +
            std::to_string(worker.nic_port) + " is out of range for device '" +
            device_name + "' (" + want_bdf + "), which has " +
            std::to_string(static_cast<int>(device_attr.phys_port_cnt)) +
            " physical port(s)");
      }

      ibv_port_attr port_attr{};
      if (ibv_query_port(opened.get(), static_cast<uint8_t>(worker.nic_port),
                         &port_attr) != 0) {
        throw_errno("ibv_query_port('" + device_name + "', port " +
                    std::to_string(worker.nic_port) + ")");
      }
      if (port_attr.state != IBV_PORT_ACTIVE) {
        // Fail closed: a down/initializing port cannot carry GPUDirect traffic
        // and the plan forbids any fallback path.
        throw std::runtime_error(
            "hardware inventory: NIC '" + device_name + "' (" + want_bdf +
            ") port " + std::to_string(worker.nic_port) +
            " is not ACTIVE (ibv_port_state " +
            std::to_string(static_cast<int>(port_attr.state)) + ")");
      }

      LocalNicInfo nic;
      nic.pci_bdf = want_bdf;
      nic.ibv_device_name = device_name;
      nic.port = worker.nic_port;
      inv.nics.push_back(std::move(nic));
    }
  }

  // hwloc: permitted CPU/NUMA sets for this process plus per-GPU locality.
  if (hwloc_topology_init(&inv.topology) != 0) {
    inv.topology = nullptr;
    throw_errno("hwloc_topology_init");
  }
  // PCI devices are filtered out of a default hwloc 2.x topology, which would
  // make every hwloc_get_pcidev_by_busid lookup below return null.
  if (hwloc_topology_set_io_types_filter(inv.topology,
                                         HWLOC_TYPE_FILTER_KEEP_ALL) != 0) {
    throw_errno("hwloc_topology_set_io_types_filter");
  }
  if (hwloc_topology_load(inv.topology) != 0) {
    throw_errno("hwloc_topology_load");
  }

  {
    hwloc_const_cpuset_t allowed_cpus =
        hwloc_topology_get_allowed_cpuset(inv.topology);
    if (allowed_cpus == nullptr) {
      throw std::runtime_error(
          "hardware inventory: hwloc reported no allowed cpuset for this "
          "process");
    }
    inv.allowed_cpuset = hwloc_bitmap_dup(allowed_cpus);
    if (inv.allowed_cpuset == nullptr) {
      throw std::runtime_error(
          "hardware inventory: hwloc_bitmap_dup(allowed cpuset) failed");
    }
    // Intersect with the process's own affinity mask when the kernel exposes
    // it: an administratively allowed CPU the process may not use is not a CPU
    // this engine can bind to.
    hwloc_cpuset_t proc_cpus = hwloc_bitmap_alloc();
    if (proc_cpus == nullptr) {
      throw std::runtime_error(
          "hardware inventory: hwloc_bitmap_alloc(process cpuset) failed");
    }
    if (hwloc_get_proc_cpubind(inv.topology, ::getpid(), proc_cpus,
                               HWLOC_CPUBIND_PROCESS) == 0 &&
        !hwloc_bitmap_iszero(proc_cpus)) {
      hwloc_bitmap_and(inv.allowed_cpuset, inv.allowed_cpuset, proc_cpus);
    }
    hwloc_bitmap_free(proc_cpus);
    if (hwloc_bitmap_iszero(inv.allowed_cpuset)) {
      throw std::runtime_error(
          "hardware inventory: the intersection of the allowed cpuset and this "
          "process's CPU affinity is empty on node '" +
          my_node_id + "'");
    }
  }

  {
    hwloc_const_nodeset_t allowed_nodes =
        hwloc_topology_get_allowed_nodeset(inv.topology);
    if (allowed_nodes == nullptr) {
      throw std::runtime_error(
          "hardware inventory: hwloc reported no allowed nodeset for this "
          "process");
    }
    inv.allowed_nodeset = hwloc_bitmap_dup(allowed_nodes);
    if (inv.allowed_nodeset == nullptr) {
      throw std::runtime_error(
          "hardware inventory: hwloc_bitmap_dup(allowed nodeset) failed");
    }
    if (hwloc_bitmap_iszero(inv.allowed_nodeset)) {
      throw std::runtime_error(
          "hardware inventory: the allowed NUMA nodeset is empty on node '" +
          my_node_id + "'");
    }
  }

  for (LocalGpuInfo &gpu : inv.gpus) {
    gpu.pci_ancestor_path = hwloc_ancestor_path(inv.topology, gpu.pci_bdf);
  }
  for (const LocalGpuInfo *required : required_gpus) {
    // required_gpus points into inv.gpus, which was not reallocated after the
    // pointers were taken (no push_back happens between).
    if (required->pci_ancestor_path.empty()) {
      throw std::runtime_error(
          "hardware inventory: GPU '" + required->uuid + "' (" +
          required->pci_bdf +
          ") is required by the manifest but could not be located in the hwloc "
          "topology; NUMA/locality binding would be a guess");
    }
  }

  return inv;
}

// ---------------------------------------------------------------------------
// cuda_bind_current_thread
// ---------------------------------------------------------------------------

void cuda_bind_current_thread(int32_t cuda_ordinal,
                              const std::string &gpu_uuid) {
  if (cuda_ordinal < 0) {
    throw std::runtime_error(
        "hardware inventory: refusing to bind CUDA ordinal " +
        std::to_string(cuda_ordinal) + " for GPU '" + gpu_uuid +
        "'; the ordinal was never resolved by enumeration");
  }
  if (const cudaError_t rc = cudaSetDevice(static_cast<int>(cuda_ordinal));
      rc != cudaSuccess) {
    throw_cuda_rt("cudaSetDevice(" + std::to_string(cuda_ordinal) + ")", rc);
  }
  // cudaSetDevice is lazy: without a real runtime call there is no primary
  // context and cuCtxGetDevice below would fail with INVALID_CONTEXT.
  if (const cudaError_t rc = cudaFree(nullptr); rc != cudaSuccess) {
    throw_cuda_rt("cudaFree(0) while forcing the primary context for ordinal " +
                      std::to_string(cuda_ordinal),
                  rc);
  }

  CUdevice bound = 0;
  if (const CUresult rc = cuCtxGetDevice(&bound); rc != CUDA_SUCCESS) {
    throw_cu("cuCtxGetDevice after binding ordinal " +
                 std::to_string(cuda_ordinal),
             rc);
  }
  CUuuid bound_uuid{};
  if (const CUresult rc = cuDeviceGetUuid_v2(&bound_uuid, bound);
      rc != CUDA_SUCCESS) {
    throw_cu("cuDeviceGetUuid_v2 for the device bound at ordinal " +
                 std::to_string(cuda_ordinal),
             rc);
  }

  const std::string bound_hex = cuuid_hex_body(bound_uuid);
  const std::string want_hex = uuid_hex_body(gpu_uuid);
  if (want_hex.size() != 32) {
    throw std::runtime_error(
        "hardware inventory: manifest GPU uuid '" + gpu_uuid +
        "' does not contain a 32-hex-digit UUID body; cannot verify the bound "
        "device");
  }
  if (bound_hex != want_hex) {
    throw std::runtime_error(
        "hardware inventory: CUDA ordinal " + std::to_string(cuda_ordinal) +
        " bound device uuid body '" + bound_hex +
        "' but the manifest requires '" + gpu_uuid + "' (body '" + want_hex +
        "'); CUDA_VISIBLE_DEVICES and the manifest disagree");
  }
}

// ---------------------------------------------------------------------------
// ThreadBindingGuard
// ---------------------------------------------------------------------------

ThreadBindingGuard::ThreadBindingGuard(const LocalInventory &inv) {
  if (inv.topology == nullptr || inv.allowed_cpuset == nullptr ||
      inv.allowed_nodeset == nullptr) {
    throw std::runtime_error(
        "hardware inventory: ThreadBindingGuard requires a probed inventory "
        "(topology and allowed cpuset/nodeset must be present)");
  }
  topology_ = inv.topology;

  prior_cpuset_ = hwloc_bitmap_alloc();
  prior_nodeset_ = hwloc_bitmap_alloc();
  if (prior_cpuset_ == nullptr || prior_nodeset_ == nullptr) {
    hwloc_bitmap_free(prior_cpuset_);
    hwloc_bitmap_free(prior_nodeset_);
    prior_cpuset_ = nullptr;
    prior_nodeset_ = nullptr;
    throw std::runtime_error(
        "hardware inventory: hwloc_bitmap_alloc for the prior thread binding "
        "failed");
  }
  // A thread with no explicit binding yields an error here; that is not fatal,
  // it just means there is nothing to restore.
  prior_cpuset_valid_ =
      hwloc_get_cpubind(topology_, prior_cpuset_, HWLOC_CPUBIND_THREAD) == 0;
  prior_policy_ = HWLOC_MEMBIND_DEFAULT;
  prior_nodeset_valid_ =
      hwloc_get_membind(topology_, prior_nodeset_, &prior_policy_,
                        HWLOC_MEMBIND_THREAD | HWLOC_MEMBIND_BYNODESET) == 0;

  if (hwloc_set_cpubind(topology_, inv.allowed_cpuset,
                        HWLOC_CPUBIND_THREAD | HWLOC_CPUBIND_STRICT) == 0) {
    cpu_bound_strict_ = true;
  } else if (hwloc_set_cpubind(topology_, inv.allowed_cpuset,
                               HWLOC_CPUBIND_THREAD) == 0) {
    cpu_bound_strict_ = false;
  } else {
    const int saved = errno;
    hwloc_bitmap_free(prior_cpuset_);
    hwloc_bitmap_free(prior_nodeset_);
    prior_cpuset_ = nullptr;
    prior_nodeset_ = nullptr;
    throw std::runtime_error(
        std::string("hardware inventory: hwloc_set_cpubind(THREAD) failed for "
                    "the permitted cpuset: ") +
        std::strerror(saved) + " (errno " + std::to_string(saved) + ")");
  }

  if (hwloc_set_membind(topology_, inv.allowed_nodeset, HWLOC_MEMBIND_BIND,
                        HWLOC_MEMBIND_THREAD | HWLOC_MEMBIND_BYNODESET |
                            HWLOC_MEMBIND_STRICT) == 0) {
    memory_bound_ = true;
  } else if (hwloc_set_membind(
                 topology_, inv.allowed_nodeset, HWLOC_MEMBIND_BIND,
                 HWLOC_MEMBIND_THREAD | HWLOC_MEMBIND_BYNODESET) == 0) {
    memory_bound_ = true;
  } else {
    const int saved = errno;
    if (saved == ENOSYS || saved == EXDEV) {
      // The kernel has no memory-binding support at all: there is nothing to
      // bind to, so record it and keep the CPU binding rather than failing a
      // machine that cannot express the request.
      memory_bound_ = false;
    } else {
      restore_noexcept();
      throw std::runtime_error(
          std::string(
              "hardware inventory: hwloc_set_membind(THREAD) failed for "
              "the permitted nodeset: ") +
          std::strerror(saved) + " (errno " + std::to_string(saved) + ")");
    }
  }
}

ThreadBindingGuard::~ThreadBindingGuard() { restore_noexcept(); }

void ThreadBindingGuard::restore_noexcept() noexcept {
  if (topology_ != nullptr) {
    if (prior_cpuset_valid_ && prior_cpuset_ != nullptr &&
        !hwloc_bitmap_iszero(prior_cpuset_)) {
      if (hwloc_set_cpubind(topology_, prior_cpuset_, HWLOC_CPUBIND_THREAD) !=
          0) {
        std::fprintf(stderr,
                     "hardware inventory: failed to restore the prior thread "
                     "cpu binding (errno %d)\n",
                     errno);
      }
    }
    if (memory_bound_ && prior_nodeset_valid_ && prior_nodeset_ != nullptr &&
        !hwloc_bitmap_iszero(prior_nodeset_)) {
      if (hwloc_set_membind(topology_, prior_nodeset_, prior_policy_,
                            HWLOC_MEMBIND_THREAD | HWLOC_MEMBIND_BYNODESET) !=
          0) {
        std::fprintf(stderr,
                     "hardware inventory: failed to restore the prior thread "
                     "memory binding (errno %d)\n",
                     errno);
      }
    }
  }
  if (prior_cpuset_ != nullptr) {
    hwloc_bitmap_free(prior_cpuset_);
    prior_cpuset_ = nullptr;
  }
  if (prior_nodeset_ != nullptr) {
    hwloc_bitmap_free(prior_nodeset_);
    prior_nodeset_ = nullptr;
  }
  prior_cpuset_valid_ = false;
  prior_nodeset_valid_ = false;
  topology_ = nullptr;
}

} // namespace tnd::distributed

#endif // TND_HAS_RDMA
