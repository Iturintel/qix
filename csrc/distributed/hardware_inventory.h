#pragma once

// Local hardware inventory — the ACTUAL probe behind the immutable rank mesh
// (the distributed foundations design, Part A
// behavior step 2).
//
// This TU compiles ONLY into tnd_distributed_native, which the build gates
// behind TND_ENABLE_RDMA on Linux with hwloc + NVML + libibverbs + CUDA
// present. Like csrc/distributed/rdma_context.h, the whole body is wrapped in
// #ifdef TND_HAS_RDMA so that an accidental include from a CPU-only TU yields
// an empty translation unit instead of a missing-<hwloc.h> error. Nothing here
// links libtorch.
//
// Contract (the plan's hw_probe Trn):
//   * Everything is PROBED, never assumed. The GPU identity triple
//     (gpu_uuid <-> nvml_device_index <-> cuda_visible_ordinal) is resolved
//     ONCE, at bootstrap, from real enumeration. The visible CUDA ordinal is
//     NEVER inferred from a rank, a local rank, or a worker index: with one
//     process per GPU and CUDA_VISIBLE_DEVICES=3 the ordinal is 0 while the
//     local rank is 3, and the two must diverge correctly. The CUDA driver's
//     view of the VISIBLE set (cuDeviceGetCount/cuDeviceGet/cuDeviceGetUuid_v2)
//     is the ONLY source of that ordinal — NVML indexes the whole machine and
//     is deliberately not used for it.
//   * Fail closed, never degrade. A missing nvidia-peermem module, a manifest
//     GPU UUID absent from enumeration, a manifest GPU filtered out of the
//     process's CUDA_VISIBLE_DEVICES set, an active MIG mode without an
//     explicit MIG slice UUID in the manifest, an unknown/non-local NIC, a
//     down NIC port, an empty permitted cpuset, or a topology lookup that
//     cannot place a required GPU all throw std::runtime_error naming the
//     offending value. There is no TCP/host-staging fallback anywhere in this
//     path (plan invariant: RDMA opt-in never silently falls back).
//   * NVLink edges are reported only when the remote endpoint resolves to a
//     GPU that this probe actually enumerated. An NVSwitch endpoint is NOT a
//     direct GPU-to-GPU link and is never fabricated into an edge.
//   * A registered MR is not a transfer and an inventory is not a topology
//     service: this file discovers local identity and locality only.

#ifdef TND_HAS_RDMA

#include <hwloc.h>

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "csrc/distributed/rank_mesh.h"

namespace tnd::distributed {

// One enumerated GPU (or, when MIG is active, one MIG compute instance of an
// enumerated parent). Identities live in separate namespaces on purpose: the
// UUID is globally unique, the PCI BDF is only per-node unique, the NVML index
// is machine-wide, and the CUDA ordinal is process-visible only.
struct LocalGpuInfo {
  // NVML UUID string, verbatim ("GPU-xxxxxxxx-..." or, for a MIG compute
  // instance, the driver's "MIG-..." form). Globally unique.
  std::string uuid;
  // "dddd:bb:dd.f" lowercase hex, built from NVML's nvmlPciInfo_t. For a MIG
  // instance this is the PARENT device's BDF (a slice has no BDF of its own).
  std::string pci_bdf;
  // Index this device (or its parent, for a MIG instance) occupies in NVML's
  // machine-wide enumeration. NOT a CUDA ordinal and NOT a rank.
  int32_t nvml_device_index = -1;
  // Index into this process's CUDA_VISIBLE_DEVICES-filtered device set,
  // resolved by matching cuDeviceGetUuid_v2 against `uuid`. -1 means the
  // device exists on the machine but is NOT visible to this process.
  int32_t cuda_visible_ordinal = -1;
  // True for a MIG-enabled parent AND for each of its compute instances.
  bool mig_enabled = false;
  // (peer_gpu_uuid, local_endpoint) for every ACTIVE NVLink whose remote PCI
  // address resolves to a GPU this probe enumerated. local_endpoint is
  // "nvlink:<link index>". Unresolvable remotes (NVSwitch, non-GPU endpoints,
  // peers outside this host) are skipped, never invented.
  std::vector<std::pair<std::string, std::string>> nvlink_edges;
  // hwloc locality path from the NUMA node down to the PCI device, e.g.
  // "numa:0/Package:0/Bridge/PCI:0000:01:00.0". Empty only for devices the
  // manifest does not reference (a required GPU that cannot be placed throws).
  std::string pci_ancestor_path;
};

// One RDMA-capable NIC port referenced by this node's manifest workers.
struct LocalNicInfo {
  // "dddd:bb:dd.f" lowercase hex, resolved from
  // /sys/class/infiniband/<name>/device (libibverbs exposes no BDF directly).
  std::string pci_bdf;
  // libibverbs device name, e.g. "mlx5_0". This is the only stable handle
  // ibverbs accepts, and it is what RdmaDeviceContext opens.
  std::string ibv_device_name;
  // 1-based physical port, validated against ibv_query_device's phys_port_cnt
  // and queried for link state.
  int32_t port = 0;
};

// Move-only owner of the probe result. It owns three hwloc resources — the
// loaded topology plus the duplicated allowed cpuset/nodeset — because
// ThreadBindingGuard needs all three (hwloc_set_cpubind takes a topology) and
// because the caller must be able to keep the inventory alive for the whole
// process without re-loading the topology on every bind.
class LocalInventory {
public:
  LocalInventory() = default;
  ~LocalInventory();

  LocalInventory(const LocalInventory &) = delete;
  LocalInventory &operator=(const LocalInventory &) = delete;
  LocalInventory(LocalInventory &&other) noexcept;
  LocalInventory &operator=(LocalInventory &&other) noexcept;

  // Frees the hwloc topology and bitmaps and clears the vectors. Idempotent.
  void close() noexcept;

  // Every GPU NVML enumerated on this host (plus MIG compute instances when
  // MIG is active), in NVML index order.
  std::vector<LocalGpuInfo> gpus;
  // NIC ports this node's manifest workers reference, deduplicated.
  std::vector<LocalNicInfo> nics;

  // Loaded hwloc topology with I/O objects kept (PCI devices are filtered out
  // of a default hwloc 2.x topology and would make the locality walk fail).
  // Owned; nullptr before a successful probe.
  hwloc_topology_t topology = nullptr;
  // Duplicated (owned) permitted CPU/NUMA sets for this process.
  hwloc_cpuset_t allowed_cpuset = nullptr;
  hwloc_nodeset_t allowed_nodeset = nullptr;

  // Identity lookups used by the placement backend to turn a RankContext's
  // manifest identity into a real ordinal/device name. Case-insensitive.
  // Return nullptr when absent — callers decide whether that is fatal.
  const LocalGpuInfo *find_gpu_by_uuid(const std::string &uuid) const;
  const LocalNicInfo *find_nic_by_bdf(const std::string &pci_bdf) const;
};

// Probe the ACTUAL hardware of `my_node_id` and cross-validate it against the
// immutable mesh. Resolves the gpu_uuid <-> (nvml_index, cuda_visible_ordinal)
// invariant once, here, and never from a rank.
//
// Throws std::runtime_error when: `my_node_id` is absent from the mesh;
// nvidia-peermem is not loaded; NVML/CUDA/hwloc/ibverbs initialization or a
// lookup fails; a manifest GPU UUID is not among the enumerated devices; a
// manifest GPU is not visible to this process (CUDA_VISIBLE_DEVICES filtered
// it out); the manifest's declared cuda_visible_devices disagrees with the
// process environment; a manifest GPU's declared BDF disagrees with NVML; MIG
// is active on a device the manifest references by its parent UUID; a manifest
// NIC BDF matches no local ibverbs device; a manifest NIC port is out of range
// or the link is down; the permitted cpuset/nodeset is empty; or a required
// GPU cannot be placed in the hwloc topology.
LocalInventory probe_local_inventory(const RankMesh &mesh,
                                     const std::string &my_node_id);

// Bind the CALLING thread's CUDA device to `cuda_ordinal` and verify — from
// the driver, not from bookkeeping — that the bound device really is
// `gpu_uuid`. cudaSetDevice alone proves nothing: it is lazy and it indexes
// the visible set, so a stale CUDA_VISIBLE_DEVICES would silently bind the
// wrong GPU. This forces the primary context, reads back the current device
// with cuCtxGetDevice, and compares cuDeviceGetUuid_v2 against the manifest
// UUID. A mismatch throws std::runtime_error naming BOTH UUIDs.
void cuda_bind_current_thread(int32_t cuda_ordinal,
                              const std::string &gpu_uuid);

// Noncopyable RAII CPU/memory affinity for the calling thread.
//
// The ctor records the thread's prior cpu/memory binding, then binds it to the
// inventory's permitted cpuset/nodeset with HWLOC_CPUBIND_STRICT /
// HWLOC_MEMBIND_STRICT, falling back to the non-strict form when the kernel
// refuses strict binding. If even the non-strict bind fails it throws (the
// driver/worker thread must not run unbound while the data path assumes
// locality). Memory binding is the one documented exception: when the kernel
// reports the operation unsupported (ENOSYS/EXDEV — no NUMA support at all)
// the guard records "not bound" and continues rather than failing a machine
// that has nothing to bind to; every other membind error throws.
//
// The dtor restores the recorded prior binding best-effort and never throws.
class ThreadBindingGuard {
public:
  explicit ThreadBindingGuard(const LocalInventory &inv);
  ~ThreadBindingGuard();

  ThreadBindingGuard(const ThreadBindingGuard &) = delete;
  ThreadBindingGuard &operator=(const ThreadBindingGuard &) = delete;
  ThreadBindingGuard(ThreadBindingGuard &&) = delete;
  ThreadBindingGuard &operator=(ThreadBindingGuard &&) = delete;

  // True when the CPU set was applied with HWLOC_CPUBIND_STRICT.
  bool cpu_bound_strict() const noexcept { return cpu_bound_strict_; }
  // False when the kernel reports memory binding unsupported.
  bool memory_bound() const noexcept { return memory_bound_; }

private:
  void restore_noexcept() noexcept;

  hwloc_topology_t topology_ = nullptr; // borrowed from the inventory
  hwloc_cpuset_t prior_cpuset_ = nullptr;
  hwloc_nodeset_t prior_nodeset_ = nullptr;
  hwloc_membind_policy_t prior_policy_ = HWLOC_MEMBIND_DEFAULT;
  bool prior_cpuset_valid_ = false;
  bool prior_nodeset_valid_ = false;
  bool cpu_bound_strict_ = false;
  bool memory_bound_ = false;
};

} // namespace tnd::distributed

#endif // TND_HAS_RDMA
