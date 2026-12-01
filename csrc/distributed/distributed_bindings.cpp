// _tnd_distributed — the pybind11 module of the native distributed backend.
//
// Plan: the distributed foundations design,
// Part A behavior step 6 (DAG node H). This TU compiles ONLY into
// `tnd_distributed_native`, which the build gates behind TND_ENABLE_RDMA on
// Linux with CUDA + hwloc + libibverbs + NVML present
// (CMakeLists.txt TND_ENABLE_RDMA block, target_compile_definitions(... PRIVATE
// TND_HAS_RDMA=1)). It is the ONLY place that bridges the vendor-free core
// (rank mesh / RankContext / placement seam, in `tnd_paged_core`) to Python.
//
// What this module owns:
//   * the strict rank-mesh surface: `parse_rank_mesh`, `build_rank_context`;
//   * the actual local hardware probe: `probe_local_inventory`;
//   * the registered GPU-KV pool surface: `register_kv_cache` /
//     `deregister_kv_cache` / `seal_registrations`;
//   * the placement seam: at module init it installs the REAL
//     NativePlacement (`bind` = enumerate-and-bind this thread's CUDA device +
//     cpuset, `unbind` = restore the prior cpu/memory binding), so
//     `get_native_placement().active()` is true exactly when this module is
//     loaded. `rdma_enabled()` reports that.
//
// Contract boundaries this file respects:
//   * `cuda_ordinal` is resolved by ACTUAL enumeration (this module), never
//     derived from `global_rank`/`local_rank`/worker index. One process per GPU
//     with CUDA_VISIBLE_DEVICES=3 gets cuda_ordinal 0 while local_rank is 3.
//   * Fail closed: every rejection is a raise. There is no silent no-op on the
//     GPU path and no TCP/host-staging fallback anywhere.
//   * `deregister_kv_cache` is the ONE mechanical enforcement point for
//     deregistration failure (plan blocker 5): kDeregFailed becomes
//     `RuntimeError`, which the Python adapter lets propagate to the existing
//     `ServeLoop::set_fatal_handler` seam so acceptance closes. No
//     TeardownResult is handed back to a caller that could then free memory.
//   * An `rkey` is a remote-access capability. It is exposed as a read-only
//     property for the transport phase and is NEVER logged, never serialized
//     into topology JSON, and never put in the discovery beacon.

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "csrc/distributed/native_placement.h"
#include "csrc/distributed/rank_context.h"
#include "csrc/distributed/rank_mesh.h"

#ifdef TND_HAS_RDMA

#include <hwloc.h>

#include "csrc/distributed/dlpack_lease.h"
#include "csrc/distributed/gpu_kv_registration_pool.h"
#include "csrc/distributed/hardware_inventory.h"
#include "csrc/distributed/rdma_context.h"
#include "csrc/distributed/registration_pool_logic.h"

#endif // TND_HAS_RDMA

namespace py = pybind11;

namespace tnd {
namespace distributed {
namespace {

// ---------------------------------------------------------------------------
// Rank-mesh / inventory serialization
// ---------------------------------------------------------------------------

py::dict mesh_to_dict(const RankMesh &mesh) {
  py::dict out;
  out["schema_version"] = mesh.schema_version;
  out["epoch_id"] = mesh.epoch_id;
  // world_size() is the parse-frozen prefix sum; it only throws on int32
  // overflow, which parse_rank_mesh already rejected.
  out["world_size"] = mesh.world_size();

  py::list groups;
  for (const ExecutionGroup &group : mesh.execution_groups) {
    py::dict g;
    g["group_id"] = group.group_id;
    g["tp_size"] = group.tp_size;
    g["ep_size"] = group.ep_size;
    py::list ranks;
    for (int32_t rank : group.ranks) {
      ranks.append(rank);
    }
    g["ranks"] = ranks;
    groups.append(g);
  }
  out["execution_groups"] = groups;

  py::list nodes;
  for (const NodeEntry &node : mesh.nodes) {
    py::dict n;
    n["node_id"] = node.node_id;
    n["node_ip"] = node.node_ip;
    py::list workers;
    for (const LocalWorkerEntry &worker : node.local_workers) {
      py::dict w;
      w["worker_id"] = worker.worker_id;
      w["gpu_uuid"] = worker.gpu_uuid;
      w["gpu_pci_bdf"] = worker.gpu_pci_bdf;
      w["nic_pci_bdf"] = worker.nic_pci_bdf;
      w["nic_port"] = worker.nic_port;
      w["cuda_visible_devices"] = worker.cuda_visible_devices;
      workers.append(w);
    }
    n["local_workers"] = workers;
    nodes.append(n);
  }
  out["nodes"] = nodes;
  return out;
}

py::dict parse_rank_mesh_dict(const std::string &json_path) {
  return mesh_to_dict(parse_rank_mesh(json_path));
}

#ifdef TND_HAS_RDMA

// ---------------------------------------------------------------------------
// Process-lifetime native state
//
// One slot per process (function-local static): the probed inventory, the NIC
// device + protection domain the registered pools share, the rank context that
// resolved them, the weak registry of live pools (weak so the single owner —
// GenerationModelRunner — keeps deciding when a pool dies), and the seal
// marker.
// ---------------------------------------------------------------------------

struct RegistrationState {
  std::mutex mu;
  std::shared_ptr<RankContext> ctx;
  std::shared_ptr<LocalInventory> inventory;
  std::string cached_node_id;
  std::string cached_epoch_id;
  std::shared_ptr<RankMesh> cached_mesh; // keeps the probed mesh alive
  std::shared_ptr<RdmaDeviceContext> device;
  std::shared_ptr<RdmaProtectionDomain> pd;
  std::vector<std::weak_ptr<GpuKvRegistrationPool>> pools;
  bool sealed = false;
  uint64_t seal_generation = 0;
};

RegistrationState &state() {
  static RegistrationState s;
  return s;
}

// Probe (or reuse) the local inventory for `ctx`. The cache key is the FULL
// identity of the mesh this process was bootstrapped against — node, epoch and
// mesh pointer — so a new epoch re-probes instead of binding against stale
// hardware. Callers hold state().mu.
std::shared_ptr<LocalInventory>
cached_inventory_locked(const RankContext &ctx) {
  RegistrationState &st = state();
  if (st.inventory && st.cached_node_id == ctx.node_id &&
      st.cached_epoch_id == ctx.epoch_id &&
      st.cached_mesh.get() == ctx.mesh.get()) {
    return st.inventory;
  }
  if (!ctx.mesh) {
    throw std::runtime_error(
        "tnd.distributed: RankContext carries no rank mesh; cannot probe the "
        "local hardware inventory");
  }
  auto inventory = std::make_shared<LocalInventory>(
      probe_local_inventory(*ctx.mesh, ctx.node_id));
  st.inventory = inventory;
  st.cached_node_id = ctx.node_id;
  st.cached_epoch_id = ctx.epoch_id;
  // Re-associating the mesh may move this process to a different NIC, so the
  // old PD must not be reused. Existing pools hold their own shared_ptr, so
  // they stay valid.
  st.cached_mesh = ctx.mesh;
  st.device.reset();
  st.pd.reset();
  return inventory;
}

// The context to register against: the one the caller supplied to bind_thread,
// else built from the environment. Callers hold state().mu.
std::shared_ptr<RankContext> active_or_env_context_locked() {
  RegistrationState &st = state();
  if (st.ctx) {
    return st.ctx;
  }
  const char *manifest = std::getenv("TND_DISTRIBUTED_MANIFEST");
  if (manifest == nullptr || *manifest == '\0') {
    throw std::runtime_error(
        "tnd.distributed: TND_DISTRIBUTED_MANIFEST is not set and no "
        "RankContext was supplied; GPU KV registration requires a rank mesh "
        "manifest");
  }
  auto ctx = build_rank_context(std::string(manifest));
  st.ctx = ctx;
  return ctx;
}

// Open (once) the protection domain this process registers against. Callers
// hold state().mu.
void ensure_pd_locked(const RankContext &ctx) {
  RegistrationState &st = state();
  if (st.pd) {
    return;
  }
  const std::shared_ptr<LocalInventory> inventory =
      cached_inventory_locked(ctx);
  const LocalNicInfo *nic = inventory->find_nic_by_bdf(ctx.nic_pci_bdf);
  if (nic == nullptr) {
    throw std::runtime_error(
        "tnd.distributed: manifest NIC BDF '" + ctx.nic_pci_bdf +
        "' matches no local ibverbs device on node '" + ctx.node_id + "'");
  }
  auto device = std::make_shared<RdmaDeviceContext>(nic->ibv_device_name);
  st.device = device;
  st.pd = std::make_shared<RdmaProtectionDomain>(device);
}

// ---------------------------------------------------------------------------
// Placement seam
// ---------------------------------------------------------------------------

// The handle returned by NativePlacement::bind. Owns the probed inventory (the
// ThreadBindingGuard borrows its topology) and the guard, whose destructor
// restores the thread's prior cpu/memory binding.
struct PlacementHandle {
  std::shared_ptr<LocalInventory> inventory;
  std::unique_ptr<ThreadBindingGuard> guard;
  int32_t cuda_ordinal = -1;
};

// NativePlacement::BindFn. Runs on the DRIVER thread (ServeLoop::driver_main)
// or the worker thread (InferenceWorker._drive) — the threads that actually do
// engine work — never on the Python calling thread.
void *placement_bind(const RankContext &ctx) {
  std::lock_guard<std::mutex> lock(state().mu);

  const std::shared_ptr<LocalInventory> inventory =
      cached_inventory_locked(ctx);

  // The ordinal must come from real enumeration (this probe), never from a
  // rank. ctx.cuda_ordinal carries the resolved value when build_rank_context
  // resolved it; -1 means "resolve it now".
  int32_t ordinal = ctx.cuda_ordinal;
  if (ordinal < 0) {
    const LocalGpuInfo *gpu = inventory->find_gpu_by_uuid(ctx.gpu_uuid);
    if (gpu == nullptr) {
      throw std::runtime_error("tnd.distributed: GPU uuid '" + ctx.gpu_uuid +
                               "' was not enumerated on node '" + ctx.node_id +
                               "'");
    }
    if (gpu->cuda_visible_ordinal < 0) {
      throw std::runtime_error(
          "tnd.distributed: GPU uuid '" + ctx.gpu_uuid +
          "' is not visible to this process (CUDA_VISIBLE_DEVICES filtered it "
          "out); refusing to bind a thread to an unseen device");
    }
    ordinal = gpu->cuda_visible_ordinal;
  }

  // Bind the CPU/memory locality first, then the CUDA device. If the CUDA
  // bind throws, the guard's destructor restores the prior cpu binding.
  auto handle = std::make_unique<PlacementHandle>();
  handle->guard = std::make_unique<ThreadBindingGuard>(*inventory);
  cuda_bind_current_thread(ordinal, ctx.gpu_uuid);
  handle->inventory = inventory;
  handle->cuda_ordinal = ordinal;
  return handle.release();
}

// NativePlacement::UnbindFn. Restores the prior binding and frees the handle.
void placement_unbind(void *handle) {
  delete static_cast<PlacementHandle *>(handle);
}

// ---------------------------------------------------------------------------
// Hardware-probe serialization
// ---------------------------------------------------------------------------

std::string bitmap_to_string(hwloc_const_bitmap_t bitmap) {
  if (bitmap == nullptr) {
    return std::string();
  }
  // hwloc_bitmap_snprintf truncates safely; 1024 bytes covers any cpuset /
  // nodeset a single host exposes.
  char buf[1024] = {0};
  hwloc_bitmap_snprintf(buf, sizeof(buf), bitmap);
  return std::string(buf);
}

py::dict probe_local_inventory_dict(const std::string &manifest_path,
                                    const std::string &node_id) {
  const RankMesh mesh = parse_rank_mesh(manifest_path);
  LocalInventory inventory = probe_local_inventory(mesh, node_id);

  py::dict out;
  out["node_id"] = node_id;
  out["epoch_id"] = mesh.epoch_id;

  py::list gpus;
  for (const LocalGpuInfo &gpu : inventory.gpus) {
    py::dict g;
    g["uuid"] = gpu.uuid;
    g["pci_bdf"] = gpu.pci_bdf;
    g["nvml_device_index"] = gpu.nvml_device_index;
    g["cuda_visible_ordinal"] = gpu.cuda_visible_ordinal;
    g["mig_enabled"] = gpu.mig_enabled;
    g["pci_ancestor_path"] = gpu.pci_ancestor_path;
    py::list edges;
    for (const auto &edge : gpu.nvlink_edges) {
      py::tuple pair(2);
      pair[0] = edge.first;
      pair[1] = edge.second;
      edges.append(pair);
    }
    g["nvlink_edges"] = edges;
    gpus.append(g);
  }
  out["gpus"] = gpus;

  py::list nics;
  for (const LocalNicInfo &nic : inventory.nics) {
    py::dict n;
    n["pci_bdf"] = nic.pci_bdf;
    n["ibv_device_name"] = nic.ibv_device_name;
    n["port"] = nic.port;
    nics.append(n);
  }
  out["nics"] = nics;

  py::dict cpuset;
  cpuset["bitmap"] = bitmap_to_string(inventory.allowed_cpuset);
  cpuset["count"] = inventory.allowed_cpuset != nullptr
                        ? hwloc_bitmap_weight(inventory.allowed_cpuset)
                        : 0;
  out["cpuset"] = cpuset;

  py::dict nodeset;
  nodeset["bitmap"] = bitmap_to_string(inventory.allowed_nodeset);
  nodeset["count"] = inventory.allowed_nodeset != nullptr
                         ? hwloc_bitmap_weight(inventory.allowed_nodeset)
                         : 0;
  out["nodeset"] = nodeset;
  return out;
}

// ---------------------------------------------------------------------------
// Rank context (native bootstrap)
// ---------------------------------------------------------------------------

// `build_rank_context` in rank_context.h deliberately leaves `cuda_ordinal` at
// -1: the ordinal is resolved by ACTUAL enumeration, and enumeration needs
// CUDA/cuDeviceGetUuid, which the vendor-free core cannot do. The native
// bootstrap resolves it here, once, from the same inventory the placement seam
// uses — never from the rank.
std::shared_ptr<RankContext>
build_rank_context_native(const std::string &manifest_path) {
  std::shared_ptr<RankContext> ctx = build_rank_context(manifest_path);

  std::lock_guard<std::mutex> lock(state().mu);
  state().ctx = ctx;
  const std::shared_ptr<LocalInventory> inventory =
      cached_inventory_locked(*ctx);

  const LocalGpuInfo *gpu = inventory->find_gpu_by_uuid(ctx->gpu_uuid);
  if (gpu == nullptr) {
    throw std::runtime_error("tnd.distributed: rank context GPU uuid '" +
                             ctx->gpu_uuid + "' was not enumerated on node '" +
                             ctx->node_id + "'");
  }
  if (gpu->cuda_visible_ordinal < 0) {
    throw std::runtime_error(
        "tnd.distributed: rank context GPU uuid '" + ctx->gpu_uuid +
        "' is not visible to this process (CUDA_VISIBLE_DEVICES filtered it "
        "out); refusing to publish a cuda_ordinal that would bind the wrong "
        "device");
  }
  ctx->cuda_ordinal = gpu->cuda_visible_ordinal;
  return ctx;
}

// ---------------------------------------------------------------------------
// Registered GPU KV pool
// ---------------------------------------------------------------------------

std::shared_ptr<GpuKvRegistrationPool>
register_kv_cache(py::object tensor, const std::string &label) {
  // The argument MUST be a DLPack-exporting tensor. A KV-cache WRAPPER
  // (PagedKVCache / V4PagedCompressor / V4PagedWindow) has no __dlpack__;
  // passing one is a caller bug and must be loud, never a silent
  // no-registration.
  if (!py::hasattr(tensor, "__dlpack__")) {
    throw py::type_error(
        "register_kv_cache('" + label +
        "'): argument is not a DLPack-exporting tensor (missing __dlpack__); "
        "pass the torch.Tensor, not the KV-cache wrapper");
  }

  {
    std::lock_guard<std::mutex> lock(state().mu);
    if (state().sealed) {
      throw std::runtime_error(
          "register_kv_cache('" + label +
          "'): the registration set is sealed; registration happens at startup "
          "only (before CUDA graph capture), never on the decode path");
    }
  }

  // Export the capsule WITHOUT holding state().mu: __dlpack__() runs Python
  // (torch allocates the DLManagedTensor), and holding our mutex across a
  // Python callback invites a deadlock for no benefit.
  py::object exported = tensor.attr("__dlpack__")();
  if (!PyCapsule_CheckExact(exported.ptr())) {
    throw py::type_error("register_kv_cache('" + label +
                         "'): tensor.__dlpack__() did not return a DLPack "
                         "capsule");
  }
  py::capsule capsule = py::reinterpret_borrow<py::capsule>(exported);

  // Consumes the capsule (renames it "used_dltensor*", takes the deleter).
  auto lease = std::make_unique<OwningDlPackLease>(capsule);

  std::lock_guard<std::mutex> lock(state().mu);
  if (state().sealed) {
    // Seal happened while the capsule was being exported: refuse rather than
    // register into an already-captured graph.
    throw std::runtime_error(
        "register_kv_cache('" + label +
        "'): the registration set was sealed concurrently; refusing a late "
        "registration");
  }

  const std::shared_ptr<RankContext> ctx = active_or_env_context_locked();
  ensure_pd_locked(*ctx);

  std::shared_ptr<GpuKvRegistrationPool> pool;
  try {
    pool = create_gpu_kv_pool_from_dlpack(
        state().pd, std::move(lease), make_real_registration_seam(state().pd));
  } catch (const std::exception &e) {
    // Re-throw with the label so the operator can tell WHICH KV root failed.
    // The lease was moved into the factory; if it threw after consuming it, its
    // destructor ran the DLPack deleter — correct, never a leak.
    throw std::runtime_error("register_kv_cache('" + label +
                             "'): registration failed: " + e.what());
  }
  if (!pool) {
    throw std::runtime_error("register_kv_cache('" + label +
                             "'): the pool factory returned null");
  }

  state().pools.push_back(pool); // weak: the owner still decides the lifetime
  return pool;
}

void deregister_kv_cache(const py::object &handle) {
  if (handle.is_none()) {
    throw std::runtime_error("deregister_kv_cache: null handle");
  }
  const auto pool = handle.cast<std::shared_ptr<GpuKvRegistrationPool>>();
  if (!pool) {
    throw std::runtime_error("deregister_kv_cache: null pool handle");
  }

  const GpuKvRegistrationPool::TeardownResult result = pool->teardown();

  {
    std::lock_guard<std::mutex> lock(state().mu);
    auto &pools = state().pools;
    for (auto it = pools.begin(); it != pools.end();) {
      const std::shared_ptr<GpuKvRegistrationPool> live = it->lock();
      if (!live || live == pool) {
        it = pools.erase(it);
      } else {
        ++it;
      }
    }
  }

  switch (result) {
  case GpuKvRegistrationPool::TeardownResult::kOk:
    return;
  case GpuKvRegistrationPool::TeardownResult::kDeregFailed:
    // THE mechanical enforcement point (plan blocker 5). This exception
    // propagates through ModelRunner.teardown() to the existing
    // ServeLoop::set_fatal_handler seam, which stops acceptance. No caller
    // gets a value that would let it free memory the NIC still holds.
    throw std::runtime_error(
        "RDMA MR deregistration failed; process must stop");
  case GpuKvRegistrationPool::TeardownResult::kOpsOutstanding:
    throw std::runtime_error("teardown blocked by outstanding ops");
  }
  throw std::runtime_error("deregister_kv_cache: unknown teardown result");
}

void seal_registrations() {
  std::vector<std::shared_ptr<GpuKvRegistrationPool>> live;
  {
    std::lock_guard<std::mutex> lock(state().mu);
    state().sealed = true;
    ++state().seal_generation;
    live.reserve(state().pools.size());
    for (const auto &weak : state().pools) {
      if (auto pool = weak.lock()) {
        live.push_back(std::move(pool));
      }
    }
  }
  // Freeze each pool's MR set outside our mutex (pool::seal takes the pool's
  // own lock). Required before acquire_op(), mirroring the plan's
  // seal-at-startup ordering.
  for (const auto &pool : live) {
    pool->seal();
  }
}

// Binds the CALLING thread and hands the opaque handle back as a capsule.
// The capsule deliberately carries NO destructor: releasing it without calling
// unbind_thread() leaks the handle but can never double-unbind, and the
// contract (bind on a thread, unbind on that same thread) stays explicit.
py::capsule bind_thread(const std::shared_ptr<RankContext> &ctx) {
  if (!ctx) {
    throw std::runtime_error("bind_thread: null RankContext");
  }
  {
    std::lock_guard<std::mutex> lock(state().mu);
    if (!state().ctx) {
      state().ctx = ctx; // later registrations reuse this exact context
    } else if (state().ctx->node_id != ctx->node_id ||
               state().ctx->epoch_id != ctx->epoch_id) {
      // The process's placement identity is immutable for the mesh's lifetime.
      // Silently keeping the first context would leave registrations bound to
      // another node/epoch's mesh — fail loudly instead.
      throw std::runtime_error(
          "bind_thread: this process already resolved placement for node '" +
          state().ctx->node_id + "' epoch '" + state().ctx->epoch_id +
          "'; refusing a different rank context (node '" + ctx->node_id +
          "' epoch '" + ctx->epoch_id + "')");
    }
  }
  const NativePlacement placement = get_native_placement();
  if (!placement.active()) {
    throw std::runtime_error(
        "bind_thread: the native placement backend is not registered; refusing "
        "to report a bound thread");
  }
  void *handle = placement.bind(*ctx);
  if (handle == nullptr) {
    throw std::runtime_error(
        "bind_thread: the native placement returned a null handle");
  }
  return py::capsule(handle);
}

// NativePlacement::UnbindFn, reached through the capsule bind_thread returned.
void unbind_thread(const py::object &handle) {
  if (handle.is_none()) {
    return; // inactive placement: bind_thread was a no-op
  }
  if (!PyCapsule_CheckExact(handle.ptr())) {
    throw py::type_error(
        "unbind_thread: handle is not the capsule returned by bind_thread()");
  }
  void *raw = PyCapsule_GetPointer(handle.ptr(), nullptr);
  if (raw == nullptr) {
    return;
  }
  const NativePlacement placement = get_native_placement();
  if (placement.unbind == nullptr) {
    throw std::runtime_error(
        "unbind_thread: the native placement backend is not registered; "
        "cannot release the binding");
  }
  placement.unbind(raw);
}

#endif // TND_HAS_RDMA

} // namespace
} // namespace distributed
} // namespace tnd

// ===========================================================================
// Module definition
// ===========================================================================

PYBIND11_MODULE(_tnd_distributed, m) {
  using tnd::distributed::RankContext;

  m.doc() =
      "Native distributed backend for TND: immutable rank mesh, local hardware "
      "inventory, registered GPU KV memory pool, and the thread-placement "
      "seam. A registered MR is NOT a transfer; multi-node serving is not live "
      "in this slice.";

  // ---- RankContext ------------------------------------------------------
  py::class_<RankContext, std::shared_ptr<RankContext>>(m, "RankContext",
                                                        R"doc(
The per-process placement tuple derived from an immutable rank mesh.

cuda_ordinal is resolved by ACTUAL CUDA enumeration (device UUID match), never
from a rank: with one process per GPU and CUDA_VISIBLE_DEVICES=3 the ordinal is
0 while local_rank is 3.
)doc")
      .def_property_readonly("global_rank",
                             [](const RankContext &c) { return c.global_rank; })
      .def_property_readonly("world_size",
                             [](const RankContext &c) { return c.world_size; })
      .def_property_readonly("local_rank",
                             [](const RankContext &c) { return c.local_rank; })
      .def_property_readonly(
          "local_world_size",
          [](const RankContext &c) { return c.local_world_size; })
      .def_property_readonly("group_rank",
                             [](const RankContext &c) { return c.group_rank; })
      .def_property_readonly(
          "cuda_ordinal", [](const RankContext &c) { return c.cuda_ordinal; })
      .def_property_readonly("gpu_uuid",
                             [](const RankContext &c) { return c.gpu_uuid; })
      .def_property_readonly("gpu_pci_bdf",
                             [](const RankContext &c) { return c.gpu_pci_bdf; })
      .def_property_readonly("nic_pci_bdf",
                             [](const RankContext &c) { return c.nic_pci_bdf; })
      .def_property_readonly("nic_port",
                             [](const RankContext &c) { return c.nic_port; })
      .def_property_readonly("node_id",
                             [](const RankContext &c) { return c.node_id; })
      .def_property_readonly("node_ip",
                             [](const RankContext &c) { return c.node_ip; })
      .def_property_readonly("epoch_id",
                             [](const RankContext &c) { return c.epoch_id; })
      // Read-only epoch endpoint the sibling discovery/election fragment binds
      // to. Discovery never mutates a running epoch's mesh.
      .def("mesh_epoch_id", &RankContext::mesh_epoch_id,
           "Immutable execution-group epoch id for this mesh")
      .def("__repr__", [](const RankContext &c) {
        return "<RankContext rank=" + std::to_string(c.global_rank) + "/" +
               std::to_string(c.world_size) +
               " local=" + std::to_string(c.local_rank) +
               " cuda_ordinal=" + std::to_string(c.cuda_ordinal) +
               " node=" + c.node_id + " epoch=" + c.epoch_id + ">";
      });

  // ---- Rank mesh --------------------------------------------------------
  m.def("parse_rank_mesh", &tnd::distributed::parse_rank_mesh_dict,
        py::arg("path"),
        R"doc(
Strictly parse a rank mesh manifest into a dict.

Rejects (std::runtime_error) duplicate node_id/node_ip/gpu_uuid/within-node
gpu_pci_bdf, unknown fields, invalid IPv4/IPv6 or PCI BDF literals, an empty
local_workers list, a schema_version mismatch, ranks that do not cover
[0, world_size) exactly once, overlapping execution groups,
tp_size*ep_size != ranks.size(), and int32 overflow. Ranks are frozen at parse
time by prefix-sum — never arrival order.
)doc");

  m.def("build_rank_context",
#ifdef TND_HAS_RDMA
        &tnd::distributed::build_rank_context_native,
#else
        &tnd::distributed::build_rank_context,
#endif
        py::arg("manifest_path"),
        R"doc(
Parse the manifest, resolve THIS process from the environment, validate the
environment against the mesh, probe the local hardware, and return a
RankContext. Throws on any mismatch — there is no partial context.
)doc");

  // ---- Local hardware inventory ----------------------------------------
#ifdef TND_HAS_RDMA
  m.def("probe_local_inventory", &tnd::distributed::probe_local_inventory_dict,
        py::arg("manifest_path"), py::arg("node_id"),
        R"doc(
Probe the ACTUAL hardware of `node_id` and cross-validate it against the mesh.

Returns a dict with `gpus` (uuid / pci_bdf / nvml_device_index /
cuda_visible_ordinal / mig_enabled / nvlink_edges / pci_ancestor_path), `nics`
(pci_bdf / ibv_device_name / port), and `cpuset` / `nodeset` summaries. Throws
when nvidia-peermem is missing, a manifest GPU is not enumerated or not visible,
MIG is active without an explicit slice, a NIC BDF is unknown/down, or the
permitted cpuset is empty. No TCP fallback.
)doc");

  // ---- Registered GPU KV pool ------------------------------------------
  py::class_<GpuKvRegistrationPool, std::shared_ptr<GpuKvRegistrationPool>>(
      m, "GpuKvRegistrationPool",
      R"doc(
An opaque handle to one GPU KV memory registration (one MR).

Read-only geometry only: the Python layer never mutates a registration except
through deregister_kv_cache(). `rkey` is a remote-access capability — it is for
the RDMA transport phase and must never be logged or serialized.
)doc")
      .def_property_readonly("base_ptr",
                             [](const GpuKvRegistrationPool &p) {
                               return reinterpret_cast<uintptr_t>(p.base_ptr());
                             })
      .def_property_readonly(
          "total_bytes",
          [](const GpuKvRegistrationPool &p) { return p.total_bytes(); })
      .def_property_readonly(
          "lkey", [](const GpuKvRegistrationPool &p) { return p.lkey(); })
      .def_property_readonly(
          "rkey", [](const GpuKvRegistrationPool &p) { return p.rkey(); })
      .def_property_readonly(
          "generation_id",
          [](const GpuKvRegistrationPool &p) { return p.generation_id(); })
      .def("is_quarantined", &GpuKvRegistrationPool::is_quarantined,
           "True once a failed deregistration quarantined this MR")
      .def("__repr__", [](const GpuKvRegistrationPool &p) {
        // Deliberately NO rkey/pointer here: this string may reach any log.
        return "<GpuKvRegistrationPool generation=" +
               std::to_string(p.generation_id()) +
               " bytes=" + std::to_string(p.total_bytes()) +
               " quarantined=" + (p.is_quarantined() ? "True" : "False") + ">";
      });

  m.def("register_kv_cache", &tnd::distributed::register_kv_cache,
        py::arg("tensor"), py::arg("label"),
        R"doc(
Register one persistent GPU KV tensor's bytes with the NIC (one MR).

`tensor` MUST be a torch.Tensor carrying __dlpack__; the capsule is CONSUMED
(ownership transfers to the pool). Passing a KV-cache wrapper raises TypeError.
Registration is only legal before seal_registrations(); afterwards it raises.
)doc");

  m.def("deregister_kv_cache", &tnd::distributed::deregister_kv_cache,
        py::arg("handle"), R"doc(
Tear down one registered pool.

Returns None on success. Raises RuntimeError("RDMA MR deregistration failed;
process must stop") when ibv_dereg_mr fails — the ONE enforcement point that
must reach the server's fatal handler. Raises RuntimeError("teardown blocked by
outstanding ops") when a live op lease blocks teardown; the caller retries.
)doc");

  m.def("seal_registrations", &tnd::distributed::seal_registrations, R"doc(
Freeze the registration set: seal every live pool (required before any op lease)
and refuse any further registration. Called once at startup, before CUDA graph
capture.
)doc");

  // ---- Placement seam ---------------------------------------------------
  m.def("bind_thread", &tnd::distributed::bind_thread, py::arg("rank_ctx"),
        R"doc(
Bind the CALLING thread to its rank's CUDA device and permitted cpuset.

Call this from the thread that does engine work (the serve driver thread or the
inference worker thread), never from the Python calling thread. Throws when the
backend is not registered or the GPU is not visible to this process.
)doc");

  // The placement handle is an opaque, non-owning capsule: it has NO
  // destructor, so releasing it without unbind_thread() leaks the handle (and
  // never double-unbinds). The contract is explicit: bind, then unbind on the
  // same thread.
  m.def("unbind_thread", &tnd::distributed::unbind_thread, py::arg("handle"),
        R"doc(
Restore the calling thread's prior cpu/memory binding and release the handle
returned by bind_thread(). Tolerates None (inactive placement).
)doc");
#else
  m.def(
      "probe_local_inventory",
      [](const std::string &, const std::string &) -> py::dict {
        throw std::runtime_error(
            "tnd.distributed: this build has no native RDMA backend "
            "(TND_HAS_RDMA is not defined); rebuild with TND_ENABLE_RDMA=ON");
      },
      py::arg("manifest_path"), py::arg("node_id"));
  m.def(
      "register_kv_cache",
      [](py::object, const std::string &label) -> py::object {
        throw std::runtime_error(
            "tnd.distributed: register_kv_cache('" + label +
            "') requires the native RDMA backend (TND_ENABLE_RDMA=ON)");
      },
      py::arg("tensor"), py::arg("label"));
  m.def(
      "deregister_kv_cache",
      [](const py::object &) {
        throw std::runtime_error(
            "tnd.distributed: deregister_kv_cache requires the native RDMA "
            "backend (TND_ENABLE_RDMA=ON)");
      },
      py::arg("handle"));
  m.def("seal_registrations", [] {
    throw std::runtime_error(
        "tnd.distributed: seal_registrations requires the native RDMA backend "
        "(TND_ENABLE_RDMA=ON)");
  });
  m.def(
      "bind_thread",
      [](const std::shared_ptr<tnd::distributed::RankContext> &) {
        throw std::runtime_error(
            "tnd.distributed: bind_thread requires the native RDMA backend "
            "(TND_ENABLE_RDMA=ON)");
      },
      py::arg("rank_ctx"));
  m.def(
      "unbind_thread",
      [](const py::object &) {
        // No placement was ever registered in this build: nothing to restore.
      },
      py::arg("handle"));
#endif // TND_HAS_RDMA

  // ---- Placement registration ------------------------------------------
#ifdef TND_HAS_RDMA
  // Install the REAL placement implementation at import time. This is what
  // makes get_native_placement().active() true for the whole process (the seam
  // symbols are pinned default-visible in native_placement.h, so the server —
  // built with -fvisibility=hidden — reads THIS slot). Without it, a server
  // started with TND_DISTRIBUTED_MANIFEST set fails closed rather than binding
  // no device.
  tnd::distributed::NativePlacement placement;
  placement.bind = &tnd::distributed::placement_bind;
  placement.unbind = &tnd::distributed::placement_unbind;
  tnd::distributed::register_native_placement(placement);
#endif

  m.def(
      "rdma_enabled",
      []() -> bool {
#ifdef TND_HAS_RDMA
        return tnd::distributed::get_native_placement().active();
#else
        return false;
#endif
      },
      R"doc(
True when the native placement backend is loaded and registered, i.e. GPU
placement and KV registration are available in this process.
)doc");
}
