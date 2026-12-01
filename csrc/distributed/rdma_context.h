// RAII ibverbs device/context/protection-domain ownership.
//
// This is the vendor half of the registered GPU KV pool (plan behaviour step 4,
// DAG node D). It compiles ONLY in tnd_distributed_native, which the build
// gates behind TND_ENABLE_RDMA on Linux with libibverbs present (CMakeLists.txt
// TND_ENABLE_RDMA block). The whole header body is wrapped in #ifdef
// TND_HAS_RDMA so that an accidental include from a CPU-only TU yields an empty
// translation unit instead of a missing-<infiniband/verbs.h> error.
//
// Contract:
//   * one RdmaDeviceContext per opened NIC (ibv_get_device_list ->
//   ibv_open_device
//     -> ibv_alloc_pd), destroyed in reverse: dealloc PD, close device.
//   * RdmaProtectionDomain is the shared handle the registration pool takes. It
//     does NOT own the ibv_pd*: the RdmaDeviceContext does. Registering memory
//     (ibv_reg_mr) and deregistering it (ibv_dereg_mr) happen against that PD.
//   * lkey is local-only (an sge descriptor for local/loopback work requests)
//   and
//     rkey is a remote-access capability. NEVER log, serialize to topology
//     JSON, or otherwise distribute an rkey; it is exchanged out-of-band in the
//     RDMA transport phase, not in this slice.
//   * This slice registers memory only. A registered MR is NOT a transfer: no
//     queue pairs, no completion queues, no remote descriptor exchange here.
#pragma once

#ifdef TND_HAS_RDMA

#include <infiniband/verbs.h>

#include <memory>
#include <string>
#include <vector>

namespace tnd {
namespace distributed {

// Noncopyable RAII over one opened IB device + its protection domain.
//
// Device lookup is by ibv_device NAME (e.g. "mlx5_0"), which hardware_inventory
// resolves from the manifest's nic_pci_bdf via the device's BDF. The name is
// the only stable handle ibverbs exposes for this purpose; do not guess it from
// a PCI BDF string here.
class RdmaDeviceContext {
public:
  // Names of all IB devices visible to this process. Frees the device list
  // before returning; safe to call before/without a context.
  static std::vector<std::string> list_device_names();

  // Opens `device_name` and allocates its protection domain. Throws
  // std::runtime_error (device not found / ibv_open_device / ibv_alloc_pd
  // failed) or std::invalid_argument on an empty name. On any failure the
  // context is not left half-initialized.
  explicit RdmaDeviceContext(const std::string &device_name);
  ~RdmaDeviceContext();

  RdmaDeviceContext(const RdmaDeviceContext &) = delete;
  RdmaDeviceContext &operator=(const RdmaDeviceContext &) = delete;
  RdmaDeviceContext(RdmaDeviceContext &&other) noexcept;
  RdmaDeviceContext &operator=(RdmaDeviceContext &&other) noexcept;

  ibv_context *context() const noexcept { return ctx_; }
  // Owned by this context; valid until the context is destroyed.
  ibv_pd *pd() const noexcept { return pd_; }
  const std::string &device_name() const noexcept { return device_name_; }
  // Verbs command file descriptor (ibv_context::cmd_fd); -1 when not open.
  int fd() const noexcept;

private:
  void close_noexcept() noexcept;

  std::string device_name_;
  ibv_context *ctx_ = nullptr;
  ibv_pd *pd_ = nullptr;
};

// Shared protection-domain handle for the registration pool. Holds the device
// context alive via shared_ptr; the ibv_pd* is non-owning (the context frees
// it).
class RdmaProtectionDomain {
public:
  explicit RdmaProtectionDomain(std::shared_ptr<RdmaDeviceContext> device)
      : device_(std::move(device)) {}

  // The PD the pool registers against. Never null for a constructed instance.
  ibv_pd *get() const noexcept { return device_ ? device_->pd() : nullptr; }
  ibv_context *context() const noexcept {
    return device_ ? device_->context() : nullptr;
  }
  const RdmaDeviceContext &device_context() const { return *device_; }
  const std::shared_ptr<RdmaDeviceContext> &device_handle() const noexcept {
    return device_;
  }

private:
  std::shared_ptr<RdmaDeviceContext> device_;
};

} // namespace distributed
} // namespace tnd

#endif // TND_HAS_RDMA
