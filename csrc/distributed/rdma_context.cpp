// ibverbs device/context/PD RAII — see csrc/distributed/rdma_context.h for the
// contract (lkey local-only, rkey never distributed, MR != transfer).
//
// Compiled ONLY into tnd_distributed_native, which the build creates solely
// when TND_ENABLE_RDMA=ON (Linux + CUDA + hwloc + libibverbs + NVML).
// TND_HAS_RDMA is defined PRIVATE on that target, so this TU deliberately does
// not guard itself: if the macro is ever missing, the member definitions below
// fail to compile rather than silently producing a library with no verbs code.
#include "csrc/distributed/rdma_context.h"

#include <cerrno>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace tnd {
namespace distributed {

namespace {

// Frees the device list on every exit path, including exceptions thrown while
// naming devices (vector growth) or after a failed open.
class DeviceListGuard {
public:
  explicit DeviceListGuard(ibv_device **list) noexcept : list_(list) {}
  ~DeviceListGuard() {
    if (list_ != nullptr)
      ibv_free_device_list(list_);
  }
  DeviceListGuard(const DeviceListGuard &) = delete;
  DeviceListGuard &operator=(const DeviceListGuard &) = delete;

private:
  ibv_device **list_;
};

std::string verbs_errno(const char *what) {
  const int saved = errno;
  std::string msg(what);
  if (saved != 0) {
    msg += ": ";
    msg += std::strerror(saved);
  }
  return msg;
}

} // namespace

std::vector<std::string> RdmaDeviceContext::list_device_names() {
  ibv_device **list = ibv_get_device_list(nullptr);
  if (list == nullptr) {
    throw std::runtime_error(verbs_errno("ibv_get_device_list failed"));
  }
  const DeviceListGuard guard(list);
  std::vector<std::string> names;
  for (size_t i = 0; list[i] != nullptr; ++i) {
    const char *name = ibv_get_device_name(list[i]);
    if (name != nullptr)
      names.emplace_back(name);
  }
  return names;
}

RdmaDeviceContext::RdmaDeviceContext(const std::string &device_name)
    : device_name_(device_name) {
  if (device_name_.empty()) {
    throw std::invalid_argument("RdmaDeviceContext: empty IB device name");
  }

  ibv_device **list = ibv_get_device_list(nullptr);
  if (list == nullptr) {
    throw std::runtime_error(
        verbs_errno("RdmaDeviceContext: ibv_get_device_list failed"));
  }
  const DeviceListGuard guard(list);

  ibv_device *match = nullptr;
  for (size_t i = 0; list[i] != nullptr; ++i) {
    const char *name = ibv_get_device_name(list[i]);
    if (name != nullptr && device_name_ == name) {
      match = list[i];
      break;
    }
  }
  if (match == nullptr) {
    std::string msg = "RdmaDeviceContext: no IB device named '" + device_name_ +
                      "'; available:";
    bool any = false;
    for (size_t i = 0; list[i] != nullptr; ++i) {
      const char *available = ibv_get_device_name(list[i]);
      if (available == nullptr)
        continue;
      msg += ' ';
      msg += available;
      any = true;
    }
    if (!any)
      msg += " (none - no IB devices visible to this process)";
    throw std::runtime_error(msg);
  }

  // Safe to free the list right after the open: the returned context keeps its
  // own reference to the device, which stays valid until ibv_close_device.
  ctx_ = ibv_open_device(match);
  if (ctx_ == nullptr) {
    throw std::runtime_error(verbs_errno(
        ("RdmaDeviceContext: ibv_open_device('" + device_name_ + "') failed")
            .c_str()));
  }

  pd_ = ibv_alloc_pd(ctx_);
  if (pd_ == nullptr) {
    const std::string msg = verbs_errno(
        ("RdmaDeviceContext: ibv_alloc_pd('" + device_name_ + "') failed")
            .c_str());
    ibv_close_device(ctx_);
    ctx_ = nullptr;
    throw std::runtime_error(msg);
  }
}

RdmaDeviceContext::~RdmaDeviceContext() { close_noexcept(); }

RdmaDeviceContext::RdmaDeviceContext(RdmaDeviceContext &&other) noexcept
    : device_name_(std::move(other.device_name_)), ctx_(other.ctx_),
      pd_(other.pd_) {
  other.ctx_ = nullptr;
  other.pd_ = nullptr;
}

RdmaDeviceContext &
RdmaDeviceContext::operator=(RdmaDeviceContext &&other) noexcept {
  if (this == &other)
    return *this;
  close_noexcept();
  device_name_ = std::move(other.device_name_);
  ctx_ = other.ctx_;
  pd_ = other.pd_;
  other.ctx_ = nullptr;
  other.pd_ = nullptr;
  return *this;
}

int RdmaDeviceContext::fd() const noexcept {
  return ctx_ != nullptr ? ctx_->cmd_fd : -1;
}

void RdmaDeviceContext::close_noexcept() noexcept {
  // Reverse of construction. The PD must be deallocated before the device
  // closes; deregistering every MR that used this PD is the pool's
  // responsibility (it must happen first, or ibv_dealloc_pd/ibv_close_device
  // fail).
  if (pd_ != nullptr) {
    ibv_dealloc_pd(pd_);
    pd_ = nullptr;
  }
  if (ctx_ != nullptr) {
    ibv_close_device(ctx_);
    ctx_ = nullptr;
  }
}

} // namespace distributed
} // namespace tnd
