// Ownership-CONSUMING DLPack lease for the registered GPU KV pool.
//
// csrc/core/dlpack_interop.h stays UNTOUCHED and is included here only for the
// plain DLPack ABI structs it already defines (tnd::dl::DLDevice / DLDataType /
// DLTensor / DLManagedTensor) and for its BORROWED helper `view_from_dlpack`,
// which is a different contract: it reads a `tensor.__dlpack__()` capsule
// without consuming it, so the exporter (torch) keeps ownership for the
// duration of the op call.
//
// The registration pool needs the opposite contract. It stores a GPU pointer
// for the process lifetime and hands it to ibv_reg_mr, so it must CONSUME the
// capsule: take the exporter's deleter, rename the capsule so the exporter
// cannot hand the same allocation out twice ("dltensor" -> "used_dltensor"),
// and call the deleter exactly once — when the registration is torn down, or
// never if the registration failed and the memory is quarantined.
//
// Contract (plan behaviour step 4, critical anchor
// `csrc/distributed/dlpack_lease.h`):
//   * move-only RAII; copy construction/assignment deleted.
//   * rejects any capsule whose name is neither "dltensor" (legacy
//     DLManagedTensor) nor "dltensor_versioned" (DLPack 1.x
//     DLManagedTensorVersioned). Both ABI layouts are handled explicitly.
//   * renames the consumed capsule to "used_dltensor" /
//     "used_dltensor_versioned" so a second consumer cannot double-consume.
//   * ~OwningDlPackLease() invokes the exporter deleter with the GIL held,
//   because
//     torch's deleter decrefs Python objects. If the Python runtime is already
//     finalized the deleter is NOT invoked (leak-safe, NumPy-sanctioned
//     behaviour: a leak is preferable to a crash during late static
//     destruction).
//   * release() detaches the lease WITHOUT invoking the deleter. This is the
//     kDeregFailed quarantine path: the MR is still registered in the NIC, so
//     the backing allocation MUST NOT be freed and the deleter MUST NOT run.
//     After release(), is_valid()==false and destruction never frees.
//   * the recorded geometry (data_ptr/total_bytes/device_id) survives
//   release();
//     it describes the detached allocation. Callers must gate USE on
//     is_valid().
//
// This header is header-only and vendor-free: no CUDA headers, no libtorch, no
// ibverbs — only pybind11 (for the CPython capsule API) and the C++ standard
// library. It is compiled into tnd_paged_core.
#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

#include <pybind11/pybind11.h>

#include "csrc/core/dlpack_interop.h"

namespace tnd {
namespace distributed {

namespace py = pybind11;

// ---- DLPack 1.x ABI
// ---------------------------------------------------------- Mirrors
// include/dlpack/dlpack.h (DLPACK_MAJOR_VERSION == 1) field-for-field for the
// parts this lease reads, which are not present in csrc/core/dlpack_interop.h.
// See https://github.com/dmlc/dlpack — the layout below is ABI-stable and the
// static_asserts at the bottom of this block pin every offset we depend on.
struct DLPackVersion {
  uint32_t major;
  uint32_t minor;
};

struct DLManagedTensorVersioned {
  DLPackVersion version;
  void *manager_ctx; // NOLINT(readability-identifier-naming): DLPack ABI name
  void (*deleter)(DLManagedTensorVersioned *self);
  uint64_t flags;
  dl::DLTensor dl_tensor;
};

inline constexpr char kDltensorCapsuleName[] = "dltensor";
inline constexpr char kUsedDltensorCapsuleName[] = "used_dltensor";
inline constexpr char kDltensorVersionedCapsuleName[] = "dltensor_versioned";
inline constexpr char kUsedDltensorVersionedCapsuleName[] =
    "used_dltensor_versioned";

// DLPack major version this lease understands. A producer advertising any other
// major version has a different DLManagedTensorVersioned data layout (that is
// exactly what a major bump means), so the only permitted action is to call the
// deleter and stop reading the struct — which is what the ctor does.
inline constexpr uint32_t kDLPackVersionMajor = 1;

// ---- helpers (internal)
// ------------------------------------------------------
namespace dlpack_lease_detail {

// DLPack GetDataSize: product of the shape, times ceil(bits*lanes / 8) bytes
// per element. uint64 end-to-end — the V4 KV pools exceed 4 GiB (5.4 GiB at 1M
// tokens) and must not be truncated anywhere on this path.
inline uint64_t total_bytes(const dl::DLTensor &t, const char *what) {
  if (t.ndim < 0) {
    throw std::runtime_error(std::string("tnd.distributed: ") + what +
                             " capsule has negative ndim");
  }
  if (t.ndim > 0 && t.shape == nullptr) {
    throw std::runtime_error(std::string("tnd.distributed: ") + what +
                             " capsule has ndim>0 but a null shape");
  }
  uint64_t elements = 1;
  for (int32_t d = 0; d < t.ndim; ++d) {
    const int64_t dim = t.shape[d];
    if (dim < 0) {
      throw std::runtime_error(std::string("tnd.distributed: ") + what +
                               " capsule has a negative shape dimension");
    }
    const uint64_t udim = static_cast<uint64_t>(dim);
    if (udim != 0 && elements > UINT64_MAX / udim) {
      throw std::runtime_error(std::string("tnd.distributed: ") + what +
                               " capsule byte size overflows uint64");
    }
    elements *= udim;
  }
  const uint64_t elem_bytes = (static_cast<uint64_t>(t.dtype.bits) *
                                   static_cast<uint64_t>(t.dtype.lanes) +
                               7u) /
                              8u;
  if (elem_bytes != 0 && elements > UINT64_MAX / elem_bytes) {
    throw std::runtime_error(std::string("tnd.distributed: ") + what +
                             " capsule byte size overflows uint64");
  }
  return elements * elem_bytes;
}

// The registration pool registers GPU memory with the NIC. Anything else is a
// caller bug; refuse loudly rather than registering host memory by accident.
inline int32_t gpu_device_id(const dl::DLTensor &t, const char *what) {
  if (t.device.device_type != dl::kDLCUDA) {
    throw std::runtime_error(std::string("tnd.distributed: ") + what +
                             " capsule is not a CUDA tensor (device_type=" +
                             std::to_string(t.device.device_type) +
                             "); GPU KV "
                             "registration requires kDLCUDA (2)");
  }
  return t.device.device_id;
}

inline void *base_data_ptr(const dl::DLTensor &t) {
  return reinterpret_cast<void *>(reinterpret_cast<char *>(t.data) +
                                  t.byte_offset);
}

} // namespace dlpack_lease_detail

// ---- OWNERSHIP-CONSUMING lease ----------------------------------------------
class OwningDlPackLease {
public:
  // Consumes `capsule`. Takes a non-const copy of the handle because the
  // capsule is renamed in place (pybind11's set_name is not const-qualified).
  explicit OwningDlPackLease(py::capsule capsule);

  // Invokes the exporter deleter under the GIL unless release() was called.
  ~OwningDlPackLease() noexcept;

  OwningDlPackLease(const OwningDlPackLease &) = delete;
  OwningDlPackLease &operator=(const OwningDlPackLease &) = delete;
  OwningDlPackLease(OwningDlPackLease &&other) noexcept;
  OwningDlPackLease &operator=(OwningDlPackLease &&other) noexcept;

  // Start of the tensor's bytes: dl_tensor.data + dl_tensor.byte_offset.
  void *data_ptr() const noexcept { return data_ptr_; }
  // Size of the tensor's own bytes (excludes byte_offset), in uint64.
  uint64_t total_bytes() const noexcept { return total_bytes_; }
  int32_t device_id() const noexcept { return device_id_; }

  // False once release() has detached the lease (or after a move-from).
  bool is_valid() const noexcept { return !detached_; }
  // True when the consumed capsule was a "dltensor_versioned" (DLPack 1.x) one.
  bool is_versioned() const noexcept { return versioned_ != nullptr; }

  // Detach WITHOUT invoking the deleter: the kDeregFailed quarantine path.
  // After this call is_valid()==false and destruction never frees the backing.
  // Idempotent.
  void release() noexcept;

private:
  // Deleter invocation. Both are noexcept: they swallow any exception escaping
  // the exporter's deleter so a destructor can never throw (std::terminate).
  static void invoke_legacy_deleter(dl::DLManagedTensor *mt) noexcept;
  static void invoke_versioned_deleter(DLManagedTensorVersioned *mt) noexcept;

  // Free what this lease currently owns (no-op when detached).
  void release_owned() noexcept;
  // Drop all owned state without invoking any deleter.
  void detach() noexcept;

  dl::DLManagedTensor *legacy_ = nullptr;         // one of these is non-null
  DLManagedTensorVersioned *versioned_ = nullptr; // until detached
  void *data_ptr_ = nullptr;
  uint64_t total_bytes_ = 0;
  int32_t device_id_ = 0;
  bool detached_ = false;
};

inline OwningDlPackLease::OwningDlPackLease(py::capsule capsule) {
  const char *raw_name = capsule.name();
  if (raw_name == nullptr) {
    throw std::runtime_error("tnd.distributed: DLPack capsule has a null name "
                             "(not a DLPack capsule)");
  }
  const std::string name(raw_name);

  if (name == kDltensorCapsuleName) {
    auto *mt = static_cast<dl::DLManagedTensor *>(capsule.get_pointer());
    if (mt == nullptr) {
      throw std::runtime_error(
          "tnd.distributed: null DLManagedTensor in a 'dltensor' capsule");
    }
    void *const data = dlpack_lease_detail::base_data_ptr(mt->dl_tensor);
    const uint64_t bytes =
        dlpack_lease_detail::total_bytes(mt->dl_tensor, "dltensor");
    const int32_t device =
        dlpack_lease_detail::gpu_device_id(mt->dl_tensor, "dltensor");
    // Rename only after every validation passed: if we throw above, the capsule
    // is still the owner and its destructor calls the deleter — correct, never
    // a leak and never a double free. If set_name throws here, we own nothing
    // yet.
    capsule.set_name(kUsedDltensorCapsuleName);
    legacy_ = mt;
    data_ptr_ = data;
    total_bytes_ = bytes;
    device_id_ = device;
    return;
  }

  if (name == kDltensorVersionedCapsuleName) {
    auto *mt = static_cast<DLManagedTensorVersioned *>(capsule.get_pointer());
    if (mt == nullptr) {
      throw std::runtime_error("tnd.distributed: null DLManagedTensorVersioned "
                               "in a 'dltensor_versioned' capsule");
    }
    if (mt->version.major != kDLPackVersionMajor) {
      // Spec (DLPack 1.x, DLPackVersion doc): on a major mismatch the consumer
      // must call the deleter and MUST NOT read any other field — the data
      // layout past `version`/`deleter` (whose offsets future ABI changes keep
      // stable) is not ours to interpret. Detach first so this object can never
      // free twice.
      const uint32_t major = mt->version.major;
      const uint32_t minor = mt->version.minor;
      detach();
      invoke_versioned_deleter(mt);
      throw std::runtime_error(
          "tnd.distributed: unsupported DLPack major version " +
          std::to_string(major) + "." + std::to_string(minor) +
          " (this build understands " + std::to_string(kDLPackVersionMajor) +
          ".x); the capsule was released via its deleter");
    }
    void *const data = dlpack_lease_detail::base_data_ptr(mt->dl_tensor);
    const uint64_t bytes =
        dlpack_lease_detail::total_bytes(mt->dl_tensor, "dltensor_versioned");
    const int32_t device =
        dlpack_lease_detail::gpu_device_id(mt->dl_tensor, "dltensor_versioned");
    capsule.set_name(kUsedDltensorVersionedCapsuleName);
    versioned_ = mt;
    data_ptr_ = data;
    total_bytes_ = bytes;
    device_id_ = device;
    return;
  }

  throw std::runtime_error(
      "tnd.distributed: capsule '" + name +
      "' is not a DLPack producer capsule "
      "('dltensor'/'dltensor_versioned'); it was already consumed or is "
      "not DLPack");
}

inline OwningDlPackLease::~OwningDlPackLease() noexcept { release_owned(); }

inline OwningDlPackLease::OwningDlPackLease(OwningDlPackLease &&other) noexcept
    : legacy_(other.legacy_), versioned_(other.versioned_),
      data_ptr_(other.data_ptr_), total_bytes_(other.total_bytes_),
      device_id_(other.device_id_), detached_(other.detached_) {
  other.detach();
}

inline OwningDlPackLease &
OwningDlPackLease::operator=(OwningDlPackLease &&other) noexcept {
  if (this == &other)
    return *this;
  release_owned(); // free what we currently own before taking other's
  legacy_ = other.legacy_;
  versioned_ = other.versioned_;
  data_ptr_ = other.data_ptr_;
  total_bytes_ = other.total_bytes_;
  device_id_ = other.device_id_;
  detached_ = other.detached_;
  other.detach();
  return *this;
}

inline void OwningDlPackLease::release() noexcept { detach(); }

inline void OwningDlPackLease::release_owned() noexcept {
  if (detached_)
    return;
  if (legacy_ != nullptr)
    invoke_legacy_deleter(legacy_);
  if (versioned_ != nullptr)
    invoke_versioned_deleter(versioned_);
  detach();
}

inline void OwningDlPackLease::detach() noexcept {
  legacy_ = nullptr;
  versioned_ = nullptr;
  detached_ = true;
  // data_ptr_/total_bytes_/device_id_ intentionally survive: they describe the
  // detached allocation (e.g. the quarantined kDeregFailed MR). Use is_valid()
  // gate.
}

inline void
OwningDlPackLease::invoke_legacy_deleter(dl::DLManagedTensor *mt) noexcept {
  if (mt == nullptr || mt->deleter == nullptr)
    return;
  // DLPack deleter contract: if it touches Python objects (torch decrefs the
  // exporter tensor) it MUST run with the GIL held. If the interpreter is
  // already finalized we must NOT call it — leak-safe, per NumPy's DLPack
  // capsule handling.
  if (!Py_IsInitialized())
    return;
  const PyGILState_STATE gil = PyGILState_Ensure();
  try {
    mt->deleter(mt);
  } catch (...) {
    // A throwing deleter in a noexcept destructor path would std::terminate.
  }
  PyGILState_Release(gil);
}

inline void OwningDlPackLease::invoke_versioned_deleter(
    DLManagedTensorVersioned *mt) noexcept {
  if (mt == nullptr || mt->deleter == nullptr)
    return;
  if (!Py_IsInitialized())
    return;
  const PyGILState_STATE gil = PyGILState_Ensure();
  try {
    mt->deleter(mt);
  } catch (...) {
  }
  PyGILState_Release(gil);
}

// ---- ABI layout pins
// --------------------------------------------------------- These fail the
// build if a struct ever drifts from the DLPack ABI: a wrong offset means we
// would read the wrong bytes from a real exporter's capsule.
static_assert(sizeof(dl::DLDevice) == 8, "DLDevice must be {int32,int32}");
static_assert(sizeof(dl::DLDataType) == 4, "DLDataType must be {u8,u8,u16}");
static_assert(offsetof(dl::DLTensor, data) == 0, "DLTensor.data offset");
static_assert(offsetof(dl::DLTensor, device) == 8, "DLTensor.device offset");
static_assert(offsetof(dl::DLTensor, ndim) == 16, "DLTensor.ndim offset");
static_assert(offsetof(dl::DLTensor, dtype) == 20, "DLTensor.dtype offset");
static_assert(offsetof(dl::DLTensor, shape) == 24, "DLTensor.shape offset");
static_assert(offsetof(dl::DLTensor, strides) == 32, "DLTensor.strides offset");
static_assert(offsetof(dl::DLTensor, byte_offset) == 40,
              "DLTensor.byte_offset offset");
static_assert(sizeof(dl::DLTensor) == 48, "DLTensor size");
static_assert(offsetof(dl::DLManagedTensor, manager_ctx) ==
                  sizeof(dl::DLTensor),
              "DLManagedTensor.manager_ctx offset");
static_assert(sizeof(DLPackVersion) == 8, "DLPackVersion must be {u32,u32}");
static_assert(offsetof(DLManagedTensorVersioned, version) == 0,
              "DLManagedTensorVersioned.version offset");
static_assert(offsetof(DLManagedTensorVersioned, manager_ctx) == 8,
              "DLManagedTensorVersioned.manager_ctx offset");
static_assert(offsetof(DLManagedTensorVersioned, deleter) == 16,
              "DLManagedTensorVersioned.deleter offset");
static_assert(offsetof(DLManagedTensorVersioned, flags) == 24,
              "DLManagedTensorVersioned.flags offset");
static_assert(offsetof(DLManagedTensorVersioned, dl_tensor) == 32,
              "DLManagedTensorVersioned.dl_tensor offset");

} // namespace distributed
} // namespace tnd
