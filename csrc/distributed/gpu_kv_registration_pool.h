// Real ibverbs GPU KV registration pool — the VENDOR half of plan behaviour
// step 4 (DAG node G).
//
// Plan: the distributed foundations design,
// Part A steps 4-6. This translation unit pair compiles ONLY into
// `tnd_distributed_native`, which the build creates solely when
// TND_ENABLE_RDMA=ON (Linux + CUDA + hwloc + libibverbs + NVML).
//
// Split of responsibility (the reason this file exists at all):
//   * csrc/distributed/registration_pool_logic.{h,cpp} owns the vendor-free
//     LOGIC — byte-range checks, alias dedup, partial-overlap rejection, the
//     op-lease state machine, `TeardownResult` mapping and the kDeregFailed
//     quarantine. It links nothing vendor-specific and is what the CPU test
//     exercises with an injected mock seam.
//   * THIS file supplies the REAL function pointers behind that seam and the
//     CUDA pointer validation that must precede any `ibv_reg_mr` of device
//     memory. It includes <infiniband/verbs.h> and <cuda.h>; the header below
//     deliberately includes neither, so a test TU that only needs the
//     factories can link my header without the vendor include paths.
//
// Vendor-neutral declaration surface: the only types crossing this boundary are
// `void*`, `uint64_t`, `int32_t` and the two vendor-free interfaces from
// registration_pool_logic.h (`RegistrationSeam`, `BackingLease`,
// `ReleaseBackingFn`). `RdmaProtectionDomain` is forward-declared here and only
// dereferenced in the .cpp.
//
// Contract (plan step 4):
//   * `make_real_registration_seam` returns a seam whose `reg` calls
//     ibv_reg_mr(IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE |
//     IBV_ACCESS_REMOTE_READ) and whose `dereg` calls ibv_dereg_mr. It also
//     publishes the resulting `ibv_mr*` through `export_mr_handle` (RegFn's
//     signature cannot return it) and the allocation identity through
//     `identity` (CU_POINTER_ATTRIBUTE_BUFFER_ID).
//   * Every real registration is preceded by the FULL CUDA pointer validation
//     below — including from inside the real `reg` itself, so an MR cannot be
//     registered without it even if a caller reaches GpuKvRegistrationPool::
//     create() directly. Validation is startup-only (seal at startup) and is
//     never on the decode/prefill/graph-replay path.
//   * lkey is local-only. rkey is a remote-access capability and is NEVER
//     logged, serialized to topology JSON, or otherwise published; neither is
//     a remote vaddr or an ibv_mr* (plan contract item 13).
//   * A registered MR is NOT a transfer: no queue pairs, no completion queues,
//     no remote descriptor exchange in this slice. Missing nvidia-peermem or a
//     NIC is a loud failure — there is NO TCP/host-staging fallback.
#pragma once

#ifdef TND_HAS_RDMA

#include <cstdint>
#include <memory>
#include <string>

#include "csrc/distributed/dlpack_lease.h"
#include "csrc/distributed/registration_pool_logic.h"

namespace tnd {
namespace distributed {

// csrc/distributed/rdma_context.h (vendor header, deliberately not included
// here). The pool holds it by shared_ptr so the PD outlives every MR
// registered against it.
class RdmaProtectionDomain;

// ---- Native CUDA memory lease: a VALIDATOR, not an owner -------------------
//
// For C++ native callers that already own their device memory (no DLPack
// capsule). It holds NO deleter and NEVER frees the backing: it records the
// geometry and proves, at construction, that the bytes are registrable device
// memory (full `validate_cuda_pointer` below, including the
// CU_POINTER_ATTRIBUTE_SYNC_MEMOPS arm required before ibv_reg_mr).
//
// Ownership stays with the caller through the external-owner overload of
// GpuKvRegistrationPool::create (owner_ctx + ReleaseBackingFn).
class NativeCudaMemoryLease {
public:
  // Throws std::invalid_argument when the pointer is not registrable device
  // memory (host, managed, async-pool, wrong device ordinal, VMM/remappable, a
  // range that leaves its allocation) and std::runtime_error when the CUDA
  // driver cannot answer (no current context, unsupported query, SYNC_MEMOPS
  // refused). `device_id` is the process-visible CUDA ordinal the bytes must
  // belong to.
  NativeCudaMemoryLease(void *ptr, uint64_t bytes, int device_id);
  ~NativeCudaMemoryLease() = default;

  NativeCudaMemoryLease(const NativeCudaMemoryLease &) = delete;
  NativeCudaMemoryLease &operator=(const NativeCudaMemoryLease &) = delete;
  // Movable: no owned resource, but copying is still a caller bug (two
  // validators for one registration invite pointer drift).
  NativeCudaMemoryLease(NativeCudaMemoryLease &&other) noexcept;
  NativeCudaMemoryLease &operator=(NativeCudaMemoryLease &&other) noexcept;

  void *data_ptr() const noexcept { return ptr_; }
  uint64_t total_bytes() const noexcept { return bytes_; }
  int device_id() const noexcept { return device_id_; }
  // False only after a move-from: a validated lease is always valid.
  bool is_valid() const noexcept { return valid_; }

private:
  void *ptr_ = nullptr;
  uint64_t bytes_ = 0;
  int device_id_ = 0;
  bool valid_ = false;
};

// ---- Real ibverbs registration seam ---------------------------------------
//
// `pd` must be a live protection domain (its ibv_pd* non-null). The returned
// seam's opaque context — and therefore the registration it publishes — lives
// for the PROCESS lifetime: the seam is a POD of function pointers that the
// pool stores by value, so it cannot own its own context, while the pool must
// still be able to deregister long after this factory returned. One small entry
// per registered pool is retained (the same process-lifetime discipline as the
// kDeregFailed quarantine in registration_pool_logic.cpp).
//
// Throws std::invalid_argument for a null protection domain or a domain whose
// device was never opened.
RegistrationSeam
make_real_registration_seam(std::shared_ptr<RdmaProtectionDomain> pd);

// ---- CUDA pointer validation ----------------------------------------------
//
// The gate that must pass before any ibv_reg_mr of device memory. Queries the
// CUDA driver for ALL of:
//   * CU_POINTER_ATTRIBUTE_MEMORY_TYPE      -> must be CU_MEMORYTYPE_DEVICE
//   * CU_POINTER_ATTRIBUTE_IS_MANAGED       -> must be false
//   * CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL   -> must equal expected_ordinal
//   * CU_POINTER_ATTRIBUTE_CONTEXT          -> must match the current context
//   * CU_POINTER_ATTRIBUTE_BUFFER_ID        -> dedup identity (also validated)
//   * CU_POINTER_ATTRIBUTE_MEMPOOL_HANDLE   -> must be NULL (async pool = no)
//   * CU_POINTER_ATTRIBUTE_RANGE_START_ADDR / RANGE_SIZE, cross-checked against
//     cuMemGetAddressRange: a mismatch means the query reported a RESERVED VMM
//     range rather than the mapped allocation, which GPUDirect cannot register
//   * cuPointerSetAttribute(CU_POINTER_ATTRIBUTE_SYNC_MEMOPS, one, ptr) — value
//     FIRST (the driver signature is (value, attribute, ptr)), REQUIRED before
//     ibv_reg_mr.
//
// Conservative refusal, never a guess: an unsupported or failing query is a
// rejection, and there is NO allocator switch and NO retry with a different
// allocator. One consequence worth stating out loud: CU_POINTER_ATTRIBUTE_
// MEMPOOL_HANDLE only exists from CUDA 11.2 on, so on an older driver the query
// itself fails and registration is refused rather than assumed safe.
//   std::invalid_argument — the pointer is present but not registrable.
//   std::runtime_error    — the driver cannot answer (no current context,
//                           unsupported query, SYNC_MEMOPS refused).
bool validate_cuda_pointer(void *ptr, uint64_t bytes, int32_t expected_ordinal);

// ---- Pool factories -------------------------------------------------------
//
// Both validate the CUDA pointer for the WHOLE backing allocation, then
// delegate to GpuKvRegistrationPool::create (registration_pool_logic.h), which
// holds the alias-dedup / range bookkeeping. Both throw std::invalid_argument
// on a null/invalid protection domain or backing, and propagate the logic's
// errors unchanged.
//
// Registers the whole allocation: offset 0, length == total_bytes.
std::shared_ptr<GpuKvRegistrationPool>
create_gpu_kv_pool_from_dlpack(std::shared_ptr<RdmaProtectionDomain> pd,
                               std::unique_ptr<OwningDlPackLease> lease,
                               RegistrationSeam seam);

// External-owner (native, non-DLPack) path. The pool does not own the bytes:
// `release_fn(owner_ctx)` is called on CLEAN teardown only, never after a
// failed deregistration (the NIC still holds the MR).
std::shared_ptr<GpuKvRegistrationPool>
create_gpu_kv_pool_from_native(std::shared_ptr<RdmaProtectionDomain> pd,
                               void *ptr, uint64_t bytes, int device_id,
                               void *owner_ctx, ReleaseBackingFn release_fn,
                               RegistrationSeam seam);

// ---- Preflight ------------------------------------------------------------
//
// Human-readable reason a GPU KV registration cannot proceed here, or an empty
// string when it can. Used by the hardware-gated tests (and by callers that
// want a NOT RUN verdict instead of an exception) to distinguish "no
// GPU/NIC/nvidia-peermem in this environment" from "the registration path is
// broken". Checks: nvidia-peermem loaded, CUDA driver usable with at least one
// visible device, at least one ibverbs device whose PD can be allocated.
std::string gpu_kv_registration_preflight_error();

} // namespace distributed
} // namespace tnd

#endif // TND_HAS_RDMA
