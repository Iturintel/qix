// Vendor-free registration-pool LOGIC for the registered GPU KV memory pool.
//
// Plan: the distributed foundations design,
// Part A behaviour step 4 (DAG node F, critical anchor
// `csrc/distributed/registration_pool_logic.h`).
//
// This translation unit is compiled into `tnd_paged_core` and links NOTHING
// vendor-specific: no CUDA, no libibverbs, no pybind11/Python, no libtorch.
// The real ibv_reg_mr/ibv_dereg_mr and the CUDA pointer-attribute queries live
// in `tnd_distributed_native` (csrc/distributed/gpu_kv_registration_pool.cpp),
// which supplies a `RegistrationSeam` of real function pointers and calls into
// the logic below. That split is what lets the CPU test
// (tests/test_distributed_registration_pool_logic.cpp) genuinely link and run
// under `-DTND_DISABLE_CUDA=ON` with an injected mock seam.
//
// What this TU owns:
//   * byte-range validation, uint64 end-to-end (a V4 KV pool row is > 4 GiB —
//     6 GiB is a real geometry, NOT a theoretical edge);
//   * alias dedup by allocation identity + EXACT range (a second registration
//   of
//     the same identity and same range returns the existing pool, single MR);
//   * partial-overlap rejection (std::invalid_argument) — overlapping MRs on
//   one
//     allocation would give two lkeys for one range, which the scheduler cannot
//     reason about;
//   * the op-lease state machine (nonblocking teardown: an outstanding lease
//     yields kOpsOutstanding, NEVER an indefinite wait);
//   * teardown result mapping and the kDeregFailed quarantine.
//
// Deliberate non-goals (plan step 4 contract items 11/12): no queue pairs, no
// completion queues, no remote descriptor exchange, and NO TCP/host-bounce
// fallback. A registered MR is NOT a transfer.
//
// Types that live in the vendor half and are therefore only FORWARD-DECLARED
// here (this TU must not pull their headers):
//   * `RdmaProtectionDomain` — csrc/distributed/rdma_context.h (TND_HAS_RDMA).
//     Held as shared_ptr so the PD outlives every MR registered against it; a
//     shared_ptr<incomplete> is legal as long as the deleter was captured where
//     the type was complete (which is the case for every non-test caller).
//   * `OwningDlPackLease` — csrc/distributed/dlpack_lease.h (pybind11 capsule
//     API). The overload of create() that takes one is DECLARED here and
//     DEFINED in gpu_kv_registration_pool.cpp, which is the only place allowed
//     to include dlpack_lease.h. This TU adapts through `BackingLease` instead.
#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tnd {
namespace distributed {

class RdmaProtectionDomain; // csrc/distributed/rdma_context.h (TND_HAS_RDMA)
class OwningDlPackLease;    // csrc/distributed/dlpack_lease.h (native only)

// ---- Injectable vendor seam ------------------------------------------------
//
// RegFn: registers [ptr, ptr+bytes) with the protection domain. `pd` is the
//   seam's opaque context (the real implementation resolves the ibv_pd* from
//   it). Returns 0 on success and writes the local/remote keys, or a nonzero
//   error code on failure.
// DeregFn: deregisters the opaque handle. Returns 0 on success; a nonzero value
//   means ibv_dereg_mr failed (e.g. EBUSY) and MUST NOT be followed by freeing
//   the backing allocation, the PD, or the context.
// MrHandleFn: the bridge that makes DeregFn callable at all. RegFn returns only
//   an int plus the two keys (signature pinned by the plan), so it cannot also
//   hand back the ibv_mr*. The real implementation therefore publishes the
//   handle through its own `pd` context and exposes it here; the logic calls
//   this immediately after a successful reg and stores the result as the opaque
//   handle it later passes to DeregFn. Required whenever `dereg` is set —
//   create() rejects that combination loudly rather than leaking a silent
//   no-deregistration teardown.
// IdentityFn: the dedup identity of the underlying allocation. In production
//   this is CU_POINTER_ATTRIBUTE_BUFFER_ID (stable across aliases of one
//   allocation). Null means "use the pointer address", which gives exact
//   pointer+range dedup — sufficient for a caller that never re-bases.
using RegFn = int (*)(void *pd, void *ptr, uint64_t bytes, uint32_t *out_lkey,
                      uint32_t *out_rkey);
using DeregFn = int (*)(void *mr_handle);
using MrHandleFn = void *(*)(void *pd);
using IdentityFn = uint64_t (*)(void *ptr, uint64_t bytes);

struct RegistrationSeam {
  void *pd = nullptr;
  RegFn reg = nullptr;
  DeregFn dereg = nullptr;
  MrHandleFn export_mr_handle = nullptr;
  IdentityFn identity = nullptr;
};

// Local scatter/gather entry. Layout-identical to `struct ibv_sge`
// {uint64_t addr; uint32_t length; uint32_t lkey;} — this header cannot include
// <infiniband/verbs.h> (vendor-free TU), so the native side is expected to
// static_assert that compatibility where ibverbs IS available. `lkey` is
// local-only and may be logged; `rkey` (below) may NOT.
struct SgeDescriptor {
  uint64_t addr;
  uint32_t length;
  uint32_t lkey;
};
static_assert(sizeof(SgeDescriptor) == 16,
              "SgeDescriptor must stay layout-identical to ibv_sge");

// Remote descriptor for the RDMA transport phase. NO `lkey` field: an lkey is
// meaningless on the peer. `remote_vaddr` and `rkey` are REDACTED in every log,
// topology JSON and public capability distribution (plan step 4 contract 13);
// `length` is uint64 because a V4 KV pool exceeds 4 GiB and must not be
// narrowed anywhere on this path.
struct RemoteBlockDescriptor {
  uint64_t remote_vaddr;
  uint32_t rkey;
  uint64_t length;
};

// ---- Backing-lease interface ----------------------------------------------
//
// The vendor-free projection of the pool's ownership of the registered bytes.
// `OwningDlPackLease` satisfies this contract verbatim (data_ptr/total_bytes/
// is_valid/release); the native TU adapts it, and the external-owner path has
// its own trivial implementation. Keeping the pool behind this interface is
// what keeps dlpack_lease.h (and therefore pybind11/Python.h) out of
// `tnd_paged_core`.
class BackingLease {
public:
  virtual ~BackingLease() = default;

  // Start of the allocation's bytes.
  virtual void *data_ptr() const noexcept = 0;
  // Size of the allocation's bytes, uint64.
  virtual uint64_t total_bytes() const noexcept = 0;
  // False once release() detached the lease (or after a move-from).
  virtual bool is_valid() const noexcept = 0;
  // Detach WITHOUT freeing the backing. This is the kDeregFailed quarantine
  // path: the MR is still registered in the NIC, so the backing MUST NOT be
  // freed. Idempotent, noexcept.
  virtual void release() noexcept = 0;
};

// Called on CLEAN teardown for the external-owner (native, non-DLPack) path.
// NOT called after a failed deregistration: the allocation must outlive the
// registration that the NIC still holds.
using ReleaseBackingFn = void (*)(void *owner_ctx);

// ---- Op lease -------------------------------------------------------------
//
// RAII claim on the pool that blocks teardown while outstanding. Bound to the
// pool through a weak_ptr, never a raw pointer: if the pool died first, the
// destructor is a no-op instead of a use-after-free. Move-only.
class GpuKvRegistrationPool;

class OpLease {
public:
  // Acquires a claim. Throws std::runtime_error if the pool is already gone,
  // not sealed, or already torn down/quarantined (all caller bugs).
  explicit OpLease(std::weak_ptr<GpuKvRegistrationPool> pool);
  ~OpLease();

  OpLease(const OpLease &) = delete;
  OpLease &operator=(const OpLease &) = delete;
  OpLease(OpLease &&other) noexcept;
  OpLease &operator=(OpLease &&other) noexcept;

  // True while this object holds a claim on a live pool.
  bool holds_claim() const noexcept { return claimed_; }

private:
  void release_claim() noexcept;

  std::weak_ptr<GpuKvRegistrationPool> pool_;
  bool claimed_ = false;
};

// ---- Registration pool ----------------------------------------------------
class GpuKvRegistrationPool
    : public std::enable_shared_from_this<GpuKvRegistrationPool> {
public:
  enum class TeardownResult {
    kOk,          // MR deregistered (or there was nothing to deregister)
    kDeregFailed, // ibv_dereg_mr failed -> quarantined; process MUST NOT serve
                  // on
    kOpsOutstanding, // outstanding OpLease(s); retry after they are released
  };

  // Ownership-consuming variant used by the vendor-free path and by tests:
  // the pool owns the backing through `lease`.
  static std::shared_ptr<GpuKvRegistrationPool>
  create(std::shared_ptr<RdmaProtectionDomain> pd,
         std::unique_ptr<BackingLease> lease, uint64_t offset, uint64_t length,
         RegistrationSeam seam);

  // External-owner (native, no DLPack) variant. The bytes belong to
  // `owner_ctx`, which `release_fn` frees on CLEAN teardown. `validator` is not
  // needed here: CUDA pointer validation happens in the native TU before this
  // call. Both callbacks are optional; when absent the bytes are never freed by
  // the pool. They are recorded only if this call registers a NEW MR — if an
  // alias dedup returns an already-registered pool, that pool's own callbacks
  // (and allocation) are the ones that govern.
  static std::shared_ptr<GpuKvRegistrationPool>
  create(std::shared_ptr<RdmaProtectionDomain> pd, void *ptr, uint64_t bytes,
         uint64_t offset, uint64_t length, void *owner_ctx,
         ReleaseBackingFn release_fn, RegistrationSeam seam);

  // DLPack variant. DECLARED here, DEFINED in
  // csrc/distributed/gpu_kv_registration_pool.cpp (native TU): adapting it
  // needs dlpack_lease.h -> pybind11, which this host-only TU must not include.
  static std::shared_ptr<GpuKvRegistrationPool>
  create(std::shared_ptr<RdmaProtectionDomain> pd,
         std::unique_ptr<OwningDlPackLease> lease, uint64_t offset,
         uint64_t length, RegistrationSeam seam);

  ~GpuKvRegistrationPool();

  GpuKvRegistrationPool(const GpuKvRegistrationPool &) = delete;
  GpuKvRegistrationPool &operator=(const GpuKvRegistrationPool &) = delete;

  // lkey is local-only (a valid sge descriptor). rkey is a remote-access
  // capability: never log it, never place it in topology JSON.
  uint32_t lkey() const noexcept { return lkey_; }
  uint32_t rkey() const noexcept { return rkey_; }
  void *base_ptr() const noexcept { return base_ptr_; }
  uint64_t total_bytes() const noexcept { return total_bytes_; }

  // Local sge for [offset, offset+length) inside the registered range.
  // Throws std::out_of_range when the slice leaves the range, is empty (an
  // ibv_sge with length 0 is not a valid work-request element), or exceeds the
  // uint32 sge length field (>4 GiB must be posted as several sges).
  struct SgeDescriptor get_local_sge(uint64_t offset, uint64_t length) const;

  // Remote descriptor for the same slice. Same bounds rule (empty slice
  // rejected too). Throws std::out_of_range — never clamps, never silently
  // narrows.
  RemoteBlockDescriptor get_remote_descriptor(uint64_t offset,
                                              uint64_t length) const;

  // Freeze the MR set. Required before acquire_op(): ops are leased against a
  // sealed registration set, mirroring the plan's seal-at-startup ordering.
  // Idempotent.
  void seal() noexcept;

  // Identity of this pool's registration (monotonic across the process).
  uint64_t generation_id() const noexcept { return generation_; }

  // Blocks teardown while outstanding; throws if not sealed / already gone.
  OpLease acquire_op();

  // Nonblocking. Idempotent: kOk once torn down cleanly, kDeregFailed once
  // quarantined. Returns kOpsOutstanding (and does nothing) while any OpLease
  // is outstanding — the caller retries; there is NO indefinite wait here.
  TeardownResult teardown() noexcept;

  // Diagnostics: true once a failed deregistration has quarantined this
  // registration (MR kept registered, backing not freed, PD retained). A
  // quarantined pool's destructor is a no-op.
  bool is_quarantined() const noexcept { return quarantined_; }

private:
  GpuKvRegistrationPool(std::shared_ptr<RdmaProtectionDomain> pd,
                        std::unique_ptr<BackingLease> lease, void *owner_ctx,
                        ReleaseBackingFn release_fn, uint64_t offset,
                        uint64_t length, RegistrationSeam seam);

  // Shared implementation of every factory. `owner_ctx`/`release_fn` are stored
  // on a NEWLY registered pool only; when the call is satisfied by alias dedup
  // the existing pool (and its own ownership callbacks) is returned untouched.
  static std::shared_ptr<GpuKvRegistrationPool>
  create_impl(std::shared_ptr<RdmaProtectionDomain> pd,
              std::unique_ptr<BackingLease> lease, void *owner_ctx,
              ReleaseBackingFn release_fn, uint64_t offset, uint64_t length,
              RegistrationSeam seam);

  // Registry bookkeeping for alias dedup (see the .cpp).
  void retract_alias() noexcept;
  // Move the still-registered MR into the process-lifetime quarantine.
  // Called with mu_ held.
  void quarantine_registration() noexcept;

  bool try_acquire_op();
  void release_op() noexcept;

  friend class OpLease;

  std::shared_ptr<RdmaProtectionDomain> pd_;
  std::unique_ptr<BackingLease> lease_;
  void *owner_ctx_ = nullptr;
  ReleaseBackingFn release_fn_ = nullptr;
  void *base_ptr_ = nullptr;
  uint64_t total_bytes_ = 0;
  uint64_t alloc_total_bytes_ = 0;
  uint64_t identity_ = 0;
  uint32_t lkey_ = 0;
  uint32_t rkey_ = 0;
  void *mr_handle_ = nullptr;
  bool sealed_ = false;
  bool torn_down_ = false;
  bool quarantined_ = false;
  bool tearing_down_ = false;
  std::atomic<uint32_t> active_ops_{0};
  uint64_t generation_ = 0;
  RegistrationSeam seam_;
  mutable std::mutex mu_;
};

} // namespace distributed
} // namespace tnd
