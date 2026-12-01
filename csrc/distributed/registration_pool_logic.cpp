// Vendor-free registration-pool LOGIC — see registration_pool_logic.h for the
// contract, the vendor seam, and why this TU pulls no vendor header.
//
// Plan: Part A behaviour step 4 (DAG node F). Compiled into `tnd_paged_core`.
#include "csrc/distributed/registration_pool_logic.h"

#include <cstdio>
#include <limits>
#include <utility>

namespace tnd {
namespace distributed {

namespace {

// ---- helpers ---------------------------------------------------------------

// Slice validation for create(): `offset`/`length` must describe a non-empty
// sub-range of an allocation of `alloc_bytes` bytes. uint64 arithmetic
// throughout; the comparison is written as `length > alloc_bytes - offset` so
// it cannot overflow.
void validate_creation_range(uint64_t offset, uint64_t length,
                             uint64_t alloc_bytes, const char *what) {
  if (length == 0) {
    throw std::invalid_argument(std::string("tnd.distributed: ") + what +
                                ": zero-length registration range");
  }
  if (offset > alloc_bytes || length > alloc_bytes - offset) {
    throw std::invalid_argument(
        std::string("tnd.distributed: ") + what + ": registration range [" +
        std::to_string(offset) + ", " + std::to_string(offset + length) +
        ") leaves the allocation (" + std::to_string(alloc_bytes) + " bytes)");
  }
}

// Half-open overlap test. Both lengths are non-zero here; the end addresses are
// saturated instead of wrapped so a pathological 0xFFFF... range cannot report
// a false "no overlap".
bool ranges_overlap(uint64_t a_off, uint64_t a_len, uint64_t b_off,
                    uint64_t b_len) {
  const uint64_t a_end = a_off > std::numeric_limits<uint64_t>::max() - a_len
                             ? std::numeric_limits<uint64_t>::max()
                             : a_off + a_len;
  const uint64_t b_end = b_off > std::numeric_limits<uint64_t>::max() - b_len
                             ? std::numeric_limits<uint64_t>::max()
                             : b_off + b_len;
  return a_off < b_end && b_off < a_end;
}

uint64_t next_generation() noexcept {
  static std::atomic<uint64_t> next{1};
  return next.fetch_add(1, std::memory_order_relaxed);
}

// ---- process-lifetime alias registry ---------------------------------------
//
// One entry per live registration, keyed by (allocation identity, offset,
// length). Consulted only inside create() (once per registration, at startup —
// never on the decode/prefill/graph-replay path), so a single process-wide
// mutex is the right cost model here: it also makes "check for a duplicate" and
// "publish the new registration" one atomic step, which a lock-free design
// cannot do without a two-phase register-then-rollback dance.
struct AliasEntry {
  uint64_t identity;
  uint64_t offset;
  uint64_t length;
  std::weak_ptr<GpuKvRegistrationPool> pool;
};

// Heap-allocated on first use and deliberately never destroyed: a
// function-local static object would run its destructor during static
// destruction, where the pools' backing leases (and, for the DLPack path, the
// Python runtime) may already be gone. Leaking the bookkeeping containers is
// the safe choice.
std::mutex &registry_mu() {
  static auto *mu = new std::mutex();
  return *mu;
}

std::vector<AliasEntry> &registry() {
  static auto *entries = new std::vector<AliasEntry>();
  return *entries;
}

void prune_expired_aliases(std::vector<AliasEntry> &entries) {
  for (auto it = entries.begin(); it != entries.end();) {
    if (it->pool.expired()) {
      it = entries.erase(it);
    } else {
      ++it;
    }
  }
}

// ---- process-lifetime quarantine -------------------------------------------
//
// A registration whose ibv_dereg_mr FAILED cannot be dropped: the NIC may still
// hold the MR, so the backing allocation must not be freed, the PD must not be
// released, and the OwningDlPackLease must be detached (release()) so its
// deleter never runs. All of that is parked here for the lifetime of the
// process. The process is required to stop serving at that point (the adapter
// raises, which reaches ServeLoop::set_fatal_handler).
struct QuarantinedRegistration {
  std::unique_ptr<BackingLease> lease; // already release()d — owns nothing
  std::shared_ptr<void> pd;            // keeps the PD (and device ctx) alive
  void *mr_handle;                     // still registered in the NIC
  uint64_t generation;
};

std::mutex &quarantine_mu() {
  static auto *mu = new std::mutex();
  return *mu;
}

std::vector<QuarantinedRegistration> &quarantine() {
  static auto *entries = new std::vector<QuarantinedRegistration>();
  return *entries;
}

// ---- external-owner backing lease ------------------------------------------
//
// BackingLease over memory the caller owns (the native, non-DLPack path). It
// owns nothing: release() only clears the validity flag, and the caller's
// ReleaseBackingFn is what actually frees the bytes — called on CLEAN teardown
// only, never after a failed deregistration.
class ExternalBackingLease final : public BackingLease {
public:
  ExternalBackingLease(void *ptr, uint64_t bytes) : ptr_(ptr), bytes_(bytes) {}

  void *data_ptr() const noexcept override { return ptr_; }
  uint64_t total_bytes() const noexcept override { return bytes_; }
  bool is_valid() const noexcept override { return valid_; }
  void release() noexcept override { valid_ = false; }

private:
  void *ptr_;
  uint64_t bytes_;
  bool valid_ = true;
};

} // namespace

// ---- OpLease ---------------------------------------------------------------

OpLease::OpLease(std::weak_ptr<GpuKvRegistrationPool> pool)
    : pool_(std::move(pool)) {
  std::shared_ptr<GpuKvRegistrationPool> live = pool_.lock();
  if (!live) {
    throw std::runtime_error(
        "tnd.distributed: OpLease: registration pool is gone");
  }
  if (!live->try_acquire_op()) {
    throw std::runtime_error(
        "tnd.distributed: OpLease: registration pool is not sealed, or is "
        "already torn down/quarantined (generation=" +
        std::to_string(live->generation_id()) + ")");
  }
  claimed_ = true;
}

OpLease::~OpLease() { release_claim(); }

OpLease::OpLease(OpLease &&other) noexcept
    : pool_(std::move(other.pool_)), claimed_(other.claimed_) {
  other.claimed_ = false;
}

OpLease &OpLease::operator=(OpLease &&other) noexcept {
  if (this != &other) {
    release_claim();
    pool_ = std::move(other.pool_);
    claimed_ = other.claimed_;
    other.claimed_ = false;
  }
  return *this;
}

void OpLease::release_claim() noexcept {
  if (!claimed_) {
    return;
  }
  claimed_ = false;
  // weak_ptr: a pool destroyed while this lease was outstanding yields nullptr
  // here — a no-op instead of a use-after-free.
  if (std::shared_ptr<GpuKvRegistrationPool> live = pool_.lock()) {
    live->release_op();
  }
}

// ---- GpuKvRegistrationPool -------------------------------------------------

GpuKvRegistrationPool::GpuKvRegistrationPool(
    std::shared_ptr<RdmaProtectionDomain> pd,
    std::unique_ptr<BackingLease> lease, void *owner_ctx,
    ReleaseBackingFn release_fn, uint64_t offset, uint64_t length,
    RegistrationSeam seam)
    : pd_(std::move(pd)), lease_(std::move(lease)), owner_ctx_(owner_ctx),
      release_fn_(release_fn), total_bytes_(length), identity_(0),
      generation_(next_generation()), seam_(seam) {
  base_ptr_ = static_cast<char *>(lease_->data_ptr()) + offset;
}

std::shared_ptr<GpuKvRegistrationPool>
GpuKvRegistrationPool::create(std::shared_ptr<RdmaProtectionDomain> pd,
                              std::unique_ptr<BackingLease> lease,
                              uint64_t offset, uint64_t length,
                              RegistrationSeam seam) {
  return create_impl(std::move(pd), std::move(lease), nullptr, nullptr, offset,
                     length, seam);
}

std::shared_ptr<GpuKvRegistrationPool>
GpuKvRegistrationPool::create_impl(std::shared_ptr<RdmaProtectionDomain> pd,
                                   std::unique_ptr<BackingLease> lease,
                                   void *owner_ctx, ReleaseBackingFn release_fn,
                                   uint64_t offset, uint64_t length,
                                   RegistrationSeam seam) {
  if (seam.reg == nullptr) {
    throw std::invalid_argument(
        "tnd.distributed: registration pool: seam.reg is null");
  }
  if (seam.dereg != nullptr && seam.export_mr_handle == nullptr) {
    // RegFn's signature (pinned by the plan) returns only a status code plus
    // the two keys, so it cannot also hand back the ibv_mr* that DeregFn needs.
    // Without export_mr_handle the registration could never be deregistered —
    // refuse instead of silently leaking an MR for the process lifetime.
    throw std::invalid_argument(
        "tnd.distributed: registration pool: seam.dereg is set but "
        "seam.export_mr_handle is null, so the deregistration handle is "
        "unobtainable");
  }
  if (!lease) {
    throw std::invalid_argument(
        "tnd.distributed: registration pool: null backing lease");
  }
  if (!lease->is_valid()) {
    throw std::invalid_argument(
        "tnd.distributed: registration pool: backing lease is already "
        "detached (released or moved-from) — refusing to register bytes the "
        "pool does not own");
  }
  void *const alloc_ptr = lease->data_ptr();
  if (alloc_ptr == nullptr) {
    throw std::invalid_argument(
        "tnd.distributed: registration pool: backing lease has a null "
        "data_ptr");
  }
  const uint64_t alloc_bytes = lease->total_bytes();
  validate_creation_range(offset, length, alloc_bytes, "registration pool");

  const uint64_t identity =
      seam.identity != nullptr
          ? seam.identity(alloc_ptr, alloc_bytes)
          : static_cast<uint64_t>(reinterpret_cast<uintptr_t>(alloc_ptr));
  void *const base = static_cast<char *>(alloc_ptr) + offset;

  std::lock_guard<std::mutex> lk(registry_mu());
  std::vector<AliasEntry> &entries = registry();
  prune_expired_aliases(entries);
  for (const AliasEntry &e : entries) {
    if (e.identity != identity) {
      continue;
    }
    std::shared_ptr<GpuKvRegistrationPool> existing = e.pool.lock();
    if (!existing || existing->quarantined_ || existing->torn_down_ ||
        existing->tearing_down_) {
      continue; // a dead/quarantined registration is not a dedup target
    }
    if (e.offset == offset && e.length == length) {
      // ALIAS: the same allocation, the same exact range. One MR already covers
      // it, so the incoming lease is dropped (its deleter releases only the
      // reference the second capsule held) and the existing pool is returned.
      return existing;
    }
    if (ranges_overlap(e.offset, e.length, offset, length)) {
      throw std::invalid_argument(
          "tnd.distributed: registration pool: partial overlap between "
          "[offset=" +
          std::to_string(e.offset) + ", length=" + std::to_string(e.length) +
          ") and [offset=" + std::to_string(offset) +
          ", length=" + std::to_string(length) +
          ") on one allocation (identity=" + std::to_string(identity) + ")");
    }
  }

  // Vendor registration happens under the registry lock on purpose (once per
  // registration, at startup): it keeps "detect a duplicate" and "publish the
  // new registration" atomic, so two concurrent identical creates cannot both
  // win. A completed MR is published exactly once.
  uint32_t lkey = 0;
  uint32_t rkey = 0;
  const int rc = seam.reg(seam.pd, base, length, &lkey, &rkey);
  if (rc != 0) {
    // Registration failed: nothing is registered, so the lease (and, for the
    // DLPack path, the exporter's reference) is released by normal destruction
    // at scope exit. No registry entry was published.
    throw std::runtime_error(
        "tnd.distributed: registration pool: registration failed (rc=" +
        std::to_string(rc) + ", length=" + std::to_string(length) + ")");
  }
  void *const mr_handle = seam.export_mr_handle != nullptr
                              ? seam.export_mr_handle(seam.pd)
                              : nullptr;

  std::shared_ptr<GpuKvRegistrationPool> pool(
      new GpuKvRegistrationPool(std::move(pd), std::move(lease), owner_ctx,
                                release_fn, offset, length, seam));
  pool->base_ptr_ = base;
  pool->total_bytes_ = length;
  pool->alloc_total_bytes_ = alloc_bytes;
  pool->identity_ = identity;
  pool->lkey_ = lkey;
  pool->rkey_ = rkey;
  pool->mr_handle_ = mr_handle;
  entries.push_back(AliasEntry{identity, offset, length, pool});
  return pool;
}

std::shared_ptr<GpuKvRegistrationPool> GpuKvRegistrationPool::create(
    std::shared_ptr<RdmaProtectionDomain> pd, void *ptr, uint64_t bytes,
    uint64_t offset, uint64_t length, void *owner_ctx,
    ReleaseBackingFn release_fn, RegistrationSeam seam) {
  if (ptr == nullptr) {
    throw std::invalid_argument(
        "tnd.distributed: registration pool: null external backing pointer");
  }
  return create_impl(
      std::move(pd),
      std::unique_ptr<BackingLease>(new ExternalBackingLease(ptr, bytes)),
      owner_ctx, release_fn, offset, length, seam);
}

GpuKvRegistrationPool::~GpuKvRegistrationPool() {
  if (quarantined_) {
    // The MR, the PD and the (detached) lease live in the process-lifetime
    // quarantine. Reaching for them here would deregister an MR whose
    // deregistration already failed. No-op by design.
    return;
  }
  if (torn_down_) {
    return;
  }
  // Contract: the single owner (GenerationModelRunner) drains every op lease
  // and calls teardown() before destroying the pool. This is the safety net —
  // and it must never free memory that is still registered.
  if (teardown() == TeardownResult::kOpsOutstanding) {
    std::lock_guard<std::mutex> lk(mu_);
    std::fprintf(
        stderr,
        "tnd.distributed: registration pool destroyed with %u "
        "outstanding op lease(s) (generation=%llu); the registration is "
        "quarantined (MR kept, backing NOT freed) — this is a lifetime "
        "bug in the caller\n",
        active_ops_.load(std::memory_order_relaxed),
        static_cast<unsigned long long>(generation_));
    quarantine_registration();
  }
}

struct SgeDescriptor
GpuKvRegistrationPool::get_local_sge(uint64_t offset, uint64_t length) const {
  if (length == 0 || offset > total_bytes_ || length > total_bytes_ - offset) {
    throw std::out_of_range(
        "tnd.distributed: get_local_sge: slice [offset=" +
        std::to_string(offset) + ", length=" + std::to_string(length) +
        ") leaves the registered range (" + std::to_string(total_bytes_) +
        " bytes, generation=" + std::to_string(generation_) + ")");
  }
  if (length > std::numeric_limits<uint32_t>::max()) {
    // ibv_sge.length is uint32. A >4 GiB slice must be posted as several sges;
    // narrowing it here would silently describe the wrong bytes to the NIC.
    throw std::out_of_range(
        "tnd.distributed: get_local_sge: slice length " +
        std::to_string(length) +
        " does not fit the uint32 sge length field; split it into multiple "
        "sges");
  }
  SgeDescriptor sge{};
  sge.addr =
      reinterpret_cast<uintptr_t>(static_cast<char *>(base_ptr_) + offset);
  sge.length = static_cast<uint32_t>(length);
  sge.lkey = lkey_;
  return sge;
}

RemoteBlockDescriptor
GpuKvRegistrationPool::get_remote_descriptor(uint64_t offset,
                                             uint64_t length) const {
  if (length == 0 || offset > total_bytes_ || length > total_bytes_ - offset) {
    throw std::out_of_range(
        "tnd.distributed: get_remote_descriptor: slice [offset=" +
        std::to_string(offset) + ", length=" + std::to_string(length) +
        ") leaves the registered range (" + std::to_string(total_bytes_) +
        " bytes, generation=" + std::to_string(generation_) + ")");
  }
  RemoteBlockDescriptor desc{};
  desc.remote_vaddr =
      reinterpret_cast<uintptr_t>(static_cast<char *>(base_ptr_) + offset);
  desc.rkey = rkey_; // REDACTED everywhere it is printed/serialized
  desc.length = length;
  return desc;
}

void GpuKvRegistrationPool::seal() noexcept {
  std::lock_guard<std::mutex> lk(mu_);
  sealed_ = true;
}

OpLease GpuKvRegistrationPool::acquire_op() {
  return OpLease(weak_from_this());
}

bool GpuKvRegistrationPool::try_acquire_op() {
  std::lock_guard<std::mutex> lk(mu_);
  if (!sealed_ || torn_down_ || quarantined_ || tearing_down_) {
    return false;
  }
  active_ops_.fetch_add(1, std::memory_order_relaxed);
  return true;
}

void GpuKvRegistrationPool::release_op() noexcept {
  std::lock_guard<std::mutex> lk(mu_);
  active_ops_.fetch_sub(1, std::memory_order_relaxed);
}

GpuKvRegistrationPool::TeardownResult
GpuKvRegistrationPool::teardown() noexcept {
  std::lock_guard<std::mutex> lk(mu_);
  if (quarantined_) {
    return TeardownResult::kDeregFailed; // idempotent: still quarantined
  }
  if (torn_down_) {
    return TeardownResult::kOk; // idempotent
  }
  if (active_ops_.load(std::memory_order_acquire) > 0) {
    // NONBLOCKING: no wait, no spin, no deadlock. The caller retries.
    return TeardownResult::kOpsOutstanding;
  }
  tearing_down_ = true; // refuse new leases for the duration of the close

  // 1. Deregister with the NIC. On failure the MR may still be registered, so
  //    EVERYTHING is retained (see quarantine_registration()).
  if (mr_handle_ != nullptr && seam_.dereg != nullptr) {
    const int rc = seam_.dereg(mr_handle_);
    if (rc != 0) {
      std::fprintf(
          stderr,
          "tnd.distributed: ibv_dereg_mr failed (rc=%d, generation=%llu, "
          "mr=<redacted>); the registration is quarantined and this "
          "process must stop serving\n",
          rc, static_cast<unsigned long long>(generation_));
      quarantine_registration();
      tearing_down_ = false;
      return TeardownResult::kDeregFailed;
    }
  }
  mr_handle_ = nullptr;

  // 2. Release the backing. For the DLPack path this destroys the
  //    OwningDlPackLease, whose deleter runs with the GIL held (inside the
  //    native adaptor) — never before the MR is deregistered.
  lease_.reset();

  // 3. Drop the protection domain (the last reference may close the device
  //    context). 4. Then, and only then, the external owner's release callback.
  pd_.reset();
  if (release_fn_ != nullptr) {
    try {
      release_fn_(owner_ctx_);
    } catch (...) {
      // A throwing user callback must not escape a noexcept close path.
    }
  }
  owner_ctx_ = nullptr;
  release_fn_ = nullptr;

  torn_down_ = true;
  tearing_down_ = false;
  retract_alias();
  return TeardownResult::kOk;
}

void GpuKvRegistrationPool::quarantine_registration() noexcept {
  if (lease_) {
    // Detach: the deleter MUST NOT run while the MR may still be registered.
    // OwningDlPackLease::release() does exactly this (is_valid() becomes
    // false).
    lease_->release();
  }
  QuarantinedRegistration q;
  q.lease = std::move(lease_);
  q.pd = std::shared_ptr<void>(pd_);
  q.mr_handle = mr_handle_;
  q.generation = generation_;
  mr_handle_ = nullptr;
  quarantined_ = true;
  std::lock_guard<std::mutex> lk(quarantine_mu());
  quarantine().push_back(std::move(q));
}

void GpuKvRegistrationPool::retract_alias() noexcept {
  std::lock_guard<std::mutex> lk(registry_mu());
  std::vector<AliasEntry> &entries = registry();
  const GpuKvRegistrationPool *self = this;
  for (auto it = entries.begin(); it != entries.end();) {
    std::shared_ptr<GpuKvRegistrationPool> live = it->pool.lock();
    if (!live || live.get() == self) {
      it = entries.erase(it);
    } else {
      ++it;
    }
  }
}

} // namespace distributed
} // namespace tnd
