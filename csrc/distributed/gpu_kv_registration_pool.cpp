// Real ibverbs + CUDA driver half of the registered GPU KV pool — see
// csrc/distributed/gpu_kv_registration_pool.h for the contract (lkey
// local-only, rkey never logged, MR != transfer, no TCP/host fallback).
//
// Compiled ONLY into `tnd_distributed_native`, which the build creates solely
// when TND_ENABLE_RDMA=ON (Linux + CUDA + hwloc + libibverbs + NVML).
// TND_HAS_RDMA is defined PRIVATE on that target, so this TU deliberately does
// not guard itself: if the macro is ever missing, the member definitions below
// fail to compile rather than silently producing a library with no verbs code.
#include "csrc/distributed/gpu_kv_registration_pool.h"

#include <cuda.h>
#include <infiniband/verbs.h>

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <utility>
#include <vector>

#include "csrc/distributed/rdma_context.h"

namespace tnd {
namespace distributed {

namespace {

// ---- ibverbs access flags -------------------------------------------------
//
// Local write (the local sge half of a work request), remote write and remote
// read (the peer half). Remote READ is what lets a peer fetch KV blocks for a
// decode step; without it the registration would be write-only and useless for
// the transport phase, without LOCAL_WRITE the local side could not post.
constexpr int kRegistrationAccessFlags =
    IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;

// `SgeDescriptor` (registration_pool_logic.h) is the vendor-free projection of
// `struct ibv_sge`. The two must stay interchangeable by layout, and this TU is
// the only place where both types are visible, so the assertion lives here: a
// future field reorder in either struct is a build break instead of a silently
// mis-encoded work request.
static_assert(sizeof(SgeDescriptor) == sizeof(ibv_sge),
              "SgeDescriptor must stay layout-identical to ibv_sge");
static_assert(offsetof(SgeDescriptor, addr) == offsetof(ibv_sge, addr),
              "SgeDescriptor::addr must alias ibv_sge::addr");
static_assert(offsetof(SgeDescriptor, length) == offsetof(ibv_sge, length),
              "SgeDescriptor::length must alias ibv_sge::length");
static_assert(offsetof(SgeDescriptor, lkey) == offsetof(ibv_sge, lkey),
              "SgeDescriptor::lkey must alias ibv_sge::lkey");

// ---- error naming ---------------------------------------------------------

std::string cuda_result_name(CUresult rc) {
  const char *name = nullptr;
  if (cuGetErrorName(rc, &name) == CUDA_SUCCESS && name != nullptr) {
    return name;
  }
  return "CUDA error " + std::to_string(static_cast<int>(rc));
}

std::string memory_type_name(unsigned int type) {
  switch (type) {
  case CU_MEMORYTYPE_HOST:
    return "CU_MEMORYTYPE_HOST";
  case CU_MEMORYTYPE_DEVICE:
    return "CU_MEMORYTYPE_DEVICE";
  case CU_MEMORYTYPE_ARRAY:
    return "CU_MEMORYTYPE_ARRAY";
  case CU_MEMORYTYPE_UNIFIED:
    return "CU_MEMORYTYPE_UNIFIED";
  default:
    return "unknown CUmemorytype(" + std::to_string(type) + ")";
  }
}

// errno captured right after a failing verbs call. rdma-core returns a positive
// errno from ibv_reg_mr/ibv_dereg_mr and additionally sets errno; older
// libraries return -1. Normalize both to a positive code so the caller's
// diagnostic (and the logic's `rc`) is never a bare -1.
int verbs_error_code(int rc) {
  const int e = errno;
  if (e != 0) {
    return e;
  }
  return rc > 0 ? rc : EIO;
}

// ---- CUDA driver bring-up -------------------------------------------------

void ensure_cuda_driver_initialized() {
  // cuInit is idempotent and process-wide; the flag also keeps the *first*
  // failure sticky, because a driver that failed to initialize once will not
  // start answering queries later.
  static std::once_flag once;
  static CUresult result = CUDA_SUCCESS;
  std::call_once(once, [] { result = cuInit(0); });
  if (result != CUDA_SUCCESS) {
    throw std::runtime_error(
        "tnd.distributed: CUDA pointer validation: cuInit failed (" +
        cuda_result_name(result) + ")");
  }
}

// The device ordinal of the CURRENT context, i.e. the process-visible ordinal
// the rank's bound device resolves to. Registration always happens on the
// thread that bound the rank's device, so this is the ordinal the pointer must
// belong to — and a missing context is a fail-closed error, not a guess.
int32_t current_visible_ordinal() {
  ensure_cuda_driver_initialized();
  CUcontext current = nullptr;
  const CUresult rc = cuCtxGetCurrent(&current);
  if (rc != CUDA_SUCCESS) {
    throw std::runtime_error(
        "tnd.distributed: CUDA pointer validation: cuCtxGetCurrent failed (" +
        cuda_result_name(rc) + ")");
  }
  if (current == nullptr) {
    throw std::runtime_error(
        "tnd.distributed: CUDA pointer validation: no current CUDA context. "
        "Bind the rank's device (cudaSetDevice/cuCtxSetCurrent) on this thread "
        "before registering device memory; refusing to guess which device owns "
        "the pointer.");
  }
  CUdevice device = 0;
  const CUresult dev_rc = cuCtxGetDevice(&device);
  if (dev_rc != CUDA_SUCCESS) {
    throw std::runtime_error(
        "tnd.distributed: CUDA pointer validation: cuCtxGetDevice failed (" +
        cuda_result_name(dev_rc) + ")");
  }
  return static_cast<int32_t>(device);
}

// One attribute query, fail-closed. `what` names the attribute so the
// diagnostic is actionable without ever printing the device address.
void require_attribute(void *out, CUpointer_attribute attribute,
                       const char *what, CUdeviceptr ptr) {
  const CUresult rc = cuPointerGetAttribute(out, attribute, ptr);
  if (rc != CUDA_SUCCESS) {
    throw std::runtime_error(
        std::string("tnd.distributed: CUDA pointer validation: query ") + what +
        " failed (" + cuda_result_name(rc) +
        "); refusing to assume the pointer is registrable device memory");
  }
}

} // namespace

// ---------------------------------------------------------------------------
// CUDA pointer validation
// ---------------------------------------------------------------------------

bool validate_cuda_pointer(void *ptr, uint64_t bytes,
                           int32_t expected_ordinal) {
  if (ptr == nullptr) {
    throw std::invalid_argument(
        "tnd.distributed: CUDA pointer validation: null device pointer");
  }
  if (bytes == 0) {
    throw std::invalid_argument(
        "tnd.distributed: CUDA pointer validation: zero-length registration "
        "range");
  }
  ensure_cuda_driver_initialized();
  const CUdeviceptr dptr = reinterpret_cast<CUdeviceptr>(ptr);

  // 1. Memory type. MEMORY_TYPE alone cannot identify VMM storage (step 7
  //    below), but it is the cheapest way to refuse host/array memory.
  unsigned int memory_type = 0;
  require_attribute(&memory_type, CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
                    "CU_POINTER_ATTRIBUTE_MEMORY_TYPE", dptr);
  if (memory_type != CU_MEMORYTYPE_DEVICE) {
    throw std::invalid_argument(
        "tnd.distributed: CUDA pointer validation: memory type is " +
        memory_type_name(memory_type) +
        ", not CU_MEMORYTYPE_DEVICE. GPU KV registration requires device "
        "memory pinned for the NIC; there is no host-staging/TCP fallback.");
  }

  // 2. Managed (unified) memory migrates under the driver's control and cannot
  //    be held still for a NIC MR.
  int is_managed = 0;
  require_attribute(&is_managed, CU_POINTER_ATTRIBUTE_IS_MANAGED,
                    "CU_POINTER_ATTRIBUTE_IS_MANAGED", dptr);
  if (is_managed != 0) {
    throw std::invalid_argument(
        "tnd.distributed: CUDA pointer validation: pointer is managed "
        "(CU_POINTER_ATTRIBUTE_IS_MANAGED is true); managed memory migrates "
        "and cannot back a GPUDirect MR");
  }

  // 3. The pointer must belong to the ordinal the rank bound.
  int ordinal = -1;
  require_attribute(&ordinal, CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL,
                    "CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL", dptr);
  if (ordinal != expected_ordinal) {
    throw std::invalid_argument(
        "tnd.distributed: CUDA pointer validation: pointer belongs to CUDA "
        "ordinal " +
        std::to_string(ordinal) +
        " but the rank's device is "
        "ordinal " +
        std::to_string(expected_ordinal) +
        "; registering another device's memory would produce an MR the rank's "
        "NIC path can never use");
  }

  // 4. Context agreement. The attribute must name a context, and the calling
  //    thread must be in exactly that context: a pointer registered while a
  //    different context is current is a classic wrong-device bug that
  //    ibv_reg_mr would happily accept.
  CUcontext context = nullptr;
  require_attribute(&context, CU_POINTER_ATTRIBUTE_CONTEXT,
                    "CU_POINTER_ATTRIBUTE_CONTEXT", dptr);
  if (context == nullptr) {
    throw std::invalid_argument(
        "tnd.distributed: CUDA pointer validation: pointer carries no CUDA "
        "context; only a live device allocation can be registered");
  }
  CUcontext current = nullptr;
  const CUresult current_rc = cuCtxGetCurrent(&current);
  if (current_rc != CUDA_SUCCESS) {
    throw std::runtime_error(
        "tnd.distributed: CUDA pointer validation: cuCtxGetCurrent failed (" +
        cuda_result_name(current_rc) + ")");
  }
  if (current == nullptr) {
    throw std::runtime_error(
        "tnd.distributed: CUDA pointer validation: no current CUDA context on "
        "this thread; bind the rank's device before registering its memory");
  }
  if (current != context) {
    throw std::invalid_argument(
        "tnd.distributed: CUDA pointer validation: pointer belongs to a "
        "different CUDA context than the one current on this thread");
  }

  // 5. Allocation identity — also the dedup identity the pool stores, so a
  //    failing query here would silently change alias-dedup semantics.
  unsigned long long buffer_id = 0;
  require_attribute(&buffer_id, CU_POINTER_ATTRIBUTE_BUFFER_ID,
                    "CU_POINTER_ATTRIBUTE_BUFFER_ID", dptr);

  // 6. Async (stream-ordered) pool memory. The handle is non-null exactly for a
  //    pool-backed allocation; a driver that cannot answer is a rejection (see
  //    require_attribute). No allocator switch, no retry.
  CUmemoryPool mempool = nullptr;
  require_attribute(&mempool, CU_POINTER_ATTRIBUTE_MEMPOOL_HANDLE,
                    "CU_POINTER_ATTRIBUTE_MEMPOOL_HANDLE", dptr);
  if (mempool != nullptr) {
    throw std::invalid_argument(
        "tnd.distributed: CUDA pointer validation: pointer comes from an async "
        "memory pool (CU_POINTER_ATTRIBUTE_MEMPOOL_HANDLE is non-null); "
        "async-pool storage is not registrable in this slice and the allocator "
        "is NOT switched");
  }

  // 7. RANGE_* + cuMemGetAddressRange. On a VMM (cuMemCreate/cuMemMap)
  //    allocation the attribute reports the RESERVED range rather than the
  //    mapped sub-allocation, which is exactly the case GPUDirect cannot
  //    register. Cross-checking the two is how that is detected.
  void *range_start = nullptr;
  require_attribute(&range_start, CU_POINTER_ATTRIBUTE_RANGE_START_ADDR,
                    "CU_POINTER_ATTRIBUTE_RANGE_START_ADDR", dptr);
  size_t range_size = 0;
  require_attribute(&range_size, CU_POINTER_ATTRIBUTE_RANGE_SIZE,
                    "CU_POINTER_ATTRIBUTE_RANGE_SIZE", dptr);

  CUdeviceptr alloc_base = 0;
  size_t alloc_size = 0;
  const CUresult range_rc =
      cuMemGetAddressRange(&alloc_base, &alloc_size, dptr);
  if (range_rc != CUDA_SUCCESS) {
    throw std::runtime_error(
        "tnd.distributed: CUDA pointer validation: cuMemGetAddressRange failed "
        "(" +
        cuda_result_name(range_rc) +
        "); the allocation's mapped span cannot be established (remappable or "
        "unsupported allocation), so registration is refused");
  }
  if (range_start != reinterpret_cast<void *>(alloc_base) ||
      range_size != alloc_size) {
    throw std::invalid_argument(
        "tnd.distributed: CUDA pointer validation: "
        "CU_POINTER_ATTRIBUTE_RANGE_START_ADDR/RANGE_SIZE disagree with "
        "cuMemGetAddressRange, i.e. the attributes describe a reserved range "
        "rather than the mapped allocation (VMM/remappable storage); GPUDirect "
        "registration of that storage is refused in this slice");
  }

  const uint64_t base_addr = static_cast<uint64_t>(alloc_base);
  const uint64_t ptr_addr = static_cast<uint64_t>(dptr);
  const uint64_t alloc_bytes = static_cast<uint64_t>(alloc_size);
  if (ptr_addr < base_addr) {
    throw std::invalid_argument(
        "tnd.distributed: CUDA pointer validation: cuMemGetAddressRange "
        "returned a base above the pointer; refusing an inconsistent span");
  }
  const uint64_t offset = ptr_addr - base_addr;
  if (offset > alloc_bytes || bytes > alloc_bytes - offset) {
    throw std::invalid_argument(
        "tnd.distributed: CUDA pointer validation: registration range of " +
        std::to_string(bytes) + " bytes at offset " + std::to_string(offset) +
        " leaves the mapped allocation (" + std::to_string(alloc_bytes) +
        " bytes); never clamp, never register past the allocation");
  }

  // 8. SYNC_MEMOPS. Required before ibv_reg_mr: it keeps the driver from
  //    deferring memory operations that would race the NIC. Signature is
  //    (value, attribute, ptr) — value FIRST.
  const int one = 1;
  const CUresult sync_rc =
      cuPointerSetAttribute(&one, CU_POINTER_ATTRIBUTE_SYNC_MEMOPS, dptr);
  if (sync_rc != CUDA_SUCCESS) {
    throw std::runtime_error(
        "tnd.distributed: CUDA pointer validation: "
        "cuPointerSetAttribute(CU_POINTER_ATTRIBUTE_SYNC_MEMOPS) failed (" +
        cuda_result_name(sync_rc) +
        "); this is required before ibv_reg_mr, so registration is refused");
  }
  return true;
}

// ---------------------------------------------------------------------------
// Native cross-check lease (validator only — holds no deleter)
// ---------------------------------------------------------------------------

NativeCudaMemoryLease::NativeCudaMemoryLease(void *ptr, uint64_t bytes,
                                             int device_id)
    : ptr_(ptr), bytes_(bytes), device_id_(device_id), valid_(false) {
  // Validates (and arms SYNC_MEMOPS) before the lease is ever observable.
  validate_cuda_pointer(ptr_, bytes_, device_id_);
  valid_ = true;
}

NativeCudaMemoryLease::NativeCudaMemoryLease(
    NativeCudaMemoryLease &&other) noexcept
    : ptr_(other.ptr_), bytes_(other.bytes_), device_id_(other.device_id_),
      valid_(other.valid_) {
  other.ptr_ = nullptr;
  other.bytes_ = 0;
  other.valid_ = false;
}

NativeCudaMemoryLease &
NativeCudaMemoryLease::operator=(NativeCudaMemoryLease &&other) noexcept {
  if (this == &other) {
    return *this;
  }
  ptr_ = other.ptr_;
  bytes_ = other.bytes_;
  device_id_ = other.device_id_;
  valid_ = other.valid_;
  other.ptr_ = nullptr;
  other.bytes_ = 0;
  other.valid_ = false;
  return *this;
}

// ---------------------------------------------------------------------------
// Real ibverbs seam
// ---------------------------------------------------------------------------

namespace {

// Per-seam registration state. The seam's opaque `pd` slot points at this,
// never at the ibv_pd* directly: two pools share one PD (one NIC, one process)
// and each must keep its OWN MR handle.
struct RealSeamContext {
  ibv_pd *pd = nullptr;
  // Keeps the protection domain (and therefore the ibv_context) alive for as
  // long as the seam can be used to deregister.
  std::shared_ptr<RdmaProtectionDomain> domain;
  std::mutex mu;
  ibv_mr *mr = nullptr;
};

struct SeamRegistry {
  std::mutex mu;
  std::map<void *, std::shared_ptr<RealSeamContext>> entries;
};

// Process-lifetime on purpose: the seam is a POD the pool stores by value, so
// it cannot own its context, while the pool must still be able to deregister
// after the factory returned. A heap object (never destroyed) also removes any
// static-destruction-order hazard with quarantined registrations that outlive
// the last pool. One entry per registered pool, created at startup.
SeamRegistry &seam_registry() {
  static SeamRegistry *registry = new SeamRegistry();
  return *registry;
}

std::shared_ptr<RealSeamContext> find_seam_context(void *pd_ctx) {
  if (pd_ctx == nullptr) {
    return nullptr;
  }
  SeamRegistry &registry = seam_registry();
  std::lock_guard<std::mutex> lock(registry.mu);
  const auto it = registry.entries.find(pd_ctx);
  return it == registry.entries.end() ? nullptr : it->second;
}

// Drops the stashed handle after a SUCCESSFUL deregistration. A failed
// deregistration leaves it in place on purpose: the MR is still registered and
// must stay reachable for the quarantine path.
void forget_mr(ibv_mr *mr) {
  SeamRegistry &registry = seam_registry();
  std::lock_guard<std::mutex> lock(registry.mu);
  for (auto &entry : registry.entries) {
    RealSeamContext &ctx = *entry.second;
    std::lock_guard<std::mutex> inner(ctx.mu);
    if (ctx.mr == mr) {
      ctx.mr = nullptr;
    }
  }
}

// Allocation identity for alias dedup: the driver's BUFFER_ID is stable across
// aliases of one allocation (entries pools aliasing pools[r], indexer lanes
// aliasing index_pool). Falling back to the address is the documented
// "identity is unavailable" behaviour, never a fabricated id.
uint64_t real_buffer_identity(void *ptr, uint64_t /*bytes*/) {
  if (ptr == nullptr) {
    return 0;
  }
  unsigned long long buffer_id = 0;
  if (cuPointerGetAttribute(&buffer_id, CU_POINTER_ATTRIBUTE_BUFFER_ID,
                            reinterpret_cast<CUdeviceptr>(ptr)) ==
      CUDA_SUCCESS) {
    return static_cast<uint64_t>(buffer_id);
  }
  return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr));
}

int real_registration_reg(void *pd_ctx, void *ptr, uint64_t bytes,
                          uint32_t *out_lkey, uint32_t *out_rkey) {
  if (ptr == nullptr || bytes == 0 || out_lkey == nullptr ||
      out_rkey == nullptr) {
    return EINVAL;
  }
  const std::shared_ptr<RealSeamContext> ctx = find_seam_context(pd_ctx);
  if (!ctx) {
    return EINVAL;
  }
  // Last line of defence: this is the ONLY place this process creates an MR on
  // this path, so the full CUDA validation runs here even when the caller
  // reached GpuKvRegistrationPool::create() directly. Validation failures
  // propagate as exceptions (with a precise diagnostic) rather than a bare
  // error code.
  validate_cuda_pointer(ptr, bytes, current_visible_ordinal());

  std::lock_guard<std::mutex> lock(ctx->mu);
  if (ctx->mr != nullptr) {
    // A previous registration on this seam was never deregistered. It is still
    // registered in the NIC and must remain deregisterable, so refuse the new
    // one instead of dropping the handle.
    std::fprintf(stderr,
                 "tnd.distributed: registration seam already holds a live MR "
                 "(not deregistered); refusing to register a second one\n");
    return EBUSY;
  }
  ibv_mr *const mr = ibv_reg_mr(ctx->pd, ptr, static_cast<size_t>(bytes),
                                kRegistrationAccessFlags);
  if (mr == nullptr) {
    // No fallback of any kind: a missing nvidia-peermem module, an
    // inaccessible NIC, or memlock exhaustion are all fatal for this request.
    return verbs_error_code(-1);
  }
  ctx->mr = mr;
  *out_lkey = mr->lkey; // local-only, safe to log
  *out_rkey = mr->rkey; // remote capability: never logged
  return 0;
}

int real_registration_dereg(void *mr_handle) {
  if (mr_handle == nullptr) {
    return EINVAL;
  }
  auto *const mr = static_cast<ibv_mr *>(mr_handle);
  if (ibv_dereg_mr(mr) != 0) {
    const int rc = verbs_error_code(-1);
    // Redacted: no mr pointer, no keys. The errno is the actionable part.
    std::fprintf(stderr,
                 "tnd.distributed: ibv_dereg_mr failed (errno=%d); the MR "
                 "stays registered and the backing allocation must NOT be "
                 "freed (quarantine path)\n",
                 rc);
    return rc;
  }
  forget_mr(mr);
  return 0;
}

void *real_export_mr_handle(void *pd_ctx) {
  const std::shared_ptr<RealSeamContext> ctx = find_seam_context(pd_ctx);
  if (!ctx) {
    return nullptr;
  }
  std::lock_guard<std::mutex> lock(ctx->mu);
  return ctx->mr;
}

} // namespace

RegistrationSeam
make_real_registration_seam(std::shared_ptr<RdmaProtectionDomain> pd) {
  if (!pd) {
    throw std::invalid_argument(
        "tnd.distributed: make_real_registration_seam: null protection domain");
  }
  ibv_pd *const raw_pd = pd->get();
  if (raw_pd == nullptr) {
    throw std::invalid_argument(
        "tnd.distributed: make_real_registration_seam: protection domain has "
        "no ibv_pd (the RDMA device was never opened)");
  }
  auto ctx = std::make_shared<RealSeamContext>();
  ctx->pd = raw_pd;
  ctx->domain = pd;

  RegistrationSeam seam;
  seam.pd = ctx.get();
  seam.reg = &real_registration_reg;
  seam.dereg = &real_registration_dereg;
  seam.export_mr_handle = &real_export_mr_handle;
  seam.identity = &real_buffer_identity;
  {
    SeamRegistry &registry = seam_registry();
    std::lock_guard<std::mutex> lock(registry.mu);
    registry.entries[seam.pd] = std::move(ctx);
  }
  return seam;
}

// ---------------------------------------------------------------------------
// Pool factories
// ---------------------------------------------------------------------------

namespace {

// Vendor-free projection of the ownership-CONSUMING DLPack lease, so the pool
// (in tnd_paged_core) never sees dlpack_lease.h / pybind11. Ownership transfer
// is exact: the lease is moved in, and its deleter runs when this object is
// destroyed — unless release() detached it first (kDeregFailed quarantine).
class DlPackBackingLease final : public BackingLease {
public:
  explicit DlPackBackingLease(std::unique_ptr<OwningDlPackLease> lease)
      : lease_(std::move(lease)) {}

  void *data_ptr() const noexcept override { return lease_->data_ptr(); }
  uint64_t total_bytes() const noexcept override {
    return lease_->total_bytes();
  }
  bool is_valid() const noexcept override { return lease_->is_valid(); }
  void release() noexcept override { lease_->release(); }

private:
  std::unique_ptr<OwningDlPackLease> lease_;
};

} // namespace

std::shared_ptr<GpuKvRegistrationPool>
GpuKvRegistrationPool::create(std::shared_ptr<RdmaProtectionDomain> pd,
                              std::unique_ptr<OwningDlPackLease> lease,
                              uint64_t offset, uint64_t length,
                              RegistrationSeam seam) {
  if (!pd) {
    throw std::invalid_argument(
        "tnd.distributed: registration pool: null protection domain");
  }
  if (!lease) {
    throw std::invalid_argument(
        "tnd.distributed: registration pool: null DLPack backing lease");
  }
  if (!lease->is_valid()) {
    throw std::invalid_argument(
        "tnd.distributed: registration pool: DLPack backing lease is already "
        "detached (released or moved-from)");
  }
  if (lease->data_ptr() == nullptr) {
    throw std::invalid_argument(
        "tnd.distributed: registration pool: DLPack backing lease has a null "
        "data_ptr");
  }
  // Validate BEFORE the lease is moved: the CUDA checks must see the live
  // geometry, and a rejection must leave the caller's lease untouched so the
  // exporter still owns its allocation.
  validate_cuda_pointer(lease->data_ptr(), lease->total_bytes(),
                        lease->device_id());
  return create(
      std::move(pd),
      std::unique_ptr<BackingLease>(new DlPackBackingLease(std::move(lease))),
      offset, length, seam);
}

std::shared_ptr<GpuKvRegistrationPool>
create_gpu_kv_pool_from_dlpack(std::shared_ptr<RdmaProtectionDomain> pd,
                               std::unique_ptr<OwningDlPackLease> lease,
                               RegistrationSeam seam) {
  if (!lease) {
    throw std::invalid_argument(
        "tnd.distributed: create_gpu_kv_pool_from_dlpack: null DLPack lease");
  }
  const uint64_t length = lease->total_bytes();
  return GpuKvRegistrationPool::create(std::move(pd), std::move(lease),
                                       /*offset=*/0, length, seam);
}

std::shared_ptr<GpuKvRegistrationPool>
create_gpu_kv_pool_from_native(std::shared_ptr<RdmaProtectionDomain> pd,
                               void *ptr, uint64_t bytes, int device_id,
                               void *owner_ctx, ReleaseBackingFn release_fn,
                               RegistrationSeam seam) {
  if (!pd) {
    throw std::invalid_argument(
        "tnd.distributed: create_gpu_kv_pool_from_native: null protection "
        "domain");
  }
  if (ptr == nullptr || bytes == 0) {
    throw std::invalid_argument(
        "tnd.distributed: create_gpu_kv_pool_from_native: null or empty "
        "backing allocation");
  }
  validate_cuda_pointer(ptr, bytes, device_id);
  return GpuKvRegistrationPool::create(std::move(pd), ptr, bytes, /*offset=*/0,
                                       bytes, owner_ctx, release_fn, seam);
}

// ---------------------------------------------------------------------------
// Preflight
// ---------------------------------------------------------------------------

namespace {

bool path_exists(const char *path) {
  struct stat st;
  return ::stat(path, &st) == 0;
}

// The same module detection as hardware_inventory.cpp's bootstrap gate: either
// the legacy nv_peer_mem client or the in-tree nvidia_peermem registers itself
// under /sys/kernel/mm/memory_peers/ (and appears in /proc/modules).
bool peermem_loaded() {
  if (path_exists("/sys/kernel/mm/memory_peers/nv_peer_mem") ||
      path_exists("/sys/kernel/mm/memory_peers/nvidia-peermem") ||
      path_exists("/sys/kernel/mm/memory_peers/nvidia_peermem")) {
    return true;
  }
  std::FILE *const modules = std::fopen("/proc/modules", "r");
  if (modules == nullptr) {
    return false;
  }
  bool found = false;
  char line[1024];
  while (!found && std::fgets(line, sizeof(line), modules) != nullptr) {
    const std::string text(line);
    const size_t space = text.find(' ');
    const std::string name = text.substr(0, space);
    found = name == "nvidia_peermem" || name == "nv_peer_mem";
  }
  std::fclose(modules);
  return found;
}

} // namespace

std::string gpu_kv_registration_preflight_error() {
  if (!peermem_loaded()) {
    return "nvidia-peermem is not loaded; GPUDirect RDMA registration of "
           "device memory requires it (no TCP/host fallback)";
  }
  try {
    ensure_cuda_driver_initialized();
  } catch (const std::exception &e) {
    return e.what();
  }
  int device_count = 0;
  const CUresult count_rc = cuDeviceGetCount(&device_count);
  if (count_rc != CUDA_SUCCESS) {
    return "cuDeviceGetCount failed (" + cuda_result_name(count_rc) + ")";
  }
  if (device_count <= 0) {
    return "no CUDA device is visible to this process";
  }
  const std::vector<std::string> names = RdmaDeviceContext::list_device_names();
  if (names.empty()) {
    return "no ibverbs device is visible to this process";
  }
  try {
    RdmaDeviceContext probe(names.front());
    if (probe.pd() == nullptr) {
      return "ibverbs device '" + names.front() +
             "' opened but produced no protection domain";
    }
  } catch (const std::exception &e) {
    return std::string("cannot open ibverbs device '") + names.front() +
           "': " + e.what();
  }
  return std::string();
}

} // namespace distributed
} // namespace tnd
