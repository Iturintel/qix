// ---------------------------------------------------------------------------
// libtnd_alloc.so C ABI.
//
// Consumed by libtnd_preload.so (preload/tnd_preload.cpp) — every Driver-API
// hook in the preload routes here. Plain C signatures so the preload can
// dlopen+dlsym without dragging in C++ runtime.
//
// See specs/DESIGN_TRT_PRELOAD_ALLOCATOR.md §15.
// ---------------------------------------------------------------------------

#ifndef TND_ALLOC_C_API_H
#define TND_ALLOC_C_API_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Idempotent. Reads TND_ALLOC_RESERVE_GB. Does NOT touch a device until first
// allocation. Returns 0 on success; errno (currently always 0).
int  tnd_alloc_init(void);

// Allocate `size` bytes of VRAM on `device`. 0 on success, errno on failure
// (ENOMEM, EOPNOTSUPP, EINVAL, ENODEV).
int  tnd_alloc_gpu_on(int device, void** out_ptr, size_t size);

// Free a pointer previously returned by tnd_alloc_gpu_on. Pass device=-1 to
// resolve from the owns-ptr table. 0 on success, EINVAL if unknown.
int  tnd_alloc_free_gpu_on(int device, void* ptr);

// Query pointer ownership. Sets *out_dev when owned. 0 on success, EINVAL
// if not owned by any pool.
int  tnd_alloc_owns_ptr(void* ptr, int* out_dev);

// Allocate pinned host memory. Uses MAP_HUGETLB + cudaHostRegister when the
// kernel module's hugepage reserve has free pages; otherwise falls back to
// cuMemHostAlloc via the preload's resolved real_cuMemHostAlloc. 0 on success.
int  tnd_alloc_host(void** out_ptr, size_t size, unsigned flags);

int  tnd_alloc_free_host(void* ptr);

// Tear down the pool for `device`. cuMemUnmap + cuMemRelease every cached
// handle; cuMemAddressFree the reservation. Outstanding pointers become
// invalid. Idempotent.
void tnd_alloc_destroy_device(int device);

// Test hook — returns the live physical-handle count for `device`'s pool.
// Used by tests/alloc/test_tnd_alloc_c_api.cpp, tests/alloc/test_trt_gpu_allocator.cpp
// and tests/test_vmm_allocator.py. Returns 0 if the device has no pool initialized.
size_t tnd_alloc_test_handle_count(int device);

// ---------------------------------------------------------------------------
// PyTorch CUDAPluggableAllocator entry points (T-TRT-KV-VMM-ENGINE / spec §2.5).
//
// CUDAPluggableAllocator expects a different ABI than tnd_alloc_gpu_on:
// pointer-return rather than errno-out-param, and the per-call CUDA stream
// handle as a tail argument. These wrappers adapt the existing pool C API
// to that contract so PyTorch tensors can be backed by CudaVmmPool via:
//
//     torch.cuda.memory.change_current_allocator(
//         torch.cuda.memory.CUDAPluggableAllocator(
//             "libtnd_alloc.so", "tnd_vmm_alloc", "tnd_vmm_free"))
//
// `stream` is currently unused — CudaVmmPool has no async path; the same
// mapping is visible on every stream of the device by construction. When a
// future stream-aware pool path lands, swap the wrappers for stream-aware
// calls.
//
// Allocation failure returns nullptr; PyTorch handles that by raising
// torch.OutOfMemoryError. NEVER throws — this is a C ABI consumed via dlopen.
// ---------------------------------------------------------------------------
void* tnd_vmm_alloc(size_t size, int device, void* stream);
void  tnd_vmm_free (void* ptr, size_t size, int device, void* stream);

// ---------------------------------------------------------------------------
// Growable fixed-address arrays (the growable KV pool). One address range is reserved per array, and physical memory
// is mapped into it as the array grows. The base address never changes, so
// pointers baked into captured CUDA graphs stay valid. tnd.kv_growth uses
// these for the KV pool. Independent of the per-device pools above.
// ---------------------------------------------------------------------------

// Reserve `bytes` (rounded up to the granularity) of address space on
// `device`; nothing is mapped yet. *out_granularity receives the mapping unit.
// 0 on success, errno on failure (EOPNOTSUPP: the device has no VMM).
int  tnd_vmm_arena_reserve(int device, size_t bytes, void** out_base,
                           size_t* out_granularity);

// Map [base + offset, base + offset + bytes), rounded out to whole granules.
// Granules already mapped stay as they are. 0 on success, EINVAL for an
// unknown base or a range past the reservation, ENOMEM when the device is
// out of memory.
int  tnd_vmm_arena_commit(void* base, size_t offset, size_t bytes);

// Unmap everything and free the reservation. The caller has synchronized the
// device first. An unknown base is a no-op.
void tnd_vmm_arena_release(void* base);

// What the driver calls behind tnd_vmm_arena_commit have cost one arena since
// tnd_vmm_arena_reserve. Backing one run of granules is one cuMemCreate, one
// cuMemMap and one cuMemSetAccess (a run is up to 1 GiB since 2026-11-23,
// csrc/alloc/vmm_backing_runs.h); each *_ns field is the wall time of that
// call summed over every run (std::chrono::steady_clock). 32 bytes, no
// padding: the layout is frozen, the run count has its own call below.
typedef struct tnd_vmm_commit_stats {
    uint64_t granules;       // granules backed; a failed granule is not counted
    uint64_t create_ns;      // total time in cuMemCreate
    uint64_t map_ns;         // total time in cuMemMap
    uint64_t set_access_ns;  // total time in cuMemSetAccess
} tnd_vmm_commit_stats;

// Fill *out with the totals for the arena at `base`. 0 on success, EINVAL for
// a null `out` or an unknown base. Added after the three calls above: a
// libtnd_alloc.so built before it has no such symbol, so look it up with dlsym
// (ctypes: hasattr) before calling.
int  tnd_vmm_arena_commit_stats(void* base, tnd_vmm_commit_stats* out);

// *out_runs: the driver allocations (runs of granules) the arena at `base` has
// made since tnd_vmm_arena_reserve. 0 on success, EINVAL for a null pointer or
// an unknown base. Added 2026-11-23: look it up with dlsym (ctypes: hasattr).
int  tnd_vmm_arena_commit_runs(void* base, uint64_t* out_runs);

#ifdef __cplusplus
}
#endif

#endif  // TND_ALLOC_C_API_H
