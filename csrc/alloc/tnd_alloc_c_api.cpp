#include "csrc/alloc/tnd_alloc_c_api.h"
#include "csrc/alloc/cuda_vmm_pool.h"

#include <cuda.h>

#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>

namespace {

using tnd::alloc::CudaVmmPool;

class Registry {
public:
    static Registry& instance() {
        static Registry r;
        return r;
    }

    int init() {
        bool expected = false;
        if (initialized_.compare_exchange_strong(expected, true)) {
            // Read optional env override TND_ALLOC_RESERVE_GB → bytes.
            if (const char* env = std::getenv("TND_ALLOC_RESERVE_GB")) {
                const long gb = std::strtol(env, nullptr, 10);
                if (gb > 0 && gb < 4096) {
                    reserve_bytes_ = static_cast<std::size_t>(gb) << 30;
                }
            }
            // Idempotent driver init. cuInit returns CUDA_SUCCESS on second call.
            CUresult rc = cuInit(0);
            (void)rc;  // Surfaces per-pool on first allocation.
        }
        return 0;
    }

    CudaVmmPool* pool_for(int device) {
        {
            std::shared_lock<std::shared_mutex> rl(mtx_);
            auto it = pools_.find(device);
            if (it != pools_.end()) return it->second.get();
        }
        std::unique_lock<std::shared_mutex> wl(mtx_);
        auto it = pools_.find(device);
        if (it != pools_.end()) return it->second.get();

        auto pool = std::make_unique<CudaVmmPool>();
        CudaVmmPool::Config cfg{};
        cfg.device        = device;
        cfg.reserve_bytes = reserve_bytes_;
        if (int e = pool->init(cfg); e != 0) {
            errno = e;
            return nullptr;
        }
        auto* raw = pool.get();
        pools_.emplace(device, std::move(pool));
        return raw;
    }

    // owns-ptr lookup: O(N_devices). With N_devices typically ≤ 8 this is
    // cheaper than a global pointer->device side-table that would require
    // every alloc/free to acquire a second lock.
    int find_owning_device(void* ptr) const {
        const CUdeviceptr cptr = reinterpret_cast<CUdeviceptr>(ptr);
        std::shared_lock<std::shared_mutex> rl(mtx_);
        for (const auto& kv : pools_) {
            if (kv.second->owns(cptr)) return kv.first;
        }
        return -1;
    }

    void destroy_device(int device) {
        std::unique_lock<std::shared_mutex> wl(mtx_);
        auto it = pools_.find(device);
        if (it == pools_.end()) return;
        it->second->destroy();
        pools_.erase(it);
    }

    std::size_t test_handle_count(int device) {
        std::shared_lock<std::shared_mutex> rl(mtx_);
        auto it = pools_.find(device);
        if (it == pools_.end()) return 0;
        return it->second->test_handle_count();
    }

private:
    Registry() = default;
    ~Registry() {
        std::unique_lock<std::shared_mutex> wl(mtx_);
        for (auto& kv : pools_) kv.second->destroy();
        pools_.clear();
    }

    std::atomic<bool> initialized_{false};
    std::size_t reserve_bytes_ = 0;  // 0 → pool auto-sizes per device
    mutable std::shared_mutex mtx_;
    std::unordered_map<int, std::unique_ptr<CudaVmmPool>> pools_;
};

// ---------------------------------------------------------------------------
// Pinned host allocator — minimal, sits on top of real CUDA host alloc for now.
// MAP_HUGETLB path is wired in P3 alongside the cuMemHostAlloc hook because
// it needs the preload's resolved real_cuMemHostAlloc fallback.
// ---------------------------------------------------------------------------

std::mutex                          g_host_mtx;
std::unordered_map<void*, std::size_t> g_host_records;

// Growable arrays (tnd_vmm_arena_*): one CudaVmmPool per array, keyed by its
// base address. Kept apart from Registry, whose per-device pool is sized from
// TND_ALLOC_RESERVE_GB or 85 % of free memory and serves allocate()/free().
std::mutex                                                     g_arena_mtx;
std::unordered_map<CUdeviceptr, std::unique_ptr<CudaVmmPool>>  g_arenas;

}  // namespace

extern "C" {

int tnd_alloc_init(void) {
    return Registry::instance().init();
}

int tnd_alloc_gpu_on(int device, void** out_ptr, size_t size) {
    if (out_ptr == nullptr || size == 0) return EINVAL;
    tnd_alloc_init();
    CudaVmmPool* pool = Registry::instance().pool_for(device);
    if (pool == nullptr) return errno == 0 ? EIO : errno;

    CUdeviceptr p = 0;
    int e = pool->allocate(size, &p);
    if (e != 0) return e;
    *out_ptr = reinterpret_cast<void*>(p);
    return 0;
}

int tnd_alloc_free_gpu_on(int device, void* ptr) {
    if (ptr == nullptr) return 0;
    if (device < 0) {
        device = Registry::instance().find_owning_device(ptr);
        if (device < 0) return EINVAL;
    }
    CudaVmmPool* pool = Registry::instance().pool_for(device);
    if (pool == nullptr) return EINVAL;
    return pool->free(reinterpret_cast<CUdeviceptr>(ptr));
}

int tnd_alloc_owns_ptr(void* ptr, int* out_dev) {
    if (ptr == nullptr) return EINVAL;
    const int dev = Registry::instance().find_owning_device(ptr);
    if (dev < 0) return EINVAL;
    if (out_dev) *out_dev = dev;
    return 0;
}

int tnd_alloc_host(void** out_ptr, size_t size, unsigned /*flags*/) {
    if (out_ptr == nullptr || size == 0) return EINVAL;

    // P2.a path: vanilla cudaHostAlloc via the driver API. The MAP_HUGETLB
    // fast-path lands in P3 when we have access to the preload's resolved
    // real_cuMemHostAlloc symbol and the kernel module's hugepage reserve
    // status via /proc/tnd/status.
    void* p = nullptr;
    CUresult rc = cuMemHostAlloc(&p, size, /*flags=*/0);
    // Pinned host memory belongs to a context. cuMemHostAlloc fails with
    // CUDA_ERROR_INVALID_CONTEXT (201) when none is current (cuInit(0) alone,
    // as in a bare test binary), and with CUDA_ERROR_CONTEXT_IS_DESTROYED (709)
    // when the current one is a primary context whose last user released it
    //. Then make device 0's primary
    // context current, the one the CUDA runtime would pick, and try once more.
    // The retain is kept: the memory must outlive this call. Inside torch a
    // live context is current and the first call succeeds.
    if (rc == CUDA_ERROR_INVALID_CONTEXT || rc == CUDA_ERROR_CONTEXT_IS_DESTROYED) {
        CUdevice dev = 0;
        CUcontext primary = nullptr;
        if (cuDeviceGet(&dev, 0) != CUDA_SUCCESS ||
            cuDevicePrimaryCtxRetain(&primary, dev) != CUDA_SUCCESS) {
            return EIO;
        }
        if (cuCtxSetCurrent(primary) != CUDA_SUCCESS) {
            cuDevicePrimaryCtxRelease(dev);
            return EIO;
        }
        rc = cuMemHostAlloc(&p, size, /*flags=*/0);
    }
    if (rc != CUDA_SUCCESS) {
        return rc == CUDA_ERROR_OUT_OF_MEMORY ? ENOMEM : EIO;
    }
    {
        std::lock_guard<std::mutex> lk(g_host_mtx);
        g_host_records.emplace(p, size);
    }
    *out_ptr = p;
    return 0;
}

int tnd_alloc_free_host(void* ptr) {
    if (ptr == nullptr) return 0;
    {
        std::lock_guard<std::mutex> lk(g_host_mtx);
        auto it = g_host_records.find(ptr);
        if (it == g_host_records.end()) return EINVAL;
        g_host_records.erase(it);
    }
    CUresult rc = cuMemFreeHost(ptr);
    return rc == CUDA_SUCCESS ? 0 : EIO;
}

void tnd_alloc_destroy_device(int device) {
    Registry::instance().destroy_device(device);
}

size_t tnd_alloc_test_handle_count(int device) {
    return Registry::instance().test_handle_count(device);
}

// ---------------------------------------------------------------------------
// PyTorch CUDAPluggableAllocator wrappers — see header for design notes.
// Pointer-returning ABI; nullptr on failure. `stream` is currently unused
// (CudaVmmPool has no async path; the mapping is visible on every stream).
// ---------------------------------------------------------------------------
void* tnd_vmm_alloc(size_t size, int device, void* /*stream*/) {
    if (size == 0) return nullptr;
    void* ptr = nullptr;
    const int rc = tnd_alloc_gpu_on(device, &ptr, size);
    if (rc != 0) return nullptr;
    return ptr;
}

void tnd_vmm_free(void* ptr, size_t /*size*/, int device, void* /*stream*/) {
    if (ptr == nullptr) return;
    // device==-1 -> resolve via owns-ptr table; PyTorch sometimes calls free
    // without knowing the right device (cross-device tensor migrations).
    (void)tnd_alloc_free_gpu_on(device, ptr);
    // No-throw / no-return — PyTorch ignores the return value.
}

// ---------------------------------------------------------------------------
// Growable fixed-address arrays — see header.
// ---------------------------------------------------------------------------
int tnd_vmm_arena_reserve(int device, size_t bytes, void** out_base,
                          size_t* out_granularity) {
    if (out_base == nullptr || bytes == 0) return EINVAL;
    cuInit(0);  // idempotent; a failure surfaces from init() below
    auto pool = std::make_unique<CudaVmmPool>();
    CudaVmmPool::Config cfg{};
    cfg.device        = device;
    cfg.reserve_bytes = bytes;
    if (int e = pool->init(cfg); e != 0) return e;
    const CUdeviceptr base = pool->base();
    if (out_granularity) *out_granularity = pool->granularity();
    std::lock_guard<std::mutex> lk(g_arena_mtx);
    g_arenas.emplace(base, std::move(pool));
    *out_base = reinterpret_cast<void*>(base);
    return 0;
}

int tnd_vmm_arena_commit(void* base, size_t offset, size_t bytes) {
    CudaVmmPool* pool = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_arena_mtx);
        auto it = g_arenas.find(reinterpret_cast<CUdeviceptr>(base));
        if (it == g_arenas.end()) return EINVAL;
        pool = it->second.get();
    }
    return pool->commit(offset, bytes);
}

void tnd_vmm_arena_release(void* base) {
    std::unique_ptr<CudaVmmPool> pool;
    {
        std::lock_guard<std::mutex> lk(g_arena_mtx);
        auto it = g_arenas.find(reinterpret_cast<CUdeviceptr>(base));
        if (it == g_arenas.end()) return;
        pool = std::move(it->second);
        g_arenas.erase(it);
    }
    pool->destroy();
}

int tnd_vmm_arena_commit_stats(void* base, tnd_vmm_commit_stats* out) {
    if (out == nullptr) return EINVAL;
    CudaVmmPool* pool = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_arena_mtx);
        auto it = g_arenas.find(reinterpret_cast<CUdeviceptr>(base));
        if (it == g_arenas.end()) return EINVAL;
        pool = it->second.get();
    }
    const CudaVmmPool::CommitStats s = pool->commit_stats();
    out->granules      = s.granules;
    out->create_ns     = s.create_ns;
    out->map_ns        = s.map_ns;
    out->set_access_ns = s.set_access_ns;
    return 0;
}

int tnd_vmm_arena_commit_runs(void* base, uint64_t* out_runs) {
    if (out_runs == nullptr) return EINVAL;
    CudaVmmPool* pool = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_arena_mtx);
        auto it = g_arenas.find(reinterpret_cast<CUdeviceptr>(base));
        if (it == g_arenas.end()) return EINVAL;
        pool = it->second.get();
    }
    *out_runs = pool->commit_stats().runs;
    return 0;
}

}  // extern "C"
