#include "csrc/alloc/cuda_vmm_pool.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "csrc/alloc/vmm_backing_runs.h"

namespace tnd::alloc {

namespace {

int cu_to_errno(CUresult rc) {
    switch (rc) {
        case CUDA_SUCCESS:                    return 0;
        case CUDA_ERROR_INVALID_VALUE:        return EINVAL;
        case CUDA_ERROR_OUT_OF_MEMORY:        return ENOMEM;
        case CUDA_ERROR_NOT_SUPPORTED:        return EOPNOTSUPP;
        case CUDA_ERROR_INVALID_DEVICE:       return ENODEV;
        case CUDA_ERROR_DEINITIALIZED:        return EIO;
        case CUDA_ERROR_NOT_INITIALIZED:      return EIO;
        case CUDA_ERROR_NO_DEVICE:            return ENODEV;
        default:                              return EIO;
    }
}

// cuMemGetInfo answers for the CURRENT context's device and fails with
// CUDA_ERROR_INVALID_CONTEXT (201) when no context is current: after cuInit(0)
// alone, as in a bare test binary, there is none. Ask with this
// device's primary context pushed, then pop it. Inside torch the primary
// context is already alive, so the retain only bumps its reference count.
CUresult device_mem_info(int device, std::size_t* free_bytes, std::size_t* total_bytes) {
    CUdevice dev = 0;
    CUresult rc = cuDeviceGet(&dev, device);
    if (rc != CUDA_SUCCESS) return rc;
    CUcontext ctx = nullptr;
    rc = cuDevicePrimaryCtxRetain(&ctx, dev);
    if (rc != CUDA_SUCCESS) return rc;
    rc = cuCtxPushCurrent(ctx);
    if (rc == CUDA_SUCCESS) {
        rc = cuMemGetInfo(free_bytes, total_bytes);
        CUcontext popped = nullptr;
        cuCtxPopCurrent(&popped);
    }
    cuDevicePrimaryCtxRelease(dev);
    return rc;
}

CUmemAllocationProp make_prop(int device) {
    CUmemAllocationProp prop{};
    prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id   = device;
    return prop;
}

}  // namespace

CudaVmmPool::~CudaVmmPool() {
    destroy();
}

int CudaVmmPool::init(const Config& cfg) {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    if (initialized_) return 0;

    cfg_ = cfg;

    // Probe device for VMM support.
    int vmm_supported = 0;
    CUresult rc = cuDeviceGetAttribute(
        &vmm_supported,
        CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
        cfg_.device);
    if (rc != CUDA_SUCCESS || !vmm_supported) {
        return EOPNOTSUPP;
    }

    // Granularity (typically 2 MiB on Ampere / Hopper).
    CUmemAllocationProp prop = make_prop(cfg_.device);
    std::size_t gran = 0;
    rc = cuMemGetAllocationGranularity(
        &gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
    if (rc != CUDA_SUCCESS || gran == 0) {
        return cu_to_errno(rc);
    }
    granularity_ = gran;
    max_run_granules_ = vmm_max_run_granules(granularity_, std::getenv("TND_VMM_RUN_MIB"));

    // Sizing the reservation:
    //   * caller override (cfg.reserve_bytes) wins,
    //   * else 0.85 * cuMemGetInfo.free,
    //   * rounded up to granularity.
    std::size_t reserve = cfg_.reserve_bytes;
    if (reserve == 0) {
        std::size_t free_bytes = 0, total_bytes = 0;
        rc = device_mem_info(cfg_.device, &free_bytes, &total_bytes);
        if (rc != CUDA_SUCCESS) return cu_to_errno(rc);
        reserve = (free_bytes * 85u) / 100u;
    }
    reserve = round_up(reserve, granularity_);
    if (reserve == 0) return EINVAL;

    if (int e = reserve_address_range(reserve); e != 0) {
        return e;
    }

    // Free list starts as one giant span covering the reservation.
    free_list_.emplace(reservation_base_, reservation_size_);
    handles_.assign(reservation_size_ / granularity_, /*CUmemGenericAllocationHandle*/ 0);
    run_len_.assign(reservation_size_ / granularity_, 0);

    initialized_ = true;
    return 0;
}

int CudaVmmPool::reserve_address_range(std::size_t bytes) {
    const std::size_t align = cfg_.address_alignment ? cfg_.address_alignment : granularity_;
    CUdeviceptr base = 0;
    CUresult rc = cuMemAddressReserve(
        &base, bytes, align, /*addr=*/0, /*flags=*/0);
    if (rc != CUDA_SUCCESS) return cu_to_errno(rc);
    reservation_base_ = base;
    reservation_size_ = bytes;
    return 0;
}

int CudaVmmPool::ensure_backing(CUdeviceptr aligned_base, std::size_t aligned_size) {
    // Caller holds pool_mtx_. aligned_base and aligned_size are multiples of
    // granularity_ and lie inside the reservation.
    const std::size_t first = (aligned_base - reservation_base_) / granularity_;
    const std::size_t count = aligned_size / granularity_;

    CUmemAllocationProp prop = make_prop(cfg_.device);
    CUmemAccessDesc access{};
    access.location = prop.location;
    access.flags    = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

    // Wall time of each driver call (CommitStats). Four clock reads a run
    // time the three calls; the totals are added to the atomics once, below.
    using Clock = std::chrono::steady_clock;
    const auto elapsed_ns = [](Clock::time_point from, Clock::time_point to) {
        return static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(to - from).count());
    };
    std::uint64_t backed = 0, runs = 0, create_ns = 0, map_ns = 0, set_access_ns = 0;
    int err = 0;

    // One driver allocation per run of unbacked granules (vmm_backing_runs.h).
    // A run the driver refuses for lack of memory is retried at half its size,
    // down to one granule, so the pool still backs as much as fits.
    const auto plan = plan_backing_runs(first, count, max_run_granules_,
                                        [this](std::size_t i) { return handles_[i] != 0; });
    for (const BackingRun& run : plan) {
        std::size_t done = 0;
        std::size_t ask = run.count;
        while (done < run.count) {
            const std::size_t n = std::min(ask, run.count - done);
            const std::size_t bytes = n * granularity_;
            const CUdeviceptr vptr = reservation_base_ + (run.first + done) * granularity_;

            CUmemGenericAllocationHandle handle = 0;
            const auto t0 = Clock::now();
            CUresult rc = cuMemCreate(&handle, bytes, &prop, 0);
            const auto t1 = Clock::now();
            create_ns += elapsed_ns(t0, t1);
            if (rc == CUDA_ERROR_OUT_OF_MEMORY && vmm_run_after_oom(n) > 0) {
                ask = vmm_run_after_oom(n);
                continue;
            }
            if (rc != CUDA_SUCCESS) {
                err = cu_to_errno(rc);
                break;
            }

            rc = cuMemMap(vptr, bytes, /*offset=*/0, handle, /*flags=*/0);
            const auto t2 = Clock::now();
            map_ns += elapsed_ns(t1, t2);
            if (rc != CUDA_SUCCESS) {
                cuMemRelease(handle);
                err = cu_to_errno(rc);
                break;
            }

            rc = cuMemSetAccess(vptr, bytes, &access, 1);
            const auto t3 = Clock::now();
            set_access_ns += elapsed_ns(t2, t3);
            if (rc != CUDA_SUCCESS) {
                cuMemUnmap(vptr, bytes);
                cuMemRelease(handle);
                err = cu_to_errno(rc);
                break;
            }
            const std::size_t g0 = run.first + done;
            for (std::size_t k = 0; k < n; ++k) handles_[g0 + k] = handle;
            run_len_[g0] = static_cast<std::uint32_t>(n);
            backed += n;
            ++runs;
            done += n;
        }
        if (err != 0) break;
    }

    stat_granules_.fetch_add(backed, std::memory_order_relaxed);
    stat_runs_.fetch_add(runs, std::memory_order_relaxed);
    stat_create_ns_.fetch_add(create_ns, std::memory_order_relaxed);
    stat_map_ns_.fetch_add(map_ns, std::memory_order_relaxed);
    stat_set_access_ns_.fetch_add(set_access_ns, std::memory_order_relaxed);
    return err;
}

int CudaVmmPool::allocate(std::size_t size, CUdeviceptr* out_ptr) {
    if (size == 0 || out_ptr == nullptr) return EINVAL;

    std::unique_lock<std::mutex> lk(pool_mtx_);
    if (!initialized_) return EIO;

    const std::size_t aligned = round_up(size, granularity_);

    // First-fit on the ordered free list. The map keys are start addresses,
    // not sizes; with the alloc rates this allocator targets a linear scan
    // is cheaper than maintaining a parallel size-sorted index.
    auto it = std::find_if(
        free_list_.begin(), free_list_.end(),
        [&](const auto& kv) { return kv.second >= aligned; });
    if (it == free_list_.end()) return ENOMEM;

    const CUdeviceptr block_base = it->first;
    const std::size_t block_size = it->second;
    free_list_.erase(it);
    if (block_size > aligned) {
        free_list_.emplace(block_base + aligned, block_size - aligned);
    }

    if (int e = ensure_backing(block_base, aligned); e != 0) {
        // Put the block back; do not partially commit on failure.
        free_list_.emplace(block_base, aligned);
        return e;
    }

    in_use_bytes_ += aligned;
    *out_ptr = block_base;

    {
        std::lock_guard<std::shared_mutex> rl(record_mtx_);
        records_.emplace(block_base, AllocRecord{block_base, aligned, size});
    }
    return 0;
}

int CudaVmmPool::free(CUdeviceptr ptr) {
    AllocRecord rec{};
    {
        std::lock_guard<std::shared_mutex> rl(record_mtx_);
        auto it = records_.find(ptr);
        if (it == records_.end()) return EINVAL;
        rec = it->second;
        records_.erase(it);
    }

    std::lock_guard<std::mutex> lk(pool_mtx_);
    if (!initialized_) return EIO;

    in_use_bytes_ -= rec.size;

    // Coalesce with neighbouring free spans.
    CUdeviceptr base = rec.base;
    std::size_t size = rec.size;

    auto next = free_list_.lower_bound(base);
    if (next != free_list_.end() && next->first == base + size) {
        size += next->second;
        free_list_.erase(next);
    }
    if (!free_list_.empty()) {
        auto prev_it = free_list_.lower_bound(base);
        if (prev_it != free_list_.begin()) {
            --prev_it;
            if (prev_it->first + prev_it->second == base) {
                base = prev_it->first;
                size += prev_it->second;
                free_list_.erase(prev_it);
            }
        }
    }
    free_list_.emplace(base, size);

    // Physical handles are NOT released on free — they stay mapped for the
    // pool's lifetime. This is what makes the allocator fast on steady-state
    // alloc/free traffic (TRT activation scratch).
    return 0;
}

int CudaVmmPool::commit(std::size_t offset, std::size_t bytes) {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    if (!initialized_) return EIO;
    if (bytes == 0) return 0;
    if (offset > reservation_size_ || bytes > reservation_size_ - offset) return EINVAL;
    const std::size_t lo = offset / granularity_ * granularity_;
    const std::size_t hi = round_up(offset + bytes, granularity_);
    return ensure_backing(reservation_base_ + lo, hi - lo);
}

CudaVmmPool::CommitStats CudaVmmPool::commit_stats() const {
    CommitStats s;
    s.granules      = stat_granules_.load(std::memory_order_relaxed);
    s.create_ns     = stat_create_ns_.load(std::memory_order_relaxed);
    s.map_ns        = stat_map_ns_.load(std::memory_order_relaxed);
    s.set_access_ns = stat_set_access_ns_.load(std::memory_order_relaxed);
    s.runs          = stat_runs_.load(std::memory_order_relaxed);
    return s;
}

bool CudaVmmPool::owns(CUdeviceptr ptr) const {
    std::shared_lock<std::shared_mutex> rl(record_mtx_);
    return records_.find(ptr) != records_.end();
}

int CudaVmmPool::release_all_handles() {
    // Caller holds pool_mtx_. A run is unmapped and released once, from its
    // first granule; every granule it covers is cleared.
    for (std::size_t i = 0; i < handles_.size(); ++i) {
        const std::size_t n = i < run_len_.size() ? run_len_[i] : 0;
        if (handles_[i] == 0 || n == 0) continue;
        const CUdeviceptr vptr = reservation_base_ + i * granularity_;
        cuMemUnmap(vptr, n * granularity_);
        cuMemRelease(handles_[i]);
        for (std::size_t k = 0; k < n && i + k < handles_.size(); ++k) handles_[i + k] = 0;
        run_len_[i] = 0;
    }
    std::fill(handles_.begin(), handles_.end(), CUmemGenericAllocationHandle{0});
    return 0;
}

void CudaVmmPool::destroy() {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    if (!initialized_) return;

    {
        std::lock_guard<std::shared_mutex> rl(record_mtx_);
        records_.clear();
    }

    release_all_handles();
    handles_.clear();
    run_len_.clear();

    if (reservation_base_ != 0 && reservation_size_ != 0) {
        cuMemAddressFree(reservation_base_, reservation_size_);
    }
    reservation_base_ = 0;
    reservation_size_ = 0;
    granularity_      = 0;
    in_use_bytes_     = 0;
    stat_granules_.store(0, std::memory_order_relaxed);
    stat_create_ns_.store(0, std::memory_order_relaxed);
    stat_map_ns_.store(0, std::memory_order_relaxed);
    stat_set_access_ns_.store(0, std::memory_order_relaxed);
    stat_runs_.store(0, std::memory_order_relaxed);
    free_list_.clear();
    initialized_ = false;
}

std::size_t CudaVmmPool::test_handle_count() const {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    return std::count_if(
        handles_.begin(), handles_.end(),
        [](CUmemGenericAllocationHandle h) { return h != 0; });
}

std::size_t CudaVmmPool::test_run_count() const {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    return std::count_if(run_len_.begin(), run_len_.end(),
                         [](std::uint32_t n) { return n != 0; });
}

std::size_t CudaVmmPool::test_free_bytes() const {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    std::size_t total = 0;
    for (const auto& kv : free_list_) total += kv.second;
    return total;
}

std::size_t CudaVmmPool::test_in_use_bytes() const {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    return in_use_bytes_;
}

}  // namespace tnd::alloc
