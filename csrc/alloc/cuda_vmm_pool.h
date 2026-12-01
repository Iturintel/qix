// ---------------------------------------------------------------------------
// CudaVmmPool — per-device CUDA VMM-backed allocator.
//
// Reserves a contiguous virtual address range on a CUDA device via
// cuMemAddressReserve. Physical memory is created lazily via cuMemCreate and
// mapped into the reservation with cuMemMap + cuMemSetAccess, in whole
// granules (cuMemGetAllocationGranularity, 2 MiB). One run of consecutive
// unbacked granules is one driver allocation, up to 1 GiB (vmm_backing_runs.h);
// before 2026-11-23 each granule was its own. Free list with coalescing tracks
// the virtual range; physical handles are cached and released only on
// destroy().
//
// Thread-safe. Lock granularity:
//   * std::mutex for the free list / handle cache (alloc/free path).
//   * std::shared_mutex for the AllocRecord map (reader-heavy hook lookups).
//
// See specs/DESIGN_TRT_PRELOAD_ALLOCATOR.md §4 for the design rationale.
//
// This file is built only when TND_HAS_CUDA=ON. On non-CUDA builds the
// whole csrc/alloc target is skipped (csrc/alloc/CMakeLists.txt returns
// early).
// ---------------------------------------------------------------------------

#ifndef TND_ALLOC_CUDA_VMM_POOL_H
#define TND_ALLOC_CUDA_VMM_POOL_H

#include <cuda.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>
#include <vector>

namespace tnd::alloc {

struct AllocRecord {
    CUdeviceptr base = 0;        // start of the user-visible allocation
    std::size_t size = 0;        // rounded-up size (granularity multiple)
    std::size_t user_size = 0;   // size the caller asked for
};

class CudaVmmPool {
public:
    struct Config {
        int device = 0;
        std::size_t reserve_bytes = 0;       // 0 → auto (0.85 * cuMemGetInfo.free)
        std::size_t address_alignment = 0;   // 0 → granularity
    };

    CudaVmmPool() = default;
    ~CudaVmmPool();

    CudaVmmPool(const CudaVmmPool&) = delete;
    CudaVmmPool& operator=(const CudaVmmPool&) = delete;

    /// Initialize the pool. Idempotent. Returns 0 on success, errno on failure.
    /// EOPNOTSUPP — VMM not supported on this device.
    /// ENOMEM     — cuMemAddressReserve failed.
    /// EINVAL     — bad config.
    int init(const Config& cfg);

    /// Allocate `size` bytes. Returns 0 on success, ENOMEM if no virtual range
    /// fits or if physical mapping fails, EINVAL if size==0.
    int allocate(std::size_t size, CUdeviceptr* out_ptr);

    /// Free a pointer previously returned by allocate(). Returns 0 on success,
    /// EINVAL if the pointer is unknown to this pool.
    int free(CUdeviceptr ptr);

    /// Check whether `ptr` is owned by this pool.
    bool owns(CUdeviceptr ptr) const;

    /// Back [base() + offset, base() + offset + bytes) with physical memory,
    /// rounded out to whole granules; granules already backed stay as they
    /// are. For a reservation used as one fixed-address array that grows in
    /// place (the KV arenas, tnd_vmm_arena_*), never mixed with allocate().
    /// 0 on success, EINVAL past the reservation, ENOMEM when the device is
    /// out of memory (granules backed before the failure stay backed).
    int commit(std::size_t offset, std::size_t bytes);

    /// Time the driver calls that back granules have taken, summed over this
    /// pool since init(). allocate() and commit() both back granules, so both
    /// count. Each run of granules (`runs`) is one cuMemCreate, one cuMemMap
    /// and one cuMemSetAccess; the three *_ns fields are the wall time of each
    /// call (std::chrono::steady_clock), so slow driver mapping shows up as
    /// (create_ns + map_ns + set_access_ns) / granules. A call that fails
    /// adds its own time but its granules are not counted.
    struct CommitStats {
        std::uint64_t granules      = 0;
        std::uint64_t create_ns     = 0;
        std::uint64_t map_ns        = 0;
        std::uint64_t set_access_ns = 0;
        std::uint64_t runs          = 0;   // driver allocations made
    };

    /// Totals so far. Takes no lock, so it does not wait for a commit() that
    /// is still running; the fields may then lag by that call's granules.
    CommitStats commit_stats() const;

    /// Start of the reservation (0 before init()).
    CUdeviceptr base() const { return reservation_base_; }

    /// Release every physical handle and the address reservation. After
    /// destroy() returns, the pool is back to uninitialized state and can be
    /// re-init()ed.
    void destroy();

    // Test hooks — used by tests/alloc/ to inspect internal state without
    // exposing private members. Do not call from production code.
    /// Granules backed (each run's handle is recorded on every granule it covers).
    std::size_t test_handle_count() const;
    /// Driver allocations live: runs of granules, each one cuMemCreate.
    std::size_t test_run_count() const;
    /// The largest run, in granules (TND_VMM_RUN_MIB, default 1 GiB).
    std::size_t max_run_granules() const { return max_run_granules_; }
    std::size_t test_free_bytes() const;
    std::size_t test_in_use_bytes() const;
    std::size_t granularity() const { return granularity_; }

private:
    // The pool tracks two parallel structures over the same address range:
    //   free_list_  — coalesced free spans, keyed by their start address.
    //   records_    — outstanding allocations, keyed by the user pointer.
    // Physical runs created via cuMemCreate are cached in handles_ indexed by
    // their granularity-aligned virtual offset; they are kept mapped (cuMemMap
    // + cuMemSetAccess) for the pool's lifetime to amortize creation cost
    // across alloc/free cycles.

    struct FreeSpan {
        CUdeviceptr base;
        std::size_t size;
    };

    int   ensure_backing(CUdeviceptr aligned_base, std::size_t aligned_size);
    int   release_all_handles();
    int   reserve_address_range(std::size_t bytes);

    static std::size_t round_up(std::size_t v, std::size_t mul) {
        return (v + mul - 1u) / mul * mul;
    }

    mutable std::mutex pool_mtx_;
    mutable std::shared_mutex record_mtx_;

    Config cfg_{};
    bool   initialized_ = false;
    CUdeviceptr  reservation_base_ = 0;
    std::size_t  reservation_size_ = 0;
    std::size_t  granularity_ = 0;
    std::size_t  in_use_bytes_ = 0;

    // Free list — std::map keyed on base address keeps iteration ordered for
    // coalescing. Splay tree / interval tree is overkill at the alloc rates
    // a typical TRT inference run produces (low thousands per second peak).
    std::map<CUdeviceptr, std::size_t> free_list_;

    // AllocRecord map. shared_mutex because hook dispatchers do a contains()
    // on every free/owns query.
    std::unordered_map<CUdeviceptr, AllocRecord> records_;

    // Physical handle cache. handles_[offset / granularity] holds the
    // CUmemGenericAllocationHandle of the run that backs that granule (the
    // same handle on every granule of a run). 0 means "not yet backed" —
    // ensure_backing() materializes lazily. run_len_[i] is the run's length
    // in granules on its first granule, 0 elsewhere: a run is unmapped and
    // released as a whole (cuMemUnmap cannot split a mapping).
    std::vector<CUmemGenericAllocationHandle> handles_;
    std::vector<std::uint32_t> run_len_;
    std::size_t max_run_granules_ = 1;

    // Driver time of ensure_backing(), see CommitStats. Written under
    // pool_mtx_ once per ensure_backing() call; atomic so commit_stats() can
    // read without taking pool_mtx_.
    std::atomic<std::uint64_t> stat_granules_{0};
    std::atomic<std::uint64_t> stat_create_ns_{0};
    std::atomic<std::uint64_t> stat_map_ns_{0};
    std::atomic<std::uint64_t> stat_set_access_ns_{0};
    std::atomic<std::uint64_t> stat_runs_{0};
};

}  // namespace tnd::alloc

#endif  // TND_ALLOC_CUDA_VMM_POOL_H
