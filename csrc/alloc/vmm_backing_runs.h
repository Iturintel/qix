// ---------------------------------------------------------------------------
// vmm_backing_runs.h -- how CudaVmmPool groups granules into driver allocations.
//
// Before 2026-11-23 every 2 MiB granule was its own cuMemCreate + cuMemMap +
// cuMemSetAccess. A DeepSeek-V4 KV pool of 160 GiB on one B300 EP rank was
// 81,860 driver allocations, mapped at 14.4 ms a granule (1,176.6 s); a later
// growth of 2,911 granules took 110.8 s at step 1. One run of unbacked
// granules is now one allocation, up to `max_run` granules, so the same pool
// is a few hundred allocations.
//
// Pure arithmetic, no CUDA: tests/test_vmm_backing_runs.cpp.
// ---------------------------------------------------------------------------

#ifndef TND_ALLOC_VMM_BACKING_RUNS_H
#define TND_ALLOC_VMM_BACKING_RUNS_H

#include <cstddef>
#include <cstdlib>
#include <vector>

namespace tnd::alloc {

/// One driver allocation: `count` granules from granule `first`.
struct BackingRun {
    std::size_t first = 0;
    std::size_t count = 0;
};

/// The default largest run: 1 GiB. A run that the driver refuses for lack of
/// memory is halved down to one granule (CudaVmmPool::ensure_backing), so the
/// cap bounds only how much one call asks for at once.
constexpr std::size_t kDefaultMaxRunBytes = std::size_t(1) << 30;

/// Granules [first, first + count) that are not backed yet, as runs of
/// consecutive granules, each at most `max_run` granules (0 is read as 1).
/// `is_backed(i)` answers for granule i. Backed granules split runs.
template <class IsBacked>
std::vector<BackingRun> plan_backing_runs(std::size_t first, std::size_t count,
                                          std::size_t max_run, IsBacked is_backed) {
    if (max_run == 0) max_run = 1;
    std::vector<BackingRun> runs;
    std::size_t i = first;
    const std::size_t end = first + count;
    while (i < end) {
        if (is_backed(i)) {
            ++i;
            continue;
        }
        BackingRun r{i, 0};
        while (i < end && r.count < max_run && !is_backed(i)) {
            ++r.count;
            ++i;
        }
        runs.push_back(r);
    }
    return runs;
}

/// The largest run in granules for a pool of `granularity`-byte granules.
/// `env_mib`: the value of TND_VMM_RUN_MIB, or null. A positive number of MiB
/// sets the cap (rounded down to whole granules, at least one); "2" on a
/// 2 MiB granule restores one allocation per granule, the rule before
/// 2026-11-23, for an A/B run. Unset, empty or not a positive number: 1 GiB.
inline std::size_t vmm_max_run_granules(std::size_t granularity, const char* env_mib) {
    if (granularity == 0) return 1;
    std::size_t bytes = kDefaultMaxRunBytes;
    if (env_mib != nullptr && *env_mib >= '0' && *env_mib <= '9') {  // no sign, no space
        char* end = nullptr;
        const unsigned long long v = std::strtoull(env_mib, &end, 10);
        if (end != env_mib && *end == '\0' && v > 0) bytes = std::size_t(v) << 20;
    }
    const std::size_t n = bytes / granularity;
    return n == 0 ? 1 : n;
}

/// The run size to ask for after the driver refused `n` granules for lack of
/// memory: half, at least one. Returns 0 when `n` is already one granule
/// (nothing smaller to try).
inline std::size_t vmm_run_after_oom(std::size_t n) {
    return n <= 1 ? 0 : n / 2;
}

}  // namespace tnd::alloc

#endif  // TND_ALLOC_VMM_BACKING_RUNS_H
