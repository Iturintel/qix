// CudaVmmPool's run planning (csrc/alloc/vmm_backing_runs.h), on the CPU.
// One driver
// allocation per run of unbacked granules instead of one per 2 MiB granule.

#include "csrc/alloc/vmm_backing_runs.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <vector>

using tnd::alloc::BackingRun;
using tnd::alloc::plan_backing_runs;
using tnd::alloc::vmm_max_run_granules;
using tnd::alloc::vmm_run_after_oom;

namespace {

constexpr std::size_t kMiB = std::size_t(1) << 20;
constexpr std::size_t kGran = 2 * kMiB;  // the granule on every GPU the engine runs on

std::size_t covered(const std::vector<BackingRun>& runs) {
    std::size_t n = 0;
    for (const auto& r : runs) n += r.count;
    return n;
}

}  // namespace

// The EP rank's pool on 4x B300: 81,860 granules (160 GiB) that were 81,860
// cuMemCreate calls. In one commit they are now 160 runs of 1 GiB at most.
TEST(VmmBackingRuns, AFreshRangeIsOneAllocationPerGiB) {
    const std::size_t count = 81860;
    const std::size_t max_run = vmm_max_run_granules(kGran, nullptr);
    ASSERT_EQ(max_run, 512u);
    const auto runs = plan_backing_runs(0, count, max_run, [](std::size_t) { return false; });
    EXPECT_EQ(runs.size(), (count + max_run - 1) / max_run);
    EXPECT_EQ(covered(runs), count);
    for (const auto& r : runs) EXPECT_LE(r.count, max_run);
    EXPECT_EQ(runs.front().first, 0u);
    EXPECT_EQ(runs.back().first + runs.back().count, count);
}

// Granules already backed (a slab's first granule shared with its neighbour, or
// an earlier commit) split runs and are never backed twice.
TEST(VmmBackingRuns, BackedGranulesSplitRunsAndAreSkipped) {
    std::vector<bool> backed(20, false);
    backed[0] = backed[5] = backed[6] = backed[19] = true;
    const auto runs = plan_backing_runs(0, 20, 512, [&](std::size_t i) { return bool(backed[i]); });
    ASSERT_EQ(runs.size(), 2u);
    EXPECT_EQ(runs[0].first, 1u);
    EXPECT_EQ(runs[0].count, 4u);
    EXPECT_EQ(runs[1].first, 7u);
    EXPECT_EQ(runs[1].count, 12u);
    // Boundary: everything backed, and an empty range: no driver call at all.
    EXPECT_TRUE(plan_backing_runs(0, 20, 512, [](std::size_t) { return true; }).empty());
    EXPECT_TRUE(plan_backing_runs(7, 0, 512, [](std::size_t) { return false; }).empty());
    // A range that starts past granule 0 keeps its own offsets.
    const auto mid = plan_backing_runs(100, 3, 2, [](std::size_t) { return false; });
    ASSERT_EQ(mid.size(), 2u);
    EXPECT_EQ(mid[0].first, 100u);
    EXPECT_EQ(mid[1].first, 102u);
    EXPECT_EQ(mid[1].count, 1u);
}

// TND_VMM_RUN_MIB: "2" on a 2 MiB granule is the old one-granule rule (the A/B
// arm); anything that is not a positive number of MiB keeps the 1 GiB default.
TEST(VmmBackingRuns, TheRunCapComesFromTheEnvironment) {
    EXPECT_EQ(vmm_max_run_granules(kGran, nullptr), 512u);
    EXPECT_EQ(vmm_max_run_granules(kGran, ""), 512u);
    EXPECT_EQ(vmm_max_run_granules(kGran, "2"), 1u);
    EXPECT_EQ(vmm_max_run_granules(kGran, "1"), 1u) << "below one granule is one granule";
    EXPECT_EQ(vmm_max_run_granules(kGran, "256"), 128u);
    EXPECT_EQ(vmm_max_run_granules(kGran, "0"), 512u);
    EXPECT_EQ(vmm_max_run_granules(kGran, "-4"), 512u);
    EXPECT_EQ(vmm_max_run_granules(kGran, "12x"), 512u);
    EXPECT_EQ(vmm_max_run_granules(0, nullptr), 1u);
    // max_run 0 is read as one granule, never an endless loop.
    EXPECT_EQ(plan_backing_runs(0, 3, 0, [](std::size_t) { return false; }).size(), 3u);
}

// A run the driver refuses for lack of memory is retried at half its size down
// to one granule, so a nearly full device still backs every granule that fits.
TEST(VmmBackingRuns, OutOfMemoryHalvesDownToOneGranule) {
    std::size_t n = 512;
    std::vector<std::size_t> asked;
    while (n != 0) {
        asked.push_back(n);
        n = vmm_run_after_oom(n);
    }
    EXPECT_EQ(asked, (std::vector<std::size_t>{512, 256, 128, 64, 32, 16, 8, 4, 2, 1}));
    EXPECT_EQ(vmm_run_after_oom(1), 0u);
    EXPECT_EQ(vmm_run_after_oom(0), 0u);
    EXPECT_EQ(vmm_run_after_oom(3), 1u);
}
