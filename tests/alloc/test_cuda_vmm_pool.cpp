// ---------------------------------------------------------------------------
// CudaVmmPool unit + stress tests (P2.a — DESIGN_TRT_PRELOAD_ALLOCATOR §17).
//
// All tests soft-skip when no CUDA device is reachable. The GoogleTest log
// records the skip reason so CI artifacts make the cause explicit.
// ---------------------------------------------------------------------------

#include "csrc/alloc/cuda_vmm_pool.h"

#include <cuda.h>
#include <gtest/gtest.h>

#include <atomic>
#include <thread>
#include <vector>

namespace {

bool cuda_runtime_available() {
    static bool checked = false;
    static bool ok = false;
    if (checked) return ok;
    checked = true;
    if (cuInit(0) != CUDA_SUCCESS) return false;
    int count = 0;
    if (cuDeviceGetCount(&count) != CUDA_SUCCESS) return false;
    ok = count > 0;
    return ok;
}

#define REQUIRE_CUDA() \
    do { if (!cuda_runtime_available()) GTEST_SKIP() << "no CUDA device"; } while (0)

class CudaVmmPoolTest : public ::testing::Test {
protected:
    void SetUp() override {
        REQUIRE_CUDA();
        cfg_.device        = 0;
        // 64 MiB reservation is plenty for the unit suite and small enough
        // to fit on any test runner.
        cfg_.reserve_bytes = 64ull << 20;
    }
    void TearDown() override {
        pool_.destroy();
    }

    tnd::alloc::CudaVmmPool        pool_;
    tnd::alloc::CudaVmmPool::Config cfg_{};
};

TEST_F(CudaVmmPoolTest, InitReturnsZero) {
    ASSERT_EQ(pool_.init(cfg_), 0);
    EXPECT_GE(pool_.granularity(), 1u << 16);  // ≥ 64 KiB on any supported GPU
    EXPECT_EQ(pool_.test_in_use_bytes(), 0u);
}

TEST_F(CudaVmmPoolTest, AllocFreeRoundtrip) {
    ASSERT_EQ(pool_.init(cfg_), 0);
    CUdeviceptr p = 0;
    ASSERT_EQ(pool_.allocate(1 << 20, &p), 0);
    EXPECT_NE(p, 0u);
    EXPECT_TRUE(pool_.owns(p));
    EXPECT_GE(pool_.test_in_use_bytes(), 1u << 20);

    ASSERT_EQ(pool_.free(p), 0);
    EXPECT_FALSE(pool_.owns(p));
    EXPECT_EQ(pool_.test_in_use_bytes(), 0u);
}

TEST_F(CudaVmmPoolTest, GranularityRoundingForTinyAllocs) {
    ASSERT_EQ(pool_.init(cfg_), 0);
    CUdeviceptr p = 0;
    ASSERT_EQ(pool_.allocate(/*size=*/1, &p), 0);
    // Even a 1-byte request consumes a full granularity unit internally.
    EXPECT_EQ(pool_.test_in_use_bytes(), pool_.granularity());
    pool_.free(p);
}

TEST_F(CudaVmmPoolTest, OOMOnOversize) {
    ASSERT_EQ(pool_.init(cfg_), 0);
    CUdeviceptr p = 0;
    // 128 MiB > 64 MiB reservation.
    EXPECT_EQ(pool_.allocate(128ull << 20, &p), ENOMEM);
}

TEST_F(CudaVmmPoolTest, FreeUnknownPointerRejects) {
    ASSERT_EQ(pool_.init(cfg_), 0);
    // 0xDEAD is obviously not pool-owned.
    EXPECT_EQ(pool_.free(static_cast<CUdeviceptr>(0xDEADull)), EINVAL);
}

TEST_F(CudaVmmPoolTest, CoalesceAfterFree) {
    ASSERT_EQ(pool_.init(cfg_), 0);
    const std::size_t before = pool_.test_free_bytes();

    std::vector<CUdeviceptr> ptrs(8);
    for (auto& p : ptrs) ASSERT_EQ(pool_.allocate(2ull << 20, &p), 0);
    for (auto p : ptrs)  ASSERT_EQ(pool_.free(p), 0);

    EXPECT_EQ(pool_.test_in_use_bytes(), 0u);
    EXPECT_EQ(pool_.test_free_bytes(),   before)
        << "free list must coalesce back to a single span after all frees";
}

TEST_F(CudaVmmPoolTest, DestroyReleasesPhysicalHandles) {
    ASSERT_EQ(pool_.init(cfg_), 0);
    CUdeviceptr p = 0;
    ASSERT_EQ(pool_.allocate(4ull << 20, &p), 0);
    EXPECT_GE(pool_.test_handle_count(), 1u);

    pool_.destroy();
    EXPECT_EQ(pool_.test_handle_count(), 0u);
    EXPECT_EQ(pool_.test_in_use_bytes(), 0u);
}

TEST_F(CudaVmmPoolTest, ConcurrentAllocFreeStress) {
    ASSERT_EQ(pool_.init(cfg_), 0);

    constexpr int kThreads    = 4;
    constexpr int kIterations = 256;
    std::atomic<bool> ok{true};
    std::vector<std::thread> workers;

    for (int t = 0; t < kThreads; ++t) {
        workers.emplace_back([&, t]() {
            for (int i = 0; i < kIterations; ++i) {
                CUdeviceptr p = 0;
                // Mix sizes to exercise coalescing.
                const std::size_t sz = ((t + i) % 4 + 1) * (1ull << 20);
                if (pool_.allocate(sz, &p) != 0 || p == 0) { ok = false; return; }
                if (pool_.free(p) != 0)                    { ok = false; return; }
            }
        });
    }
    for (auto& w : workers) w.join();
    EXPECT_TRUE(ok);
    EXPECT_EQ(pool_.test_in_use_bytes(), 0u);
}

// commit() backs whole granules, once each, and the backed range is device
// memory a kernel can write.
TEST_F(CudaVmmPoolTest, CommitBacksWholeGranulesOnce) {
    ASSERT_EQ(pool_.init(cfg_), 0);
    const std::size_t g = pool_.granularity();

    ASSERT_EQ(pool_.commit(g / 2, 16), 0);          // inside granule 0
    EXPECT_EQ(pool_.test_handle_count(), 1u);
    ASSERT_EQ(pool_.commit(g - 1, g + 2), 0);       // granules 0..2; 0 is backed
    EXPECT_EQ(pool_.test_handle_count(), 3u);
    ASSERT_EQ(pool_.commit(0, 3 * g), 0);           // nothing new
    EXPECT_EQ(pool_.test_handle_count(), 3u);
    EXPECT_EQ(pool_.commit(cfg_.reserve_bytes - g, 2 * g), EINVAL);
    EXPECT_EQ(pool_.test_in_use_bytes(), 0u)        // commit is not allocate
        << "commit must not touch the allocator's accounting";

    CUcontext ctx = nullptr;
    ASSERT_EQ(cuDevicePrimaryCtxRetain(&ctx, 0), CUDA_SUCCESS);
    ASSERT_EQ(cuCtxSetCurrent(ctx), CUDA_SUCCESS);
    ASSERT_EQ(cuMemsetD8(pool_.base(), 0x5a, 3 * g), CUDA_SUCCESS);
    std::vector<unsigned char> host(3 * g);
    ASSERT_EQ(cuMemcpyDtoH(host.data(), pool_.base(), host.size()), CUDA_SUCCESS);
    EXPECT_EQ(host.front(), 0x5a);
    EXPECT_EQ(host.back(), 0x5a);
    cuDevicePrimaryCtxRelease(0);
}

// One run of unbacked granules is one driver allocation
// (defect 1): a fresh 3-granule commit is one
// cuMemCreate, a later 2-granule extension a second, and a run is unmapped
// whole on destroy (cuMemUnmap cannot split a mapping).
TEST_F(CudaVmmPoolTest, CommitBacksARunAsOneAllocation) {
    ASSERT_EQ(pool_.init(cfg_), 0);
    const std::size_t g = pool_.granularity();
    ASSERT_GE(pool_.max_run_granules(), 3u) << "TND_VMM_RUN_MIB set below 3 granules";

    ASSERT_EQ(pool_.commit(0, 3 * g), 0);
    EXPECT_EQ(pool_.test_handle_count(), 3u);
    EXPECT_EQ(pool_.test_run_count(), 1u);
    ASSERT_EQ(pool_.commit(0, 5 * g), 0);           // granules 3..4 are the new run
    EXPECT_EQ(pool_.test_handle_count(), 5u);
    EXPECT_EQ(pool_.test_run_count(), 2u);
    EXPECT_EQ(pool_.commit_stats().runs, 2u);
    EXPECT_EQ(pool_.commit_stats().granules, 5u);

    pool_.destroy();
    EXPECT_EQ(pool_.test_handle_count(), 0u);
    EXPECT_EQ(pool_.test_run_count(), 0u);
}

}  // namespace
