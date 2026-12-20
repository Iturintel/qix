// ---------------------------------------------------------------------------
// libtnd_alloc.so C-ABI contract tests (P2.a).
//
// Mirrors the contract documented in csrc/alloc/tnd_alloc_c_api.h and the
// spec at specs/DESIGN_TRT_PRELOAD_ALLOCATOR.md §15.
// ---------------------------------------------------------------------------

#include "csrc/alloc/tnd_alloc_c_api.h"

#include <cuda.h>
#include <gtest/gtest.h>

#include <cerrno>
#include <cstring>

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

class TndAllocCApiTest : public ::testing::Test {
protected:
    void SetUp() override {
        REQUIRE_CUDA();
        ASSERT_EQ(tnd_alloc_init(), 0);
    }
    void TearDown() override {
        tnd_alloc_destroy_device(0);
    }
};

TEST_F(TndAllocCApiTest, InitIsIdempotent) {
    EXPECT_EQ(tnd_alloc_init(), 0);
    EXPECT_EQ(tnd_alloc_init(), 0);
    EXPECT_EQ(tnd_alloc_init(), 0);
}

TEST_F(TndAllocCApiTest, AllocFreeRoundtrip) {
    void* p = nullptr;
    ASSERT_EQ(tnd_alloc_gpu_on(0, &p, 1 << 20), 0);
    EXPECT_NE(p, nullptr);
    int dev = -42;
    EXPECT_EQ(tnd_alloc_owns_ptr(p, &dev), 0);
    EXPECT_EQ(dev, 0);
    EXPECT_EQ(tnd_alloc_free_gpu_on(0, p), 0);
    EXPECT_EQ(tnd_alloc_owns_ptr(p, nullptr), EINVAL);
}

TEST_F(TndAllocCApiTest, FreeWithDeviceMinusOneResolves) {
    void* p = nullptr;
    ASSERT_EQ(tnd_alloc_gpu_on(0, &p, 4 << 20), 0);
    EXPECT_EQ(tnd_alloc_free_gpu_on(/*device=*/-1, p), 0);
}

TEST_F(TndAllocCApiTest, FreeUnknownReturnsEINVAL) {
    EXPECT_EQ(tnd_alloc_free_gpu_on(0, reinterpret_cast<void*>(0xDEADul)), EINVAL);
    EXPECT_EQ(tnd_alloc_free_gpu_on(-1, reinterpret_cast<void*>(0xDEADul)), EINVAL);
}

TEST_F(TndAllocCApiTest, RejectZeroSize) {
    void* p = nullptr;
    EXPECT_EQ(tnd_alloc_gpu_on(0, &p, 0), EINVAL);
}

TEST_F(TndAllocCApiTest, OwnsRejectsNonPoolPointer) {
    int dev = -1;
    EXPECT_EQ(tnd_alloc_owns_ptr(reinterpret_cast<void*>(0xBEEFul), &dev), EINVAL);
}

TEST_F(TndAllocCApiTest, DestroyDeviceIsIdempotent) {
    void* p = nullptr;
    ASSERT_EQ(tnd_alloc_gpu_on(0, &p, 1 << 20), 0);
    tnd_alloc_destroy_device(0);
    tnd_alloc_destroy_device(0);  // second call must not crash
    EXPECT_EQ(tnd_alloc_test_handle_count(0), 0u);
}

TEST_F(TndAllocCApiTest, HostAllocFree) {
    void* h = nullptr;
    int rc = tnd_alloc_host(&h, 1 << 16, 0);
    if (rc == ENOMEM) GTEST_SKIP() << "host allocator out of memory";
    ASSERT_EQ(rc, 0);
    EXPECT_NE(h, nullptr);
    EXPECT_EQ(tnd_alloc_free_host(h), 0);
    EXPECT_EQ(tnd_alloc_free_host(h), EINVAL);  // double-free rejected
}

// the default pool size reads the device's free memory, and pinned
// host memory needs a context. Both used to fail with EIO when no context was
// current (CUDA_ERROR_INVALID_CONTEXT). Clear the thread's context first, so
// the test does not depend on what an earlier test left current.
TEST(TndAllocNoContextTest, DefaultReserveAndHostAllocNeedNoCurrentContext) {
    REQUIRE_CUDA();
    ASSERT_EQ(cuCtxSetCurrent(nullptr), CUDA_SUCCESS);
    ASSERT_EQ(tnd_alloc_init(), 0);
    tnd_alloc_destroy_device(0);
    void* p = nullptr;
    EXPECT_EQ(tnd_alloc_gpu_on(0, &p, 1 << 20), 0);
    EXPECT_EQ(tnd_alloc_free_gpu_on(0, p), 0);
    tnd_alloc_destroy_device(0);
    ASSERT_EQ(cuCtxSetCurrent(nullptr), CUDA_SUCCESS);
    void* h = nullptr;
    EXPECT_EQ(tnd_alloc_host(&h, 1 << 16, 0), 0);
    EXPECT_EQ(tnd_alloc_free_host(h), 0);
    // A released primary context left current (what test_cuda_vmm_pool.cpp's
    // context test does) is as unusable as none.
    CUcontext ctx = nullptr;
    ASSERT_EQ(cuDevicePrimaryCtxRetain(&ctx, 0), CUDA_SUCCESS);
    ASSERT_EQ(cuCtxSetCurrent(ctx), CUDA_SUCCESS);
    cuDevicePrimaryCtxRelease(0);
    cuDevicePrimaryCtxRelease(0);  // the retain tnd_alloc_host kept above
    h = nullptr;
    EXPECT_EQ(tnd_alloc_host(&h, 1 << 16, 0), 0);
    EXPECT_EQ(tnd_alloc_free_host(h), 0);
}

// Growable arrays: reserve, map in place, release.
TEST_F(TndAllocCApiTest, ArenaReserveCommitRelease) {
    void* base = nullptr;
    size_t g = 0;
    ASSERT_EQ(tnd_vmm_arena_reserve(0, 8ull << 20, &base, &g), 0);
    ASSERT_NE(base, nullptr);
    ASSERT_GT(g, 0u);
    const size_t size = ((8ull << 20) + g - 1) / g * g;

    EXPECT_EQ(tnd_vmm_arena_commit(base, 0, g), 0);
    EXPECT_EQ(tnd_vmm_arena_commit(base, g / 2, g), 0);       // one granule new
    EXPECT_EQ(tnd_vmm_arena_commit(base, size - g, 2 * g), EINVAL);
    int not_an_arena = 0;
    EXPECT_EQ(tnd_vmm_arena_commit(&not_an_arena, 0, g), EINVAL);
    // The arena is not one of the per-device pools.
    EXPECT_EQ(tnd_alloc_owns_ptr(base, nullptr), EINVAL);

    tnd_vmm_arena_release(base);
    EXPECT_EQ(tnd_vmm_arena_commit(base, 0, g), EINVAL);
    tnd_vmm_arena_release(base);  // unknown now: no-op
}

TEST_F(TndAllocCApiTest, ArenaRejectsBadArguments) {
    void* base = nullptr;
    EXPECT_EQ(tnd_vmm_arena_reserve(0, 0, &base, nullptr), EINVAL);
    EXPECT_EQ(tnd_vmm_arena_reserve(0, 1 << 20, nullptr, nullptr), EINVAL);
}

}  // namespace
