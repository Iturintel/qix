// Vendor-free tests for the registration-pool logic (plan Part A, behaviour
// step 4 — verification section "Test 3 — Registration pool logic (CPU, mock
// RegistrationSeam — no real ibv_reg_mr, no CUDA)").
//
// This TU links `tnd_paged_core` only (via tnd_paged_core_tests) and injects a
// mock RegistrationSeam, so it genuinely builds and runs under
// `-DTND_DISABLE_CUDA=ON -DTND_BUILD_TESTS=ON` with no GPU, no NIC and no
// libibverbs. tnd_paged_core_tests links NO pybind11/Python (verified in
// CMakeLists.txt), so the DLPack-capsule half of the ownership contract
// (OwningDlPackLease) cannot be exercised here — its real-capsule behaviour is
// covered in tnd_distributed_native_tests. What is exercised here is the
// ownership EFFECT the pool depends on, through `BackingLease`: keep the bytes
// alive, release() (never free) on a failed deregistration, and destroy (free)
// only on a clean teardown.
#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <utility>

#include "csrc/distributed/registration_pool_logic.h"

namespace tnd {
namespace distributed {
namespace {

using TeardownResult = GpuKvRegistrationPool::TeardownResult;

// ---- mock vendor seam ------------------------------------------------------
struct MockPd {
  int reg_calls = 0;
  int dereg_calls = 0;
  int reg_rc = 0;   // nonzero -> mock registration failure
  int dereg_rc = 0; // nonzero -> mock ibv_dereg_mr failure
  void *last_mr = nullptr;
  void *deregistered_mr = nullptr;
};

// Single-threaded test process: the seam's RegFn gets `pd`, but DeregFn's
// signature takes only the opaque MR handle, so the mock resolves the counters
// through this active-mock pointer.
MockPd *g_mock = nullptr;

int mock_reg(void *pd, void *ptr, uint64_t bytes, uint32_t *out_lkey,
             uint32_t *out_rkey) {
  (void)pd;
  (void)ptr;
  if (g_mock == nullptr) {
    return -1;
  }
  ++g_mock->reg_calls;
  if (g_mock->reg_rc != 0) {
    return g_mock->reg_rc;
  }
  g_mock->last_mr = reinterpret_cast<void *>(
      static_cast<uintptr_t>(0xAB0000u + g_mock->reg_calls));
  *out_lkey = 0x1100u + static_cast<uint32_t>(g_mock->reg_calls);
  *out_rkey = 0x2200u + static_cast<uint32_t>(g_mock->reg_calls);
  (void)bytes;
  return 0;
}

void *mock_export_mr(void *pd) {
  (void)pd;
  return g_mock != nullptr ? g_mock->last_mr : nullptr;
}

int mock_dereg(void *mr_handle) {
  if (g_mock == nullptr) {
    return -1;
  }
  ++g_mock->dereg_calls;
  g_mock->deregistered_mr = mr_handle;
  return g_mock->dereg_rc;
}

int g_release_backing_calls = 0;

void mock_release_backing(void *owner_ctx) {
  ++g_release_backing_calls;
  if (owner_ctx != nullptr) {
    ++*static_cast<int *>(owner_ctx);
  }
}

// ---- mock backing lease ----------------------------------------------------
// Mirrors the OwningDlPackLease contract the pool relies on: release() detaches
// without freeing; destruction is what frees. `live_` makes both observable.
class MockLease final : public BackingLease {
public:
  MockLease(void *ptr, uint64_t bytes) : ptr_(ptr), bytes_(bytes) {
    live_.fetch_add(1, std::memory_order_relaxed);
  }
  ~MockLease() override { live_.fetch_sub(1, std::memory_order_relaxed); }

  void *data_ptr() const noexcept override { return ptr_; }
  uint64_t total_bytes() const noexcept override { return bytes_; }
  bool is_valid() const noexcept override { return valid_; }
  void release() noexcept override {
    valid_ = false;
    ++release_calls_;
  }

  int release_calls() const noexcept { return release_calls_; }

  static int live() noexcept { return live_.load(std::memory_order_relaxed); }

private:
  void *ptr_;
  uint64_t bytes_;
  bool valid_ = true;
  int release_calls_ = 0;
  static std::atomic<int> live_;
};

std::atomic<int> MockLease::live_{0};

// A distinct, never-dereferenced fake allocation base per slot.
void *fake_alloc(uintptr_t slot) {
  return reinterpret_cast<void *>(static_cast<uintptr_t>(0x4000000000ULL) +
                                  slot * 0x10000000ULL);
}

std::shared_ptr<RdmaProtectionDomain> no_pd() { return nullptr; }

class RegistrationPoolLogicTest : public ::testing::Test {
protected:
  void SetUp() override {
    mock_ = MockPd{};
    g_mock = &mock_;
    g_release_backing_calls = 0;
  }
  void TearDown() override { g_mock = nullptr; }

  RegistrationSeam seam() {
    RegistrationSeam s;
    s.pd = &mock_;
    s.reg = &mock_reg;
    s.dereg = &mock_dereg;
    s.export_mr_handle = &mock_export_mr;
    return s;
  }

  MockPd mock_;
};

// ---- sge / descriptor slicing ---------------------------------------------

TEST_F(RegistrationPoolLogicTest, LocalSgeCoversSliceAndRejectsOutOfRange) {
  auto lease = std::make_unique<MockLease>(fake_alloc(1), 4096);
  auto pool =
      GpuKvRegistrationPool::create(no_pd(), std::move(lease), 0, 4096, seam());
  ASSERT_NE(pool, nullptr);
  EXPECT_GT(pool->lkey(), 0u);
  EXPECT_EQ(pool->total_bytes(), 4096u);

  const SgeDescriptor sge = pool->get_local_sge(0, 1024);
  EXPECT_EQ(sge.addr, reinterpret_cast<uintptr_t>(pool->base_ptr()));
  EXPECT_EQ(sge.length, 1024u);
  EXPECT_EQ(sge.lkey, pool->lkey());

  const SgeDescriptor tail =
      pool->get_local_sge(1024, 3072); // ends exactly at the end
  EXPECT_EQ(tail.addr, reinterpret_cast<uintptr_t>(pool->base_ptr()) + 1024);
  EXPECT_EQ(tail.length, 3072u);

  EXPECT_THROW(pool->get_local_sge(4096, 1), std::out_of_range);
  EXPECT_THROW(pool->get_local_sge(0, 4097), std::out_of_range);
  EXPECT_THROW(pool->get_local_sge(0, 0), std::out_of_range);
  EXPECT_THROW(pool->get_local_sge(UINT64_MAX, 1), std::out_of_range);
}

TEST_F(RegistrationPoolLogicTest,
       SgeRejectsSlicesWiderThanTheUint32LengthField) {
  const uint64_t six_gib = 6ULL * 1024 * 1024 * 1024;
  auto lease = std::make_unique<MockLease>(fake_alloc(2), six_gib);
  auto pool = GpuKvRegistrationPool::create(no_pd(), std::move(lease), 0,
                                            six_gib, seam());
  // A >4 GiB slice cannot be described by one ibv_sge: refuse instead of
  // narrowing the length into the uint32 field.
  EXPECT_THROW(pool->get_local_sge(0, six_gib), std::out_of_range);
  EXPECT_THROW(pool->get_local_sge(0, static_cast<uint64_t>(UINT32_MAX) + 1),
               std::out_of_range);
  EXPECT_NO_THROW(pool->get_local_sge(0, UINT32_MAX));
}

TEST_F(RegistrationPoolLogicTest,
       RegistrationHonoursOffsetInsideTheAllocation) {
  auto lease = std::make_unique<MockLease>(fake_alloc(3), 8192);
  auto pool = GpuKvRegistrationPool::create(no_pd(), std::move(lease), 1024,
                                            2048, seam());
  EXPECT_EQ(pool->total_bytes(), 2048u);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(pool->base_ptr()),
            reinterpret_cast<uintptr_t>(fake_alloc(3)) + 1024);
  EXPECT_THROW(pool->get_local_sge(2048, 1), std::out_of_range);
}

TEST_F(RegistrationPoolLogicTest, RemoteDescriptorKeepsUint64Length) {
  // 6 GiB pool row: a uint32 length would narrow 6442450944 to 2147483648.
  const uint64_t six_gib = 6ULL * 1024 * 1024 * 1024;
  auto lease = std::make_unique<MockLease>(fake_alloc(4), six_gib);
  auto pool = GpuKvRegistrationPool::create(no_pd(), std::move(lease), 0,
                                            six_gib, seam());
  const RemoteBlockDescriptor desc = pool->get_remote_descriptor(0, six_gib);
  EXPECT_EQ(desc.length, six_gib);
  EXPECT_EQ(desc.length, 6442450944ULL);
  EXPECT_NE(desc.length, static_cast<uint64_t>(static_cast<uint32_t>(six_gib)));
  EXPECT_EQ(desc.rkey, pool->rkey());
  EXPECT_EQ(desc.remote_vaddr, reinterpret_cast<uintptr_t>(pool->base_ptr()));
  EXPECT_THROW(pool->get_remote_descriptor(six_gib, 1), std::out_of_range);
  EXPECT_THROW(pool->get_remote_descriptor(0, 0), std::out_of_range);
}

TEST_F(RegistrationPoolLogicTest,
       RemoteDescriptorCarriesUint64MaxWithoutTruncation) {
  // A mock lease can describe a range larger than any real allocation; the
  // point is that nothing on this path narrows a uint64 length.
  auto lease = std::make_unique<MockLease>(fake_alloc(5), UINT64_MAX);
  auto pool = GpuKvRegistrationPool::create(no_pd(), std::move(lease), 0,
                                            UINT64_MAX, seam());
  const RemoteBlockDescriptor desc = pool->get_remote_descriptor(0, UINT64_MAX);
  EXPECT_EQ(desc.length, UINT64_MAX);
}

// ---- op leases -------------------------------------------------------------

TEST_F(RegistrationPoolLogicTest, OpLeaseBlocksTeardownAndIsNonblocking) {
  auto lease = std::make_unique<MockLease>(fake_alloc(6), 4096);
  auto pool =
      GpuKvRegistrationPool::create(no_pd(), std::move(lease), 0, 4096, seam());

  // Ops are leased against a sealed MR set.
  EXPECT_THROW(pool->acquire_op(), std::runtime_error);
  pool->seal();

  {
    OpLease op = pool->acquire_op();
    EXPECT_TRUE(op.holds_claim());
    // NONBLOCKING: no wait, no dereg, just the verdict.
    EXPECT_EQ(pool->teardown(), TeardownResult::kOpsOutstanding);
    EXPECT_EQ(mock_.dereg_calls, 0);
  }

  EXPECT_EQ(pool->teardown(), TeardownResult::kOk);
  EXPECT_EQ(mock_.dereg_calls, 1);
  EXPECT_EQ(mock_.deregistered_mr, mock_.last_mr);
  // Idempotent: a second close does not deregister twice.
  EXPECT_EQ(pool->teardown(), TeardownResult::kOk);
  EXPECT_EQ(mock_.dereg_calls, 1);
}

TEST_F(RegistrationPoolLogicTest, MovedOpLeaseKeepsTheClaim) {
  auto lease = std::make_unique<MockLease>(fake_alloc(7), 4096);
  auto pool =
      GpuKvRegistrationPool::create(no_pd(), std::move(lease), 0, 4096, seam());
  pool->seal();
  {
    OpLease first = pool->acquire_op();
    OpLease second = std::move(first);
    EXPECT_FALSE(first.holds_claim());
    EXPECT_TRUE(second.holds_claim());
    EXPECT_EQ(pool->teardown(), TeardownResult::kOpsOutstanding);
  }
  EXPECT_EQ(pool->teardown(), TeardownResult::kOk);
  EXPECT_EQ(mock_.dereg_calls, 1);
}

// ---- kDeregFailed quarantine ----------------------------------------------

TEST_F(RegistrationPoolLogicTest, DeregFailureQuarantinesMrLeaseAndPd) {
  // Observable PD ownership: a shared_ptr with a null stored pointer but a real
  // deleter — the deleter runs exactly when the last reference drops, which is
  // what "the PD is not freed" means.
  auto pd_frees = std::make_shared<int>(0);
  std::shared_ptr<RdmaProtectionDomain> pd(
      static_cast<RdmaProtectionDomain *>(nullptr),
      [pd_frees](RdmaProtectionDomain *) { ++*pd_frees; });

  auto lease = std::make_unique<MockLease>(fake_alloc(8), 4096);
  auto pool =
      GpuKvRegistrationPool::create(pd, std::move(lease), 0, 4096, seam());
  ASSERT_NE(pool, nullptr);
  const int leases_before = MockLease::live();
  EXPECT_EQ(*pd_frees, 0);

  mock_.dereg_rc = 16; // EBUSY
  EXPECT_EQ(pool->teardown(), TeardownResult::kDeregFailed);
  EXPECT_TRUE(pool->is_quarantined());
  EXPECT_EQ(mock_.dereg_calls, 1);

  // The lease was release()d, NOT freed: no deleter/backing release happened
  // and the lease object is still owned by the process-lifetime quarantine.
  EXPECT_EQ(MockLease::live(), leases_before);
  // The PD is retained, not released.
  EXPECT_EQ(*pd_frees, 0);
  // Repeated closes report the same terminal verdict, and never re-deregister.
  EXPECT_EQ(pool->teardown(), TeardownResult::kDeregFailed);
  EXPECT_EQ(mock_.dereg_calls, 1);

  // Destroying the pool is a no-op for the quarantined registration: the MR is
  // still held, the backing is still not freed, the PD is still retained.
  pool.reset();
  EXPECT_EQ(MockLease::live(), leases_before);
  EXPECT_EQ(*pd_frees, 0);
  EXPECT_EQ(mock_.dereg_calls, 1);

  // Sever the quarantine's PD reference so the process-exit deleter cannot
  // observe the shared counter after this test's locals die. In the mock the
  // quarantine is process-lifetime by design (nothing can safely deregister the
  // MR), so this is purely to keep the fixture hermetic.
  pd.reset();
}

TEST_F(RegistrationPoolLogicTest,
       CleanTeardownReleasesTheLeaseAndThePdExactlyOnce) {
  auto pd_frees = std::make_shared<int>(0);
  std::shared_ptr<RdmaProtectionDomain> pd(
      static_cast<RdmaProtectionDomain *>(nullptr),
      [pd_frees](RdmaProtectionDomain *) { ++*pd_frees; });
  const int leases_before = MockLease::live();
  auto lease = std::make_unique<MockLease>(fake_alloc(9), 4096);
  auto pool =
      GpuKvRegistrationPool::create(pd, std::move(lease), 0, 4096, seam());
  EXPECT_EQ(MockLease::live(), leases_before + 1);

  EXPECT_EQ(pool->teardown(), TeardownResult::kOk);
  EXPECT_EQ(mock_.dereg_calls, 1);
  // The backing lease is destroyed by the pool on a clean close (for the DLPack
  // path this is where the exporter's deleter runs and frees the tensor).
  EXPECT_EQ(MockLease::live(), leases_before);
  // The pool dropped its PD reference; the test still holds one, so the PD is
  // freed exactly when the last reference goes.
  EXPECT_EQ(*pd_frees, 0);
  pd.reset();
  EXPECT_EQ(*pd_frees, 1);
  pool.reset();
  EXPECT_EQ(*pd_frees, 1); // no double release
}

// ---- external-owner variant ------------------------------------------------

TEST_F(RegistrationPoolLogicTest,
       ExternalOwnerReleaseCallbackRunsOnlyOnCleanTeardown) {
  int ctx_counter = 0;
  auto pool = GpuKvRegistrationPool::create(no_pd(), fake_alloc(10), 1u << 20,
                                            0, 1u << 20, &ctx_counter,
                                            &mock_release_backing, seam());
  EXPECT_EQ(pool->total_bytes(), 1u << 20);
  EXPECT_EQ(pool->base_ptr(), fake_alloc(10));

  EXPECT_EQ(pool->teardown(), TeardownResult::kOk);
  EXPECT_EQ(g_release_backing_calls, 1);
  EXPECT_EQ(ctx_counter, 1);

  // Failed deregistration must NOT release the owner's backing.
  int other_counter = 0;
  mock_.dereg_rc = 16;
  auto doomed = GpuKvRegistrationPool::create(no_pd(), fake_alloc(11), 4096, 0,
                                              4096, &other_counter,
                                              &mock_release_backing, seam());
  EXPECT_EQ(doomed->teardown(), TeardownResult::kDeregFailed);
  EXPECT_TRUE(doomed->is_quarantined());
  EXPECT_EQ(other_counter, 0);
}

TEST_F(RegistrationPoolLogicTest, ExternalOwnerNullPointerIsRejected) {
  EXPECT_THROW(GpuKvRegistrationPool::create(no_pd(), nullptr, 4096, 0, 4096,
                                             nullptr, nullptr, seam()),
               std::invalid_argument);
}

// ---- alias dedup and overlap ----------------------------------------------

TEST_F(RegistrationPoolLogicTest, IdenticalAliasRangeDedupsToASingleMr) {
  void *const alloc = fake_alloc(12);
  auto first = GpuKvRegistrationPool::create(
      no_pd(), std::make_unique<MockLease>(alloc, 8192), 0, 4096, seam());
  EXPECT_EQ(mock_.reg_calls, 1);

  const int leases_before = MockLease::live();
  {
    auto duplicate_lease = std::make_unique<MockLease>(alloc, 8192);
    EXPECT_EQ(MockLease::live(), leases_before + 1);
    auto duplicate = GpuKvRegistrationPool::create(
        no_pd(), std::move(duplicate_lease), 0, 4096, seam());
    EXPECT_EQ(duplicate.get(), first.get()); // one MR, one pool
    EXPECT_EQ(mock_.reg_calls, 1);
  }
  // The duplicate lease was consumed by the dedup path and dropped again: it is
  // NOT retained alongside the existing registration.
  EXPECT_EQ(MockLease::live(), leases_before);

  // A non-overlapping slice of the same allocation is a SECOND registration.
  auto sibling = GpuKvRegistrationPool::create(
      no_pd(), std::make_unique<MockLease>(alloc, 8192), 4096, 4096, seam());
  EXPECT_NE(sibling.get(), first.get());
  EXPECT_EQ(mock_.reg_calls, 2);

  // After a clean close the address is no longer a dedup target.
  EXPECT_EQ(first->teardown(), TeardownResult::kOk);
  EXPECT_EQ(sibling->teardown(), TeardownResult::kOk);
  auto reregistered = GpuKvRegistrationPool::create(
      no_pd(), std::make_unique<MockLease>(alloc, 8192), 0, 4096, seam());
  EXPECT_EQ(mock_.reg_calls, 3);
  EXPECT_EQ(reregistered->teardown(), TeardownResult::kOk);
}

TEST_F(RegistrationPoolLogicTest, PartiallyOverlappingRangeIsRejected) {
  void *const alloc = fake_alloc(13);
  auto first = GpuKvRegistrationPool::create(
      no_pd(), std::make_unique<MockLease>(alloc, 16384), 0, 4096, seam());
  EXPECT_THROW(GpuKvRegistrationPool::create(
                   no_pd(), std::make_unique<MockLease>(alloc, 16384), 2048,
                   4096, seam()),
               std::invalid_argument);
  EXPECT_EQ(mock_.reg_calls, 1);

  // Adjacency is not overlap.
  auto adjacent = GpuKvRegistrationPool::create(
      no_pd(), std::make_unique<MockLease>(alloc, 16384), 4096, 4096, seam());
  EXPECT_EQ(mock_.reg_calls, 2);
  EXPECT_EQ(first->teardown(), TeardownResult::kOk);
  EXPECT_EQ(adjacent->teardown(), TeardownResult::kOk);
}

TEST_F(RegistrationPoolLogicTest, IdentityCallbackDrivesAllocationScopedDedup) {
  // The production seam supplies CU_POINTER_ATTRIBUTE_BUFFER_ID, which is
  // stable across aliases of one allocation even when the pointers differ.
  struct IdentitySeam {
    static uint64_t identity(void *, uint64_t) { return 0x5EEDu; }
  };
  RegistrationSeam s = seam();
  s.identity = &IdentitySeam::identity;

  void *const alias_a = fake_alloc(14);
  void *const alias_b = fake_alloc(15);
  auto first = GpuKvRegistrationPool::create(
      no_pd(), std::make_unique<MockLease>(alias_a, 8192), 0, 4096, s);
  // Same allocation identity + same exact range, different pointer -> dedup.
  auto alias = GpuKvRegistrationPool::create(
      no_pd(), std::make_unique<MockLease>(alias_b, 8192), 0, 4096, s);
  EXPECT_EQ(alias.get(), first.get());
  EXPECT_EQ(mock_.reg_calls, 1);

  // Same allocation identity, overlapping range, different pointer -> rejected.
  EXPECT_THROW(
      GpuKvRegistrationPool::create(
          no_pd(), std::make_unique<MockLease>(alias_b, 8192), 1024, 4096, s),
      std::invalid_argument);
  EXPECT_EQ(mock_.reg_calls, 1);
  EXPECT_EQ(first->teardown(), TeardownResult::kOk);
}

// ---- seam / range misconfiguration ----------------------------------------

TEST_F(RegistrationPoolLogicTest, MisconfiguredSeamIsRejectedLoudly) {
  // No reg function at all.
  RegistrationSeam no_reg = seam();
  no_reg.reg = nullptr;
  EXPECT_THROW(GpuKvRegistrationPool::create(
                   no_pd(), std::make_unique<MockLease>(fake_alloc(16), 4096),
                   0, 4096, no_reg),
               std::invalid_argument);

  // A dereg function whose handle can never be obtained.
  RegistrationSeam no_handle = seam();
  no_handle.export_mr_handle = nullptr;
  EXPECT_THROW(GpuKvRegistrationPool::create(
                   no_pd(), std::make_unique<MockLease>(fake_alloc(17), 4096),
                   0, 4096, no_handle),
               std::invalid_argument);
  EXPECT_EQ(mock_.reg_calls, 0); // refused before touching the vendor
}

TEST_F(RegistrationPoolLogicTest, RangeAndLeaseGuardsRejectBeforeRegistering) {
  EXPECT_THROW(GpuKvRegistrationPool::create(
                   no_pd(), std::make_unique<MockLease>(fake_alloc(18), 4096),
                   0, 0, seam()),
               std::invalid_argument); // empty slice
  EXPECT_THROW(GpuKvRegistrationPool::create(
                   no_pd(), std::make_unique<MockLease>(fake_alloc(19), 4096),
                   2048, 4096, seam()),
               std::invalid_argument); // past the allocation
  EXPECT_THROW(GpuKvRegistrationPool::create(
                   no_pd(), std::make_unique<MockLease>(fake_alloc(20), 4096),
                   UINT64_MAX, 1, seam()),
               std::invalid_argument); // offset overflow guard
  EXPECT_THROW(GpuKvRegistrationPool::create(
                   no_pd(), std::unique_ptr<BackingLease>(), 0, 4096, seam()),
               std::invalid_argument); // null lease
  EXPECT_THROW(
      GpuKvRegistrationPool::create(
          no_pd(), std::make_unique<MockLease>(nullptr, 4096), 0, 4096, seam()),
      std::invalid_argument); // null data_ptr

  auto lease = std::make_unique<MockLease>(fake_alloc(21), 4096);
  lease->release();
  EXPECT_THROW(
      GpuKvRegistrationPool::create(no_pd(), std::move(lease), 0, 4096, seam()),
      std::invalid_argument); // already-detached lease
  EXPECT_EQ(mock_.reg_calls, 0);
}

TEST_F(RegistrationPoolLogicTest, FailedRegistrationThrowsAndPublishesNoAlias) {
  void *const alloc = fake_alloc(22);
  mock_.reg_rc = 5; // EIO-ish
  EXPECT_THROW(
      GpuKvRegistrationPool::create(
          no_pd(), std::make_unique<MockLease>(alloc, 4096), 0, 4096, seam()),
      std::runtime_error);
  EXPECT_EQ(mock_.reg_calls, 1);

  // The failed attempt left no alias behind: the same range registers now.
  mock_.reg_rc = 0;
  auto retry = GpuKvRegistrationPool::create(
      no_pd(), std::make_unique<MockLease>(alloc, 4096), 0, 4096, seam());
  EXPECT_EQ(mock_.reg_calls, 2);
  EXPECT_EQ(retry->teardown(), TeardownResult::kOk);
}

TEST_F(RegistrationPoolLogicTest, GenerationIdsAreDistinctPerRegistration) {
  auto first = GpuKvRegistrationPool::create(
      no_pd(), std::make_unique<MockLease>(fake_alloc(23), 4096), 0, 4096,
      seam());
  auto second = GpuKvRegistrationPool::create(
      no_pd(), std::make_unique<MockLease>(fake_alloc(24), 4096), 0, 4096,
      seam());
  EXPECT_NE(first->generation_id(), second->generation_id());
  EXPECT_NE(first->generation_id(), 0u);
  EXPECT_EQ(first->teardown(), TeardownResult::kOk);
  EXPECT_EQ(second->teardown(), TeardownResult::kOk);
}

} // namespace
} // namespace distributed
} // namespace tnd
