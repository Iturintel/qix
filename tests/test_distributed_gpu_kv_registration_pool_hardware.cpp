// Hardware-gated tests for the REAL ibverbs GPU KV registration pool
// (csrc/distributed/gpu_kv_registration_pool.{h,cpp} + the vendor-free logic in
// csrc/distributed/registration_pool_logic.{h,cpp}).
//
// GATING: every test soft-skips with the reason from
// `gpu_kv_registration_preflight_error()` (no nvidia-peermem / no CUDA device /
// no ibverbs device) or from its own environment probe, so a CPU-only or
// NIC-less host reports NOT RUN rather than PASS.
//
// DEPENDENCIES: this file includes csrc/distributed/rdma_context.h, i.e.
// <infiniband/verbs.h>. The `tnd_distributed_native_tests` target is only
// configured with TND_ENABLE_RDMA=ON, which already requires libibverbs, so the
// target must carry IBVERBS_INCLUDE_DIR (the CMake owner's line, plan step 6).
// Device memory comes from a real torch CUDA tensor via the embedded
// interpreter — the same producer the production registration hook uses — so
// the DLPack lease, the CUDA validation, ibv_reg_mr and the teardown ordering
// are all exercised against reality, not a mock.
//
// What is pinned here (plan behaviour step 4, hardware rows):
//   * a torch CUDA tensor is registered through the DLPack lease: lkey()>0,
//     rkey()>0, and neither key nor any pointer is ever printed;
//   * an outstanding OpLease makes teardown() return kOpsOutstanding
//     (nonblocking, no wait) and a released one lets it return kOk;
//   * clean teardown deregisters the MR and runs the DLPack deleter afterwards
//     (observable: the exporter's allocation is released);
//   * a failing deregistration yields kDeregFailed + is_quarantined(), keeps
//     the MR registered, and does NOT run the DLPack deleter;
//   * a host without nvidia-peermem fails the registration LOUDLY with no
//     TCP/host-staging fallback;
//   * the real seam is complete (reg/dereg/export_mr_handle/identity) and a
//     null protection domain or null backing is rejected before any verbs call.

#include <gtest/gtest.h>

#include <cerrno>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <pybind11/embed.h>
#include <pybind11/pybind11.h>

#include "csrc/distributed/gpu_kv_registration_pool.h"
#include "csrc/distributed/rdma_context.h"

namespace tnd {
namespace distributed {
namespace {

namespace py = pybind11;

// One MiB is far above the driver granularity and far below anything that would
// make a test host sweat; the point is a REAL MR over REAL device memory.
constexpr uint64_t kTensorBytes = 1u << 20;

// ---------------------------------------------------------------------------
// Embedded interpreter (torch is imported lazily per test)
// ---------------------------------------------------------------------------

// Heap-allocated and never destroyed: a namespace-scope py::object would decref
// after Py_Finalize during static destruction.
struct PythonState {
  std::unique_ptr<py::scoped_interpreter> interp;
};

PythonState &py_state() {
  static PythonState *state = new PythonState();
  return *state;
}

class TorchEnvironment : public ::testing::Environment {
public:
  void SetUp() override {
    py_state().interp = std::make_unique<py::scoped_interpreter>();
  }
  void TearDown() override { py_state().interp.reset(); }
};

::testing::Environment *const kTorchEnv =
    ::testing::AddGlobalTestEnvironment(new TorchEnvironment);

// Soft-skip whenever the environment cannot support a registration at all.
#define REQUIRE_RDMA_HARDWARE()                                                \
  do {                                                                         \
    const std::string why =                                                    \
        ::tnd::distributed::gpu_kv_registration_preflight_error();             \
    if (!why.empty())                                                          \
      GTEST_SKIP() << why;                                                     \
  } while (0)

bool torch_cuda_ready() {
  try {
    return py::module_::import("torch")
        .attr("cuda")
        .attr("is_available")()
        .cast<bool>();
  } catch (const py::error_already_set &) {
    return false;
  }
}

// The observable that proves the DLPack deleter did (or did not) run: torch's
// caching allocator reports ACTIVE allocations, so a freed backing drops back
// to the baseline while a quarantined one does not.
uint64_t torch_memory_allocated() {
  return py::module_::import("torch")
      .attr("cuda")
      .attr("memory_allocated")()
      .cast<uint64_t>();
}

// A real CUDA tensor owned by torch: the exact producer the production hook
// feeds to the pool.
py::object make_cuda_tensor(uint64_t bytes) {
  py::module_ torch = py::module_::import("torch");
  torch.attr("cuda").attr("set_device")(0);
  return torch.attr("empty")(py::make_tuple(bytes),
                             py::arg("dtype") = torch.attr("uint8"),
                             py::arg("device") = "cuda");
}

// __dlpack__() capsule for a tensor, as the adapter receives it.
py::object tensor_dlpack_capsule(const py::object &tensor) {
  return tensor.attr("__dlpack__")();
}

std::shared_ptr<RdmaProtectionDomain> open_first_domain() {
  const std::vector<std::string> names = RdmaDeviceContext::list_device_names();
  if (names.empty()) {
    return nullptr;
  }
  auto device = std::make_shared<RdmaDeviceContext>(names.front());
  return std::make_shared<RdmaProtectionDomain>(device);
}

// ---------------------------------------------------------------------------
// Input rejection (no hardware needed)
// ---------------------------------------------------------------------------

TEST(GpuKvRegistrationPoolHardware, RejectsNullProtectionDomainAndNullBacking) {
  EXPECT_THROW(make_real_registration_seam(nullptr), std::invalid_argument);
  EXPECT_THROW(
      create_gpu_kv_pool_from_dlpack(nullptr, nullptr, RegistrationSeam{}),
      std::invalid_argument);
  EXPECT_THROW(create_gpu_kv_pool_from_native(nullptr, nullptr, 0, 0, nullptr,
                                              nullptr, RegistrationSeam{}),
               std::invalid_argument);
}

// ---------------------------------------------------------------------------
// The real seam
// ---------------------------------------------------------------------------

TEST(GpuKvRegistrationPoolHardware, RealSeamIsCompleteAndUsable) {
  REQUIRE_RDMA_HARDWARE();
  const std::shared_ptr<RdmaProtectionDomain> pd = open_first_domain();
  if (!pd) {
    GTEST_SKIP() << "no ibverbs device could be opened";
  }

  const RegistrationSeam seam = make_real_registration_seam(pd);
  // The logic refuses a seam that sets dereg without export_mr_handle (an MR
  // that could never be deregistered); the real seam must supply both.
  EXPECT_NE(seam.pd, nullptr);
  EXPECT_NE(seam.reg, nullptr);
  EXPECT_NE(seam.dereg, nullptr);
  EXPECT_NE(seam.export_mr_handle, nullptr);
  EXPECT_NE(seam.identity, nullptr);
  // Nothing is registered yet, so the published handle is null and the identity
  // falls back to the allocation identity of a CUDA pointer only when asked.
  EXPECT_EQ(seam.export_mr_handle(seam.pd), nullptr);
}

// ---------------------------------------------------------------------------
// Register / op lease / clean teardown
// ---------------------------------------------------------------------------

TEST(GpuKvRegistrationPoolHardware, RegistersTorchTensorAndTearsDownCleanly) {
  REQUIRE_RDMA_HARDWARE();
  if (!torch_cuda_ready()) {
    GTEST_SKIP() << "torch with CUDA is not importable";
  }
  const std::shared_ptr<RdmaProtectionDomain> pd = open_first_domain();
  if (!pd) {
    GTEST_SKIP() << "no ibverbs device could be opened";
  }

  const uint64_t baseline = torch_memory_allocated();
  {
    py::object tensor = make_cuda_tensor(kTensorBytes);
    py::object capsule = tensor_dlpack_capsule(tensor);
    auto lease = std::make_unique<OwningDlPackLease>(py::capsule(capsule));
    ASSERT_TRUE(lease->is_valid());
    ASSERT_EQ(lease->total_bytes(), kTensorBytes);

    const RegistrationSeam seam = make_real_registration_seam(pd);
    std::shared_ptr<GpuKvRegistrationPool> pool =
        create_gpu_kv_pool_from_dlpack(pd, std::move(lease), seam);
    ASSERT_NE(pool, nullptr);

    // lkey is local-only; rkey is a remote capability that is never printed —
    // the assertion messages below deliberately name no key and no pointer.
    EXPECT_GT(pool->lkey(), 0u) << "no local key: the MR was not registered";
    EXPECT_GT(pool->rkey(), 0u) << "no remote key: the MR cannot be shared";
    EXPECT_EQ(pool->total_bytes(), kTensorBytes);
    EXPECT_FALSE(pool->is_quarantined());

    pool->seal();
    {
      OpLease op(pool);
      EXPECT_TRUE(op.holds_claim());
      // Nonblocking close: an outstanding op lease must NOT be waited on.
      EXPECT_EQ(pool->teardown(),
                GpuKvRegistrationPool::TeardownResult::kOpsOutstanding);
      EXPECT_FALSE(pool->is_quarantined());
    }
    // Lease released -> the MR can be deregistered.
    EXPECT_EQ(pool->teardown(), GpuKvRegistrationPool::TeardownResult::kOk);
    EXPECT_FALSE(pool->is_quarantined());

    // Drop the only remaining Python reference: if the DLPack deleter ran (it
    // runs after the deregistration), the exporter's allocation is released.
    tensor = py::object();
    capsule = py::object();
  }

  EXPECT_EQ(torch_memory_allocated(), baseline)
      << "the DLPack deleter did not release the exporter's allocation after a "
         "clean teardown";
}

// ---------------------------------------------------------------------------
// Quarantine on a failed deregistration
// ---------------------------------------------------------------------------

namespace {

// A deregistration that always fails. Paired with the REAL reg/export_mr_handle
// it leaves a genuinely registered MR behind, which is exactly the state the
// quarantine must preserve.
int failing_dereg(void * /*mr_handle*/) { return EBUSY; }

} // namespace

TEST(GpuKvRegistrationPoolHardware,
     FailedDeregistrationQuarantinesAndKeepsBacking) {
  REQUIRE_RDMA_HARDWARE();
  if (!torch_cuda_ready()) {
    GTEST_SKIP() << "torch with CUDA is not importable";
  }
  const std::shared_ptr<RdmaProtectionDomain> pd = open_first_domain();
  if (!pd) {
    GTEST_SKIP() << "no ibverbs device could be opened";
  }

  const uint64_t baseline = torch_memory_allocated();
  {
    py::object tensor = make_cuda_tensor(kTensorBytes);
    py::object capsule = tensor_dlpack_capsule(tensor);
    auto lease = std::make_unique<OwningDlPackLease>(py::capsule(capsule));

    RegistrationSeam seam = make_real_registration_seam(pd);
    seam.dereg = &failing_dereg; // the failure under test
    std::shared_ptr<GpuKvRegistrationPool> pool =
        create_gpu_kv_pool_from_dlpack(pd, std::move(lease), seam);
    ASSERT_NE(pool, nullptr);
    ASSERT_GT(pool->lkey(), 0u);

    pool->seal();
    EXPECT_EQ(pool->teardown(),
              GpuKvRegistrationPool::TeardownResult::kDeregFailed);
    // Quarantined: MR still registered, backing NOT freed, PD retained. The
    // process MUST NOT keep serving on this registration.
    EXPECT_TRUE(pool->is_quarantined());

    tensor = py::object();
    capsule = py::object();
    // ~GpuKvRegistrationPool is a no-op in the quarantined state; the pool
    // shared_ptr dies at scope exit and nothing is deregistered or freed.
  }

  // The DLPack deleter did NOT run: the NIC still holds the MR, so the backing
  // allocation must outlive this test (deliberate, process-lifetime
  // quarantine).
  EXPECT_GT(torch_memory_allocated(), baseline)
      << "a quarantined registration freed its backing allocation";
}

// ---------------------------------------------------------------------------
// Missing nvidia-peermem: loud failure, no fallback
// ---------------------------------------------------------------------------

TEST(GpuKvRegistrationPoolHardware, MissingPeermemFailsLoudlyWithoutFallback) {
  // Inverted gate: this row is only exercisable on a host WITHOUT the module.
  const std::string preflight = gpu_kv_registration_preflight_error();
  if (preflight.find("nvidia-peermem") == std::string::npos) {
    GTEST_SKIP()
        << "nvidia-peermem is loaded; the missing-module path cannot be "
           "exercised on this host";
  }
  if (!torch_cuda_ready()) {
    GTEST_SKIP() << "torch with CUDA is not importable";
  }
  const std::shared_ptr<RdmaProtectionDomain> pd = open_first_domain();
  if (!pd) {
    GTEST_SKIP() << "no ibverbs device could be opened";
  }

  py::object tensor = make_cuda_tensor(kTensorBytes);
  py::object capsule = tensor_dlpack_capsule(tensor);
  auto lease = std::make_unique<OwningDlPackLease>(py::capsule(capsule));
  const RegistrationSeam seam = make_real_registration_seam(pd);

  // Registers the MR against device memory with no peer-memory client: the
  // verbs call fails and the failure surfaces as an exception. There is no
  // SHM/TCP/host-staging path to fall back to.
  try {
    create_gpu_kv_pool_from_dlpack(pd, std::move(lease), seam);
    FAIL() << "registration succeeded without nvidia-peermem";
  } catch (const std::runtime_error &e) {
    EXPECT_NE(std::string(e.what()).find("registration failed"),
              std::string::npos)
        << e.what();
  }
}

} // namespace
} // namespace distributed
} // namespace tnd
