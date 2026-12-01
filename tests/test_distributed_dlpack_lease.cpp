// Hardware-free tests for the ownership-CONSUMING DLPack lease
// (csrc/distributed/dlpack_lease.h) used by the registered GPU KV pool.
//
// These tests need a live CPython interpreter (they build real `py::capsule`
// objects and the lease's destructor takes the GIL) but no GPU, NIC, or
// nvml/ibverbs dependency — the mock producer below hands out a heap buffer
// that stands in for a torch allocation. The file therefore compiles into the
// `tnd_distributed_native_tests` target (Linux + Python), per plan behaviour
// step 4/6.
//
// What is pinned here (plan dlpack_lease.h contract):
//   * a "dltensor" capsule is CONSUMED: renamed in place to "used_dltensor"
//     exactly once, so a second consumer cannot double-consume it;
//   * a "dltensor_versioned" capsule is likewise consumed/renamed;
//   * an unsupported DLPack major version invokes the exporter deleter and
//     throws without ever reading the un-versioned layout;
//   * ~OwningDlPackLease runs the exporter deleter with the GIL held;
//   * release() detaches WITHOUT running the deleter (the kDeregFailed
//     quarantine path) and keeps the recorded geometry;
//   * move construction/assignment transfer ownership exactly once;
//   * the recorded geometry is data + byte_offset with bytes excluding it.

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <pybind11/embed.h>
#include <pybind11/pybind11.h>

#include "csrc/distributed/dlpack_lease.h"

namespace tnd {
namespace distributed {
namespace {

namespace py = pybind11;

// ---------------------------------------------------------------------------
// Interpreter
// ---------------------------------------------------------------------------

// The lease's deleter calls PyGILState_Ensure/PyGILState_Release and
// Py_IsInitialized(), so every test needs a live interpreter. gtest_main owns
// main(), so the interpreter is created for the whole suite by a global
// environment instead of per-test (py::scoped_interpreter must not nest).
class PythonInterpreterEnvironment : public ::testing::Environment {
public:
  void SetUp() override {
    interpreter_ = std::make_unique<py::scoped_interpreter>();
  }
  void TearDown() override { interpreter_.reset(); }

private:
  std::unique_ptr<py::scoped_interpreter> interpreter_;
};

::testing::Environment *const kPythonInterpreterEnv =
    ::testing::AddGlobalTestEnvironment(new PythonInterpreterEnvironment);

// ---------------------------------------------------------------------------
// Mock DLPack producer
// ---------------------------------------------------------------------------

// Stands in for the torch exporter: a heap buffer plus the DLPack managed
// tensor that describes it. The mock OWNS the buffer and the tensor (freed
// when the fixture drops it), so the deleter only records that it ran and
// optionally drops one Python reference — which is the property under test,
// not the freeing itself.
struct MockProducer {
  int deleter_calls = 0;
  int last_major_seen = 0;
  PyObject *py_ref = nullptr; // dropped by the deleter when non-null
  std::vector<int64_t> shape{8};
  std::unique_ptr<char[]> buffer;
  dl::DLManagedTensor legacy{};
  DLManagedTensorVersioned versioned{};

  size_t bytes() const {
    size_t elements = 1;
    for (int64_t d : shape)
      elements *= static_cast<size_t>(d);
    return elements * 4; // fp32
  }

  // Caller must have called make_buffer() first; returns the base allocation.
  void *base() const { return buffer.get(); }

  void make_buffer(uint64_t byte_offset = 0) {
    buffer = std::make_unique<char[]>(bytes() + byte_offset);
  }

  void make_legacy(uint64_t byte_offset = 0) {
    legacy.dl_tensor.data = base();
    legacy.dl_tensor.device = dl::DLDevice{dl::kDLCUDA, 3};
    legacy.dl_tensor.ndim = static_cast<int32_t>(shape.size());
    legacy.dl_tensor.dtype = dl::DLDataType{dl::kDLFloat, 32, 1};
    legacy.dl_tensor.shape = shape.data();
    legacy.dl_tensor.strides = nullptr;
    legacy.dl_tensor.byte_offset = byte_offset;
    legacy.manager_ctx = this;
    legacy.deleter = &MockProducer::legacy_deleter;
  }

  void make_versioned(uint32_t major, uint64_t byte_offset = 0) {
    versioned.version = DLPackVersion{major, 0};
    versioned.manager_ctx = this;
    versioned.deleter = &MockProducer::versioned_deleter;
    versioned.flags = 0;
    versioned.dl_tensor.data = base();
    versioned.dl_tensor.device = dl::DLDevice{dl::kDLCUDA, 3};
    versioned.dl_tensor.ndim = static_cast<int32_t>(shape.size());
    versioned.dl_tensor.dtype = dl::DLDataType{dl::kDLFloat, 32, 1};
    versioned.dl_tensor.shape = shape.data();
    versioned.dl_tensor.strides = nullptr;
    versioned.dl_tensor.byte_offset = byte_offset;
  }

  // A producer capsule that does NOT free on GC: ownership moves to whichever
  // consumer takes it, mirroring the DLPack convention.
  py::capsule legacy_capsule() {
    return py::capsule(static_cast<void *>(&legacy), kDltensorCapsuleName);
  }
  py::capsule versioned_capsule() {
    return py::capsule(static_cast<void *>(&versioned),
                       kDltensorVersionedCapsuleName);
  }

private:
  static void legacy_deleter(dl::DLManagedTensor *self) {
    auto *p = static_cast<MockProducer *>(self->manager_ctx);
    ++p->deleter_calls;
    if (p->py_ref != nullptr) {
      Py_DECREF(p->py_ref); // crashes if the GIL is not held
      p->py_ref = nullptr;
    }
  }
  static void versioned_deleter(DLManagedTensorVersioned *self) {
    auto *p = static_cast<MockProducer *>(self->manager_ctx);
    ++p->deleter_calls;
    p->last_major_seen = static_cast<int>(self->version.major);
    if (p->py_ref != nullptr) {
      Py_DECREF(p->py_ref);
      p->py_ref = nullptr;
    }
  }
};

// ---------------------------------------------------------------------------
// Legacy ("dltensor") capsule
// ---------------------------------------------------------------------------

TEST(OwningDlPackLease, ConsumesLegacyCapsuleAndRenamesItInPlace) {
  MockProducer p;
  p.make_buffer(/*byte_offset=*/16);
  p.make_legacy(/*byte_offset=*/16);
  py::capsule cap = p.legacy_capsule();

  OwningDlPackLease lease(cap);
  EXPECT_TRUE(lease.is_valid());
  EXPECT_FALSE(lease.is_versioned());
  // data + byte_offset, compared as integers: void* arithmetic is not legal.
  EXPECT_EQ(reinterpret_cast<uintptr_t>(lease.data_ptr()),
            reinterpret_cast<uintptr_t>(p.base()) + 16);
  EXPECT_EQ(lease.total_bytes(), p.bytes()); // excludes byte_offset
  EXPECT_EQ(lease.device_id(), 3);

  // Consumed exactly once: the capsule's name is renamed in place, so the
  // Python object no longer advertises itself as a producer capsule.
  ASSERT_NE(cap.name(), nullptr);
  EXPECT_STREQ(cap.name(), kUsedDltensorCapsuleName);
  EXPECT_TRUE(PyCapsule_IsValid(cap.ptr(), kUsedDltensorCapsuleName) == 1);

  // A second consumer of the same capsule must be refused rather than
  // aliasing the same allocation twice.
  py::capsule same_object(cap);
  EXPECT_THROW(OwningDlPackLease second(same_object), std::runtime_error);
}

TEST(OwningDlPackLease, DestructorInvokesTheExporterDeleterOnce) {
  MockProducer p;
  p.make_buffer();
  p.make_legacy();
  {
    OwningDlPackLease lease(p.legacy_capsule());
    EXPECT_EQ(p.deleter_calls, 0);
  }
  EXPECT_EQ(p.deleter_calls, 1);
}

TEST(OwningDlPackLease, DeleterRunsWithTheGilHeld) {
  MockProducer p;
  p.make_buffer();
  p.make_legacy();
  // Two references: ours and the one the deleter must drop. A Py_DECREF from
  // an un-GIL'd thread would crash or corrupt the refcount, so the survived
  // decrement is the assertion that the GIL was taken. The local keeps the
  // object reachable after the mock clears its own slot.
  PyObject *const obj = PyLong_FromLong(7);
  ASSERT_NE(obj, nullptr);
  ASSERT_EQ(Py_REFCNT(obj), 1);
  p.py_ref = obj;

  {
    py::capsule cap = p.legacy_capsule();
    Py_INCREF(obj); // hand the deleter its own reference
    OwningDlPackLease lease(cap);
  }

  EXPECT_EQ(Py_REFCNT(obj), 1); // decremented under the GIL
  EXPECT_EQ(p.deleter_calls, 1);
  Py_DECREF(obj);
}

TEST(OwningDlPackLease, ReleaseDetachesWithoutRunningTheDeleter) {
  MockProducer p;
  p.make_buffer();
  p.make_legacy();
  void *const data = static_cast<void *>(p.base());
  const uint64_t bytes = p.bytes();

  OwningDlPackLease lease(p.legacy_capsule());
  lease.release();

  EXPECT_FALSE(lease.is_valid());
  EXPECT_EQ(p.deleter_calls, 0); // quarantined: the MR may still be registered
  // Geometry survives the detach — it describes the detached allocation.
  EXPECT_EQ(lease.data_ptr(), data);
  EXPECT_EQ(lease.total_bytes(), bytes);
  EXPECT_EQ(lease.device_id(), 3);

  lease.release(); // idempotent
  EXPECT_EQ(p.deleter_calls, 0);
}

TEST(OwningDlPackLease, MoveTransfersOwnershipExactlyOnce) {
  MockProducer p;
  p.make_buffer();
  p.make_legacy();
  void *const data = static_cast<void *>(p.base());

  {
    OwningDlPackLease source(p.legacy_capsule());
    OwningDlPackLease moved(std::move(source));
    EXPECT_FALSE(source.is_valid()); // moved-from never frees
    EXPECT_TRUE(moved.is_valid());
    EXPECT_EQ(moved.data_ptr(), data);
  }
  EXPECT_EQ(p.deleter_calls, 1);
}

TEST(OwningDlPackLease, MoveAssignmentReleasesWhatItAlreadyOwned) {
  MockProducer first;
  MockProducer second;
  first.make_buffer();
  first.make_legacy();
  second.make_buffer();
  second.make_legacy();

  OwningDlPackLease a(first.legacy_capsule());
  OwningDlPackLease b(second.legacy_capsule());
  a = std::move(b);

  EXPECT_EQ(first.deleter_calls, 1); // the overwritten lease freed its own
  EXPECT_EQ(second.deleter_calls, 0);
  EXPECT_FALSE(b.is_valid());
  EXPECT_EQ(a.device_id(), 3);
  a.release();
  EXPECT_EQ(second.deleter_calls, 0);
}

// ---------------------------------------------------------------------------
// Versioned ("dltensor_versioned") capsule
// ---------------------------------------------------------------------------

TEST(OwningDlPackLease, ConsumesVersionedCapsuleAndRenamesIt) {
  MockProducer p;
  p.make_buffer();
  p.make_versioned(/*major=*/1);
  py::capsule cap = p.versioned_capsule();

  {
    OwningDlPackLease lease(cap);
    EXPECT_TRUE(lease.is_versioned());
    EXPECT_TRUE(lease.is_valid());
    EXPECT_EQ(lease.total_bytes(), p.bytes());
    ASSERT_NE(cap.name(), nullptr);
    EXPECT_STREQ(cap.name(), kUsedDltensorVersionedCapsuleName);
  }
  EXPECT_EQ(p.deleter_calls, 1);
  EXPECT_EQ(p.last_major_seen, 1);
}

TEST(OwningDlPackLease, UnsupportedMajorReleasesAndThrowsWithoutReadingLayout) {
  MockProducer p;
  p.make_buffer();
  p.make_versioned(/*major=*/2);
  py::capsule cap = p.versioned_capsule();

  try {
    OwningDlPackLease lease(cap);
    FAIL() << "expected std::runtime_error for DLPack major 2";
  } catch (const std::runtime_error &e) {
    EXPECT_NE(std::string(e.what()).find("unsupported DLPack major version"),
              std::string::npos);
  }
  EXPECT_EQ(p.deleter_calls, 1); // the producer's memory was released
  EXPECT_EQ(p.last_major_seen, 2);
}

// ---------------------------------------------------------------------------
// Rejections
// ---------------------------------------------------------------------------

TEST(OwningDlPackLease, RejectsNonDlpackCapsule) {
  int payload = 0;
  py::capsule not_dlpack(static_cast<void *>(&payload), "tnd_not_dlpack");
  EXPECT_THROW(OwningDlPackLease lease(not_dlpack), std::runtime_error);
}

TEST(OwningDlPackLease, RejectsAlreadyConsumedCapsule) {
  MockProducer p;
  p.make_buffer();
  p.make_legacy();
  py::capsule cap = p.legacy_capsule();
  {
    OwningDlPackLease lease(cap);
  }
  EXPECT_EQ(p.deleter_calls, 1);
  EXPECT_THROW(OwningDlPackLease second(cap), std::runtime_error);
  EXPECT_EQ(p.deleter_calls, 1); // refusing did not free a second time
}

TEST(OwningDlPackLease, RejectsHostTensor) {
  MockProducer p;
  p.make_buffer();
  p.make_legacy();
  p.legacy.dl_tensor.device = dl::DLDevice{dl::kDLCPU, 0}; // host memory
  EXPECT_THROW(OwningDlPackLease lease(p.legacy_capsule()), std::runtime_error);
  EXPECT_EQ(p.deleter_calls, 0); // nothing was consumed
}

TEST(OwningDlPackLease, RejectsNegativeShapeAndNullShape) {
  MockProducer p;
  p.make_buffer();
  p.make_legacy();
  p.legacy.dl_tensor.shape[0] = -1;
  EXPECT_THROW(OwningDlPackLease lease(p.legacy_capsule()), std::runtime_error);

  MockProducer q;
  q.make_buffer();
  q.make_legacy();
  q.legacy.dl_tensor.shape = nullptr; // ndim > 0 with a null shape
  EXPECT_THROW(OwningDlPackLease lease(q.legacy_capsule()), std::runtime_error);
}

} // namespace
} // namespace distributed
} // namespace tnd
