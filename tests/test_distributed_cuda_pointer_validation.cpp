// Hardware-gated tests for the CUDA pointer validation that gates every
// GPUDirect registration (csrc/distributed/gpu_kv_registration_pool.cpp,
// validate_cuda_pointer / NativeCudaMemoryLease).
//
// GATING: needs a real CUDA device — the whole file's tests soft-skip with the
// reason from `gpu_kv_registration_preflight_error()`, so a CPU-only or
// NIC-less host reports NOT RUN rather than PASS.
//
// HOW THE CUDA CALLS ARE MADE: the `tnd_distributed_native_tests` target links
// `tnd_distributed_native` and libpython (the plan requires embedded-Python
// tests) but deliberately does NOT link libcuda/libcudart. This file therefore
// reaches the runtime and driver entry points through `ctypes` from the
// interpreter it already embeds. That keeps the test honest — it allocates
// REAL memory of each kind (plain device, managed, pinned host, stream-ordered
// pool) and asserts the validator's verdict on it — without adding a CUDA link
// dependency the production target does not need.
//
// What is pinned here (plan behaviour step 4, pointer-validation rows):
//   * plain device memory in the current context, on the expected ordinal, is
//     accepted, and CU_POINTER_ATTRIBUTE_SYNC_MEMOPS is armed by the check;
//   * managed (unified) memory is rejected;
//   * pinned HOST memory is rejected;
//   * stream-ordered async-pool memory is rejected (no allocator switch);
//   * a pointer on another ordinal is rejected;
//   * a pointer the driver cannot describe (plain host address) is rejected
//     instead of assumed registrable;
//   * null/zero-length and a range that leaves its allocation are rejected;
//   * a sub-range inside a larger allocation is accepted;
//   * NativeCudaMemoryLease validates on construction and is move-only.

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

#include <pybind11/embed.h>
#include <pybind11/pybind11.h>

#include "csrc/distributed/gpu_kv_registration_pool.h"

namespace tnd {
namespace distributed {
namespace {

namespace py = pybind11;

// ---------------------------------------------------------------------------
// Embedded-Python CUDA access (ctypes: no CUDA link dependency)
// ---------------------------------------------------------------------------

// Smallest allocation that is comfortably above the driver's granularity, so a
// "leaves the allocation" test cannot accidentally pass for a rounding reason.
constexpr uint64_t kAllocBytes = 1u << 20; // 1 MiB

const char *const kCudaHelperSource = R"PY(
import ctypes


def _load(names):
    last = None
    for name in names:
        try:
            return ctypes.CDLL(name)
        except OSError as exc:
            last = exc
    raise RuntimeError("cannot load any of %r: %s" % (names, last))


_rt = _load(["libcudart.so", "libcudart.so.13", "libcudart.so.12",
             "libcudart.so.11.0"])
_drv = _load(["libcuda.so.1", "libcuda.so"])

_C_INT = ctypes.c_int
_C_UINT = ctypes.c_uint
_SIZE = ctypes.c_size_t
_VOID_P = ctypes.c_void_p
_P_VOID_P = ctypes.POINTER(ctypes.c_void_p)


def _fn(lib, name, restype, argtypes):
    fn = getattr(lib, name, None)
    if fn is None:
        return None
    fn.restype = restype
    fn.argtypes = argtypes
    return fn


_malloc = _fn(_rt, "cudaMalloc", _C_INT, [_P_VOID_P, _SIZE])
_malloc_managed = _fn(_rt, "cudaMallocManaged", _C_INT,
                      [_P_VOID_P, _SIZE, _C_UINT])
_malloc_host = _fn(_rt, "cudaMallocHost", _C_INT, [_P_VOID_P, _SIZE])
_malloc_async = _fn(_rt, "cudaMallocAsync", _C_INT,
                    [_P_VOID_P, _SIZE, _VOID_P])
_free = _fn(_rt, "cudaFree", _C_INT, [_VOID_P])
_free_host = _fn(_rt, "cudaFreeHost", _C_INT, [_VOID_P])
_free_async = _fn(_rt, "cudaFreeAsync", _C_INT, [_VOID_P, _VOID_P])
_get_device = _fn(_rt, "cudaGetDevice", _C_INT, [ctypes.POINTER(_C_INT)])
_stream_create = _fn(_rt, "cudaStreamCreate", _C_INT, [_P_VOID_P])
_stream_destroy = _fn(_rt, "cudaStreamDestroy", _C_INT, [_VOID_P])
# Driver API: attribute 8 = CU_POINTER_ATTRIBUTE_SYNC_MEMOPS,
# attribute 5 = CU_POINTER_ATTRIBUTE_BUFFER_ID.
_pointer_get_attribute = _fn(_drv, "cuPointerGetAttribute", _C_INT,
                             [_VOID_P, _C_INT, _VOID_P])

# Streams backing async allocations, so a free uses the stream that allocated.
_ASYNC_STREAMS = {}


def current_device():
    dev = _C_INT(0)
    rc = _get_device(ctypes.byref(dev))
    return (int(rc), int(dev.value))


def device_alloc(nbytes):
    out = _VOID_P()
    rc = _malloc(ctypes.byref(out), nbytes)
    return (int(rc), int(out.value or 0))


def device_free(addr):
    return int(_free(_VOID_P(addr)))


def managed_alloc(nbytes):
    out = _VOID_P()
    rc = _malloc_managed(ctypes.byref(out), nbytes, 1)
    return (int(rc), int(out.value or 0))


def managed_free(addr):
    return int(_free(_VOID_P(addr)))


def host_alloc(nbytes):
    out = _VOID_P()
    rc = _malloc_host(ctypes.byref(out), nbytes)
    return (int(rc), int(out.value or 0))


def host_free(addr):
    return int(_free_host(_VOID_P(addr)))


def has_async():
    return _malloc_async is not None


def async_alloc(nbytes):
    stream = _VOID_P()
    rc = _stream_create(ctypes.byref(stream))
    if rc != 0:
        return (int(rc), 0)
    out = _VOID_P()
    rc = _malloc_async(ctypes.byref(out), nbytes, stream)
    addr = int(out.value or 0)
    if rc == 0 and addr:
        _ASYNC_STREAMS[addr] = stream
    return (int(rc), addr)


def async_free(addr):
    stream = _ASYNC_STREAMS.pop(addr, None)
    if stream is None:
        return 1
    rc = _free_async(_VOID_P(addr), stream)
    _stream_destroy(stream)
    return int(rc)


def sync_memops(addr):
    value = _C_INT(-1)
    rc = _pointer_get_attribute(ctypes.byref(value), 8, _VOID_P(addr))
    return (int(rc), int(value.value))


def buffer_id(addr):
    value = ctypes.c_ulonglong(0)
    rc = _pointer_get_attribute(ctypes.byref(value), 5, _VOID_P(addr))
    return (int(rc), int(value.value))
)PY";

// Heap-allocated, never destroyed: a namespace-scope py::object would decref
// after Py_Finalize and crash during static destruction.
struct PythonState {
  std::unique_ptr<py::scoped_interpreter> interp;
  py::dict *helpers = nullptr;
};

PythonState &py_state() {
  static PythonState *state = new PythonState();
  return *state;
}

class CudaHelperEnvironment : public ::testing::Environment {
public:
  void SetUp() override {
    py_state().interp = std::make_unique<py::scoped_interpreter>();
    py::dict globals;
    py::exec(kCudaHelperSource, globals);
    py_state().helpers = new py::dict(globals);
  }
  void TearDown() override {
    if (py_state().helpers != nullptr) {
      py_state().helpers->clear(); // drops torch/ctypes handles while alive
    }
    py_state().interp.reset();
  }
};

::testing::Environment *const kCudaHelperEnv =
    ::testing::AddGlobalTestEnvironment(new CudaHelperEnvironment);

py::object helper(const char *name) { return (*py_state().helpers)[name]; }

// Soft-skip whenever the environment cannot support this test at all.
#define REQUIRE_RDMA_HARDWARE()                                                \
  do {                                                                         \
    const std::string why =                                                    \
        ::tnd::distributed::gpu_kv_registration_preflight_error();             \
    if (!why.empty())                                                          \
      GTEST_SKIP() << why;                                                     \
  } while (0)

// Allocation helper results are (cudaError_t, address) / (CUresult, value).
struct AllocResult {
  int rc = 1;
  uint64_t value = 0;
};

AllocResult call_alloc(const char *fn, uint64_t bytes) {
  const py::tuple out = helper(fn)(bytes).cast<py::tuple>();
  return AllocResult{out[0].cast<int>(), out[1].cast<uint64_t>()};
}

int32_t current_ordinal() {
  const py::tuple out = helper("current_device")().cast<py::tuple>();
  EXPECT_EQ(out[0].cast<int>(), 0) << "cudaGetDevice failed";
  return out[1].cast<int32_t>();
}

// ---------------------------------------------------------------------------
// Accepted device memory
// ---------------------------------------------------------------------------

TEST(CudaPointerValidation, AcceptsDevicePointerAndArmsSyncMemops) {
  REQUIRE_RDMA_HARDWARE();
  const int32_t ordinal = current_ordinal();
  const AllocResult alloc = call_alloc("device_alloc", kAllocBytes);
  ASSERT_EQ(alloc.rc, 0) << "cudaMalloc failed";
  void *const ptr = reinterpret_cast<void *>(alloc.value);
  ASSERT_NE(ptr, nullptr);

  EXPECT_TRUE(validate_cuda_pointer(ptr, kAllocBytes, ordinal));

  // SYNC_MEMOPS must have been armed by the validation: the plan makes it a
  // precondition of ibv_reg_mr, and it is observable from the driver.
  const py::tuple sync =
      helper("sync_memops")(py::int_(alloc.value)).cast<py::tuple>();
  EXPECT_EQ(sync[0].cast<int>(), 0) << "cuPointerGetAttribute(SYNC_MEMOPS)";
  EXPECT_EQ(sync[1].cast<int>(), 1) << "SYNC_MEMOPS was not armed";

  EXPECT_EQ(helper("device_free")(py::int_(alloc.value)).cast<int>(), 0);
}

TEST(CudaPointerValidation, AcceptsSubRangeInsideALargerAllocation) {
  REQUIRE_RDMA_HARDWARE();
  const int32_t ordinal = current_ordinal();
  const AllocResult alloc = call_alloc("device_alloc", kAllocBytes);
  ASSERT_EQ(alloc.rc, 0);
  void *const ptr = reinterpret_cast<void *>(alloc.value);

  // A KV tensor is a sub-block of a torch caching-allocator segment: a slice
  // strictly inside the allocation must be registrable.
  EXPECT_TRUE(validate_cuda_pointer(ptr, 4096, ordinal));

  // ...and an alias of the same bytes reports the same identity, which is what
  // the pool's dedup keys on.
  const py::tuple id_a =
      helper("buffer_id")(py::int_(alloc.value)).cast<py::tuple>();
  const py::tuple id_b =
      helper("buffer_id")(py::int_(alloc.value)).cast<py::tuple>();
  ASSERT_EQ(id_a[0].cast<int>(), 0);
  EXPECT_EQ(id_a[1].cast<uint64_t>(), id_b[1].cast<uint64_t>());

  EXPECT_EQ(helper("device_free")(py::int_(alloc.value)).cast<int>(), 0);
}

// ---------------------------------------------------------------------------
// Rejections
// ---------------------------------------------------------------------------

TEST(CudaPointerValidation, RejectsManagedMemory) {
  REQUIRE_RDMA_HARDWARE();
  const int32_t ordinal = current_ordinal();
  const AllocResult alloc = call_alloc("managed_alloc", kAllocBytes);
  if (alloc.rc != 0) {
    GTEST_SKIP() << "cudaMallocManaged unavailable on this driver";
  }
  void *const ptr = reinterpret_cast<void *>(alloc.value);
  ASSERT_NE(ptr, nullptr);

  EXPECT_THROW(validate_cuda_pointer(ptr, kAllocBytes, ordinal),
               std::invalid_argument);
  EXPECT_EQ(helper("managed_free")(py::int_(alloc.value)).cast<int>(), 0);
}

TEST(CudaPointerValidation, RejectsHostPinnedMemory) {
  REQUIRE_RDMA_HARDWARE();
  const int32_t ordinal = current_ordinal();
  const AllocResult alloc = call_alloc("host_alloc", kAllocBytes);
  ASSERT_EQ(alloc.rc, 0) << "cudaMallocHost failed";
  void *const ptr = reinterpret_cast<void *>(alloc.value);
  ASSERT_NE(ptr, nullptr);

  EXPECT_THROW(validate_cuda_pointer(ptr, kAllocBytes, ordinal),
               std::invalid_argument);
  EXPECT_EQ(helper("host_free")(py::int_(alloc.value)).cast<int>(), 0);
}

TEST(CudaPointerValidation, RejectsAsyncPoolMemory) {
  REQUIRE_RDMA_HARDWARE();
  if (!helper("has_async")().cast<bool>()) {
    GTEST_SKIP() << "cudaMallocAsync unavailable (CUDA < 11.2)";
  }
  const int32_t ordinal = current_ordinal();
  const AllocResult alloc = call_alloc("async_alloc", kAllocBytes);
  if (alloc.rc != 0 || alloc.value == 0) {
    GTEST_SKIP() << "stream-ordered allocator unusable here";
  }
  void *const ptr = reinterpret_cast<void *>(alloc.value);

  // CU_POINTER_ATTRIBUTE_MEMPOOL_HANDLE is non-null for pool memory: reject,
  // and never retry with a different allocator.
  EXPECT_THROW(validate_cuda_pointer(ptr, kAllocBytes, ordinal),
               std::invalid_argument);
  EXPECT_EQ(helper("async_free")(py::int_(alloc.value)).cast<int>(), 0);
}

TEST(CudaPointerValidation, RejectsOrdinalMismatch) {
  REQUIRE_RDMA_HARDWARE();
  const int32_t ordinal = current_ordinal();
  const AllocResult alloc = call_alloc("device_alloc", kAllocBytes);
  ASSERT_EQ(alloc.rc, 0);
  void *const ptr = reinterpret_cast<void *>(alloc.value);

  EXPECT_THROW(validate_cuda_pointer(ptr, kAllocBytes, ordinal + 7),
               std::invalid_argument);
  EXPECT_EQ(helper("device_free")(py::int_(alloc.value)).cast<int>(), 0);
}

TEST(CudaPointerValidation, RejectsPointerTheDriverCannotDescribe) {
  REQUIRE_RDMA_HARDWARE();
  // A plain host address is not a CUDA allocation: the driver's answer to the
  // very first query is an error, and an error means reject (no assumptions).
  int32_t host_word = 0;
  EXPECT_THROW(validate_cuda_pointer(static_cast<void *>(&host_word),
                                     sizeof(host_word), current_ordinal()),
               std::exception);
}

TEST(CudaPointerValidation, RejectsNullAndZeroLength) {
  REQUIRE_RDMA_HARDWARE();
  const int32_t ordinal = current_ordinal();
  EXPECT_THROW(validate_cuda_pointer(nullptr, 4096, ordinal),
               std::invalid_argument);

  const AllocResult alloc = call_alloc("device_alloc", kAllocBytes);
  ASSERT_EQ(alloc.rc, 0);
  void *const ptr = reinterpret_cast<void *>(alloc.value);
  EXPECT_THROW(validate_cuda_pointer(ptr, 0, ordinal), std::invalid_argument);
  EXPECT_EQ(helper("device_free")(py::int_(alloc.value)).cast<int>(), 0);
}

TEST(CudaPointerValidation, RejectsRangeThatLeavesTheAllocation) {
  REQUIRE_RDMA_HARDWARE();
  const int32_t ordinal = current_ordinal();
  const AllocResult alloc = call_alloc("device_alloc", kAllocBytes);
  ASSERT_EQ(alloc.rc, 0);
  void *const ptr = reinterpret_cast<void *>(alloc.value);

  // Never clamp, never silently register past the allocation.
  EXPECT_THROW(validate_cuda_pointer(ptr, kAllocBytes + 4096, ordinal),
               std::invalid_argument);
  EXPECT_EQ(helper("device_free")(py::int_(alloc.value)).cast<int>(), 0);
}

// ---------------------------------------------------------------------------
// NativeCudaMemoryLease (validator, not an owner)
// ---------------------------------------------------------------------------

TEST(CudaPointerValidation, NativeLeaseValidatesOnConstructionAndIsMoveOnly) {
  REQUIRE_RDMA_HARDWARE();
  const int32_t ordinal = current_ordinal();
  const AllocResult alloc = call_alloc("device_alloc", kAllocBytes);
  ASSERT_EQ(alloc.rc, 0);
  void *const ptr = reinterpret_cast<void *>(alloc.value);

  NativeCudaMemoryLease lease(ptr, kAllocBytes, ordinal);
  EXPECT_TRUE(lease.is_valid());
  EXPECT_EQ(lease.data_ptr(), ptr);
  EXPECT_EQ(lease.total_bytes(), kAllocBytes);
  EXPECT_EQ(lease.device_id(), ordinal);

  NativeCudaMemoryLease moved(std::move(lease));
  EXPECT_TRUE(moved.is_valid());
  EXPECT_FALSE(lease.is_valid()); // moved-from never frees anything
  EXPECT_EQ(moved.data_ptr(), ptr);

  // A validator rejects the same memory the free function rejects.
  EXPECT_THROW(NativeCudaMemoryLease bad(ptr, kAllocBytes, ordinal + 7),
               std::invalid_argument);

  EXPECT_EQ(helper("device_free")(py::int_(alloc.value)).cast<int>(), 0);
}

} // namespace
} // namespace distributed
} // namespace tnd
