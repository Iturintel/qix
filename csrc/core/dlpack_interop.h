// Torch-free DLPack interop for the `tnd._paged_cuda` bindings (phase 4a).
//
// The Phase-4 boundary is DLPack: Python hands torch tensors across as
// `tensor.__dlpack__()` capsules, and this header reads them into a raw view
// (`TndTensorView`) with ZERO libtorch — it only needs the (stable) DLPack ABI
// structs + the CPython capsule API via pybind11. Proven torch-free + correct by
// the phase-4c graph-capture spike:
// `dlpack_data_ptr(x.__dlpack__())` matched `x.data_ptr()`.
//
// Ownership: we BORROW. `view_from_dlpack` reads the capsule's DLManagedTensor
// without consuming/renaming/deleting it — the Python exporter (torch) keeps
// ownership for the duration of the op call. Do NOT store the pointers past the call.
#pragma once
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <pybind11/pybind11.h>

namespace tnd {
namespace dl {

namespace py = pybind11;

// ---- DLPack ABI (github.com/dmlc/dlpack; stable across versions) -------------
enum DLDeviceType : int32_t { kDLCPU = 1, kDLCUDA = 2, kDLCUDAHost = 3 };
enum DLDataTypeCode : uint8_t { kDLInt = 0, kDLUInt = 1, kDLFloat = 2, kDLBfloat = 4 };

struct DLDevice { int32_t device_type; int32_t device_id; };
struct DLDataType { uint8_t code; uint8_t bits; uint16_t lanes; };
struct DLTensor {
  void* data;
  DLDevice device;
  int32_t ndim;
  DLDataType dtype;
  int64_t* shape;
  int64_t* strides;   // in ELEMENTS (not bytes); may be null = row-major contiguous
  uint64_t byte_offset;
};
struct DLManagedTensor {
  DLTensor dl_tensor;
  void* manager_ctx;
  void (*deleter)(DLManagedTensor*);
};

// ---- Borrowed view over a DLPack capsule -------------------------------------
struct TndTensorView {
  void* data = nullptr;
  int32_t ndim = 0;
  const int64_t* shape = nullptr;
  const int64_t* strides = nullptr;  // element strides, or null if contiguous
  DLDataType dtype{};
  int32_t device_id = 0;

  int64_t size(int i) const { return shape[i]; }
  // Element stride of dim i (row-major fallback when the exporter gave null).
  int64_t stride(int i) const {
    if (strides) return strides[i];
    int64_t s = 1;
    for (int d = ndim - 1; d > i; --d) s *= shape[d];
    return s;
  }
  template <typename T> T* ptr() const {
    return reinterpret_cast<T*>(reinterpret_cast<char*>(data));
  }
  bool is_f16()  const { return dtype.code == kDLFloat  && dtype.bits == 16; }
  bool is_bf16() const { return dtype.code == kDLBfloat && dtype.bits == 16; }
  bool is_f32()  const { return dtype.code == kDLFloat  && dtype.bits == 32; }
  bool is_fp8_e4m3() const { return dtype.code == kDLFloat && dtype.bits == 8; }
  bool is_i32()  const { return dtype.code == kDLInt && dtype.bits == 32; }
};

// Read a `tensor.__dlpack__()` capsule into a borrowed view. BORROWS only — does
// not consume the capsule (no rename to "used_dltensor", no deleter call), so the
// exporter must outlive the op call (it does: the Python tensor is alive across it).
inline TndTensorView view_from_dlpack(const py::capsule& cap) {
  auto* mt = static_cast<DLManagedTensor*>(cap.get_pointer());
  if (mt == nullptr) throw std::runtime_error("tnd.dl: null DLManagedTensor capsule");
  const DLTensor& t = mt->dl_tensor;
  TndTensorView v;
  v.data = reinterpret_cast<void*>(reinterpret_cast<char*>(t.data) + t.byte_offset);
  v.ndim = t.ndim;
  v.shape = t.shape;
  v.strides = t.strides;
  v.dtype = t.dtype;
  v.device_id = t.device.device_id;
  if (t.device.device_type != kDLCUDA)
    throw std::runtime_error("tnd.dl: expected a CUDA tensor (device_type=2), got " +
                             std::to_string(t.device.device_type));
  return v;
}

// ---- DLPack PRODUCER ---------------------------------------------------------
// Export a raw CUDA device buffer as a "dltensor" capsule that `torch.from_dlpack`
// imports into a **writable, borrowed** torch tensor aliasing the buffer. The
// device memory is NOT owned by the capsule (no-op device delete) — the deleter
// frees ONLY the manager holder; the buffer must outlive every imported view (it
// does: CUDAGraphBuffers owns it for the runner's lifetime). Used by the torch-free
// CUDAGraphBuffers getters (Phase 4 / 4c).
struct DlHolder {
  DLManagedTensor mt;
  std::vector<int64_t> shape;  // kept alive; torch reads it during import
};

inline void _dl_holder_deleter(DLManagedTensor* self) {
  delete static_cast<DlHolder*>(self->manager_ctx);  // frees holder, NOT the buffer
}

inline void _dl_capsule_destructor(PyObject* cap) {
  // GC'd unconsumed ("dltensor") → free the holder. If the consumer took it
  // ("used_dltensor"), torch owns it and calls the deleter itself — do nothing.
  if (PyCapsule_IsValid(cap, "dltensor")) {
    auto* mt = static_cast<DLManagedTensor*>(PyCapsule_GetPointer(cap, "dltensor"));
    if (mt && mt->deleter) mt->deleter(mt);
  }
}

inline py::capsule make_cuda_dlpack(void* data, std::vector<int64_t> shape,
                                    uint8_t code, uint8_t bits, int device_id) {
  auto* h = new DlHolder();
  h->shape = std::move(shape);
  h->mt.dl_tensor.data = data;
  h->mt.dl_tensor.device = DLDevice{kDLCUDA, device_id};
  h->mt.dl_tensor.ndim = static_cast<int32_t>(h->shape.size());
  h->mt.dl_tensor.dtype = DLDataType{code, bits, 1};
  h->mt.dl_tensor.shape = h->shape.data();
  h->mt.dl_tensor.strides = nullptr;  // row-major contiguous
  h->mt.dl_tensor.byte_offset = 0;
  h->mt.manager_ctx = h;
  h->mt.deleter = _dl_holder_deleter;
  return py::capsule(static_cast<void*>(&h->mt), "dltensor", _dl_capsule_destructor);
}

}  // namespace dl
}  // namespace tnd
