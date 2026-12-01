/* tensor.h -- a borrowed tensor across the plugin boundary (frozen at v1).
 *
 * Layout-compatible with DLPack's DLTensor (csrc/core/dlpack_interop.h), so the
 * Python side hands down a `__dlpack__()` capsule's tensor with no copy. No
 * libtorch type crosses the ABI. The engine owns every tensor; a provider keeps
 * no pointer past the call unless its kind's contract says so.
 */
#ifndef TND_PLUGIN_TENSOR_H
#define TND_PLUGIN_TENSOR_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* DLDeviceType values used by TND. */
#define TND_DEVICE_CPU       1
#define TND_DEVICE_CUDA      2
#define TND_DEVICE_CUDA_HOST 3

/* DLDataTypeCode values used by TND. */
#define TND_DTYPE_INT    0u
#define TND_DTYPE_UINT   1u
#define TND_DTYPE_FLOAT  2u
#define TND_DTYPE_BFLOAT 4u
/* tnd_dtype.code carries any DLPack type code; FP8 and FP4 use DLPack's own codes
 * (DLPack 1.1 and later). They are not repeated here: the DLPack header torch
 * ships (ATen/dlpack.h, torch 2.8) stops at kDLBool, so this header set does not
 * name values it could not check. */

typedef struct tnd_device {
  int32_t device_type; /* TND_DEVICE_* */
  int32_t device_id;
} tnd_device;

typedef struct tnd_dtype {
  uint8_t code;  /* TND_DTYPE_* */
  uint8_t bits;
  uint16_t lanes;
} tnd_dtype;

/* Same field order and types as DLTensor. strides are in elements; NULL means
 * row-major contiguous. This struct has no struct_size: it IS DLTensor, and
 * DLPack fixes it. */
typedef struct tnd_tensor {
  void *data;
  tnd_device device;
  int32_t ndim;
  tnd_dtype dtype;
  const int64_t *shape;
  const int64_t *strides;
  uint64_t byte_offset;
} tnd_tensor;

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* TND_PLUGIN_TENSOR_H */
