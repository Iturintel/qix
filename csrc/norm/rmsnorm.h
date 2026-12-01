// CUDA RMSNorm launchers (raw pointers, no torch). Replaces the Triton
// `_rmsnorm_fwd_kernel` and `_fused_add_rmsnorm_kernel` that lived in
// python/tnd/kernels/triton_kernels.py.
//
// Callers: csrc/torch_bindings.cpp (torch ops `tnd_paged::rmsnorm` and
// `tnd_paged::fused_add_rmsnorm`) and csrc/_paged_cuda.cpp (the torch-free
// DLPack module).
#pragma once

#include <cstdint>

#include <cuda_runtime.h>

#include "csrc/norm/rmsnorm_plan.h"

namespace tnd {
namespace norm {

// y[r, :] = (x[r, :] * rstd_r) * w[:], with rstd_r = 1 / sqrt(mean(x[r, :]^2) + eps).
// All math is fp32; each output value is rounded once, on the store.
// x is [n_rows, n_cols]; w is [n_cols]; y is [n_rows, n_cols] and has the weight's
// dtype. x and w dtypes are independent. y may alias x.
// Returns cudaSuccess without launching when n_rows == 0. Returns
// cudaErrorInvalidValue for n_cols <= 0, n_rows < 0, n_rows > INT_MAX or a null
// pointer.
cudaError_t launch_rmsnorm(const void *x, DType x_type, const void *w,
                           DType w_type, void *y, int64_t n_rows, int n_cols,
                           float eps, cudaStream_t stream);

// s = x + residual (fp32); residual_out[r, :] = s rounded to the x dtype;
// out[r, :] = (s * rstd_r) * w[:] rounded to the x dtype, rstd_r as above.
// x, residual, out and residual_out share one dtype (x_type); w may differ.
// out may alias x and residual_out may alias residual.
// Same return values as launch_rmsnorm.
cudaError_t launch_fused_add_rmsnorm(const void *x, const void *residual,
                                     DType x_type, const void *w, DType w_type,
                                     void *out, void *residual_out,
                                     int64_t n_rows, int n_cols, float eps,
                                     cudaStream_t stream);

}  // namespace norm
}  // namespace tnd
