// The boundary between torch_bindings.cpp (C++17, Torch headers) and the
// vendored FlashMLA SM100 sparse prefill (C++20, CUTLASS 4.3.5-dev, no Torch).
//
// Only plain pointers, integers and a stream cross it, so neither side needs
// the other's headers or language mode. torch_bindings.cpp checks every tensor
// and fills this struct; flashmla_sparse_prefill_sm100.cu turns it into
// FlashMLA's SparseAttnFwdParams and launches the head-64, d_qk = 512 kernel.
#pragma once

#include <cstdint>

#include <cuda_runtime_api.h>

namespace tnd {

// One sparse-attention forward over ONE key table. Shapes are FlashMLA's
// (csrc/kernels/params.h, SparseAttnFwdParams):
//
//   q           [s_q, h_q, d_qk]     bf16, last dim contiguous
//   kv          [s_kv, 1, d_qk]      bf16, last dim contiguous; value == key
//   indices     [s_q, 1, topk]       int32 row ids into kv; -1 or >= s_kv = none
//   topk_length [s_q]                int32; row t reads indices[t, 0, :len]
//   attn_sink   [h_q]                fp32 logit added to the denominator
//   out         [s_q, h_q, d_v]      bf16, contiguous
//   max_logits  [s_q, h_q]           fp32 scratch the kernel writes
//   lse         [s_q, h_q]           fp32 scratch the kernel writes
//
// Strides are in elements. The kernel needs h_q == 64, d_qk == d_v == 512,
// topk a multiple of 64 and >= 128.
struct FlashMlaSparsePrefillArgs {
  int s_q = 0;
  int s_kv = 0;
  int h_q = 0;
  int d_qk = 0;
  int d_v = 0;
  int topk = 0;
  float sm_scale = 0.0f;

  const void *q = nullptr;
  int stride_q_s = 0;
  int stride_q_h = 0;

  const void *kv = nullptr;
  int stride_kv_s = 0;

  const int32_t *indices = nullptr;
  int stride_indices_s = 0;

  const int32_t *topk_length = nullptr;
  const float *attn_sink = nullptr;

  void *out = nullptr;
  float *max_logits = nullptr;
  float *lse = nullptr;

  // The fp8 epilogue (DeepSeek-V4 wo_a's input), all four set or none. With
  // them the kernel writes out_fp8 [s_q, h_q * 512] e4m3 + out_sf int32
  // [h_q * 512 / 512, sf_ld] (DeepGEMM's packed E8M0, M-major) and never `out`.
  void *out_fp8 = nullptr;
  void *out_sf = nullptr;
  const float *rope_freqs = nullptr;  // [max_pos, 32, 2] fp32
  const int64_t *rope_pos = nullptr;  // [s_q]
  int sf_ld = 0;                      // round_up(s_q, 4)

  cudaStream_t stream = nullptr;
};

// Launches the kernel on args.stream. No host read of any device buffer, so a
// CUDA-graph capture can record it. Throws (std::exception) on a shape the
// kernel refuses or a launch error.
void flashmla_sparse_prefill_sm100(const FlashMlaSparsePrefillArgs &args);

} // namespace tnd
