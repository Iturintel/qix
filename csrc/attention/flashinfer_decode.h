// Torch-free paged batch-decode via FlashInfer's C++/CUDA kernels.
//
// This is TND's raw-pointer entry into FlashInfer's decode — no libtorch, no
// flashinfer-python. It replaces the flashinfer-python wrapper (.plan()/.run())
// that python/tnd/flashinfer_attention.py currently uses, so libtnd_paged_cuda.so
// can be built against ANY torch (or none). Feasibility proven by the Phase-0
// spike, a standalone build against FlashInfer's headers:
// links zero libtorch, cosine 1.0 vs flashinfer-python.
//
// The compiled kernels need FlashInfer + CCCL (>= cuda::fast_mod_div) + CUTLASS
// headers at BUILD time only; nothing here is a runtime dependency.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace tnd {

enum class FiDtype { kF16 = 0, kBF16 = 1 };

// Persistent scratch, allocated ONCE and reused across decode steps (mirrors the
// torch.zeros workspace the flashinfer-python wrapper held). float 128MB / int 8MB
// device + 8MB pinned host by default — matches flashinfer/decode.py sizing.
struct FiDecodeWorkspace {
  void* float_buf = nullptr;
  std::size_t float_bytes = 0;
  void* int_buf = nullptr;
  std::size_t int_bytes = 0;
  void* pinned_int = nullptr;  // cudaMallocHost — DecodePlan writes host then memcpys
  std::size_t pinned_bytes = 0;
};

// Allocate/free the workspace. Return cudaError_t as int (0 == cudaSuccess).
int fi_decode_workspace_create(FiDecodeWorkspace& ws, std::size_t float_mb = 128,
                               std::size_t int_mb = 8);
void fi_decode_workspace_destroy(FiDecodeWorkspace& ws);

// Torch-free paged batch decode: out[num_seqs, num_qo_heads, head_dim] =
// attention(q, paged KV). Layout matches TND's KV cache per-layer view
// [num_blocks, num_kv_heads, page_size, head_dim] (FlashInfer HND).
//
//   q            device [num_seqs, num_qo_heads, head_dim]   (dtype)
//   k,v          device [num_blocks, num_kv_heads, page_size, head_dim]  (dtype)
//   out          device [num_seqs, num_qo_heads, head_dim]   (dtype)
//   indptr_dev   device [num_seqs+1] int32   CSR page indptr
//   indices      device [total_pages] int32  CSR page indices
//   last_page_len device [num_seqs] int32
//   indptr_host  HOST   [num_seqs+1] int32   (DecodePlan reads it on the CPU)
//   q_stride_n/h element strides of q (num_qo_heads*head_dim, head_dim for contiguous)
//   sm_scale     softmax scale (1/sqrt(head_dim) unless overridden)
//
// Supported: head_dim in {64,128}, dtype in {f16,bf16}, page_size runtime.
//
//   window_left  -1 = full attention (default); w >= 0 = attend only
//                 [kv_len - 1 - w, kv_len - 1] relative to each query's own
//                 position, FlashInfer's own convention (variants.cuh:64).
//                 This compiles a DIFFERENT kernel instantiation
//                 (DefaultAttention's use_sliding_window template bool):
//                 passing w >= 0 is not free the way changing a plain
//                 runtime scalar would be, so callers that never window
//                 (every model before gpt-oss) see no extra code or cost.
//   lse          device [num_seqs, num_qo_heads] float32, or nullptr. When
//                 non-null, FlashInfer writes each row's log-sum-exp of the
//                 (unnormalized, log2(e)-scaled) attention scores — base 2,
//                 per decode.cuh:908's sm_scale *= log2e and state.cuh:45's
//                 get_lse() = m + log2(d). This is the exact quantity
//                 sink_correction (below) and tests/test_attention_sink.py
//                 expect; a natural-base lse here would silently corrupt it.
//   sink         device [num_qo_heads] float32 learned sink logit per head
//                 (natural units), or nullptr. Non-null applies the output
//                 correction `out *= 1 / (1 + 2**(sink*log2(e) - lse))` in
//                 place after the decode kernel, on the same stream — exact,
//                 and correct even when split-KV merges partial states first
//                 (the correction reads the MERGED lse, not a partial one).
//                 Requires lse != nullptr; TORCH_CHECK's the caller if not.
//
// Vanilla attention otherwise (no soft-cap / alibi). Returns cudaError_t.
int flashinfer_paged_decode(int head_dim, FiDtype dtype, const void* q, const void* k,
                            const void* v, void* out, const int32_t* indptr_dev,
                            const int32_t* indices, const int32_t* last_page_len,
                            const int32_t* indptr_host, int num_seqs, int num_qo_heads,
                            int num_kv_heads, int page_size, int q_stride_n,
                            int q_stride_h, double sm_scale, FiDecodeWorkspace& ws,
                            cudaStream_t stream, int window_left = -1,
                            float* lse = nullptr, const float* sink = nullptr);

}  // namespace tnd
