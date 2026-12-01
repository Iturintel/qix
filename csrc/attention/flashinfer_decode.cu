// Torch-free FlashInfer paged batch-decode. Impl of flashinfer_decode.h.
// Mirrors FlashInfer csrc/batch_decode.cu Plan+Run, stripped of TensorView/torch:
// raw device pointers + a caller-owned workspace. No libtorch in this TU.
#include "csrc/attention/flashinfer_decode.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <flashinfer/allocator.h>              // GetPtrFromBaseOffset
#include <flashinfer/attention/decode.cuh>     // BatchDecodeWithPagedKVCacheDispatched
#include <flashinfer/attention/scheduler.cuh>  // DecodePlan, DecodePlanInfo, WorkEstimation
#include <flashinfer/attention/variants.cuh>   // DefaultAttention
#include <flashinfer/layout.cuh>               // QKVLayout
#include <flashinfer/page.cuh>                 // paged_kv_t
#include <flashinfer/pos_enc.cuh>              // PosEncodingMode
#include <flashinfer/utils.cuh>                // DISPATCH_GQA_GROUP_SIZE

namespace tnd {
namespace {

// The decode Params struct FlashInfer's kernels expect (from
// batch_decode_customize_config.jinja, vanilla additional-params), templated on dtype.
template <typename DType>
struct DecParams {
  using DTypeQ = DType;
  using DTypeKV = DType;
  using DTypeO = DType;
  using IdType = int32_t;

  DTypeQ* q;
  flashinfer::paged_kv_t<DTypeKV, IdType> paged_kv;
  DTypeO* o;
  float* lse;

  float* maybe_alibi_slopes;
  double logits_soft_cap;
  double sm_scale;
  double rope_rcp_scale;
  double rope_rcp_theta;

  uint32_t padded_batch_size;
  uint32_t num_qo_heads;
  IdType q_stride_n;
  IdType q_stride_h;
  int32_t window_left;
  bool enable_pdl;

  IdType* request_indices;
  IdType* kv_tile_indices;
  IdType* o_indptr;
  IdType* kv_chunk_size_ptr;
  bool* block_valid_mask;
  bool partition_kv;

  __host__ __device__ __forceinline__ int32_t get_qo_len(int32_t) const { return 1; }
  __host__ __device__ __forceinline__ int32_t get_kv_len(int32_t b) const {
    return paged_kv.get_length(b);
  }
};

// One thread per (row, head, dim): out[row,head,:] *= 1 / (1 + 2**(sink[head]
// * log2(e) - lse[row,head])). lse is FlashInfer's own base-2 log-sum-exp
// (see flashinfer_decode.h's doc comment); sink is the natural-unit learned
// logit. Reference and the derivation: tests/test_attention_sink.py. A
// `-inf` sink gives a factor of exactly 1.0 (exp2(-inf) == 0), so a model
// with no sink on some layers can pass a `-inf` row and get today's output
// back bit-for-bit, matching the CPU test's null-sink case.
constexpr float kLog2E = 1.4426950408889634f;

template <typename DType>
__global__ void sink_correction_kernel(DType* out, const float* lse, const float* sink,
                                       uint32_t num_qo_heads, uint32_t head_dim) {
  const uint32_t row = blockIdx.x;
  const uint32_t head = blockIdx.y;
  const uint32_t d = threadIdx.x;
  if (d >= head_dim) return;
  const float factor =
      1.0f / (1.0f + exp2f(sink[head] * kLog2E - lse[row * num_qo_heads + head]));
  DType* o = out + (static_cast<size_t>(row) * num_qo_heads + head) * head_dim + d;
  *o = static_cast<DType>(static_cast<float>(*o) * factor);
}

template <uint32_t HEAD_DIM, bool SLIDING, typename DType>
cudaError_t run_decode(const void* q, const void* k, const void* v, void* out,
                       const int32_t* indptr_dev, const int32_t* indices,
                       const int32_t* last_page_len, const int32_t* indptr_host,
                       int num_seqs, int num_qo_heads, int num_kv_heads, int page_size,
                       int q_stride_n, int q_stride_h, double sm_scale,
                       FiDecodeWorkspace& ws, cudaStream_t stream, int window_left,
                       float* lse, const float* sink) {
  using namespace flashinfer;
  using Params = DecParams<DType>;
  // SLIDING is a compile-time choice (CLAUDE.md: a setting that silently
  // slows or changes behavior from an environment flag is a defect; here it
  // is not an env flag at all -- it is chosen per call from window_left, see
  // flashinfer_paged_decode below). variants.cuh:88's mask check is inside
  // `if constexpr (use_sliding_window)`, so SLIDING=false compiles out the
  // window test entirely: a non-windowed layer pays nothing for this change.
  using Variant = DefaultAttention</*mask=*/false, SLIDING, /*softcap=*/false,
                                   /*alibi=*/false>;
  constexpr PosEncodingMode POS = PosEncodingMode::kNone;

  paged_kv_t<DType, int32_t> paged_kv(
      (uint32_t)num_kv_heads, (uint32_t)page_size, HEAD_DIM, (uint32_t)num_seqs,
      QKVLayout::kHND, (DType*)k, (DType*)v, (int32_t*)indices, (int32_t*)indptr_dev,
      (int32_t*)last_page_len);

  DecodePlanInfo plan_info;
  cudaError_t st = cudaSuccess;
  DISPATCH_GQA_GROUP_SIZE(num_qo_heads / num_kv_heads, GROUP_SIZE, {
    auto wef = BatchDecodeWithPagedKVCacheWorkEstimationDispatched<GROUP_SIZE, HEAD_DIM,
                                                                   POS, Variant, Params>;
    st = DecodePlan<HEAD_DIM, POS, Variant, Params>(
        ws.float_buf, ws.float_bytes, ws.int_buf, ws.pinned_int, ws.int_bytes, plan_info,
        (int32_t*)indptr_host, (uint32_t)num_seqs, (uint32_t)num_qo_heads,
        (uint32_t)page_size, /*enable_cuda_graph=*/false, stream, wef);
  });
  if (st != cudaSuccess) return st;

  Params params{};
  params.q = (DType*)q;
  params.paged_kv = paged_kv;
  params.o = (DType*)out;
  params.lse = lse;
  params.maybe_alibi_slopes = nullptr;
  params.logits_soft_cap = 0.0;
  params.sm_scale = sm_scale;
  params.rope_rcp_scale = 0.0;
  params.rope_rcp_theta = 0.0;
  params.num_qo_heads = (uint32_t)num_qo_heads;
  params.q_stride_n = q_stride_n;
  params.q_stride_h = q_stride_h;
  params.window_left = window_left;
  params.enable_pdl = false;
  params.partition_kv = false;
  params.request_indices = GetPtrFromBaseOffset<int32_t>(ws.int_buf, plan_info.request_indices_offset);
  params.kv_tile_indices = GetPtrFromBaseOffset<int32_t>(ws.int_buf, plan_info.kv_tile_indices_offset);
  params.o_indptr = GetPtrFromBaseOffset<int32_t>(ws.int_buf, plan_info.o_indptr_offset);
  params.kv_chunk_size_ptr = GetPtrFromBaseOffset<int32_t>(ws.int_buf, plan_info.kv_chunk_size_ptr_offset);

  DType* tmp_v = nullptr;
  float* tmp_s = nullptr;
  if (plan_info.split_kv) {
    tmp_v = GetPtrFromBaseOffset<DType>(ws.float_buf, plan_info.v_offset);
    tmp_s = GetPtrFromBaseOffset<float>(ws.float_buf, plan_info.s_offset);
    if (plan_info.enable_cuda_graph)
      params.block_valid_mask =
          GetPtrFromBaseOffset<bool>(ws.int_buf, plan_info.block_valid_mask_offset);
  }
  params.padded_batch_size = plan_info.padded_batch_size;

  st = BatchDecodeWithPagedKVCacheDispatched<HEAD_DIM, POS, Variant>(params, tmp_v, tmp_s,
                                                                      /*enable_pdl=*/false,
                                                                      stream);
  if (st != cudaSuccess || sink == nullptr) return st;

  // Split-KV merges every chunk's partial lse into `lse` before returning
  // (decode.cuh's MergeStates writes the combined value back into the same
  // pointer), so this always reads the row's TRUE lse, never a partial one.
  dim3 grid(num_seqs, num_qo_heads);
  sink_correction_kernel<DType><<<grid, HEAD_DIM, 0, stream>>>(
      (DType*)out, lse, sink, (uint32_t)num_qo_heads, HEAD_DIM);
  return cudaGetLastError();
}

}  // namespace

int fi_decode_workspace_create(FiDecodeWorkspace& ws, std::size_t float_mb,
                               std::size_t int_mb) {
  ws.float_bytes = float_mb << 20;
  ws.int_bytes = int_mb << 20;
  ws.pinned_bytes = int_mb << 20;
  cudaError_t e = cudaMalloc(&ws.float_buf, ws.float_bytes);
  if (e != cudaSuccess) return (int)e;
  e = cudaMalloc(&ws.int_buf, ws.int_bytes);
  if (e != cudaSuccess) return (int)e;
  e = cudaMallocHost(&ws.pinned_int, ws.pinned_bytes);
  return (int)e;
}

void fi_decode_workspace_destroy(FiDecodeWorkspace& ws) {
  if (ws.float_buf) cudaFree(ws.float_buf);
  if (ws.int_buf) cudaFree(ws.int_buf);
  if (ws.pinned_int) cudaFreeHost(ws.pinned_int);
  ws = FiDecodeWorkspace{};
}

int flashinfer_paged_decode(int head_dim, FiDtype dtype, const void* q, const void* k,
                            const void* v, void* out, const int32_t* indptr_dev,
                            const int32_t* indices, const int32_t* last_page_len,
                            const int32_t* indptr_host, int num_seqs, int num_qo_heads,
                            int num_kv_heads, int page_size, int q_stride_n,
                            int q_stride_h, double sm_scale, FiDecodeWorkspace& ws,
                            cudaStream_t stream, int window_left, float* lse,
                            const float* sink) {
  if (sink != nullptr && lse == nullptr) return (int)cudaErrorInvalidValue;
  const bool sliding = window_left >= 0;
#define TND_FI_CALL(HD, SL, DT)                                                            \
  run_decode<HD, SL, DT>(q, k, v, out, indptr_dev, indices, last_page_len, indptr_host,    \
                        num_seqs, num_qo_heads, num_kv_heads, page_size, q_stride_n,       \
                        q_stride_h, sm_scale, ws, stream, window_left, lse, sink)
  cudaError_t st;
  if (dtype == FiDtype::kF16) {
    st = (head_dim == 128)
             ? (sliding ? TND_FI_CALL(128, true, half) : TND_FI_CALL(128, false, half))
         : (head_dim == 64)
             ? (sliding ? TND_FI_CALL(64, true, half) : TND_FI_CALL(64, false, half))
             : cudaErrorInvalidValue;
  } else {
    st = (head_dim == 128)
             ? (sliding ? TND_FI_CALL(128, true, __nv_bfloat16)
                        : TND_FI_CALL(128, false, __nv_bfloat16))
         : (head_dim == 64)
             ? (sliding ? TND_FI_CALL(64, true, __nv_bfloat16)
                        : TND_FI_CALL(64, false, __nv_bfloat16))
             : cudaErrorInvalidValue;
  }
#undef TND_FI_CALL
  return (int)st;
}

}  // namespace tnd
