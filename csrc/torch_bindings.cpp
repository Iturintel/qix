// torch.library registration for TND paged attention ops.
// Registers C++/CUDA ops with PyTorch's dispatcher, enabling Python calls via
// torch.ops.tnd_paged.{op_name}. Dispatch pattern follows vLLM's
// csrc/torch_bindings.cpp and csrc/attention/paged_attention_v1.cu.

#define TND_HAS_CUDA
#ifdef TND_HAS_CUDA

#include <atomic>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include <cstdio>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/custom_class.h>
#include <torch/library.h>
#include <torch/torch.h>
#if defined(TND_ENABLE_FP8) || defined(TND_ENABLE_FP8_GEMM)
#include <cuda_fp8.h>
#endif

#include "csrc/core/cuda_graph_buffers.h"
#include "csrc/norm/rmsnorm.h" // tnd::norm::launch_rmsnorm, launch_fused_add_rmsnorm
#include "csrc/sampling/spec_verify.cuh" // tnd::launch_spec_verify_T
#ifdef TND_ENABLE_FLASHINFER
#include "csrc/attention/flashinfer_decode.h" // tnd::flashinfer_paged_decode (torch-free kernel)
#endif
#ifdef TND_ENABLE_FLASHMLA_SM100
#include <exception>

#include "csrc/attention/flashmla_sm100/flashmla_sparse_prefill.h" // tnd::flashmla_sparse_prefill_sm100
#endif

namespace tnd {

// ============================================================================
// Shared-core engagement telemetry
// ============================================================================
// EVERY engine (native tnd server, the trt_accel sampler wedge, the vLLM
// TndScheduler) drives the SAME C++ ops below. Counting invocations HERE, in
// the shared core, is the single source of truth for "did our core actually run
// this engine's decode path - no per-adapter Python duplication. Relaxed
// atomics: hot-path cost is one uncontended add. The first invocation of each
// op emits a greppable [TND-ENGAGE][core] line to stderr (the server log), so
// operators and the benchmark harness can prove attachment uniformly across all
// engines.
namespace {
std::atomic<uint64_t> g_engage_fused_greedy{0};
std::atomic<uint64_t> g_engage_fused_sample{0};
std::atomic<uint64_t> g_engage_cascade{0};
std::atomic<uint64_t> g_engage_cascade_graph{0};
std::atomic<uint64_t> g_engage_fp8_w8a8{0};
std::atomic<uint64_t> g_engage_int8_w8a8{0};
std::atomic<uint64_t> g_engage_w4a16{0};
std::atomic<uint64_t> g_engage_marlin_w4a16{0};

inline void engage_mark(std::atomic<uint64_t> &counter, const char *op) {
  if (counter.fetch_add(1, std::memory_order_relaxed) == 0) {
    std::fprintf(
        stderr,
        "[TND-ENGAGE][core] %s LIVE - first invocation; the shared TND "
        "C++ core is executing this engine's decode path.\n",
        op);
    std::fflush(stderr);
  }
}
} // namespace

extern "C" void engage_mark_int8_w8a8() {
  engage_mark(g_engage_int8_w8a8, "int8_w8a8_linear");
}

// Fire the FP8 W8A8 engagement marker from C++ for the vLLM-native path.
// The vLLM upstream cutlass_scaled_mm does NOT call our engage_mark (it's
// vLLM's own op), so the Python plugin must emit the marker. But a Python
// print is constant-folded out of the compiled graph, forcing --enforce-eager.
// This thin no-op torch op fires the marker from C++ (traces or graph-breaks
// cleanly under torch.compile, NO crash), letting the FP8 arm keep CUDA graphs.
void engage_mark_fp8_native_torch() {
  engage_mark(g_engage_fp8_w8a8, "fp8_w8a8_linear");
}

extern "C" void engage_mark_w4a16() {
  engage_mark(g_engage_w4a16, "w4a16_linear");
}

extern "C" void engage_mark_marlin_w4a16() {
  engage_mark(g_engage_marlin_w4a16, "marlin_w4a16_linear");
}

// Read the per-op invocation counters as an int64 CPU tensor. Slots are
// append-only: [fused_greedy, fused_sample, cascade, cascade_graph, fp8_w8a8,
// int8_w8a8,
//  w4a16_reference, marlin_w4a16_fast]. Device-agnostic so any engine's Python
// adapter (or a harness) can assert the core actually fired.
torch::Tensor engagement_counts_torch() {
  auto t = torch::empty({8}, torch::dtype(torch::kInt64).device(torch::kCPU));
  auto *p = t.data_ptr<int64_t>();
  p[0] = static_cast<int64_t>(
      g_engage_fused_greedy.load(std::memory_order_relaxed));
  p[1] = static_cast<int64_t>(
      g_engage_fused_sample.load(std::memory_order_relaxed));
  p[2] = static_cast<int64_t>(g_engage_cascade.load(std::memory_order_relaxed));
  p[3] = static_cast<int64_t>(
      g_engage_cascade_graph.load(std::memory_order_relaxed));
  p[4] =
      static_cast<int64_t>(g_engage_fp8_w8a8.load(std::memory_order_relaxed));
  p[5] =
      static_cast<int64_t>(g_engage_int8_w8a8.load(std::memory_order_relaxed));
  p[6] = static_cast<int64_t>(g_engage_w4a16.load(std::memory_order_relaxed));
  p[7] = static_cast<int64_t>(
      g_engage_marlin_w4a16.load(std::memory_order_relaxed));
  return t;
}

// Zero all counters (a benchmark harness resets before a pass, reads after).
void engagement_reset_torch() {
  g_engage_fused_greedy.store(0, std::memory_order_relaxed);
  g_engage_fused_sample.store(0, std::memory_order_relaxed);
  g_engage_cascade.store(0, std::memory_order_relaxed);
  g_engage_cascade_graph.store(0, std::memory_order_relaxed);
  g_engage_fp8_w8a8.store(0, std::memory_order_relaxed);
  g_engage_int8_w8a8.store(0, std::memory_order_relaxed);
  g_engage_w4a16.store(0, std::memory_order_relaxed);
  g_engage_marlin_w4a16.store(0, std::memory_order_relaxed);
}

// ============================================================================
// Forward declarations
// ============================================================================

void launch_fused_penalties(float *logits, const int *output_tokens,
                            const int *output_lens, const float *rep_penalties,
                            const float *freq_penalties,
                            const float *pres_penalties, int num_seqs,
                            int vocab_size, int max_output_len,
                            cudaStream_t stream);

void launch_batched_sampling(const float *probs, int *sampled_tokens,
                             const uint64_t *seeds, const uint64_t *offsets,
                             int num_seqs, int vocab_size, cudaStream_t stream);

void launch_apply_grammar_penalty(float *logits, const uint32_t *bitmasks,
                                  int batch_size, int vocab_size,
                                  cudaStream_t stream);

void launch_fused_greedy_sample(const float *logits, const uint32_t *bitmasks,
                                const int32_t *eos_ids, int *next_tokens,
                                int *finished, int batch_size, int vocab_size,
                                int num_eos, cudaStream_t stream);

// Templated dtype-aware launchers (fp32 / fp16 / bf16). Pointer cast happens
// in the binding below — torch's at::Half is binary-compatible with __half
// and at::BFloat16 is binary-compatible with __nv_bfloat16, so reinterpret_cast
// is safe across the FFI boundary.
template <typename T>
void launch_apply_grammar_penalty_T(T *logits, const uint32_t *bitmasks,
                                    int batch_size, int vocab_size,
                                    cudaStream_t stream, int bitmask_words);

template <typename T>
void launch_fused_greedy_sample_T(const T *logits, const uint32_t *bitmasks,
                                  const int32_t *eos_ids, int *next_tokens,
                                  int *finished, int batch_size, int vocab_size,
                                  int num_eos, cudaStream_t stream,
                                  int bitmask_words);

template <typename T>
void launch_fused_sample_T(const T *logits, const uint32_t *bitmasks,
                           const float *temperatures, const int32_t *top_ks,
                           const float *top_ps, const float *min_ps,
                           const uint64_t *seeds, const uint64_t *offsets,
                           const int32_t *eos_ids, int32_t *next_tokens,
                           int32_t *finished, int batch_size, int vocab_size,
                           int num_eos, cudaStream_t stream, int bitmask_words);

// Paged attention V1 launcher (from csrc/attention/paged_attention_v1.cu)
template <typename scalar_t, typename cache_t, int HEAD_SIZE, int BLOCK_SIZE,
          int NUM_THREADS>
void paged_attention_v1_launcher(scalar_t *out, const scalar_t *q,
                                 const cache_t *key_cache,
                                 const cache_t *value_cache,
                                 const int *block_tables, const int *seq_lens,
                                 float scale, int num_seqs, int num_heads,
                                 int num_kv_heads, int max_num_blocks_per_seq,
                                 int q_stride, int kv_block_stride,
                                 int kv_head_stride, const float *k_scale_ptr,
                                 const float *v_scale_ptr, cudaStream_t stream);

// Paged attention V2 launcher (from csrc/attention/paged_attention_v2.cu).
// V2 partitions over seq_len for parallelism at long context: each (seq, head)
// gets `max_num_partitions = ceil(max_seq_len / 512)` thread blocks instead
// of just one. A separate reduce kernel merges per-partition partials.
template <typename scalar_t, typename cache_t, int HEAD_SIZE, int BLOCK_SIZE,
          int NUM_THREADS, int PARTITION_SIZE>
void paged_attention_v2_launcher(
    scalar_t *out, float *exp_sums, float *max_logits, scalar_t *tmp_out,
    const scalar_t *q, const cache_t *key_cache, const cache_t *value_cache,
    const int *block_tables, const int *seq_lens, float scale, int num_seqs,
    int num_heads, int num_kv_heads, int max_num_blocks_per_seq, int q_stride,
    int kv_block_stride, int kv_head_stride, int max_seq_len,
    cudaStream_t stream);

// Paged attention TMA launcher (from csrc/attention/paged_attention_tma.cu).
// SM90+ (H100/B200) TMA-based paged attention v3. Replaces per-thread scalar
// K/V loads with hardware async tile copies (cp.async.bulk). Falls back to v2
// on SM80 (A100) — the dispatch below selects this path only when the device
// compute capability is >= 9.
template <typename scalar_t, typename cache_t, int HEAD_SIZE, int BLOCK_SIZE,
          int NUM_THREADS, int PARTITION_SIZE>
void paged_attention_tma_launcher(
    scalar_t *out, float *exp_sums, float *max_logits, scalar_t *tmp_out,
    const scalar_t *q, const cache_t *key_cache, const cache_t *value_cache,
    const int *block_tables, const int *seq_lens, float scale, int num_seqs,
    int num_heads, int num_kv_heads, int max_num_blocks_per_seq, int q_stride,
    int kv_block_stride, int kv_head_stride, int max_seq_len,
    cudaStream_t stream, const float *k_scale_ptr = nullptr,
    const float *v_scale_ptr = nullptr);

// TMA (v3) activation gate lives in csrc/attention/paged_attention_tma.cu and
// is declared in paged_attention_tma.cuh — ONE definition shared with
// csrc/_paged_cuda.cpp. Previously each file carried its own static copy, and
// both drifted: the comments promised "Set TND_ENABLE_TMA=1 to opt in" while
// the code returned true unconditionally on SM90+ and nothing read that
// variable. See the header for the resolution order.
//
// Declared here rather than by including paged_attention_tma.cuh: this file is
// host-compiled and that header pulls in CUTLASS device headers.
bool tnd_sm90_supported();
void tnd_tma_latch_off(cudaError_t err);
bool tnd_tma_latch_armed();
void tnd_tma_mark_live();

// Paged attention CASCADE launcher (from csrc/attention/cascade_attention.cu).
// Shared-prefix decode: one amortized pass over common_block_table + per-seq
// tail passes, merged via LSE. Allocates no scratch — caller provides
// exp_sums/max_logits/tmp_out sized [num_seqs, num_heads,
// p_parts+1(,head_size)].
template <typename scalar_t, typename cache_t, int HEAD_SIZE, int BLOCK_SIZE,
          int NUM_THREADS>
void paged_attention_cascade_launcher(
    scalar_t *out, const scalar_t *q, const cache_t *key_cache,
    const cache_t *value_cache, const int *block_tables, const int *seq_lens,
    const int *common_block_table, int num_cascade_blocks, float scale,
    int num_seqs, int num_heads, int num_kv_heads, int max_num_blocks_per_seq,
    int q_stride, int kv_block_stride, int kv_head_stride, int partition_size,
    float *exp_sums, float *max_logits, scalar_t *tmp_out, cudaStream_t stream);

template <typename scalar_t, typename cache_t, int HEAD_SIZE, int BLOCK_SIZE,
          int NUM_THREADS>
void paged_attention_cascade_graph_launcher(
    scalar_t *out, const scalar_t *q, const cache_t *key_cache,
    const cache_t *value_cache, const int *block_tables, const int *seq_lens,
    const int *common_block_table, const int *num_cascade_blocks_ptr,
    int max_cascade_blocks, float scale, int num_seqs, int num_heads,
    int num_kv_heads, int max_num_blocks_per_seq, int q_stride,
    int kv_block_stride, int kv_head_stride, int partition_size,
    float *exp_sums, float *max_logits, scalar_t *tmp_out, cudaStream_t stream);

// reshape_and_cache launcher (from csrc/cache_kernels.cu)
template <typename scalar_t, typename cache_t, int BLOCK_SIZE>
void reshape_and_cache_launcher(const scalar_t *key, const scalar_t *value,
                                cache_t *key_cache, cache_t *value_cache,
                                const int *slot_mapping,
                                const float *k_scale_ptr,
                                const float *v_scale_ptr, int num_tokens,
                                int num_kv_heads, int head_size, int key_stride,
                                int value_stride, cudaStream_t stream);

// reshape_and_cache_mla launcher (from csrc/cache_kernels.cu). Writes the
// per-token latent vector (ckv + k_pe, no head dim) into the MLA latent cache
// [num_blocks, block_size, latent_dim]. fp16 + bf16, block_size {8, 16, 32}.
template <typename scalar_t, int BLOCK_SIZE>
void reshape_and_cache_mla_launcher(const scalar_t *latent,
                                    scalar_t *latent_cache,
                                    const int *slot_mapping, int num_tokens,
                                    int latent_dim, int latent_stride,
                                    cudaStream_t stream);

// block_table_to_csr launcher (from csrc/cache_kernels.cu). Fused, sync-free
// (block_table, seq_lens) -> FlashInfer paged-KV CSR. indices is over-allocated
// to [num_seqs * max_blocks_per_seq]; logical length is indptr[num_seqs].
void block_table_to_csr_launcher(const int *block_table, const int *seq_lens,
                                 int page_size, int num_seqs,
                                 int max_blocks_per_seq, int *indptr,
                                 int *indices, int *last_page_len,
                                 cudaStream_t stream);

// ============================================================================
// Existing sampling op wrappers
// ============================================================================

void fused_penalties_torch(torch::Tensor logits, torch::Tensor output_tokens,
                           torch::Tensor output_lens,
                           torch::Tensor rep_penalties,
                           torch::Tensor freq_penalties,
                           torch::Tensor pres_penalties) {
  int num_seqs = logits.size(0);
  int vocab_size = logits.size(1);
  int max_output_len = output_tokens.size(1);

  launch_fused_penalties(
      logits.data_ptr<float>(), output_tokens.data_ptr<int>(),
      output_lens.data_ptr<int>(), rep_penalties.data_ptr<float>(),
      freq_penalties.data_ptr<float>(), pres_penalties.data_ptr<float>(),
      num_seqs, vocab_size, max_output_len, at::cuda::getCurrentCUDAStream());
}

torch::Tensor batched_sampling_torch(torch::Tensor probs, torch::Tensor seeds,
                                     torch::Tensor offsets) {
  int num_seqs = probs.size(0);
  int vocab_size = probs.size(1);

  auto sampled = torch::empty({num_seqs}, probs.options().dtype(torch::kInt32));

  launch_batched_sampling(probs.data_ptr<float>(), sampled.data_ptr<int>(),
                          seeds.data_ptr<uint64_t>(),
                          offsets.data_ptr<uint64_t>(), num_seqs, vocab_size,
                          at::cuda::getCurrentCUDAStream());

  return sampled;
}

void apply_grammar_penalty_torch(torch::Tensor logits, torch::Tensor bitmasks) {
  int batch_size = logits.size(0);
  int vocab_size = logits.size(1);
  auto stream = at::cuda::getCurrentCUDAStream();
  // the mask's own row width, not the logits'
  int bmw = bitmasks.dim() == 2 ? static_cast<int>(bitmasks.size(1)) : 0;
  const uint32_t *mask_ptr =
      reinterpret_cast<const uint32_t *>(bitmasks.data_ptr());
  switch (logits.scalar_type()) {
  case at::kFloat:
    launch_apply_grammar_penalty_T<float>(logits.data_ptr<float>(), mask_ptr,
                                          batch_size, vocab_size, stream, bmw);
    break;
  case at::kHalf:
    launch_apply_grammar_penalty_T<__half>(
        reinterpret_cast<__half *>(logits.data_ptr<at::Half>()), mask_ptr,
        batch_size, vocab_size, stream, bmw);
    break;
  case at::kBFloat16:
    launch_apply_grammar_penalty_T<__nv_bfloat16>(
        reinterpret_cast<__nv_bfloat16 *>(logits.data_ptr<at::BFloat16>()),
        mask_ptr, batch_size, vocab_size, stream, bmw);
    break;
  default:
    TORCH_CHECK(false, "apply_grammar_penalty: unsupported logits dtype ",
                logits.scalar_type(),
                " — expected float32, float16, or bfloat16");
  }
}

void fused_greedy_sample_torch(torch::Tensor logits, torch::Tensor bitmasks,
                               torch::Tensor eos_ids, torch::Tensor next_tokens,
                               torch::Tensor finished) {
  engage_mark(g_engage_fused_greedy, "fused_greedy_sample");
  int batch_size = logits.size(0);
  int vocab_size = logits.size(1);
  int num_eos = eos_ids.size(0);
  auto stream = at::cuda::getCurrentCUDAStream();
  // the mask's own row width, not the logits'
  int bmw = bitmasks.dim() == 2 ? static_cast<int>(bitmasks.size(1)) : 0;
  const uint32_t *mask_ptr =
      reinterpret_cast<const uint32_t *>(bitmasks.data_ptr());

  switch (logits.scalar_type()) {
  case at::kFloat:
    launch_fused_greedy_sample_T<float>(
        logits.data_ptr<float>(), mask_ptr, eos_ids.data_ptr<int32_t>(),
        next_tokens.data_ptr<int>(), finished.data_ptr<int>(), batch_size,
        vocab_size, num_eos, stream, bmw);
    break;
  case at::kHalf:
    launch_fused_greedy_sample_T<__half>(
        reinterpret_cast<const __half *>(logits.data_ptr<at::Half>()), mask_ptr,
        eos_ids.data_ptr<int32_t>(), next_tokens.data_ptr<int>(),
        finished.data_ptr<int>(), batch_size, vocab_size, num_eos, stream, bmw);
    break;
  case at::kBFloat16:
    launch_fused_greedy_sample_T<__nv_bfloat16>(
        reinterpret_cast<const __nv_bfloat16 *>(
            logits.data_ptr<at::BFloat16>()),
        mask_ptr, eos_ids.data_ptr<int32_t>(), next_tokens.data_ptr<int>(),
        finished.data_ptr<int>(), batch_size, vocab_size, num_eos, stream, bmw);
    break;
  default:
    TORCH_CHECK(false, "fused_greedy_sample: unsupported logits dtype ",
                logits.scalar_type(),
                " — expected float32, float16, or bfloat16");
  }
}

// Fused non-greedy draw: one launch does grammar-mask + temperature + softmax
// + top-k + top-p + min-p + renormalize + multinomial(Philox). Per-row params
// (temperatures/top_ks/top_ps/min_ps/seeds/offsets) are [batch] device tensors;
// bitmasks is [batch, ceil(vocab/32)] uint32 (SET bit == allowed, all-allow =
// -1). Writes next_tokens[batch] int32 and finished[batch] int32(0/1). See
// csrc/sampling/fused_sample.cu.
void fused_sample_torch(torch::Tensor logits, torch::Tensor bitmasks,
                        torch::Tensor temperatures, torch::Tensor top_ks,
                        torch::Tensor top_ps, torch::Tensor min_ps,
                        torch::Tensor seeds, torch::Tensor offsets,
                        torch::Tensor eos_ids, torch::Tensor next_tokens,
                        torch::Tensor finished) {
  engage_mark(g_engage_fused_sample, "fused_sample");
  int batch_size = logits.size(0);
  int vocab_size = logits.size(1);
  int num_eos = eos_ids.size(0);
  auto stream = at::cuda::getCurrentCUDAStream();
  // the mask's own row width, not the logits'
  int bmw = bitmasks.dim() == 2 ? static_cast<int>(bitmasks.size(1)) : 0;
  const uint32_t *mask_ptr =
      reinterpret_cast<const uint32_t *>(bitmasks.data_ptr());
  const float *temp_ptr = temperatures.data_ptr<float>();
  const int32_t *topk_ptr = top_ks.data_ptr<int32_t>();
  const float *topp_ptr = top_ps.data_ptr<float>();
  const float *minp_ptr = min_ps.data_ptr<float>();
  const uint64_t *seed_ptr =
      reinterpret_cast<const uint64_t *>(seeds.data_ptr());
  const uint64_t *off_ptr =
      reinterpret_cast<const uint64_t *>(offsets.data_ptr());
  const int32_t *eos_ptr = eos_ids.data_ptr<int32_t>();
  int32_t *next_ptr = next_tokens.data_ptr<int32_t>();
  int32_t *fin_ptr = finished.data_ptr<int32_t>();

  switch (logits.scalar_type()) {
  case at::kFloat:
    launch_fused_sample_T<float>(logits.data_ptr<float>(), mask_ptr, temp_ptr,
                                 topk_ptr, topp_ptr, minp_ptr, seed_ptr,
                                 off_ptr, eos_ptr, next_ptr, fin_ptr,
                                 batch_size, vocab_size, num_eos, stream, bmw);
    break;
  case at::kHalf:
    launch_fused_sample_T<__half>(
        reinterpret_cast<const __half *>(logits.data_ptr<at::Half>()), mask_ptr,
        temp_ptr, topk_ptr, topp_ptr, minp_ptr, seed_ptr, off_ptr, eos_ptr,
        next_ptr, fin_ptr, batch_size, vocab_size, num_eos, stream, bmw);
    break;
  case at::kBFloat16:
    launch_fused_sample_T<__nv_bfloat16>(
        reinterpret_cast<const __nv_bfloat16 *>(
            logits.data_ptr<at::BFloat16>()),
        mask_ptr, temp_ptr, topk_ptr, topp_ptr, minp_ptr, seed_ptr, off_ptr,
        eos_ptr, next_ptr, fin_ptr, batch_size, vocab_size, num_eos, stream, bmw);
    break;
  default:
    TORCH_CHECK(false, "fused_sample: unsupported logits dtype ",
                logits.scalar_type(),
                " — expected float32, float16, or bfloat16");
  }
}

// Lossless GPU speculative verification (greedy + exact one-hot rejection
// sampling + GPU EOS cut) in a single kernel launch. Writes packed
// [batch, k_max + 3] int32: [accepted_count, tokens[0..k_max], hit_eos].
// See csrc/sampling/spec_verify.cu and csrc/sampling/spec_verify.cuh.
void spec_verify_torch(torch::Tensor logits, torch::Tensor logit_offsets,
                       torch::Tensor draft_tokens, torch::Tensor spec_k,
                       torch::Tensor temperatures, torch::Tensor top_ks,
                       torch::Tensor top_ps, torch::Tensor min_ps,
                       torch::Tensor seeds, torch::Tensor offsets,
                       torch::Tensor ignore_eos, torch::Tensor eos_ids,
                       torch::Tensor packed_out) {
  TORCH_CHECK(logits.is_cuda() && logits.is_contiguous() && logits.dim() == 2,
              "spec_verify: logits must be a 2D contiguous CUDA tensor");
  TORCH_CHECK(draft_tokens.is_cuda() && draft_tokens.is_contiguous() &&
                  draft_tokens.dim() == 2 &&
                  draft_tokens.dtype() == torch::kInt32,
              "spec_verify: draft_tokens must be [B, K_max] contiguous int32 CUDA");
  TORCH_CHECK(packed_out.is_cuda() && packed_out.is_contiguous() &&
                  packed_out.dim() == 2 &&
                  packed_out.dtype() == torch::kInt32,
              "spec_verify: packed_out must be [B, K_max + 3] contiguous int32 CUDA");
  const int batch_size = static_cast<int>(draft_tokens.size(0));
  const int k_max = static_cast<int>(draft_tokens.size(1));
  const int total_rows = static_cast<int>(logits.size(0));
  const int vocab_size = static_cast<int>(logits.size(1));
  TORCH_CHECK(packed_out.size(0) == batch_size &&
                  packed_out.size(1) == spec_verify_packed_cols(k_max),
              "spec_verify: packed_out shape mismatch; expected [", batch_size,
              ", ", spec_verify_packed_cols(k_max), "]");
  auto check_row_1d = [&](const torch::Tensor &t, const char *name,
                          c10::ScalarType expected_dtype) {
    TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.dim() == 1 &&
                    t.size(0) == batch_size && t.scalar_type() == expected_dtype,
                "spec_verify: ", name, " must be a 1D contiguous CUDA tensor "
                "of length ", batch_size, " with dtype ", expected_dtype);
  };
  check_row_1d(logit_offsets, "logit_offsets", at::kInt);
  check_row_1d(spec_k, "spec_k", at::kInt);
  check_row_1d(temperatures, "temperatures", at::kFloat);
  check_row_1d(top_ks, "top_ks", at::kInt);
  check_row_1d(top_ps, "top_ps", at::kFloat);
  check_row_1d(min_ps, "min_ps", at::kFloat);
  auto check_u64_row_1d = [&](const torch::Tensor &t, const char *name) {
    TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.dim() == 1 &&
                    t.size(0) == batch_size && t.element_size() == 8 &&
                    !t.is_floating_point() && !t.is_complex(),
                "spec_verify: ", name,
                " must be a 1D contiguous 64-bit integer CUDA tensor of length ",
                batch_size);
  };
  check_u64_row_1d(seeds, "seeds");
  check_u64_row_1d(offsets, "offsets");
  if (ignore_eos.numel() > 0) {
    check_row_1d(ignore_eos, "ignore_eos", at::kInt);
  }
  if (eos_ids.numel() > 0) {
    TORCH_CHECK(eos_ids.is_cuda() && eos_ids.is_contiguous() &&
                    eos_ids.dim() == 1 && eos_ids.scalar_type() == at::kInt,
                "spec_verify: eos_ids must be a 1D contiguous int32 CUDA tensor");
  }

  const at::cuda::OptionalCUDAGuard device_guard(device_of(logits));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  const int32_t *lo_ptr = logit_offsets.data_ptr<int32_t>();
  const int32_t *draft_ptr =
      k_max > 0 ? draft_tokens.data_ptr<int32_t>() : nullptr;
  const int32_t *sk_ptr = spec_k.data_ptr<int32_t>();
  const float *temp_ptr = temperatures.data_ptr<float>();
  const int32_t *topk_ptr = top_ks.data_ptr<int32_t>();
  const float *topp_ptr = top_ps.data_ptr<float>();
  const float *minp_ptr = min_ps.data_ptr<float>();
  const uint64_t *seed_ptr =
      reinterpret_cast<const uint64_t *>(seeds.data_ptr());
  const uint64_t *off_ptr =
      reinterpret_cast<const uint64_t *>(offsets.data_ptr());
  const int32_t *ign_ptr =
      ignore_eos.numel() > 0 ? ignore_eos.data_ptr<int32_t>() : nullptr;
  const int num_eos = static_cast<int>(eos_ids.numel());
  const int32_t *eos_ptr =
      num_eos > 0 ? eos_ids.data_ptr<int32_t>() : nullptr;
  int32_t *out_ptr = packed_out.data_ptr<int32_t>();

  switch (logits.scalar_type()) {
  case at::kFloat:
    launch_spec_verify_T<float>(
        logits.data_ptr<float>(), lo_ptr, draft_ptr, sk_ptr, temp_ptr, topk_ptr,
        topp_ptr, minp_ptr, seed_ptr, off_ptr, ign_ptr, eos_ptr, out_ptr,
        batch_size, total_rows, vocab_size, k_max, num_eos, stream);
    break;
  case at::kHalf:
    launch_spec_verify_T<__half>(
        reinterpret_cast<const __half *>(logits.data_ptr<at::Half>()), lo_ptr,
        draft_ptr, sk_ptr, temp_ptr, topk_ptr, topp_ptr, minp_ptr, seed_ptr,
        off_ptr, ign_ptr, eos_ptr, out_ptr, batch_size, total_rows, vocab_size,
        k_max, num_eos, stream);
    break;
  case at::kBFloat16:
    launch_spec_verify_T<__nv_bfloat16>(
        reinterpret_cast<const __nv_bfloat16 *>(
            logits.data_ptr<at::BFloat16>()),
        lo_ptr, draft_ptr, sk_ptr, temp_ptr, topk_ptr, topp_ptr, minp_ptr,
        seed_ptr, off_ptr, ign_ptr, eos_ptr, out_ptr, batch_size, total_rows,
        vocab_size, k_max, num_eos, stream);
    break;
  default:
    TORCH_CHECK(false, "spec_verify: unsupported logits dtype ",
                logits.scalar_type(),
                " — expected float32, float16, or bfloat16");
  }
}

// ============================================================================
// Paged attention V1 dispatch
// ============================================================================

#define LAUNCH_V1(SCALAR_T, CACHE_T, HEAD_SIZE, BLOCK_SIZE)                    \
  paged_attention_v1_launcher<SCALAR_T, CACHE_T, HEAD_SIZE, BLOCK_SIZE, 256>(  \
      reinterpret_cast<SCALAR_T *>(out.data_ptr()),                            \
      reinterpret_cast<const SCALAR_T *>(query.data_ptr()),                    \
      reinterpret_cast<const CACHE_T *>(key_cache.data_ptr()),                 \
      reinterpret_cast<const CACHE_T *>(value_cache.data_ptr()),               \
      block_tables.data_ptr<int>(), seq_lens.data_ptr<int>(),                  \
      static_cast<float>(scale), num_seqs, num_heads, num_kv_heads,            \
      max_num_blocks_per_seq, q_stride, kv_block_stride, kv_head_stride,       \
      k_scale_ptr, v_scale_ptr, stream);

#define DISPATCH_V1_BLOCK_SIZE(SCALAR_T, CACHE_T, HEAD_SIZE)                   \
  switch (block_size) {                                                        \
  case 8:                                                                      \
    LAUNCH_V1(SCALAR_T, CACHE_T, HEAD_SIZE, 8);                                \
    break;                                                                     \
  case 16:                                                                     \
    LAUNCH_V1(SCALAR_T, CACHE_T, HEAD_SIZE, 16);                               \
    break;                                                                     \
  case 32:                                                                     \
    LAUNCH_V1(SCALAR_T, CACHE_T, HEAD_SIZE, 32);                               \
    break;                                                                     \
  default:                                                                     \
    TORCH_CHECK(false, "Unsupported block_size: ", block_size);                \
  }

#define DISPATCH_V1_HEAD_SIZE(SCALAR_T, CACHE_T)                               \
  switch (head_size) {                                                         \
  case 64:                                                                     \
    DISPATCH_V1_BLOCK_SIZE(SCALAR_T, CACHE_T, 64);                             \
    break;                                                                     \
  case 128:                                                                    \
    DISPATCH_V1_BLOCK_SIZE(SCALAR_T, CACHE_T, 128);                            \
    break;                                                                     \
  case 256:                                                                    \
    DISPATCH_V1_BLOCK_SIZE(SCALAR_T, CACHE_T, 256);                            \
    break;                                                                     \
  default:                                                                     \
    TORCH_CHECK(false, "Unsupported head_size: ", head_size);                  \
  }

// Paged attention V1: decode attention reading from paged KV cache.
// out:          [num_seqs, num_heads, head_size]
// query:        [num_seqs, num_heads, head_size]
// key_cache:    [num_blocks, num_kv_heads, block_size, head_size]
// value_cache:  [num_blocks, num_kv_heads, block_size, head_size]
// block_tables: [num_seqs, max_num_blocks_per_seq] (int32)
// seq_lens:     [num_seqs] (int32)
// k_scale/v_scale: optional per-layer FP8 dequant scales (default 1.0).
//   When key_cache.dtype() == float8_e4m3fn, each cache load dequantizes via
//     out = static_cast<float>(cache_val) * scale
//   For non-fp8 caches the scales are ignored (kernel widens cache values
//   straight to fp32 — the multiply by 1.0 is a free fma).
void paged_attention_v1_torch(torch::Tensor out, torch::Tensor query,
                              torch::Tensor key_cache,
                              torch::Tensor value_cache,
                              torch::Tensor block_tables,
                              torch::Tensor seq_lens, double scale,
                              int64_t block_size,
                              c10::optional<torch::Tensor> k_scale,
                              c10::optional<torch::Tensor> v_scale) {
  TORCH_CHECK(out.is_cuda() && query.is_cuda(), "tensors must be CUDA");
  TORCH_CHECK(out.dtype() == query.dtype(), "out/query dtype mismatch");
  TORCH_CHECK(key_cache.dtype() == value_cache.dtype(),
              "key_cache/value_cache dtype mismatch");
  TORCH_CHECK(block_tables.dtype() == torch::kInt32,
              "block_tables must be int32");
  TORCH_CHECK(seq_lens.dtype() == torch::kInt32, "seq_lens must be int32");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(query));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  int num_seqs = query.size(0);
  int num_heads = query.size(1);
  int head_size = query.size(2);
  int num_kv_heads = key_cache.size(1);
  int max_num_blocks_per_seq = block_tables.size(1);

  // key/value cache layout: [num_blocks, num_kv_heads, block_size, head_size]
  int kv_block_stride = key_cache.stride(0);
  int kv_head_stride = key_cache.stride(1);
  int q_stride = query.stride(0);

  // FP8 KV: per-layer dequant scales arrive as length-1 fp32 CUDA tensors
  // (a per-layer slice of PagedKVCache.k_scale). The kernel records the
  // device pointer at CUDA-graph capture and re-reads the live value on
  // every replay, so post-init calibration (`update_scales`) takes effect
  // immediately without recapture. Non-fp8 caches pass nullptr — the kernel
  // `if constexpr` path elides the load. See T-TRT-KV-FP8-GRAPHS.
  const float *k_scale_ptr = nullptr;
  const float *v_scale_ptr = nullptr;
  if (k_scale.has_value()) {
    TORCH_CHECK(
        k_scale->is_cuda() && k_scale->dtype() == torch::kFloat32 &&
            k_scale->numel() == 1,
        "paged_attention_v1: k_scale must be a length-1 fp32 CUDA tensor");
    k_scale_ptr = k_scale->data_ptr<float>();
  }
  if (v_scale.has_value()) {
    TORCH_CHECK(
        v_scale->is_cuda() && v_scale->dtype() == torch::kFloat32 &&
            v_scale->numel() == 1,
        "paged_attention_v1: v_scale must be a length-1 fp32 CUDA tensor");
    v_scale_ptr = v_scale->data_ptr<float>();
  }

  const auto query_dtype = query.dtype();
  const auto cache_dtype = key_cache.dtype();

  // Legacy path: cache_t == scalar_t.
  if (cache_dtype == query_dtype) {
    if (query_dtype == torch::kHalf) {
      DISPATCH_V1_HEAD_SIZE(__half, __half)
    } else if (query_dtype == torch::kBFloat16) {
      DISPATCH_V1_HEAD_SIZE(__nv_bfloat16, __nv_bfloat16)
    } else if (query_dtype == torch::kFloat32) {
      // float is only instantiated for (head_size in {64,128}, block_size=16).
      TORCH_CHECK(block_size == 16,
                  "float paged_attention_v1 only supports block_size=16");
      switch (head_size) {
      case 64:
        LAUNCH_V1(float, float, 64, 16);
        break;
      case 128:
        LAUNCH_V1(float, float, 128, 16);
        break;
      default:
        TORCH_CHECK(false,
                    "float paged_attention_v1 only supports head_size in {64, "
                    "128}; got ",
                    head_size);
      }
    } else {
      TORCH_CHECK(false,
                  "Unsupported dtype for paged_attention_v1: ", query_dtype);
    }
    return;
  }

#ifdef TND_ENABLE_FP8
  // FP8 path: cache_t = __nv_fp8_e4m3, scalar_t ∈ {__half, __nv_bfloat16}.
  if (cache_dtype == torch::kFloat8_e4m3fn) {
    TORCH_CHECK(
        k_scale_ptr != nullptr && v_scale_ptr != nullptr,
        "fp8 paged_attention_v1 requires both k_scale and v_scale tensors");
    if (query_dtype == torch::kHalf) {
      DISPATCH_V1_HEAD_SIZE(__half, __nv_fp8_e4m3)
      return;
    }
    if (query_dtype == torch::kBFloat16) {
      DISPATCH_V1_HEAD_SIZE(__nv_bfloat16, __nv_fp8_e4m3)
      return;
    }
    TORCH_CHECK(
        false, "fp8 paged_attention_v1 requires query dtype fp16 or bf16; got ",
        query_dtype);
  }
#endif

  TORCH_CHECK(false,
              "Unsupported (query dtype, cache dtype) combo for "
              "paged_attention_v1: ",
              query_dtype, " -> ", cache_dtype);
}

#undef LAUNCH_V1
#undef DISPATCH_V1_BLOCK_SIZE
#undef DISPATCH_V1_HEAD_SIZE

// ============================================================================
// Paged attention V2 dispatch
// ============================================================================
//
// V2 vs V1: V1 launches one CUDA block per (seq, head). At large seq_len that
// block does O(seq_len) serial work. V2 splits each (seq, head) into
// `max_num_partitions` blocks (PARTITION_SIZE = 512 tokens each), runs them in
// parallel, then a tiny reduce kernel merges per-partition exp_sums /
// max_logits into the final output.
//
// Aux tensors live for one call and are allocated here:
//   exp_sums   : float32 [num_seqs, num_heads, max_num_partitions]
//   max_logits : float32 [num_seqs, num_heads, max_num_partitions]
//   tmp_out    : SCALAR_T [num_seqs, num_heads, max_num_partitions, head_size]
//
// CUDA-graph integration: NOT captured today. Eager-only. The dispatcher in
// `python/tnd/attention.py` skips graph capture when v2 is selected. See
// CHANGELOG v15 — re-enabled after S1.1 fix.
//
// Currently launched only for (head_size=128, block_size=16) — matches
// Qwen2.5 / Llama-3 head dim. The Python dispatcher checks the configuration
// and falls back to v1 for unsupported (head_size, block_size).

// LAUNCH_V2 dispatches to TMA (v3) on SM90+, falling back to v2 on SM80.
// The TMA path is identical in signature and semantics — only the K/V tile
// load mechanism changes (cp.async.bulk vs scalar loads).
/* do/while(0): the macro now declares a local, and DISPATCH_V2_BLOCK_SIZE */
/* expands it under two case labels of ONE switch scope. Without the wrapper */
/* that is a redefinition, and jumping into a case past an initialization is */
/* ill-formed regardless. Matches the V2 macro in csrc/_paged_cuda.cpp. */
#define LAUNCH_V2(SCALAR_T, HEAD_SIZE, BLOCK_SIZE)                             \
  do {                                                                         \
    bool _tnd_use_tma = tnd_sm90_supported();                                  \
    if (_tnd_use_tma) {                                                        \
      paged_attention_tma_launcher<SCALAR_T, SCALAR_T, HEAD_SIZE, BLOCK_SIZE,  \
                                   256, 512>(                                  \
          reinterpret_cast<SCALAR_T *>(out.data_ptr()),                        \
          exp_sums.data_ptr<float>(), max_logits.data_ptr<float>(),            \
          reinterpret_cast<SCALAR_T *>(tmp_out.data_ptr()),                    \
          reinterpret_cast<const SCALAR_T *>(query.data_ptr()),                \
          reinterpret_cast<const SCALAR_T *>(key_cache.data_ptr()),            \
          reinterpret_cast<const SCALAR_T *>(value_cache.data_ptr()),          \
          block_tables.data_ptr<int>(), seq_lens.data_ptr<int>(),              \
          static_cast<float>(scale), num_seqs, num_heads, num_kv_heads,        \
          max_num_blocks_per_seq, q_stride, kv_block_stride, kv_head_stride,   \
          static_cast<int>(max_seq_len), stream);                              \
      /* Synchronous launch failure (invalid PTX / bad launch config) surfaces \
       */                                                                      \
      /* here. ALWAYS check cudaGetLastError — even when forced              \
       * (TND_ENABLE_TMA=1), */                                                \
      /* a launch error must not log LIVE. When armed: latch off + fall back   \
       * to */                                                                 \
      /* v2. When forced: fail-closed (TORCH_CHECK) so an A/B arm cannot       \
       * blend. */                                                             \
      {                                                                        \
        cudaError_t _tnd_e = cudaGetLastError();                               \
        if (_tnd_e != cudaSuccess) {                                           \
          if (tnd_tma_latch_armed()) {                                         \
            tnd_tma_latch_off(_tnd_e);                                         \
            _tnd_use_tma = false;                                              \
          } else {                                                             \
            TORCH_CHECK(false, "paged_attention_tma launch failed (forced): ", \
                        cudaGetErrorString(_tnd_e));                           \
          }                                                                    \
        }                                                                      \
      }                                                                        \
      if (_tnd_use_tma) {                                                      \
        tnd_tma_mark_live();                                                   \
      }                                                                        \
    }                                                                          \
    if (!_tnd_use_tma) {                                                       \
      paged_attention_v2_launcher<SCALAR_T, SCALAR_T, HEAD_SIZE, BLOCK_SIZE,   \
                                  256, 512>(                                   \
          reinterpret_cast<SCALAR_T *>(out.data_ptr()),                        \
          exp_sums.data_ptr<float>(), max_logits.data_ptr<float>(),            \
          reinterpret_cast<SCALAR_T *>(tmp_out.data_ptr()),                    \
          reinterpret_cast<const SCALAR_T *>(query.data_ptr()),                \
          reinterpret_cast<const SCALAR_T *>(key_cache.data_ptr()),            \
          reinterpret_cast<const SCALAR_T *>(value_cache.data_ptr()),          \
          block_tables.data_ptr<int>(), seq_lens.data_ptr<int>(),              \
          static_cast<float>(scale), num_seqs, num_heads, num_kv_heads,        \
          max_num_blocks_per_seq, q_stride, kv_block_stride, kv_head_stride,   \
          static_cast<int>(max_seq_len), stream);                              \
    }                                                                          \
  } while (0)

// V2 has no block_size=8 kernel (only 16/32 are instantiated in
// paged_attention_v2.cu), so the block dispatch rejects 8 — unlike V1.
#define DISPATCH_V2_BLOCK_SIZE(SCALAR_T, HEAD_SIZE)                            \
  switch (block_size) {                                                        \
  case 16:                                                                     \
    LAUNCH_V2(SCALAR_T, HEAD_SIZE, 16);                                        \
    break;                                                                     \
  case 32:                                                                     \
    LAUNCH_V2(SCALAR_T, HEAD_SIZE, 32);                                        \
    break;                                                                     \
  default:                                                                     \
    TORCH_CHECK(false,                                                         \
                "paged_attention_v2 supports block_size in {16, 32}; got ",    \
                block_size);                                                   \
  }

#define DISPATCH_V2_HEAD_SIZE(SCALAR_T)                                        \
  switch (head_size) {                                                         \
  case 64:                                                                     \
    DISPATCH_V2_BLOCK_SIZE(SCALAR_T, 64);                                      \
    break;                                                                     \
  case 128:                                                                    \
    DISPATCH_V2_BLOCK_SIZE(SCALAR_T, 128);                                     \
    break;                                                                     \
  case 256:                                                                    \
    DISPATCH_V2_BLOCK_SIZE(SCALAR_T, 256);                                     \
    break;                                                                     \
  default:                                                                     \
    TORCH_CHECK(false,                                                         \
                "paged_attention_v2 supports head_size in {64, 128, 256}; "    \
                "got ",                                                        \
                head_size);                                                    \
  }

void paged_attention_v2_torch(torch::Tensor out, torch::Tensor query,
                              torch::Tensor key_cache,
                              torch::Tensor value_cache,
                              torch::Tensor block_tables,
                              torch::Tensor seq_lens, double scale,
                              int64_t block_size, int64_t max_seq_len) {
  TORCH_CHECK(out.is_cuda() && query.is_cuda(), "tensors must be CUDA");
  TORCH_CHECK(out.dtype() == query.dtype(), "out/query dtype mismatch");
  TORCH_CHECK(key_cache.dtype() == query.dtype(),
              "key_cache/query dtype mismatch");
  TORCH_CHECK(value_cache.dtype() == query.dtype(),
              "value_cache/query dtype mismatch");
  TORCH_CHECK(block_tables.dtype() == torch::kInt32,
              "block_tables must be int32");
  TORCH_CHECK(seq_lens.dtype() == torch::kInt32, "seq_lens must be int32");
  TORCH_CHECK(max_seq_len > 0, "max_seq_len must be > 0");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(query));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  int num_seqs = query.size(0);
  int num_heads = query.size(1);
  int head_size = query.size(2);
  int num_kv_heads = key_cache.size(1);
  int max_num_blocks_per_seq = block_tables.size(1);

  int kv_block_stride = key_cache.stride(0);
  int kv_head_stride = key_cache.stride(1);
  int q_stride = query.stride(0);

  // PARTITION_SIZE = 512 (matches v2 template instantiations).
  const int PARTITION_SIZE = 512;
  int max_num_partitions =
      (static_cast<int>(max_seq_len) + PARTITION_SIZE - 1) / PARTITION_SIZE;
  TORCH_CHECK(max_num_partitions <= 128,
              "paged_attention_v2: max_num_partitions=", max_num_partitions,
              " exceeds kernel limit of 128 (max_seq_len=", max_seq_len, ")");

  // V2 launcher templates are instantiated for head_size in {64,128,256} and
  // block_size in {16,32} (fp16/bf16). The float path remains restricted to
  // (head_size=128, block_size=16) — only that float kernel/reduce is
  // instantiated in paged_attention_v2.cu. The Python dispatcher gates which
  // configs route here (_V2_SUPPORTED); check anyway so a misuse is caught.
  TORCH_CHECK((head_size == 64 || head_size == 128 || head_size == 256) &&
                  (block_size == 16 || block_size == 32),
              "paged_attention_v2 supports head_size in {64, 128, 256} and "
              "block_size in {16, 32} (got head_size=",
              head_size, ", block_size=", block_size, ")");

  auto float_opts = query.options().dtype(torch::kFloat32);
  auto exp_sums =
      torch::empty({num_seqs, num_heads, max_num_partitions}, float_opts);
  auto max_logits =
      torch::empty({num_seqs, num_heads, max_num_partitions}, float_opts);
  auto tmp_out = torch::empty(
      {num_seqs, num_heads, max_num_partitions, head_size}, query.options());

  if (query.dtype() == torch::kHalf) {
    DISPATCH_V2_HEAD_SIZE(__half)
  } else if (query.dtype() == torch::kBFloat16) {
    DISPATCH_V2_HEAD_SIZE(__nv_bfloat16)
  } else if (query.dtype() == torch::kFloat32) {
    // float v2 kernel/reduce is only instantiated for (head_size=128,
    // block_size=16). Keep the float path restricted.
    TORCH_CHECK(head_size == 128 && block_size == 16,
                "float paged_attention_v2 only supports head_size=128, "
                "block_size=16 (got head_size=",
                head_size, ", block_size=", block_size, ")");
    LAUNCH_V2(float, 128, 16);
  } else {
    TORCH_CHECK(false,
                "Unsupported dtype for paged_attention_v2: ", query.dtype());
  }
}

#undef LAUNCH_V2
#undef DISPATCH_V2_BLOCK_SIZE
#undef DISPATCH_V2_HEAD_SIZE

// ============================================================================
// Cascade (shared-prefix) attention dispatch
// ============================================================================
//
// Eager-only (not CUDA-graph captured — grid shape depends on the runtime
// prefix length; same class as the FlashInfer-in-graph follow-on). The Python
// dispatcher (`python/tnd/attention.py`) gates entry behind the
// `use_cascade_attention` heuristic + `TND_ENABLE_CASCADE`. fp16/bf16/float ×
// head_size {64,128} × block_size 16. fp8 KV cascade is out of scope.

#define LAUNCH_CASCADE(SCALAR_T, HEAD_SIZE)                                    \
  paged_attention_cascade_launcher<SCALAR_T, SCALAR_T, HEAD_SIZE, 16, 128>(    \
      reinterpret_cast<SCALAR_T *>(out.data_ptr()),                            \
      reinterpret_cast<const SCALAR_T *>(query.data_ptr()),                    \
      reinterpret_cast<const SCALAR_T *>(key_cache.data_ptr()),                \
      reinterpret_cast<const SCALAR_T *>(value_cache.data_ptr()),              \
      block_tables.data_ptr<int>(), seq_lens.data_ptr<int>(),                  \
      common_block_table.data_ptr<int>(),                                      \
      static_cast<int>(num_cascade_blocks), static_cast<float>(scale),         \
      num_seqs, num_heads, num_kv_heads, max_num_blocks_per_seq, q_stride,     \
      kv_block_stride, kv_head_stride, PARTITION_SIZE,                         \
      exp_sums.data_ptr<float>(), max_logits.data_ptr<float>(),                \
      reinterpret_cast<SCALAR_T *>(tmp_out.data_ptr()), stream);

#define DISPATCH_CASCADE_HEAD_SIZE(SCALAR_T)                                   \
  switch (head_size) {                                                         \
  case 64:                                                                     \
    LAUNCH_CASCADE(SCALAR_T, 64);                                              \
    break;                                                                     \
  case 128:                                                                    \
    LAUNCH_CASCADE(SCALAR_T, 128);                                             \
    break;                                                                     \
  default:                                                                     \
    TORCH_CHECK(false, "cascade supports head_size in {64,128}; got ",         \
                head_size);                                                    \
  }

// out/query:        [num_seqs, num_heads, head_size]
// key/value_cache:  [num_blocks, num_kv_heads, block_size, head_size]
// block_tables:     [num_seqs, max_num_blocks_per_seq] (int32) — per-seq tails
// seq_lens:         [num_seqs] (int32)
// common_block_table: [>= num_cascade_blocks] (int32) — shared prefix blocks
// num_cascade_blocks: count of leading blocks shared by ALL decode rows
void paged_attention_cascade_torch(
    torch::Tensor out, torch::Tensor query, torch::Tensor key_cache,
    torch::Tensor value_cache, torch::Tensor block_tables,
    torch::Tensor seq_lens, torch::Tensor common_block_table,
    int64_t num_cascade_blocks, double scale, int64_t block_size) {
  engage_mark(g_engage_cascade, "paged_attention_cascade");
  TORCH_CHECK(out.is_cuda() && query.is_cuda(), "tensors must be CUDA");
  TORCH_CHECK(out.dtype() == query.dtype(), "out/query dtype mismatch");
  TORCH_CHECK(
      key_cache.dtype() == query.dtype() &&
          value_cache.dtype() == query.dtype(),
      "cascade requires kv cache dtype == query dtype (fp8 unsupported)");
  TORCH_CHECK(block_tables.dtype() == torch::kInt32 &&
                  seq_lens.dtype() == torch::kInt32 &&
                  common_block_table.dtype() == torch::kInt32,
              "block_tables/seq_lens/common_block_table must be int32");
  TORCH_CHECK(num_cascade_blocks > 0, "num_cascade_blocks must be > 0");
  TORCH_CHECK(block_size == 16, "cascade supports block_size=16");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(query));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  int num_seqs = query.size(0);
  int num_heads = query.size(1);
  int head_size = query.size(2);
  int num_kv_heads = key_cache.size(1);
  int max_num_blocks_per_seq = block_tables.size(1);
  int kv_block_stride = key_cache.stride(0);
  int kv_head_stride = key_cache.stride(1);
  int q_stride = query.stride(0);

  const int PARTITION_SIZE = 512;
  const int blocks_per_part = PARTITION_SIZE / static_cast<int>(block_size);
  const int p_parts =
      (static_cast<int>(num_cascade_blocks) + blocks_per_part - 1) /
      blocks_per_part;
  const int max_num_partitions = p_parts + 1;

  TORCH_CHECK(head_size == 64 || head_size == 128,
              "cascade supports head_size in {64,128}; got ", head_size);
  TORCH_CHECK(num_cascade_blocks <= common_block_table.size(0),
              "num_cascade_blocks=", num_cascade_blocks,
              " exceeds common_block_table length ",
              common_block_table.size(0));

  auto float_opts = query.options().dtype(torch::kFloat32);
  // Zero-init the merge gate (exp_sums). The cascade reduce skips any slot with
  // exp_sums<=0, so a slot the prefix/tail pass leaves unwritten degrades to an
  // empty (ignored) partition instead of reading heap garbage. Defensive: the
  // grid is sized to cover every slot, but this makes correctness robust to any
  // partition-coverage edge and is negligible vs kernel time.
  auto exp_sums =
      torch::zeros({num_seqs, num_heads, max_num_partitions}, float_opts);
  auto max_logits = torch::full({num_seqs, num_heads, max_num_partitions},
                                -INFINITY, float_opts);
  auto tmp_out = torch::zeros(
      {num_seqs, num_heads, max_num_partitions, head_size}, query.options());

  if (query.dtype() == torch::kHalf) {
    DISPATCH_CASCADE_HEAD_SIZE(__half)
  } else if (query.dtype() == torch::kBFloat16) {
    DISPATCH_CASCADE_HEAD_SIZE(__nv_bfloat16)
  } else if (query.dtype() == torch::kFloat32) {
    DISPATCH_CASCADE_HEAD_SIZE(float)
  } else {
    TORCH_CHECK(false, "Unsupported dtype for paged_attention_cascade: ",
                query.dtype());
  }
}

#define LAUNCH_CASCADE_GRAPH(SCALAR_T, HEAD_SIZE)                              \
  paged_attention_cascade_graph_launcher<SCALAR_T, SCALAR_T, HEAD_SIZE, 16,    \
                                         128>(                                 \
      reinterpret_cast<SCALAR_T *>(out.data_ptr()),                            \
      reinterpret_cast<const SCALAR_T *>(query.data_ptr()),                    \
      reinterpret_cast<const SCALAR_T *>(key_cache.data_ptr()),                \
      reinterpret_cast<const SCALAR_T *>(value_cache.data_ptr()),              \
      block_tables.data_ptr<int>(), seq_lens.data_ptr<int>(),                  \
      common_block_table.data_ptr<int>(),                                      \
      num_cascade_blocks_dev.data_ptr<int>(),                                  \
      static_cast<int>(max_cascade_blocks), static_cast<float>(scale),         \
      num_seqs, num_heads, num_kv_heads, max_num_blocks_per_seq, q_stride,     \
      kv_block_stride, kv_head_stride, PARTITION_SIZE,                         \
      exp_sums.data_ptr<float>(), max_logits.data_ptr<float>(),                \
      reinterpret_cast<SCALAR_T *>(tmp_out.data_ptr()), stream);

#define DISPATCH_CASCADE_GRAPH_HEAD_SIZE(SCALAR_T)                             \
  switch (head_size) {                                                         \
  case 64:                                                                     \
    LAUNCH_CASCADE_GRAPH(SCALAR_T, 64);                                        \
    break;                                                                     \
  case 128:                                                                    \
    LAUNCH_CASCADE_GRAPH(SCALAR_T, 128);                                       \
    break;                                                                     \
  default:                                                                     \
    TORCH_CHECK(false, "cascade supports head_size in {64,128}; got ",         \
                head_size);                                                    \
  }

void paged_attention_cascade_graph_torch(
    torch::Tensor out, torch::Tensor query, torch::Tensor key_cache,
    torch::Tensor value_cache, torch::Tensor block_tables,
    torch::Tensor seq_lens, torch::Tensor common_block_table,
    torch::Tensor num_cascade_blocks_dev, int64_t max_cascade_blocks,
    double scale, int64_t block_size) {
  // Fires at graph CAPTURE (replay re-runs captured CUDA work without
  // re-entering this function), so a captured cascade graph shows cascade_graph
  // == 1.
  engage_mark(g_engage_cascade_graph, "paged_attention_cascade_graph");
  TORCH_CHECK(out.is_cuda() && query.is_cuda(), "tensors must be CUDA");
  TORCH_CHECK(out.dtype() == query.dtype(), "out/query dtype mismatch");
  TORCH_CHECK(
      key_cache.dtype() == query.dtype() &&
          value_cache.dtype() == query.dtype(),
      "cascade requires kv cache dtype == query dtype (fp8 unsupported)");
  TORCH_CHECK(block_tables.dtype() == torch::kInt32 &&
                  seq_lens.dtype() == torch::kInt32 &&
                  common_block_table.dtype() == torch::kInt32,
              "block_tables/seq_lens/common_block_table must be int32");
  TORCH_CHECK(num_cascade_blocks_dev.dtype() == torch::kInt32,
              "num_cascade_blocks_dev must be int32");
  TORCH_CHECK(num_cascade_blocks_dev.is_cuda(),
              "num_cascade_blocks_dev must be CUDA");
  TORCH_CHECK(num_cascade_blocks_dev.numel() == 1,
              "num_cascade_blocks_dev must be size 1");
  TORCH_CHECK(common_block_table.numel() >= max_cascade_blocks,
              "common_block_table size must be >= max_cascade_blocks");
  TORCH_CHECK(max_cascade_blocks > 0, "max_cascade_blocks must be > 0");
  TORCH_CHECK(block_size == 16, "cascade supports block_size=16");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(query));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  int num_seqs = query.size(0);
  int num_heads = query.size(1);
  int head_size = query.size(2);
  int num_kv_heads = key_cache.size(1);
  int max_num_blocks_per_seq = block_tables.size(1);
  int kv_block_stride = key_cache.stride(0);
  int kv_head_stride = key_cache.stride(1);
  int q_stride = query.stride(0);

  const int PARTITION_SIZE = 512;
  const int blocks_per_part = PARTITION_SIZE / static_cast<int>(block_size);
  const int max_p_parts =
      (static_cast<int>(max_cascade_blocks) + blocks_per_part - 1) /
      blocks_per_part;
  const int max_num_partitions = max_p_parts + 1;

  TORCH_CHECK(head_size == 64 || head_size == 128,
              "cascade supports head_size in {64,128}; got ", head_size);

  auto float_opts = query.options().dtype(torch::kFloat32);
  auto exp_sums =
      torch::empty({num_seqs, num_heads, max_num_partitions}, float_opts);
  auto max_logits = torch::full({num_seqs, num_heads, max_num_partitions},
                                -INFINITY, float_opts);
  auto tmp_out = torch::empty(
      {num_seqs, num_heads, max_num_partitions, head_size}, query.options());

  cudaError_t err = cudaMemsetAsync(exp_sums.data_ptr<float>(), 0,
                                    exp_sums.numel() * sizeof(float), stream);
  TORCH_CHECK(err == cudaSuccess,
              "cudaMemsetAsync exp_sums failed: ", cudaGetErrorString(err));

  if (query.dtype() == torch::kHalf) {
    DISPATCH_CASCADE_GRAPH_HEAD_SIZE(__half)
  } else if (query.dtype() == torch::kBFloat16) {
    DISPATCH_CASCADE_GRAPH_HEAD_SIZE(__nv_bfloat16)
  } else if (query.dtype() == torch::kFloat32) {
    DISPATCH_CASCADE_GRAPH_HEAD_SIZE(float)
  } else {
    TORCH_CHECK(false, "Unsupported dtype for paged_attention_cascade_graph: ",
                query.dtype());
  }
}

#undef LAUNCH_CASCADE_GRAPH
#undef DISPATCH_CASCADE_GRAPH_HEAD_SIZE

#undef LAUNCH_CASCADE
#undef DISPATCH_CASCADE_HEAD_SIZE

// ============================================================================
// reshape_and_cache dispatch
// ============================================================================

#define LAUNCH_RESHAPE(SCALAR_T, CACHE_T, BLOCK_SIZE)                          \
  reshape_and_cache_launcher<SCALAR_T, CACHE_T, BLOCK_SIZE>(                   \
      reinterpret_cast<const SCALAR_T *>(key.data_ptr()),                      \
      reinterpret_cast<const SCALAR_T *>(value.data_ptr()),                    \
      reinterpret_cast<CACHE_T *>(key_cache.data_ptr()),                       \
      reinterpret_cast<CACHE_T *>(value_cache.data_ptr()),                     \
      slot_mapping.data_ptr<int>(), k_scale_ptr, v_scale_ptr, num_tokens,      \
      num_kv_heads, head_size, key_stride, value_stride, stream);

#define DISPATCH_RESHAPE_BLOCK_SIZE(SCALAR_T, CACHE_T)                         \
  switch (block_size) {                                                        \
  case 8:                                                                      \
    LAUNCH_RESHAPE(SCALAR_T, CACHE_T, 8);                                      \
    break;                                                                     \
  case 16:                                                                     \
    LAUNCH_RESHAPE(SCALAR_T, CACHE_T, 16);                                     \
    break;                                                                     \
  case 32:                                                                     \
    LAUNCH_RESHAPE(SCALAR_T, CACHE_T, 32);                                     \
    break;                                                                     \
  default:                                                                     \
    TORCH_CHECK(false, "Unsupported block_size: ", block_size);                \
  }

// Writes K/V tokens into the paged cache at positions given by slot_mapping.
// key, value:   [num_tokens, num_kv_heads, head_size]
// key_cache:    [num_blocks, num_kv_heads, block_size, head_size]
// value_cache:  [num_blocks, num_kv_heads, block_size, head_size]
// slot_mapping: [num_tokens] (int32) — flat slot = block_id * block_size +
//               offset
// k_scale/v_scale: optional per-layer FP8 quantization scales (defaults 1.0).
//   When key_cache.dtype() == float8_e4m3fn, each element is stored as
//     cache[i] = clip_e4m3(input[i] / scale)
//   Decode dequantizes with the same scale (P3). For non-fp8 caches the
//   scales are ignored.
void reshape_and_cache_torch(torch::Tensor key, torch::Tensor value,
                             torch::Tensor key_cache, torch::Tensor value_cache,
                             torch::Tensor slot_mapping,
                             c10::optional<torch::Tensor> k_scale,
                             c10::optional<torch::Tensor> v_scale) {
  TORCH_CHECK(key.is_cuda() && value.is_cuda(), "tensors must be CUDA");
  TORCH_CHECK(key.dtype() == value.dtype(), "key/value dtype must match");
  TORCH_CHECK(key_cache.dtype() == value_cache.dtype(),
              "key_cache/value_cache dtype must match");
  TORCH_CHECK(slot_mapping.dtype() == torch::kInt32,
              "slot_mapping must be int32");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(key));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  int num_tokens = slot_mapping.size(0);
  int num_kv_heads = key.size(1);
  int head_size = key.size(2);
  int block_size =
      key_cache.size(2); // [blocks, kv_heads, block_size, head_size]
  int key_stride = key.stride(0);
  int value_stride = value.stride(0);

  // FP8 KV: per-layer scales as length-1 fp32 CUDA tensors. See
  // paged_attention_v1_torch above; same pointer-stable contract.
  const float *k_scale_ptr = nullptr;
  const float *v_scale_ptr = nullptr;
  if (k_scale.has_value()) {
    TORCH_CHECK(
        k_scale->is_cuda() && k_scale->dtype() == torch::kFloat32 &&
            k_scale->numel() == 1,
        "reshape_and_cache: k_scale must be a length-1 fp32 CUDA tensor");
    k_scale_ptr = k_scale->data_ptr<float>();
  }
  if (v_scale.has_value()) {
    TORCH_CHECK(
        v_scale->is_cuda() && v_scale->dtype() == torch::kFloat32 &&
            v_scale->numel() == 1,
        "reshape_and_cache: v_scale must be a length-1 fp32 CUDA tensor");
    v_scale_ptr = v_scale->data_ptr<float>();
  }

  const auto in_dtype = key.dtype();
  const auto cache_dtype = key_cache.dtype();

  // Legacy path: cache_t == scalar_t (fp16/bf16/fp32).
  if (cache_dtype == in_dtype) {
    if (in_dtype == torch::kHalf) {
      DISPATCH_RESHAPE_BLOCK_SIZE(__half, __half)
    } else if (in_dtype == torch::kBFloat16) {
      DISPATCH_RESHAPE_BLOCK_SIZE(__nv_bfloat16, __nv_bfloat16)
    } else if (in_dtype == torch::kFloat32) {
      // float launcher only instantiated for block_size in {16, 32}.
      switch (block_size) {
      case 16:
        LAUNCH_RESHAPE(float, float, 16);
        break;
      case 32:
        LAUNCH_RESHAPE(float, float, 32);
        break;
      default:
        TORCH_CHECK(false,
                    "float reshape_and_cache supports block_size "
                    "in {16, 32}; got ",
                    block_size);
      }
    } else {
      TORCH_CHECK(false, "Unsupported dtype for reshape_and_cache: ", in_dtype);
    }
    return;
  }

#ifdef TND_ENABLE_FP8
  // FP8 path: cache_t = __nv_fp8_e4m3, scalar_t ∈ {__half, __nv_bfloat16}.
  if (cache_dtype == torch::kFloat8_e4m3fn) {
    TORCH_CHECK(
        k_scale_ptr != nullptr && v_scale_ptr != nullptr,
        "fp8 reshape_and_cache requires both k_scale and v_scale tensors");
    if (in_dtype == torch::kHalf) {
      DISPATCH_RESHAPE_BLOCK_SIZE(__half, __nv_fp8_e4m3)
      return;
    }
    if (in_dtype == torch::kBFloat16) {
      DISPATCH_RESHAPE_BLOCK_SIZE(__nv_bfloat16, __nv_fp8_e4m3)
      return;
    }
    TORCH_CHECK(false,
                "fp8 reshape_and_cache requires input dtype fp16 or bf16; got ",
                in_dtype);
  }
#endif

  TORCH_CHECK(false,
              "Unsupported (input dtype, cache dtype) combo for "
              "reshape_and_cache: ",
              in_dtype, " -> ", cache_dtype);
}

#undef LAUNCH_RESHAPE
#undef DISPATCH_RESHAPE_BLOCK_SIZE

// ============================================================================
// reshape_and_cache_mla dispatch (MLA latent cache — no head dimension)
// ============================================================================

#define LAUNCH_RESHAPE_MLA(SCALAR_T, BLOCK_SIZE)                               \
  reshape_and_cache_mla_launcher<SCALAR_T, BLOCK_SIZE>(                        \
      reinterpret_cast<const SCALAR_T *>(latent.data_ptr()),                   \
      reinterpret_cast<SCALAR_T *>(latent_cache.data_ptr()),                   \
      slot_mapping.data_ptr<int>(), num_tokens, latent_dim, latent_stride,     \
      stream);

#define DISPATCH_RESHAPE_MLA_BLOCK_SIZE(SCALAR_T)                              \
  switch (block_size) {                                                        \
  case 8:                                                                      \
    LAUNCH_RESHAPE_MLA(SCALAR_T, 8);                                           \
    break;                                                                     \
  case 16:                                                                     \
    LAUNCH_RESHAPE_MLA(SCALAR_T, 16);                                          \
    break;                                                                     \
  case 32:                                                                     \
    LAUNCH_RESHAPE_MLA(SCALAR_T, 32);                                          \
    break;                                                                     \
  default:                                                                     \
    TORCH_CHECK(false, "Unsupported block_size: ", block_size);                \
  }

// Writes per-token latent vectors into the MLA paged latent cache at positions
// given by slot_mapping. MLA collapses K/V into a single shared latent (MQA
// over the latent), so there is NO num_kv_heads term.
// latent:       [num_tokens, latent_dim]  (latent_dim = kv_lora_rank + qk_rope)
// latent_cache: [num_blocks, block_size, latent_dim]  (3-D, no head dim)
// slot_mapping: [num_tokens] (int32) — flat slot = block_id * block_size +
// offset; slot < 0 is the sentinel skip (embed/pad convention).
void reshape_and_cache_mla_torch(torch::Tensor latent,
                                 torch::Tensor latent_cache,
                                 torch::Tensor slot_mapping) {
  TORCH_CHECK(latent.is_cuda() && latent_cache.is_cuda(),
              "tensors must be CUDA");
  TORCH_CHECK(latent.dtype() == latent_cache.dtype(),
              "latent/latent_cache dtype mismatch");
  TORCH_CHECK(slot_mapping.dtype() == torch::kInt32,
              "slot_mapping must be int32");
  TORCH_CHECK(latent_cache.dim() == 3,
              "latent_cache must be 3-D [num_blocks, block_size, latent_dim]");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(latent));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  int num_tokens = slot_mapping.size(0);
  int latent_dim = latent.size(1);
  // latent_cache layout: [num_blocks, block_size, latent_dim]
  int block_size = latent_cache.size(1);
  int latent_stride = latent.stride(0);

  TORCH_CHECK(latent_cache.size(2) == latent_dim, "latent_cache latent_dim (",
              latent_cache.size(2), ") mismatches latent latent_dim (",
              latent_dim, ")");

  if (latent.dtype() == torch::kHalf) {
    DISPATCH_RESHAPE_MLA_BLOCK_SIZE(__half)
  } else if (latent.dtype() == torch::kBFloat16) {
    DISPATCH_RESHAPE_MLA_BLOCK_SIZE(__nv_bfloat16)
  } else {
    TORCH_CHECK(false,
                "Unsupported dtype for reshape_and_cache_mla: ", latent.dtype(),
                " — expected float16 or bfloat16");
  }
}

// block_table_to_csr — fused, sync-free CSR build (replaces the pure-PyTorch
// builder that was 66% of the MLA decode prepare(); v45 profile). Returns
// {indptr [num_seqs+1], indices [num_seqs*max_blocks_per_seq, OVER-ALLOCATED],
//  last_page_len [num_seqs]}. The logical indices length is indptr[num_seqs];
// FlashInfer reads per-seq ranges via indptr, so trailing entries are ignored.
std::vector<torch::Tensor> block_table_to_csr_torch(torch::Tensor block_table,
                                                    torch::Tensor seq_lens,
                                                    int64_t page_size) {
  TORCH_CHECK(block_table.is_cuda() && seq_lens.is_cuda(),
              "block_table/seq_lens must be CUDA");
  TORCH_CHECK(block_table.dtype() == torch::kInt32,
              "block_table must be int32");
  TORCH_CHECK(seq_lens.dtype() == torch::kInt32, "seq_lens must be int32");
  TORCH_CHECK(block_table.dim() == 2, "block_table must be 2-D");

  int num_seqs = seq_lens.size(0);
  int max_blocks_per_seq = block_table.size(1);
  TORCH_CHECK(num_seqs <= 1024, "block_table_to_csr: num_seqs (", num_seqs,
              ") must be <= 1024 (single-block kernel)");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(block_table));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  auto opts =
      torch::TensorOptions().dtype(torch::kInt32).device(block_table.device());
  auto indptr = torch::empty({(long)num_seqs + 1}, opts);
  auto indices = torch::empty({(long)num_seqs * max_blocks_per_seq},
                              opts); // over-allocated
  auto last_page_len = torch::empty({(long)num_seqs}, opts);

  block_table_to_csr_launcher(
      block_table.data_ptr<int>(), seq_lens.data_ptr<int>(), (int)page_size,
      num_seqs, max_blocks_per_seq, indptr.data_ptr<int>(),
      indices.data_ptr<int>(), last_page_len.data_ptr<int>(), stream);
  return {indptr, indices, last_page_len};
}

#undef LAUNCH_RESHAPE_MLA
#undef DISPATCH_RESHAPE_MLA_BLOCK_SIZE

// ============================================================================
// CUDAGraphBuffers — torch custom class wrapper.
// Owns GPU static buffers for CUDA-graph captured decode. Lifetime in C++.
// Python uses `torch.classes.tnd_paged.CUDAGraphBuffers(...)`.
// ============================================================================

class CUDAGraphBuffersTorch : public torch::CustomClassHolder {
public:
  CUDAGraphBuffersTorch(int64_t max_batch_size, int64_t max_blocks_per_seq,
                        int64_t block_size, int64_t vocab_size = 0)
      : inner_(std::make_unique<CUDAGraphBuffers>(
            static_cast<int32_t>(max_batch_size),
            static_cast<int32_t>(max_blocks_per_seq),
            static_cast<int32_t>(block_size),
            static_cast<int32_t>(vocab_size))) {}

  // Build a torch::Tensor view of a device int32 buffer.
  static torch::Tensor view_device_int32(int32_t *ptr,
                                         std::vector<int64_t> shape) {
    auto options =
        torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    // from_blob does NOT take ownership; memory stays owned by
    // CUDAGraphBuffers.
    return torch::from_blob(
        ptr, std::move(shape), [](void *) { /* no-op deleter */ }, options);
  }

  torch::Tensor token_ids() const {
    return view_device_int32(inner_->token_ids(), {inner_->max_batch_size()});
  }
  torch::Tensor positions() const {
    return view_device_int32(inner_->positions(), {inner_->max_batch_size()});
  }
  torch::Tensor slot_mapping() const {
    return view_device_int32(inner_->slot_mapping(),
                             {inner_->max_batch_size()});
  }
  torch::Tensor block_table() const {
    return view_device_int32(
        inner_->block_table(),
        {inner_->max_batch_size(), inner_->max_blocks_per_seq()});
  }
  torch::Tensor seq_lens() const {
    return view_device_int32(inner_->seq_lens(), {inner_->max_batch_size()});
  }
  torch::Tensor query_start_loc() const {
    return view_device_int32(inner_->query_start_loc(),
                             {inner_->max_batch_size() + 1});
  }
  torch::Tensor sample_indices() const {
    return view_device_int32(inner_->sample_indices(),
                             {inner_->max_batch_size()});
  }
  torch::Tensor logit_bitmasks() const {
    int32_t bitmask_size = (inner_->vocab_size() + 31) / 32;
    auto options =
        torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    return torch::from_blob(
        inner_->logit_bitmasks(), {inner_->max_batch_size(), bitmask_size},
        [](void *) {}, options);
  }

  int64_t max_batch_size() const { return inner_->max_batch_size(); }
  int64_t max_blocks_per_seq() const { return inner_->max_blocks_per_seq(); }
  int64_t block_size() const { return inner_->block_size(); }

  // Populate GPU buffers from CPU int32 tensors. Async on the current CUDA
  // stream. num_reqs <= max_batch_size. Elements beyond num_reqs are zeroed
  // (no-op padding).
  void populate(torch::Tensor token_ids_cpu, torch::Tensor positions_cpu,
                torch::Tensor slot_mapping_cpu, torch::Tensor block_table_cpu,
                torch::Tensor seq_lens_cpu, torch::Tensor query_start_loc_cpu,
                torch::Tensor sample_indices_cpu, torch::Tensor bitmasks_cpu,
                int64_t num_reqs, int64_t bt_cols) {
    auto ensure = [](const torch::Tensor &t, const char *name) {
      TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
      TORCH_CHECK(t.dtype() == torch::kInt32, name, " must be int32");
      TORCH_CHECK(t.device().is_cpu(), name, " must be CPU");
    };
    ensure(token_ids_cpu, "token_ids");
    ensure(positions_cpu, "positions");
    ensure(slot_mapping_cpu, "slot_mapping");
    ensure(block_table_cpu, "block_table");
    ensure(seq_lens_cpu, "seq_lens");
    ensure(query_start_loc_cpu, "query_start_loc");
    ensure(sample_indices_cpu, "sample_indices");
    ensure(bitmasks_cpu, "logit_bitmasks");

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    inner_->populate(
        token_ids_cpu.data_ptr<int32_t>(), positions_cpu.data_ptr<int32_t>(),
        slot_mapping_cpu.data_ptr<int32_t>(),
        block_table_cpu.data_ptr<int32_t>(), seq_lens_cpu.data_ptr<int32_t>(),
        query_start_loc_cpu.data_ptr<int32_t>(),
        sample_indices_cpu.data_ptr<int32_t>(),
        reinterpret_cast<const uint32_t *>(bitmasks_cpu.data_ptr()),
        static_cast<int32_t>(num_reqs), stream, static_cast<int32_t>(bt_cols));
  }

  void zero() {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    inner_->zero(stream);
  }

  torch::Tensor num_cascade_blocks() const {
    return view_device_int32(inner_->num_cascade_blocks(), {1});
  }
  torch::Tensor common_block_table() const {
    return view_device_int32(inner_->common_block_table(),
                             {inner_->max_blocks_per_seq()});
  }

  void populate_cascade(torch::Tensor common_block_table_cpu, int64_t ncb) {
    TORCH_CHECK(common_block_table_cpu.is_contiguous(),
                "common_block_table must be contiguous");
    TORCH_CHECK(common_block_table_cpu.dtype() == torch::kInt32,
                "common_block_table must be int32");
    TORCH_CHECK(common_block_table_cpu.device().is_cpu(),
                "common_block_table must be CPU");

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    inner_->populate_cascade(common_block_table_cpu.data_ptr<int32_t>(),
                             static_cast<int32_t>(ncb), stream);
  }

private:
  std::unique_ptr<CUDAGraphBuffers> inner_;
};

#ifdef TND_ENABLE_FP8_GEMM
// ============================================================================
// FP8 W8A8 (weights + activations) - owned C++/CUDA core
// ============================================================================
// Our CUDA row-wise quant kernels (csrc/quant/fp8_quant_kernels.cu) + a
// cuBLASLt FP8 matmul with a per-token x per-channel rescale+bias epilogue
// (csrc/quant/fp8_gemm.cu). SM89+/SM90 use FP8 tensor cores; below that the op
// dequant-falls back to a compute-dtype GEMM (weight-storage win only). Shared
// core => the native engine calls it AND it is wedgeable under vLLM/TRT-LLM.
// See specs/DESIGN_FP8_W8A8_WEIGHTS.md.
extern void launch_fp8_quantize_rows_f32(const float *, uint8_t *, float *,
                                         int64_t, int64_t, cudaStream_t);
extern void launch_fp8_quantize_rows_f16(const __half *, uint8_t *, float *,
                                         int64_t, int64_t, cudaStream_t);
extern void launch_fp8_quantize_rows_bf16(const __nv_bfloat16 *, uint8_t *,
                                          float *, int64_t, int64_t,
                                          cudaStream_t);
extern void launch_fp8_dequant_rows_f16(const uint8_t *, const float *,
                                        __half *, int64_t, int64_t,
                                        cudaStream_t);
extern void launch_fp8_dequant_rows_bf16(const uint8_t *, const float *,
                                         __nv_bfloat16 *, int64_t, int64_t,
                                         cudaStream_t);
template <typename scalar_t>
void launch_fp8_w8a8_gemm_impl(const uint8_t *, const uint8_t *, const float *,
                               const float *, const scalar_t *, scalar_t *,
                               float *, void *, size_t, int64_t, int64_t,
                               int64_t, cudaDataType_t, cudaStream_t);
size_t tnd_fp8_gemm_workspace_bytes();

static bool tnd_fp8_tc_supported() {
  static int cached = -1;
  if (cached < 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, dev);
    cached = ((prop.major > 8) || (prop.major == 8 && prop.minor >= 9)) ? 1 : 0;
  }
  return cached == 1;
}

// fp8_quantize_rows(src[.., k]) -> (fp8[.., k], scale[rows] fp32). Row-wise
// e4m3, scale=amax/448. Serves load-time weight quant AND runtime activation
// quant.
std::vector<torch::Tensor> fp8_quantize_rows_torch(torch::Tensor src) {
  TORCH_CHECK(src.is_cuda(), "fp8_quantize_rows: src must be CUDA");
  auto s = src.contiguous();
  int64_t k = s.size(s.dim() - 1);
  int64_t rows = s.numel() / k;
  auto q = torch::empty(s.sizes(),
                        torch::dtype(at::kFloat8_e4m3fn).device(s.device()));
  auto scales =
      torch::empty({rows}, torch::dtype(torch::kFloat32).device(s.device()));
  auto stream = at::cuda::getCurrentCUDAStream();
  uint8_t *qp = reinterpret_cast<uint8_t *>(q.data_ptr());
  float *sp = scales.data_ptr<float>();
  switch (s.scalar_type()) {
  case at::kFloat:
    launch_fp8_quantize_rows_f32(s.data_ptr<float>(), qp, sp, rows, k, stream);
    break;
  case at::kHalf:
    launch_fp8_quantize_rows_f16(
        reinterpret_cast<const __half *>(s.data_ptr<at::Half>()), qp, sp, rows,
        k, stream);
    break;
  case at::kBFloat16:
    launch_fp8_quantize_rows_bf16(
        reinterpret_cast<const __nv_bfloat16 *>(s.data_ptr<at::BFloat16>()), qp,
        sp, rows, k, stream);
    break;
  default:
    TORCH_CHECK(false, "fp8_quantize_rows: dtype must be f32/f16/bf16");
  }
  return {q, scales};
}

// fp8_w8a8_linear(x[.., K], w_fp8[N, K], w_scale[N], bias?[N]) -> [.., N].
torch::Tensor fp8_w8a8_linear_torch(torch::Tensor x, torch::Tensor w_fp8,
                                    torch::Tensor w_scale,
                                    std::optional<torch::Tensor> bias) {
  engage_mark(g_engage_fp8_w8a8, "fp8_w8a8_linear");
  TORCH_CHECK(x.is_cuda(), "fp8_w8a8_linear: x must be CUDA");
  TORCH_CHECK(x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16,
              "fp8_w8a8_linear: x must be fp16/bf16");
  const at::cuda::OptionalCUDAGuard device_guard(device_of(x));
  const int64_t N = w_fp8.size(0), K = w_fp8.size(1);
  auto x_c = x.contiguous();
  const int64_t M = x_c.numel() / K;
  std::vector<int64_t> out_shape(x_c.sizes().vec());
  out_shape.back() = N;
  auto stream = at::cuda::getCurrentCUDAStream();

  if (!tnd_fp8_tc_supported()) {
    auto w_hp = torch::empty({N, K}, x.options());
    const uint8_t *wp = reinterpret_cast<const uint8_t *>(w_fp8.data_ptr());
    const float *wsp = w_scale.data_ptr<float>();
    if (x.scalar_type() == at::kHalf)
      launch_fp8_dequant_rows_f16(
          wp, wsp, reinterpret_cast<__half *>(w_hp.data_ptr<at::Half>()), N, K,
          stream);
    else
      launch_fp8_dequant_rows_bf16(
          wp, wsp,
          reinterpret_cast<__nv_bfloat16 *>(w_hp.data_ptr<at::BFloat16>()), N,
          K, stream);
    return at::linear(x, w_hp,
                      bias.has_value() ? bias.value() : torch::Tensor());
  }

  auto quant = fp8_quantize_rows_torch(x_c.view({M, K}));
  auto a_fp8 = quant[0];
  auto a_scale = quant[1];
  auto acc =
      torch::empty({M, N}, torch::dtype(torch::kFloat32).device(x.device()));
  auto out = torch::empty({M, N}, x.options());
  const size_t ws = tnd_fp8_gemm_workspace_bytes();
  auto workspace = torch::empty({static_cast<int64_t>(ws)},
                                torch::dtype(torch::kUInt8).device(x.device()));
  const uint8_t *ap = reinterpret_cast<const uint8_t *>(a_fp8.data_ptr());
  const uint8_t *wp = reinterpret_cast<const uint8_t *>(w_fp8.data_ptr());
  const float *asp = a_scale.data_ptr<float>();
  const float *wsp = w_scale.data_ptr<float>();
  if (x.scalar_type() == at::kHalf) {
    const __half *bp = bias.has_value() ? reinterpret_cast<const __half *>(
                                              bias.value().data_ptr<at::Half>())
                                        : nullptr;
    launch_fp8_w8a8_gemm_impl<__half>(
        ap, wp, asp, wsp, bp,
        reinterpret_cast<__half *>(out.data_ptr<at::Half>()),
        acc.data_ptr<float>(), workspace.data_ptr(), ws, M, N, K, CUDA_R_16F,
        stream);
  } else {
    const __nv_bfloat16 *bp = bias.has_value()
                                  ? reinterpret_cast<const __nv_bfloat16 *>(
                                        bias.value().data_ptr<at::BFloat16>())
                                  : nullptr;
    launch_fp8_w8a8_gemm_impl<__nv_bfloat16>(
        ap, wp, asp, wsp, bp,
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr<at::BFloat16>()),
        acc.data_ptr<float>(), workspace.data_ptr(), ws, M, N, K, CUDA_R_16BF,
        stream);
  }
  return out.view(out_shape);
}

// FP8 W8A8 via CUTLASS with the FUSED per-token x per-channel epilogue
// (csrc/quant/fp8_gemm_cutlass.cu): single kernel, no fp32 staging, no
// workspace. ADDITIVE op - `fp8_w8a8_linear` above is untouched (operator
// directive: never disturb shipped core paths; integration is a wrapper
// switch AFTER validation). SM89+ ONLY: no fallback here by design - callers
// wanting the fallback use the shipped op.
template <typename scalar_t>
void launch_fp8_w8a8_gemm_cutlass_impl(const uint8_t *, const uint8_t *,
                                       const float *, const float *,
                                       const float *, scalar_t *, int64_t,
                                       int64_t, int64_t, cudaStream_t);

torch::Tensor fp8_w8a8_linear_cutlass_torch(torch::Tensor x,
                                            torch::Tensor w_fp8,
                                            torch::Tensor w_scale,
                                            std::optional<torch::Tensor> bias) {
  engage_mark(g_engage_fp8_w8a8, "fp8_w8a8_linear_cutlass");
  TORCH_CHECK(x.is_cuda(), "fp8_w8a8_linear_cutlass: x must be CUDA");
  TORCH_CHECK(x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16,
              "fp8_w8a8_linear_cutlass: x must be fp16/bf16");
  TORCH_CHECK(tnd_fp8_tc_supported(),
              "fp8_w8a8_linear_cutlass requires SM89+ FP8 tensor cores; use "
              "tnd_paged.fp8_w8a8_linear for the dequant fallback");
  const at::cuda::OptionalCUDAGuard device_guard(device_of(x));
  const int64_t N = w_fp8.size(0), K = w_fp8.size(1);
  auto x_c = x.contiguous();
  const int64_t M = x_c.numel() / K;
  std::vector<int64_t> out_shape(x_c.sizes().vec());
  out_shape.back() = N;
  auto stream = at::cuda::getCurrentCUDAStream();

  auto quant = fp8_quantize_rows_torch(x_c.view({M, K}));
  auto a_fp8 = quant[0];
  auto a_scale = quant[1];
  // Bias in fp32 for the EVT compute stage; zeros when absent (one code path).
  torch::Tensor bias_f32 =
      bias.has_value()
          ? bias.value().to(torch::kFloat32)
          : torch::zeros({N}, torch::dtype(torch::kFloat32).device(x.device()));
  auto out = torch::empty({M, N}, x.options());
  const uint8_t *ap = reinterpret_cast<const uint8_t *>(a_fp8.data_ptr());
  const uint8_t *wp = reinterpret_cast<const uint8_t *>(w_fp8.data_ptr());
  if (x.scalar_type() == at::kHalf) {
    launch_fp8_w8a8_gemm_cutlass_impl<__half>(
        ap, wp, a_scale.data_ptr<float>(), w_scale.data_ptr<float>(),
        bias_f32.data_ptr<float>(),
        reinterpret_cast<__half *>(out.data_ptr<at::Half>()), M, N, K, stream);
  } else {
    launch_fp8_w8a8_gemm_cutlass_impl<__nv_bfloat16>(
        ap, wp, a_scale.data_ptr<float>(), w_scale.data_ptr<float>(),
        bias_f32.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr<at::BFloat16>()), M, N,
        K, stream);
  }
  return out.view(out_shape);
}

#if defined(TND_ENABLE_FP8_SM90) || defined(TND_ENABLE_FP8_SM100)
// ONE op body for the two TMA FP8 GEMMs (sm_90a and sm_100f). Both kernels come
// from csrc/quant/fp8_gemm_tma.cuh and take the same arguments; only the
// launcher and the arch check differ. Each op checks its own arch, then calls
// this with its two launchers (fp16 out, bf16 out). The body quantizes x per
// row to e4m3, runs the GEMM with the fused scale + bias epilogue, and returns
// x's shape with the last dim set to N.
using Fp8TmaLaunchHalf = void (*)(const uint8_t *, const uint8_t *,
                                  const float *, const float *, const float *,
                                  __half *, int64_t, int64_t, int64_t,
                                  cudaStream_t);
using Fp8TmaLaunchBf16 = void (*)(const uint8_t *, const uint8_t *,
                                  const float *, const float *, const float *,
                                  __nv_bfloat16 *, int64_t, int64_t, int64_t,
                                  cudaStream_t);

static torch::Tensor fp8_w8a8_linear_tma(const char *op,
                                         Fp8TmaLaunchHalf launch_half,
                                         Fp8TmaLaunchBf16 launch_bf16,
                                         torch::Tensor x, torch::Tensor w_fp8,
                                         torch::Tensor w_scale,
                                         std::optional<torch::Tensor> bias) {
  TORCH_CHECK(x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16,
              op, ": x must be fp16/bf16");
  const at::cuda::OptionalCUDAGuard device_guard(device_of(x));
  const int64_t N = w_fp8.size(0), K = w_fp8.size(1);
  auto x_c = x.contiguous();
  const int64_t M = x_c.numel() / K;
  std::vector<int64_t> out_shape(x_c.sizes().vec());
  out_shape.back() = N;
  auto stream = at::cuda::getCurrentCUDAStream();

  auto quant = fp8_quantize_rows_torch(x_c.view({M, K}));
  auto a_fp8 = quant[0];
  auto a_scale = quant[1];
  auto out = torch::empty({M, N}, x.options());
  auto bias_f32 =
      bias.has_value()
          ? bias.value().to(torch::dtype(torch::kFloat32).device(x.device()))
          : torch::zeros({N}, torch::dtype(torch::kFloat32).device(x.device()));

  const uint8_t *ap = reinterpret_cast<const uint8_t *>(a_fp8.data_ptr());
  const uint8_t *wp = reinterpret_cast<const uint8_t *>(w_fp8.data_ptr());
  const float *asp = a_scale.data_ptr<float>();
  const float *wsp = w_scale.data_ptr<float>();
  const float *bp = bias_f32.data_ptr<float>();
  if (x.scalar_type() == at::kHalf) {
    launch_half(ap, wp, asp, wsp, bp,
                reinterpret_cast<__half *>(out.data_ptr<at::Half>()), M, N, K,
                stream);
  } else {
    launch_bf16(ap, wp, asp, wsp, bp,
                reinterpret_cast<__nv_bfloat16 *>(out.data_ptr<at::BFloat16>()),
                M, N, K, stream);
  }
  return out.view(out_shape);
}
#endif // TND_ENABLE_FP8_SM90 || TND_ENABLE_FP8_SM100

#ifdef TND_ENABLE_FP8_SM90
// FP8 W8A8 for SM90 (Hopper). Fused per-token x per-channel EVT epilogue,
// TMA+WGMMA mainloop, CUTLASS 4.x. See csrc/quant/fp8_gemm_sm90.cu and
// csrc/quant/fp8_gemm_tma.cuh. Callers on SM89/SM80 use fp8_w8a8_linear_cutlass
// or fp8_w8a8_linear. Gated behind TND_ENABLE_FP8_SM90: when the kernel is not
// built the op is absent and the plugin falls back to vLLM's upstream
// cutlass_scaled_mm.
template <typename scalar_t>
void launch_fp8_w8a8_gemm_sm90_impl(const uint8_t *, const uint8_t *,
                                    const float *, const float *, const float *,
                                    scalar_t *, int64_t, int64_t, int64_t,
                                    cudaStream_t);

// The kernel behind this op is compiled for sm_90a only (its directory scope,
// csrc/quant/sm90/, replaces every other -gencode), so a launch on an
// Ampere/Ada card returns a bare cudaErrorNoKernelImageForDevice. Check the
// arch here instead:
// this used to be a device-side `#if __CUDA_ARCH__ >= 900` shim in
// csrc/quant/fp8_gemm_sm90.cu that guarded a function CUTLASS never calls.
//
// EXACTLY major == 9, NOT >= 9. `sm_90a` is an ARCHITECTURE-CONDITIONAL
// target: Hopper WGMMA instructions are emitted only for compute_90a/sm_90a
// and do NOT forward-run on Blackwell the way plain sm_90 SASS would (see
// cmake/TndPackagingContracts.cmake on the 'a' suffix). The previous
// `prop.major >= 9` admitted B200 (major == 10), where the launch returns
// cudaErrorNoKernelImageForDevice; it failed *safely* only because both
// plugin-side `fp8_sm90_correct()` probes catch the exception and de-select
// the kernel -- a numerics self-check acting as an accidental arch gate.
// Blackwell runs fp8_w8a8_linear_sm100 (sm_100f, tcgen05) instead; this op is
// Hopper-only and says so.
static bool tnd_sm90_exact_supported() {
  static int cached = -1;
  if (cached < 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, dev);
    cached = (prop.major == 9) ? 1 : 0;
  }
  return cached == 1;
}

torch::Tensor fp8_w8a8_linear_sm90_torch(torch::Tensor x, torch::Tensor w_fp8,
                                         torch::Tensor w_scale,
                                         std::optional<torch::Tensor> bias) {
  engage_mark(g_engage_fp8_w8a8, "fp8_w8a8_linear");
  TORCH_CHECK(x.is_cuda(), "fp8_w8a8_linear_sm90: x must be CUDA");
  TORCH_CHECK(tnd_sm90_exact_supported(),
              "fp8_w8a8_linear_sm90: requires compute capability 9.x (Hopper "
              "only). This kernel carries an sm_90a cubin, which is "
              "architecture-conditional and does not run on Blackwell "
              "(sm_100) or earlier arches; callers should fall back to "
              "fp8_w8a8_linear (cuBLASLt) there.");
  return fp8_w8a8_linear_tma("fp8_w8a8_linear_sm90",
                             &tnd::launch_fp8_w8a8_gemm_sm90_impl<__half>,
                             &tnd::launch_fp8_w8a8_gemm_sm90_impl<__nv_bfloat16>,
                             x, w_fp8, w_scale, bias);
}

// Grouped expert GEMM, MXFP4 weights x bf16 activations, Hopper only
// (csrc/quant/moe/moe_gemm_sm90.cu). Built in the same sm_90a scope as
// the FP8 GEMM, so it shares this gate and the exact-Hopper check.
//
//   x        [R, Kx]                bf16, rows sorted by expert; Kx <= K is the
//                                   model's real width (TMA zero-fills the rest)
//   w_packed [E, N, K/2]            uint8, two e2m1 values per byte, low nibble
//                                   first; N and K zero-padded to multiples of 128
//   w_scale  [E, N/64, K/128, 256]  uint8, the checkpoint's raw E8M0 bytes in the
//                                   collective's fold-block order (not converted:
//                                   tnd.kernels.moe_gemm.prepare_mxfp4_for_sm90)
//   offsets  [E + 1]                int64 on the device; expert e owns rows
//                                   offsets[e] .. offsets[e+1]; offsets[E] must be R
// Returns out [R, N] bf16 (padded N; the Python wrapper slices it). offsets are never read on the host, so the op has no
// host sync and can be captured in a CUDA graph.
// These declarations already sit inside `namespace tnd` (opened near the top of
// this file). Wrapping them in a second `namespace tnd` makes `tnd::tnd`, and
// every later `tnd::X` in this file then looks in the inner namespace and fails.
// The token tile (16 decode, 64 prefill) is chosen from the rows per expert in
// csrc/quant/moe/moe_gemm_sm90.cu; the scratch size depends on it.
int moe_w4a16_mxfp4_sm90_token_tile(int64_t rows, int num_experts);
size_t moe_w4a16_mxfp4_sm90_scratch_bytes(int num_experts, int token_tile);
void launch_moe_w4a16_mxfp4_sm90(const __nv_bfloat16 *x, const uint8_t *w,
                                 const uint8_t *w_scale, const int64_t *offsets,
                                 __nv_bfloat16 *out, int num_experts, int N, int K, int x_row,
                                 int token_tile, void *scratch, size_t scratch_bytes,
                                 cudaStream_t stream);

torch::Tensor moe_grouped_gemm_w4a16_sm90_torch(torch::Tensor x, torch::Tensor w_packed,
                                                torch::Tensor w_scale,
                                                torch::Tensor offsets) {
  constexpr const char *op = "moe_grouped_gemm_w4a16_sm90";
  TORCH_CHECK(tnd_sm90_exact_supported(), op,
              ": requires compute capability 9.x (Hopper only; sm_90a cubin)");
  TORCH_CHECK(x.is_cuda() && w_packed.is_cuda() && w_scale.is_cuda() && offsets.is_cuda(), op,
              ": all inputs must be CUDA tensors");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.dim() == 2 && x.is_contiguous(), op,
              ": x must be contiguous bf16 [R, Kx]");
  TORCH_CHECK(w_packed.scalar_type() == at::kByte && w_packed.dim() == 3 &&
                  w_packed.is_contiguous(),
              op, ": w_packed must be contiguous uint8 [E, N, K/2], N and K padded to 128");
  TORCH_CHECK(w_scale.scalar_type() == at::kByte && w_scale.dim() == 4 &&
                  w_scale.is_contiguous(),
              op, ": w_scale must be contiguous uint8 E8M0 fold blocks [E, N/64, K/128, 256] "
                  "(tnd.kernels.moe_gemm.prepare_mxfp4_for_sm90)");
  TORCH_CHECK(offsets.scalar_type() == at::kLong && offsets.dim() == 1 && offsets.is_contiguous(),
              op, ": offsets must be contiguous int64 [E + 1]");
  const int64_t R = x.size(0), Kx = x.size(1);
  const int64_t E = w_packed.size(0), N = w_packed.size(1), K = w_packed.size(2) * 2;
  TORCH_CHECK(N % 128 == 0 && K % 128 == 0, op,
              ": the weight's N and K must be multiples of 128 (pad at load)");
  TORCH_CHECK(Kx > 0 && Kx <= K && Kx % 8 == 0, op,
              ": x.size(1) must be in (0, K] and a multiple of 8 (TMA rows are 16-byte aligned)");
  TORCH_CHECK(w_scale.size(0) == E && w_scale.size(1) == N / 64 && w_scale.size(2) == K / 128 &&
                  w_scale.size(3) == 256,
              op, ": w_scale must be [E, N/64, K/128, 256]");
  TORCH_CHECK(offsets.size(0) == E + 1, op, ": offsets must have E + 1 entries");
  TORCH_CHECK(E <= INT32_MAX && N <= INT32_MAX && K <= INT32_MAX, op, ": extents exceed int32");

  const c10::cuda::CUDAGuard guard(x.device());
  auto out = torch::empty({R, N}, x.options());
  if (R == 0) return out;
  // R is fixed per captured CUDA graph, so the tile a graph captured is the one it replays.
  const int token_tile = tnd::moe_w4a16_mxfp4_sm90_token_tile(R, static_cast<int>(E));
  const size_t scratch_bytes =
      tnd::moe_w4a16_mxfp4_sm90_scratch_bytes(static_cast<int>(E), token_tile);
  // A torch allocation, so the caching allocator owns it and a CUDA graph can capture it.
  auto scratch = torch::empty({static_cast<int64_t>(scratch_bytes)},
                              x.options().dtype(at::kByte));
  tnd::launch_moe_w4a16_mxfp4_sm90(
      reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr()), w_packed.data_ptr<uint8_t>(),
      w_scale.data_ptr<uint8_t>(), offsets.data_ptr<int64_t>(),
      reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()), static_cast<int>(E),
      static_cast<int>(N), static_cast<int>(K), static_cast<int>(Kx), token_tile,
      scratch.data_ptr(), scratch_bytes, at::cuda::getCurrentCUDAStream());
  return out;
}
#endif // TND_ENABLE_FP8_SM90

#ifdef TND_ENABLE_FP8_SM100
// FP8 W8A8 via CUTLASS 4.x for SM100 (Blackwell) — the tcgen05 counterpart to
// the sm_90a kernel above, from the same header (csrc/quant/fp8_gemm_tma.cuh).
// See csrc/quant/fp8_gemm_sm100.cu and its
// sm100 CMakeLists (built as compute_100f). ADDITIVE op:
// nothing about the SM90/SM89/cuBLASLt paths changes. Gated behind
// TND_ENABLE_FP8_SM100 so the op is simply absent when the kernel was not built
// and the plugins fall back to vLLM's upstream cutlass_scaled_mm.
template <typename scalar_t>
void launch_fp8_w8a8_gemm_sm100_impl(const uint8_t *, const uint8_t *,
                                     const float *, const float *,
                                     const float *, scalar_t *, int64_t,
                                     int64_t, int64_t, cudaStream_t);

// THE WHOLE BLACKWELL FAMILY: major == 10, ANY minor. Not `>= 10`, and no longer
// `minor == 0`.
//
// This bound is measured, not inferred. On a real B300 SXM6 (sm_103) the same
// kernel source was built three ways and run with a verifiable input:
//
//   sm_100f (family-conditional)  -> RAN, exactly correct
//   sm_103a                       -> RAN, exactly correct
//   sm_100a (architecture-cond.)  -> LAUNCH FAILED, "Error Internal"
//
// So the earlier `minor == 0` was right FOR AN sm_100a CUBIN and is wrong for the
// sm_100f one this TU now emits: family-conditional code covers sm_100
// (B100/B200/GB200) and sm_103 (B300/GB300 NVL72) alike. Narrowing to minor 0
// would refuse the card the change was made for.
//
// Still not `>= 10`: a future major (sm_11x, Rubin) is a different family and
// this cubin makes no claim about it. The lesson from the sm_90a gate stands --
// a numerics self-check catching a launch failure is not an architecture gate,
// so the bound is stated where it is a statement about the binary.
static bool tnd_sm100_family_supported() {
  static int cached = -1;
  if (cached < 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, dev);
    cached = (prop.major == 10) ? 1 : 0;
  }
  return cached == 1;
}

torch::Tensor fp8_w8a8_linear_sm100_torch(torch::Tensor x, torch::Tensor w_fp8,
                                          torch::Tensor w_scale,
                                          std::optional<torch::Tensor> bias) {
  engage_mark(g_engage_fp8_w8a8, "fp8_w8a8_linear");
  TORCH_CHECK(x.is_cuda(), "fp8_w8a8_linear_sm100: x must be CUDA");
  TORCH_CHECK(tnd_sm100_family_supported(),
              "fp8_w8a8_linear_sm100: requires the Blackwell family (compute "
              "capability 10.x). This kernel carries an sm_100f cubin, which is "
              "FAMILY-conditional: it covers sm_100 (B100/B200/GB200) and "
              "sm_103 (B300/GB300 NVL72), and does not run on Hopper, on "
              "earlier arches, or on a future major; callers should fall back "
              "to fp8_w8a8_linear_sm90 on Hopper and fp8_w8a8_linear "
              "(cuBLASLt) elsewhere.");
  return fp8_w8a8_linear_tma(
      "fp8_w8a8_linear_sm100", &tnd::launch_fp8_w8a8_gemm_sm100_impl<__half>,
      &tnd::launch_fp8_w8a8_gemm_sm100_impl<__nv_bfloat16>, x, w_fp8, w_scale,
      bias);
}
#endif // TND_ENABLE_FP8_SM100
#endif // TND_ENABLE_FP8_GEMM

#ifdef TND_ENABLE_INT8_GEMM
std::vector<torch::Tensor> int8_quantize_rows_torch(torch::Tensor src);
torch::Tensor int8_w8a8_linear_torch(torch::Tensor x, torch::Tensor w_s8,
                                     torch::Tensor w_scale,
                                     std::optional<torch::Tensor> bias);
#endif

#ifdef TND_ENABLE_W4A16_GEMM
std::vector<torch::Tensor> w4a16_quantize_torch(torch::Tensor w,
                                                int64_t group_size);
torch::Tensor w4a16_linear_torch(torch::Tensor x, torch::Tensor w_packed,
                                 torch::Tensor scales,
                                 std::optional<torch::Tensor> bias,
                                 int64_t group_size);
#endif
#ifdef TND_ENABLE_MARLIN_W4A16
// Marlin-class W4A16: drop-in faster path for w4a16_linear (same packed
// format).
torch::Tensor marlin_w4a16_linear_torch(
    torch::Tensor x, torch::Tensor w_packed, torch::Tensor scales,
    std::optional<torch::Tensor> weight_fp16, std::optional<torch::Tensor> bias,
    int64_t group_size);
#endif

#ifdef TND_ENABLE_FLASHINFER
// Torch.op wrapper over the torch-free tnd::flashinfer_paged_decode kernel
// (csrc/attention/flashinfer_decode.h). The kernel itself links no libtorch; this thin shim extracts raw
// pointers + dims from torch tensors and forwards. The CSR (indptr/indices/
// last_page_len) is built Python-side by the FlashInfer runner's prepare(); we
// reuse it here. Persistent workspace is created once (single serving thread).
void flashinfer_decode_torch(torch::Tensor out, torch::Tensor query,
                             torch::Tensor key_cache, torch::Tensor value_cache,
                             torch::Tensor indptr, torch::Tensor indices,
                             torch::Tensor last_page_len, double scale,
                             std::optional<torch::Tensor> sink,
                             int64_t window_left) {
  TORCH_CHECK(out.is_cuda() && query.is_cuda() && key_cache.is_cuda(),
              "flashinfer_decode: CUDA tensors required");
  TORCH_CHECK(indptr.dtype() == torch::kInt32 &&
                  indices.dtype() == torch::kInt32 &&
                  last_page_len.dtype() == torch::kInt32,
              "flashinfer_decode: CSR tensors must be int32");
  if (sink.has_value()) {
    TORCH_CHECK(sink->is_cuda() && sink->dtype() == torch::kFloat32 &&
                    sink->dim() == 1 && sink->size(0) == query.size(1),
                "flashinfer_decode: sink must be a CUDA float32 [num_qo_heads] tensor");
  }

  const at::cuda::OptionalCUDAGuard device_guard(device_of(query));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  int num_seqs = query.size(0), num_qo_heads = query.size(1),
      head_size = query.size(2);
  int num_kv_heads = key_cache.size(1),
      page_size = key_cache.size(2); // HND [nblk,Hkv,page,D]
  int q_stride_n = query.stride(0), q_stride_h = query.stride(1);

  tnd::FiDtype dt;
  if (query.dtype() == torch::kFloat16)
    dt = tnd::FiDtype::kF16;
  else if (query.dtype() == torch::kBFloat16)
    dt = tnd::FiDtype::kBF16;
  else
    TORCH_CHECK(false, "flashinfer_decode: query must be fp16 or bf16");

  // DecodePlan reads the paged-kv indptr on the HOST.
  auto indptr_host = indptr.to(torch::kCPU);

  static tnd::FiDecodeWorkspace ws;
  static bool ws_init = false;
  if (!ws_init) {
    TORCH_CHECK(tnd::fi_decode_workspace_create(ws) == 0,
                "flashinfer_decode: workspace alloc failed");
    ws_init = true;
  }

  // The sink correction needs lse; allocate it only when a sink was passed,
  // so every other model's decode step allocates nothing new (same contract
  // as the kernel itself — see flashinfer_decode.h).
  torch::Tensor lse;
  float* lse_ptr = nullptr;
  const float* sink_ptr = nullptr;
  if (sink.has_value()) {
    lse = torch::empty({num_seqs, num_qo_heads},
                       query.options().dtype(torch::kFloat32));
    lse_ptr = lse.data_ptr<float>();
    sink_ptr = sink->data_ptr<float>();
  }

  int rc = tnd::flashinfer_paged_decode(
      head_size, dt, query.data_ptr(), key_cache.data_ptr(),
      value_cache.data_ptr(), out.data_ptr(), indptr.data_ptr<int32_t>(),
      indices.data_ptr<int32_t>(), last_page_len.data_ptr<int32_t>(),
      indptr_host.data_ptr<int32_t>(), num_seqs, num_qo_heads, num_kv_heads,
      page_size, q_stride_n, q_stride_h, scale, ws, stream,
      static_cast<int>(window_left), lse_ptr, sink_ptr);
  TORCH_CHECK(rc == 0,
              "flashinfer_decode: tnd::flashinfer_paged_decode failed rc=", rc);
  // gpt-oss (plan G3a): the sink correction and the sliding-window template are
  // their own code paths inside the op, so each proves itself with its own
  // [TND-ENGAGE][core] line, after the launch returned clean.
  static std::atomic<uint64_t> engaged_sink{0};
  static std::atomic<uint64_t> engaged_sliding{0};
  if (sink.has_value())
    engage_mark(engaged_sink, "flashinfer_decode+sink_correction");
  if (window_left >= 0)
    engage_mark(engaged_sliding, "flashinfer_decode+sliding_window");
}
#endif // TND_ENABLE_FLASHINFER

#ifdef TND_ENABLE_FLASHMLA_SM100
// FlashMLA's SM100 head-64 sparse prefill (vendored, MIT; the kernel and its
// provenance are in csrc/attention/flashmla_sm100/). DeepSeek-V4's prefill roads
// call it through python/tnd/kernels/v4_flashmla_prefill.py when
// TND_V4_FLASHMLA_PREFILL=1; everything else keeps the Triton sparse_attn_2src.
//
// The function: for query row t and head h, attend the kv rows named by
// indices[t, 0, :topk_length[t]] (an id < 0 or >= kv.size(0) is skipped), value
// equal to key, with exp(sink[h]) added to the softmax denominator. A row with
// nothing to attend writes zeros. `out` is written in place.
//
// Registered only when the kernel was built, so the op's presence is the probe.
// No host read of a device tensor anywhere on this path (the shapes come from
// tensor metadata), so a CUDA-graph capture records it like any other launch.

// The Blackwell family, compute capability 10.x, and nothing else: the TU is
// one sm_100f cubin, which runs on sm_100 and sm_103 and makes no claim about a
// later major.
static bool tnd_flashmla_device_is_sm10x(int dev) {
  int major = 0;
  cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
  return major == 10;
}

void flashmla_sparse_prefill_torch(torch::Tensor q, torch::Tensor kv,
                                   torch::Tensor indices,
                                   torch::Tensor topk_length,
                                   torch::Tensor sink, double sm_scale,
                                   torch::Tensor out,
                                   std::optional<torch::Tensor> rope_freqs,
                                   std::optional<torch::Tensor> rope_pos,
                                   std::optional<torch::Tensor> out_sf) {
  const char *op = "flashmla_sparse_prefill";
  // The fp8 epilogue (DeepSeek-V4 wo_a's input): with rope_freqs, rope_pos and
  // out_sf given, `out` is e4m3 [s_q, 64 * 512] and out_sf the int32 [64,
  // round_up(s_q, 4)] packed E8M0 scales; see flashmla_sparse_prefill.h.
  const bool fp8 = rope_freqs.has_value();
  TORCH_CHECK(fp8 == rope_pos.has_value() && fp8 == out_sf.has_value(), op,
              ": rope_freqs, rope_pos and out_sf come together");
  TORCH_CHECK(q.is_cuda(), op, ": q must be a CUDA tensor");
  const auto dev = q.device();
  for (const auto *t : {&kv, &indices, &topk_length, &sink, &out}) {
    TORCH_CHECK(t->device() == dev, op,
                ": every tensor must be on q's device (", dev, ")");
  }
  TORCH_CHECK(tnd_flashmla_device_is_sm10x(dev.index()), op,
              ": needs the Blackwell family (compute capability 10.x). The "
              "kernel is one sm_100f cubin (sm_100 and sm_103); other devices "
              "run the Triton sparse_attn_2src kernel instead.");

  TORCH_CHECK(q.dim() == 3 && q.scalar_type() == at::kBFloat16, op,
              ": q must be bf16 [s_q, h_q, d_qk]");
  const int64_t s_q = q.size(0), h_q = q.size(1), d_qk = q.size(2);
  TORCH_CHECK(h_q == 64 && d_qk == 512, op,
              ": the head-64 kernel takes q [s_q, 64, 512], got [", s_q, ", ",
              h_q, ", ", d_qk, "]");
  TORCH_CHECK(kv.dim() == 3 && kv.size(1) == 1 && kv.size(2) == d_qk &&
                  kv.scalar_type() == at::kBFloat16,
              op, ": kv must be bf16 [s_kv, 1, ", d_qk, "]");
  const int64_t s_kv = kv.size(0);
  TORCH_CHECK(indices.dim() == 3 && indices.size(0) == s_q &&
                  indices.size(1) == 1 && indices.scalar_type() == at::kInt,
              op, ": indices must be int32 [s_q, 1, topk]");
  const int64_t topk = indices.size(2);
  TORCH_CHECK(topk >= 128 && topk % 64 == 0, op,
              ": topk (indices.size(2)) must be a multiple of 64 and at "
              "least 128, got ",
              topk);
  TORCH_CHECK(topk_length.dim() == 1 && topk_length.size(0) == s_q &&
                  topk_length.scalar_type() == at::kInt &&
                  topk_length.is_contiguous(),
              op, ": topk_length must be contiguous int32 [s_q]");
  TORCH_CHECK(sink.dim() == 1 && sink.size(0) == h_q &&
                  sink.scalar_type() == at::kFloat && sink.is_contiguous(),
              op, ": sink must be contiguous fp32 [h_q]");
  if (fp8) {
    const int64_t sf_ld = (s_q + 3) / 4 * 4;
    TORCH_CHECK(out.dim() == 2 && out.size(0) == s_q && out.size(1) == h_q * 512 &&
                    out.scalar_type() == at::kFloat8_e4m3fn && out.is_contiguous(),
                op, ": fp8 out must be contiguous e4m3 [s_q, 64 * 512]");
    TORCH_CHECK(out_sf->dim() == 2 && out_sf->size(0) == h_q &&
                    out_sf->size(1) == sf_ld && out_sf->scalar_type() == at::kInt &&
                    out_sf->is_contiguous() && out_sf->device() == dev,
                op, ": out_sf must be contiguous int32 [64, round_up(s_q, 4)]");
    TORCH_CHECK(rope_freqs->dim() == 3 && rope_freqs->size(1) == 32 &&
                    rope_freqs->size(2) == 2 && rope_freqs->scalar_type() == at::kFloat &&
                    rope_freqs->is_contiguous() && rope_freqs->device() == dev,
                op, ": rope_freqs must be contiguous fp32 [max_pos, 32, 2]");
    TORCH_CHECK(rope_pos->dim() == 1 && rope_pos->size(0) == s_q &&
                    rope_pos->scalar_type() == at::kLong && rope_pos->is_contiguous() &&
                    rope_pos->device() == dev,
                op, ": rope_pos must be contiguous int64 [s_q]");
  } else {
    TORCH_CHECK(out.dim() == 3 && out.size(0) == s_q && out.size(1) == h_q &&
                    out.size(2) == 512 && out.scalar_type() == at::kBFloat16 &&
                    out.is_contiguous(),
                op, ": out must be contiguous bf16 [s_q, 64, 512]");
  }
  if (s_q == 0) {
    return;
  }
  TORCH_CHECK(s_kv > 0, op, ": kv has no rows");

  // The kernel moves q, kv and out with TMA: base addresses 16-byte aligned,
  // the innermost dim contiguous, every other stride a multiple of 16 bytes
  // (8 bf16 elements). It also takes strides and sizes as 32-bit ints.
  TORCH_CHECK(q.stride(2) == 1 && q.stride(1) % 8 == 0 && q.stride(0) % 8 == 0,
              op, ": q needs a contiguous last dim and 16-byte strides");
  TORCH_CHECK(kv.stride(2) == 1 && kv.stride(0) % 8 == 0, op,
              ": kv needs a contiguous last dim and a 16-byte row stride");
  TORCH_CHECK(indices.stride(2) == 1, op,
              ": indices needs a contiguous last dim");
  for (const auto *t : {&q, &kv, &out}) {
    TORCH_CHECK(reinterpret_cast<uintptr_t>(t->data_ptr()) % 16 == 0, op,
                ": q, kv and out must start on a 16-byte boundary");
  }
  constexpr int64_t kIntMax = 2147483647;
  TORCH_CHECK(s_q <= kIntMax && s_kv <= kIntMax && q.stride(0) <= kIntMax &&
                  kv.stride(0) <= kIntMax && indices.stride(0) <= kIntMax,
              op, ": a size or stride does not fit the kernel's 32-bit ints");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(q));
  // The kernel also writes per-(row, head) max logit and log-sum-exp. Nothing
  // reads them here; they are allocated from the caching allocator, which a
  // graph capture serves from its private pool.
  auto lse = torch::empty({s_q, h_q}, q.options().dtype(at::kFloat));
  auto max_logits = torch::empty({s_q, h_q}, q.options().dtype(at::kFloat));

  tnd::FlashMlaSparsePrefillArgs a;
  a.s_q = static_cast<int>(s_q);
  a.s_kv = static_cast<int>(s_kv);
  a.h_q = static_cast<int>(h_q);
  a.d_qk = static_cast<int>(d_qk);
  a.d_v = 512;
  a.topk = static_cast<int>(topk);
  a.sm_scale = static_cast<float>(sm_scale);
  a.q = q.data_ptr();
  a.stride_q_s = static_cast<int>(q.stride(0));
  a.stride_q_h = static_cast<int>(q.stride(1));
  a.kv = kv.data_ptr();
  a.stride_kv_s = static_cast<int>(kv.stride(0));
  a.indices = indices.data_ptr<int32_t>();
  a.stride_indices_s = static_cast<int>(indices.stride(0));
  a.topk_length = topk_length.data_ptr<int32_t>();
  a.attn_sink = sink.data_ptr<float>();
  // fp8: `out` (the e4m3 buffer) still backs the bf16 store's TMA descriptor,
  // which the kernel builds but never stores through on this road
  a.out = out.data_ptr();
  a.max_logits = max_logits.data_ptr<float>();
  a.lse = lse.data_ptr<float>();
  if (fp8) {
    a.out_fp8 = out.data_ptr();
    a.out_sf = out_sf->data_ptr();
    a.rope_freqs = rope_freqs->data_ptr<float>();
    a.rope_pos = rope_pos->data_ptr<int64_t>();
    a.sf_ld = static_cast<int>(out_sf->size(1));
  }
  a.stream = at::cuda::getCurrentCUDAStream(dev.index());
  try {
    tnd::flashmla_sparse_prefill_sm100(a);
  } catch (const std::exception &e) {
    TORCH_CHECK(false, op, ": ", e.what());
  }
}
#endif // TND_ENABLE_FLASHMLA_SM100

// ============================================================================
// RMSNorm (csrc/norm/rmsnorm.cu)
// ============================================================================

namespace {

tnd::norm::DType norm_dtype(const torch::Tensor &t, const char *op,
                            const char *what) {
  if (t.scalar_type() == torch::kFloat32) {
    return tnd::norm::DType::kF32;
  }
  if (t.scalar_type() == torch::kFloat16) {
    return tnd::norm::DType::kF16;
  }
  if (t.scalar_type() == torch::kBFloat16) {
    return tnd::norm::DType::kBF16;
  }
  TORCH_CHECK(false, op, ": ", what,
              " must be float32, float16 or bfloat16, got ", t.scalar_type());
  return tnd::norm::DType::kF32; // not reached: TORCH_CHECK(false) throws
}

// Checks shared by both norm ops. Returns the row length.
int64_t check_norm_args(const torch::Tensor &x, const torch::Tensor &weight,
                        const char *op) {
  TORCH_CHECK(x.is_cuda() && weight.is_cuda(), op,
              ": x and weight must be CUDA tensors");
  TORCH_CHECK(x.device() == weight.device(), op,
              ": x and weight must be on the same device");
  TORCH_CHECK(x.is_contiguous() && weight.is_contiguous(), op,
              ": x and weight must be contiguous");
  TORCH_CHECK(x.dim() >= 1 && weight.dim() == 1 &&
                  weight.size(0) == x.size(-1),
              op, ": weight must be [hidden] and x must end in hidden; got x ",
              x.sizes(), " and weight ", weight.sizes());
  const int64_t n_cols = x.size(-1);
  TORCH_CHECK(n_cols > 0 && n_cols <= INT32_MAX, op,
              ": hidden size must be in [1, 2^31), got ", n_cols);
  return n_cols;
}

} // namespace

// y = rmsnorm(x) * weight; y has the weight's dtype. x is [..., hidden].
torch::Tensor rmsnorm_torch(torch::Tensor x, torch::Tensor weight, double eps) {
  const int64_t n_cols = check_norm_args(x, weight, "rmsnorm");
  const at::cuda::OptionalCUDAGuard device_guard(device_of(x));
  torch::Tensor y =
      torch::empty(x.sizes(), x.options().dtype(weight.scalar_type()));
  if (x.numel() == 0) {
    return y;
  }
  const cudaError_t err = tnd::norm::launch_rmsnorm(
      x.data_ptr(), norm_dtype(x, "rmsnorm", "x"), weight.data_ptr(),
      norm_dtype(weight, "rmsnorm", "weight"), y.data_ptr(),
      x.numel() / n_cols, static_cast<int>(n_cols), static_cast<float>(eps),
      at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(err == cudaSuccess, "rmsnorm: launch failed: ",
              cudaGetErrorString(err));
  return y;
}

// {out, new_residual} with new_residual = x + residual and out = rmsnorm(
// new_residual) * weight, both in x's dtype. x and residual share dtype and shape.
std::vector<torch::Tensor> fused_add_rmsnorm_torch(torch::Tensor x,
                                                   torch::Tensor residual,
                                                   torch::Tensor weight,
                                                   double eps) {
  const int64_t n_cols = check_norm_args(x, weight, "fused_add_rmsnorm");
  TORCH_CHECK(residual.is_cuda() && residual.device() == x.device() &&
                  residual.is_contiguous(),
              "fused_add_rmsnorm: residual must be a contiguous CUDA tensor "
              "on x's device");
  TORCH_CHECK(residual.sizes() == x.sizes() &&
                  residual.scalar_type() == x.scalar_type(),
              "fused_add_rmsnorm: residual must match x in shape and dtype; "
              "got x ",
              x.sizes(), " ", x.scalar_type(), " and residual ",
              residual.sizes(), " ", residual.scalar_type());
  const at::cuda::OptionalCUDAGuard device_guard(device_of(x));
  torch::Tensor out = torch::empty_like(x);
  torch::Tensor new_residual = torch::empty_like(x);
  if (x.numel() == 0) {
    return {out, new_residual};
  }
  const cudaError_t err = tnd::norm::launch_fused_add_rmsnorm(
      x.data_ptr(), residual.data_ptr(),
      norm_dtype(x, "fused_add_rmsnorm", "x"), weight.data_ptr(),
      norm_dtype(weight, "fused_add_rmsnorm", "weight"), out.data_ptr(),
      new_residual.data_ptr(), x.numel() / n_cols, static_cast<int>(n_cols),
      static_cast<float>(eps), at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(err == cudaSuccess, "fused_add_rmsnorm: launch failed: ",
              cudaGetErrorString(err));
  return {out, new_residual};
}

// ============================================================================
// Torch library registration
// ============================================================================

TORCH_LIBRARY(tnd_paged, m) {
  m.class_<CUDAGraphBuffersTorch>("CUDAGraphBuffers")
      .def(torch::init<int64_t, int64_t, int64_t, int64_t>())
      .def("token_ids", &CUDAGraphBuffersTorch::token_ids)
      .def("positions", &CUDAGraphBuffersTorch::positions)
      .def("slot_mapping", &CUDAGraphBuffersTorch::slot_mapping)
      .def("block_table", &CUDAGraphBuffersTorch::block_table)
      .def("seq_lens", &CUDAGraphBuffersTorch::seq_lens)
      .def("query_start_loc", &CUDAGraphBuffersTorch::query_start_loc)
      .def("sample_indices", &CUDAGraphBuffersTorch::sample_indices)
      .def("logit_bitmasks", &CUDAGraphBuffersTorch::logit_bitmasks)
      .def("max_batch_size", &CUDAGraphBuffersTorch::max_batch_size)
      .def("max_blocks_per_seq", &CUDAGraphBuffersTorch::max_blocks_per_seq)
      .def("block_size", &CUDAGraphBuffersTorch::block_size)
      .def("populate", &CUDAGraphBuffersTorch::populate)
      .def("zero", &CUDAGraphBuffersTorch::zero)
      .def("num_cascade_blocks", &CUDAGraphBuffersTorch::num_cascade_blocks)
      .def("common_block_table", &CUDAGraphBuffersTorch::common_block_table)
      .def("populate_cascade", &CUDAGraphBuffersTorch::populate_cascade);
  m.def("fused_penalties(Tensor logits, Tensor output_tokens, Tensor "
        "output_lens, "
        "Tensor rep_penalties, Tensor freq_penalties, Tensor pres_penalties) "
        "-> ()");
  m.def(
      "batched_sampling(Tensor probs, Tensor seeds, Tensor offsets) -> Tensor");
  m.def("paged_attention_v1(Tensor(a!) out, Tensor query, Tensor key_cache, "
        "Tensor value_cache, Tensor block_tables, Tensor seq_lens, "
        "float scale, int block_size, "
        "Tensor? k_scale=None, Tensor? v_scale=None) -> ()");
  m.def("paged_attention_v2(Tensor(a!) out, Tensor query, Tensor key_cache, "
        "Tensor value_cache, Tensor block_tables, Tensor seq_lens, "
        "float scale, int block_size, int max_seq_len) -> ()");
  m.def("paged_attention_cascade(Tensor(a!) out, Tensor query, Tensor "
        "key_cache, Tensor value_cache, Tensor block_tables, Tensor seq_lens, "
        "Tensor common_block_table, int num_cascade_blocks, float scale, "
        "int block_size) -> ()");
  m.def("paged_attention_cascade_graph(Tensor(a!) out, Tensor query, Tensor "
        "key_cache, Tensor value_cache, Tensor block_tables, Tensor seq_lens, "
        "Tensor common_block_table, Tensor num_cascade_blocks_dev, int "
        "max_cascade_blocks, "
        "float scale, int block_size) -> ()");
  m.def("reshape_and_cache(Tensor key, Tensor value, Tensor(a!) key_cache, "
        "Tensor(b!) value_cache, Tensor slot_mapping, "
        "Tensor? k_scale=None, Tensor? v_scale=None) -> ()");
  m.def("reshape_and_cache_mla(Tensor latent, Tensor(a!) latent_cache, "
        "Tensor slot_mapping) -> ()");
  m.def("block_table_to_csr(Tensor block_table, Tensor seq_lens, "
        "int page_size) -> Tensor[]");
#ifdef TND_ENABLE_FLASHINFER
  // Torch-free FlashInfer paged-decode. CSR built Python-side.
  m.def("flashinfer_decode(Tensor(a!) out, Tensor query, Tensor key_cache, "
        "Tensor value_cache, Tensor indptr, Tensor indices, Tensor "
        "last_page_len, "
        "float scale, Tensor? sink=None, int window_left=-1) -> ()");
#endif
#ifdef TND_ENABLE_FLASHMLA_SM100
  // FlashMLA SM100 head-64 sparse prefill (vendored). Absent unless built.
  m.def("flashmla_sparse_prefill(Tensor q, Tensor kv, Tensor indices, "
        "Tensor topk_length, Tensor sink, float sm_scale, Tensor(a!) out, "
        "Tensor? rope_freqs=None, Tensor? rope_pos=None, Tensor(b!)? out_sf=None) "
        "-> ()");
#endif
  m.def("apply_grammar_penalty(Tensor(a!) logits, Tensor bitmasks) -> ()");
  m.def("fused_greedy_sample(Tensor logits, Tensor bitmasks, Tensor eos_ids, "
        "Tensor(a!) next_tokens, Tensor(b!) finished) -> ()");
  m.def("fused_sample(Tensor logits, Tensor bitmasks, Tensor temperatures, "
        "Tensor top_ks, Tensor top_ps, Tensor min_ps, Tensor seeds, "
        "Tensor offsets, Tensor eos_ids, Tensor(a!) next_tokens, "
        "Tensor(b!) finished) -> ()");
  m.def("spec_verify(Tensor logits, Tensor logit_offsets, Tensor draft_tokens, "
        "Tensor spec_k, Tensor temperatures, Tensor top_ks, Tensor top_ps, "
        "Tensor min_ps, Tensor seeds, Tensor offsets, Tensor ignore_eos, "
        "Tensor eos_ids, Tensor(a!) packed_out) -> ()");
#ifdef TND_ENABLE_FP8_GEMM
  // FP8 W8A8: row-wise e4m3 quant (weight load-time + activation runtime) and
  // the cuBLASLt FP8 GEMM (+ dequant fallback below SM89). See
  // specs/DESIGN_FP8_W8A8_WEIGHTS.md.
  m.def("fp8_quantize_rows(Tensor src) -> Tensor[]");
  m.def("fp8_w8a8_linear(Tensor x, Tensor w_fp8, Tensor w_scale, Tensor? bias) "
        "-> Tensor");
  m.def("fp8_w8a8_linear_cutlass(Tensor x, Tensor w_fp8, Tensor w_scale, "
        "Tensor? bias) -> Tensor");
#ifdef TND_ENABLE_FP8_SM90
  m.def("fp8_w8a8_linear_sm90(Tensor x, Tensor w_fp8, Tensor w_scale, "
        "Tensor? bias) -> Tensor");
  m.def("moe_grouped_gemm_w4a16_sm90(Tensor x, Tensor w_packed, Tensor w_scale, "
        "Tensor offsets) -> Tensor");
#endif
#ifdef TND_ENABLE_FP8_SM100
  m.def("fp8_w8a8_linear_sm100(Tensor x, Tensor w_fp8, Tensor w_scale, "
        "Tensor? bias) -> Tensor");
#endif
#endif
#ifdef TND_ENABLE_INT8_GEMM
  m.def("int8_quantize_rows(Tensor src) -> Tensor[]");
  m.def("int8_w8a8_linear(Tensor x, Tensor w_s8, Tensor w_scale, Tensor? bias) "
        "-> Tensor");
#endif
#ifdef TND_ENABLE_W4A16_GEMM
  m.def("w4a16_quantize(Tensor w, int group_size) -> Tensor[]");
  m.def("w4a16_linear(Tensor x, Tensor w_packed, Tensor scales, Tensor? bias, "
        "int group_size) -> Tensor");
#endif
#ifdef TND_ENABLE_MARLIN_W4A16
  m.def("marlin_w4a16_linear(Tensor x, Tensor w_packed, Tensor scales, Tensor? "
        "weight_fp16, Tensor? bias, int group_size) -> Tensor");
#endif
  // Shared-core engagement telemetry (device-agnostic; no CUDA needed).
  m.def("engagement_counts() -> Tensor");
  m.def("engagement_reset() -> ()");
  // Fire the FP8 engagement marker from C++ for the vLLM-native path.
  // Called by the Python plugin before vLLM's cutlass_scaled_mm dispatch so
  // the marker survives torch.compile (no eager needed, CUDA graphs preserved).
  m.def("engage_mark_fp8_native() -> ()");
  // RMSNorm and residual-add + RMSNorm (csrc/norm/rmsnorm.cu).
  m.def("rmsnorm(Tensor x, Tensor weight, float eps) -> Tensor");
  m.def("fused_add_rmsnorm(Tensor x, Tensor residual, Tensor weight, float eps) "
        "-> Tensor[]");
}

TORCH_LIBRARY_IMPL(tnd_paged, CUDA, m) {
  m.impl("rmsnorm", &rmsnorm_torch);
  m.impl("fused_add_rmsnorm", &fused_add_rmsnorm_torch);
  m.impl("fused_penalties", &fused_penalties_torch);
  m.impl("batched_sampling", &batched_sampling_torch);
  m.impl("paged_attention_v1", &paged_attention_v1_torch);
  m.impl("paged_attention_v2", &paged_attention_v2_torch);
  m.impl("paged_attention_cascade", &paged_attention_cascade_torch);
  m.impl("paged_attention_cascade_graph", &paged_attention_cascade_graph_torch);
  m.impl("reshape_and_cache", &reshape_and_cache_torch);
  m.impl("reshape_and_cache_mla", &reshape_and_cache_mla_torch);
  m.impl("block_table_to_csr", &block_table_to_csr_torch);
#ifdef TND_ENABLE_FLASHINFER
  m.impl("flashinfer_decode", &flashinfer_decode_torch);
#endif
#ifdef TND_ENABLE_FLASHMLA_SM100
  m.impl("flashmla_sparse_prefill", &flashmla_sparse_prefill_torch);
#endif
  m.impl("apply_grammar_penalty", &apply_grammar_penalty_torch);
  m.impl("fused_greedy_sample", &fused_greedy_sample_torch);
  m.impl("fused_sample", &fused_sample_torch);
  m.impl("spec_verify", &spec_verify_torch);
#ifdef TND_ENABLE_FP8_GEMM
  m.impl("fp8_quantize_rows", &fp8_quantize_rows_torch);
  m.impl("fp8_w8a8_linear", &fp8_w8a8_linear_torch);
  m.impl("fp8_w8a8_linear_cutlass", &fp8_w8a8_linear_cutlass_torch);
#ifdef TND_ENABLE_FP8_SM90
  m.impl("fp8_w8a8_linear_sm90", &fp8_w8a8_linear_sm90_torch);
  m.impl("moe_grouped_gemm_w4a16_sm90", &moe_grouped_gemm_w4a16_sm90_torch);
#endif
#ifdef TND_ENABLE_FP8_SM100
  m.impl("fp8_w8a8_linear_sm100", &fp8_w8a8_linear_sm100_torch);
#endif
#endif
#ifdef TND_ENABLE_INT8_GEMM
  m.impl("int8_quantize_rows", &int8_quantize_rows_torch);
  m.impl("int8_w8a8_linear", &int8_w8a8_linear_torch);
#endif
#ifdef TND_ENABLE_W4A16_GEMM
  m.impl("w4a16_quantize", &w4a16_quantize_torch);
  m.impl("w4a16_linear", &w4a16_linear_torch);
#endif
#ifdef TND_ENABLE_MARLIN_W4A16
  m.impl("marlin_w4a16_linear", &marlin_w4a16_linear_torch);
#endif
}

// engagement_counts / engagement_reset only read/zero host atomics - dispatch
// them device-agnostically so any engine's adapter (or a harness) can call them
// regardless of the tensor device in play.
TORCH_LIBRARY_IMPL(tnd_paged, CompositeImplicitAutograd, m) {
  m.impl("engagement_counts", &engagement_counts_torch);
  m.impl("engagement_reset", &engagement_reset_torch);
  m.impl("engage_mark_fp8_native", &engage_mark_fp8_native_torch);
}

} // namespace tnd

#endif // TND_HAS_CUDA
