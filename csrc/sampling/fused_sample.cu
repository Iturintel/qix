// Fused sampling kernel (greedy T==0 fast-path + non-greedy 2-pass radix
// histogram + stateless Philox-4x32-10 inverse-CDF draw + EOS check).
//
// One CUDA launch, one 1024-thread block per request row, implementing the
// exact semantics of python/tnd/sampler.py::Sampler.sample:
//
//   grammar-mask -> nan_to_num -> [T==0 | top_k==1 => 1-pass greedy argmax]
//   -> temperature -> softmax -> top-k -> top-p -> min-p
//   -> renormalize -> Philox-4x32-10 inverse-CDF -> EOS check
//
// Replaces the legacy 64-sweep bisection kernel (60 bisection passes + 4) with
// a 2-pass 256-bin shared-memory IEEE-754 float32 radix histogram over
// non-negative e_i = exp((x_i - lmax) / T) in [0, 1] (bits [29:22] fused with
// Z, bits [21:14] fine refinement, plus rare [13:6]/[5:0] exact tie/boundary
// fallback):
//   - T==0 or top_k==1 : 1 HBM pass
//   - T>0, no k/p      : 2 HBM passes (max + fused kept-mass/scan/draw)
//   - T>0, top-k/top-p : 3-4 HBM passes typical (vs 64 previously)
//
// Static shared memory is ~4.3 KiB (zero dynamic smem), well within sm_120's
// 99 KiB and sm_90/sm_100's 227 KiB per-block limits.
//
// Capture-safe RNG: reads per-row (seeds[row], offsets[row]) from
// device pointers every launch using stateless Philox-4x32-10 (strictly in
// [0, 1), zero cuRAND state / local spills). Callers advance offsets before
// each CUDA graph replay without recapturing.
//
// Registered as torch.ops.tnd_paged.fused_sample (csrc/torch_bindings.cpp) and
// tnd._paged_cuda.fused_sample (csrc/_paged_cuda.cpp).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "csrc/sampling/spec_verify.cuh"

namespace tnd {
namespace fused_sample_detail {

constexpr int kBlockThreads = 1024;
constexpr int kNumWarps = kBlockThreads / 32;
constexpr float kDisallowedSentinel = -1e38f;

__host__ inline void tnd_check_kernel_launch(const char* kernel_name,
                                             const char* file, int line) {
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string(kernel_name) + " launch failed at " +
                             file + ":" + std::to_string(line) + ": " +
                             cudaGetErrorString(err));
  }
}

template <typename T>
__device__ __forceinline__ float to_float(T v);
template <>
__device__ __forceinline__ float to_float<float>(float v) {
  return v;
}
template <>
__device__ __forceinline__ float to_float<__half>(__half v) {
  return __half2float(v);
}
template <>
__device__ __forceinline__ float to_float<__nv_bfloat16>(__nv_bfloat16 v) {
  return __bfloat162float(v);
}

// Inline nan_to_num matching python/tnd/sampler.py (NaN->0, +inf->1e4, -inf->-1e4).
__device__ __forceinline__ float sanitize_logit(float v) {
  if (isnan(v)) return 0.0f;
  if (isinf(v)) return signbit(v) ? -1e4f : 1e4f;
  return v;
}

__device__ __forceinline__ bool is_token_allowed(
    const uint32_t* __restrict__ rmask, int bm, int i) {
  if (rmask == nullptr) return true;
  const int w = i >> 5;
  return w < bm && ((rmask[w] >> (i & 31)) & 1u) != 0u;
}

// Warp-level argmax reduction; ties break to lower token index.
__device__ __forceinline__ void warp_reduce_argmax(float& val, int& idx) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float o_val = __shfl_down_sync(0xFFFFFFFFu, val, offset);
    const int o_idx = __shfl_down_sync(0xFFFFFFFFu, idx, offset);
    if (o_val > val || (o_val == val && o_idx < idx)) {
      val = o_val;
      idx = o_idx;
    }
  }
}

__device__ __forceinline__ int warp_reduce_sum_i32(int v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
  }
  return v;
}

// Exact sequential warp-level inclusive scan in FP32.
// Unlike Hillis-Steele (whose varying parenthesizations can produce
// non-monotonic FP32 sums or non-zero intervals on zero-mass lanes), every
// lane accumulates the identical left-to-right sum so
// warp_incl[lane] == warp_incl[lane - 1] + v[lane] bit-for-bit.
__device__ __forceinline__ float warp_exact_inclusive_scan_f32(float v,
                                                               int lane) {
  float acc = 0.0f;
  float my_incl = 0.0f;
#pragma unroll
  for (int src = 0; src < 32; ++src) {
    const float x = __shfl_sync(0xFFFFFFFFu, v, src);
    acc += x;
    if (lane == src) my_incl = acc;
  }
  return my_incl;
}

template <typename T>
__global__ void fused_sample_kernel(
    const T* __restrict__ logits,            // [B, V]
    const uint32_t* __restrict__ bitmasks,   // [B, bm] (SET bit == allowed; nullable)
    const float* __restrict__ temperatures,  // [B] (0 => greedy fast-path)
    const int32_t* __restrict__ top_ks,      // [B] (<=0 or >=V => disabled)
    const float* __restrict__ top_ps,        // [B] (>=1.0 => disabled)
    const float* __restrict__ min_ps,        // [B] (<=0 => disabled)
    const uint64_t* __restrict__ seeds,      // [B]
    const uint64_t* __restrict__ offsets,    // [B]
    const int32_t* __restrict__ eos_ids,     // [num_eos] (nullable if num_eos==0)
    int32_t* __restrict__ next_tokens,       // [B]
    int32_t* __restrict__ finished,          // [B]
    int V, int bm, int num_eos) {
  __shared__ uint32_t s_hist_cnt[256];
  __shared__ float s_hist_mass[256];
  __shared__ uint32_t s_bin_min[256];
  __shared__ uint32_t s_bin_max[256];
  __shared__ float s_warp_f[kNumWarps];
  __shared__ int s_warp_i[kNumWarps];
  __shared__ int s_warp_cnt[kNumWarps];

  __shared__ float s_lmax_raw;
  __shared__ int s_argmax_idx;
  __shared__ int s_allowed_cnt;
  __shared__ uint32_t s_prefix_bits;
  __shared__ uint32_t s_prefix_mask;
  __shared__ uint32_t s_rem_k;
  __shared__ float s_rem_mass;
  __shared__ int s_active_k;
  __shared__ int s_active_p;
  __shared__ uint32_t s_te_bits;
  __shared__ int s_done;
  __shared__ float s_target;
  __shared__ int s_selected;

  const int row = blockIdx.x;
  const int t = threadIdx.x;
  const int lane = t & 31;
  const int wid = t >> 5;

  const T* rl = logits + static_cast<size_t>(row) * V;
  const uint32_t* rmask =
      (bitmasks != nullptr) ? (bitmasks + static_cast<size_t>(row) * bm) : nullptr;
  const float raw_temp = temperatures[row];
  const int top_k = top_ks[row];
  const float top_p = top_ps[row];
  const float min_p = min_ps[row];

  // --- Pass 1: sanitized row max + argmax + allowed count (1 HBM pass) ---
  float best_val = kDisallowedSentinel;
  int best_idx = V;
  int local_allowed = 0;
  for (int i = t; i < V; i += kBlockThreads) {
    if (is_token_allowed(rmask, bm, i)) {
      ++local_allowed;
      const float x = sanitize_logit(to_float<T>(rl[i]));
      if (x > best_val || (x == best_val && i < best_idx)) {
        best_val = x;
        best_idx = i;
      }
    }
  }
  warp_reduce_argmax(best_val, best_idx);
  local_allowed = warp_reduce_sum_i32(local_allowed);
  if (lane == 0) {
    s_warp_f[wid] = best_val;
    s_warp_i[wid] = best_idx;
    s_warp_cnt[wid] = local_allowed;
  }
  __syncthreads();

  if (wid == 0) {
    float v = s_warp_f[lane];
    int idx = s_warp_i[lane];
    int cnt = s_warp_cnt[lane];
    warp_reduce_argmax(v, idx);
    cnt = warp_reduce_sum_i32(cnt);
    if (lane == 0) {
      s_lmax_raw = v;
      s_argmax_idx = (cnt > 0 && idx < V) ? idx : 0;
      s_allowed_cnt = cnt;
    }
  }
  __syncthreads();

  const int allowed_cnt = s_allowed_cnt;
  const int argmax_idx = s_argmax_idx;

  // Inline greedy fast-path (T==0, top_k==1, top_p<=0, or <=1 allowed token):
  // finishes in 1 HBM pass with exact tie-break (lower id) and EOS check.
  if (raw_temp == 0.0f || top_k == 1 || top_p <= 0.0f || allowed_cnt <= 1) {
    if (t == 0) {
      next_tokens[row] = argmax_idx;
      bool eos = false;
      for (int e = 0; e < num_eos; ++e) {
        if (argmax_idx == eos_ids[e]) {
          eos = true;
          break;
        }
      }
      finished[row] = eos ? 1 : 0;
    }
    return;
  }

  // Match python/tnd/sampler.py: negative T samples unscaled (T=1.0),
  // tiny positive T clamps to 1e-6f to prevent overflow.
  const float eff_temp = (raw_temp > 0.0f) ? fmaxf(raw_temp, 1e-6f) : 1.0f;
  const float inv_temp = 1.0f / eff_temp;
  const float lmax_raw = s_lmax_raw;

  const bool need_topk = (top_k > 0 && top_k < allowed_cnt);
  const bool need_topp = (top_p > 0.0f && top_p < 1.0f);
  const float clamped_min_p = (min_p > 0.0f) ? fminf(min_p, 1.0f) : 0.0f;
  uint32_t te_bits = (clamped_min_p > 0.0f) ? __float_as_uint(clamped_min_p) : 0u;

  // --- Passes 2..3 (typical): 256-bin smem IEEE-754 float32 radix histogram ---
  // Since e_i = exp((x_i - lmax_raw) * inv_temp) lies in [0.0f, 1.0f], bits
  // [31:30] are always 0 and __float_as_uint(e_i) is strictly order-preserving.
  // Level 0 ([29:22]) fuses Z + coarse histogram; Level 1 ([21:14]) refines the
  // winning coarse bin; Levels 2-3 ([13:6], [5:0]) run only on rare sub-bin
  // collisions so the resulting threshold is bit-exact for top-k and top-p.
  if (need_topk || need_topp) {
    if (t == 0) {
      s_prefix_bits = 0u;
      s_prefix_mask = 0u;
      s_rem_k = static_cast<uint32_t>(top_k);
      s_rem_mass = 0.0f;
      s_active_k = need_topk ? 1 : 0;
      s_active_p = need_topp ? 1 : 0;
      s_te_bits = te_bits;
      s_done = 0;
    }
    __syncthreads();

    constexpr int kShifts[4] = {22, 14, 6, 0};
    constexpr uint32_t kMasks[4] = {0xFFu, 0xFFu, 0xFFu, 0x3Fu};
    constexpr int kNBins[4] = {256, 256, 256, 64};

    for (int level = 0; level < 4; ++level) {
      if (s_done) break;
      const int shift = kShifts[level];
      const uint32_t bmask = kMasks[level];
      const int nbins = kNBins[level];
      const uint32_t prefix_bits = s_prefix_bits;
      const uint32_t prefix_mask = s_prefix_mask;

      if (t < nbins) {
        s_hist_cnt[t] = 0u;
        s_hist_mass[t] = 0.0f;
        s_bin_min[t] = 0xFFFFFFFFu;
        s_bin_max[t] = 0u;
      }
      __syncthreads();

      uint32_t local_zero_cnt = 0u;
      for (int i = t; i < V; i += kBlockThreads) {
        if (!is_token_allowed(rmask, bm, i)) continue;
        const float x = sanitize_logit(to_float<T>(rl[i]));
        const float e = __expf((x - lmax_raw) * inv_temp);
        const uint32_t bits = __float_as_uint(e);
        if (level == 0) {
          if (bits == 0u) {
            ++local_zero_cnt;
          } else {
            const uint32_t b = (bits >> 22) & 0xFFu;
            atomicAdd(&s_hist_cnt[b], 1u);
            atomicAdd(&s_hist_mass[b], e);
            atomicMin(&s_bin_min[b], bits);
            atomicMax(&s_bin_max[b], bits);
          }
        } else if ((bits & prefix_mask) == prefix_bits) {
          const uint32_t b = (bits >> shift) & bmask;
          atomicAdd(&s_hist_cnt[b], 1u);
          atomicAdd(&s_hist_mass[b], e);
          atomicMin(&s_bin_min[b], bits);
          atomicMax(&s_bin_max[b], bits);
        }
      }
      if (level == 0 && local_zero_cnt > 0u) {
        atomicAdd(&s_hist_cnt[0], local_zero_cnt);
        atomicMin(&s_bin_min[0], 0u);
      }
      __syncthreads();

      if (t == 0) {
        if (level == 0 && s_active_p) {
          float z_hist = 0.0f;
          for (int b = nbins - 1; b >= 0; --b) {
            z_hist += s_hist_mass[b];
          }
          s_rem_mass = top_p * z_hist;
        }

        int b_k = -1;
        uint32_t acc_before_k = 0u;
        bool exact_k = false;
        if (s_active_k) {
          uint32_t acc = 0u;
          for (int b = nbins - 1; b >= 0; --b) {
            const uint32_t c = s_hist_cnt[b];
            if (c == 0u) continue;
            if (acc + c >= s_rem_k) {
              b_k = b;
              acc_before_k = acc;
              exact_k = (acc + c == s_rem_k) ||
                        (s_bin_min[b] == s_bin_max[b]) || (level == 3);
              break;
            }
            acc += c;
          }
          if (b_k < 0) {
            s_active_k = 0;
          }
        }

        int b_p = -1;
        float acc_before_p = 0.0f;
        bool exact_p = false;
        if (s_active_p) {
          float acc_m = 0.0f;
          for (int b = nbins - 1; b >= 0; --b) {
            const uint32_t c = s_hist_cnt[b];
            if (c == 0u) continue;
            const float m = s_hist_mass[b];
            if (acc_m + m >= s_rem_mass) {
              b_p = b;
              acc_before_p = acc_m;
              exact_p = (c == 1u) || (s_bin_min[b] == s_bin_max[b]) ||
                        (level == 3);
              break;
            }
            acc_m += m;
          }
          if (b_p < 0) {
            s_active_p = 0;
          }
        }

        // Reconcile top-k and top-p: we want te = max(te_k, te_p, te_m).
        if (s_active_k && s_active_p) {
          if (b_k > b_p) {
            s_active_p = 0;
          } else if (b_p > b_k) {
            s_active_k = 0;
          } else {
            // Same bin: any exact constraint gives a floor s_bin_min[b].
            if (exact_k && exact_p) {
              if (s_bin_min[b_k] > s_te_bits) s_te_bits = s_bin_min[b_k];
              s_done = 1;
            } else if (exact_k) {
              if (s_bin_min[b_k] > s_te_bits) s_te_bits = s_bin_min[b_k];
              s_active_k = 0;
            } else if (exact_p) {
              if (s_bin_min[b_p] > s_te_bits) s_te_bits = s_bin_min[b_p];
              s_active_p = 0;
            }
          }
        }

        if (!s_done) {
          if (!s_active_k && !s_active_p) {
            s_done = 1;
          } else if (s_active_k && !s_active_p && exact_k) {
            if (s_bin_min[b_k] > s_te_bits) s_te_bits = s_bin_min[b_k];
            s_done = 1;
          } else if (s_active_p && !s_active_k && exact_p) {
            if (s_bin_min[b_p] > s_te_bits) s_te_bits = s_bin_min[b_p];
            s_done = 1;
          } else {
            const int b_win = s_active_k ? b_k : b_p;
            if (s_bin_max[b_win] <= s_te_bits) {
              // min_p (or prior floor) strictly dominates the winning bin.
              s_done = 1;
            } else {
              if (s_bin_min[b_win] > s_te_bits) s_te_bits = s_bin_min[b_win];
              if (s_active_k) s_rem_k -= acc_before_k;
              if (s_active_p) s_rem_mass -= acc_before_p;
              s_prefix_bits |= (static_cast<uint32_t>(b_win) << shift);
              s_prefix_mask |= (bmask << shift);
            }
          }
        }
      }
      __syncthreads();
    }
    te_bits = s_te_bits;
  }

  // --- Final pass: fused kept-mass + exact bit-partition scan + Philox draw ---
  float local = 0.0f;
  for (int i = t; i < V; i += kBlockThreads) {
    if (!is_token_allowed(rmask, bm, i)) continue;
    const float x = sanitize_logit(to_float<T>(rl[i]));
    const float e = __expf((x - lmax_raw) * inv_temp);
    if (e > 0.0f && __float_as_uint(e) >= te_bits) {
      local += e;
    }
  }

  const float warp_incl = warp_exact_inclusive_scan_f32(local, lane);
  if (lane == 31) {
    s_warp_f[wid] = warp_incl;
  }
  __syncthreads();

  if (t == 0) {
    float acc = 0.0f;
#pragma unroll
    for (int w = 0; w < kNumWarps; ++w) {
      acc += s_warp_f[w];
      s_warp_f[w] = acc;
    }
    const float M = s_warp_f[kNumWarps - 1];
    const float u = tnd::sampling_rng::philox_uniform_f32(
        seeds[row], offsets[row], static_cast<uint32_t>(row));
    float tgt = (M > 0.0f) ? (u * M) : 0.0f;
    if (M > 0.0f && tgt >= M) {
      tgt = __uint_as_float(__float_as_uint(M) - 1u);
    }
    s_target = tgt;
    s_selected = -1;
  }
  __syncthreads();

  const float warp_base = (wid > 0) ? s_warp_f[wid - 1] : 0.0f;
  const float prev_incl = __shfl_up_sync(0xFFFFFFFFu, warp_incl, 1);
  const float warp_excl = (lane > 0) ? prev_incl : 0.0f;
  const float excl = warp_base + warp_excl;
  const float incl = warp_base + warp_incl;

  // Only the single thread whose [excl, incl) spans s_target re-scans its
  // strided slice (~V / 1024 elements, L1/L2 resident). Because
  // excl(t+1) == incl(t) bit-for-bit across all 1024 threads and excl(t) <= incl(t),
  // [excl, incl) partitions [0, M) with zero gaps and zero overlaps.
  const float target = s_target;
  if (local > 0.0f && target >= excl && target < incl) {
    const float local_target = target - excl;
    float c = 0.0f;
    int picked = -1;
    int last_kept = -1;
    for (int i = t; i < V; i += kBlockThreads) {
      if (!is_token_allowed(rmask, bm, i)) continue;
      const float x = sanitize_logit(to_float<T>(rl[i]));
      const float e = __expf((x - lmax_raw) * inv_temp);
      if (e > 0.0f && __float_as_uint(e) >= te_bits) {
        last_kept = i;
        c += e;
        if (c > local_target) {
          picked = i;
          break;
        }
      }
    }
    s_selected = (picked >= 0) ? picked : last_kept;
  }
  __syncthreads();

  // O(1) finalize on thread 0 (uses Pass-1 argmax_idx if M == 0).
  if (t == 0) {
    const int sel = (s_selected >= 0) ? s_selected : argmax_idx;
    next_tokens[row] = sel;
    bool eos = false;
    for (int e = 0; e < num_eos; ++e) {
      if (sel == eos_ids[e]) {
        eos = true;
        break;
      }
    }
    finished[row] = eos ? 1 : 0;
  }
}

}  // namespace fused_sample_detail

template <typename T>
void launch_fused_sample_T(
    const T* logits, const uint32_t* bitmasks, const float* temperatures,
    const int32_t* top_ks, const float* top_ps, const float* min_ps,
    const uint64_t* seeds, const uint64_t* offsets, const int32_t* eos_ids,
    int32_t* next_tokens, int32_t* finished,
    int batch_size, int vocab_size, int num_eos, cudaStream_t stream,
    int bitmask_words = 0) {
  if (batch_size <= 0 || vocab_size <= 0) return;
  // The mask's own row width; a token past it is LM-head padding.
  const int bm = bitmask_words > 0 ? bitmask_words : (vocab_size + 31) / 32;
  fused_sample_detail::fused_sample_kernel<T>
      <<<batch_size, fused_sample_detail::kBlockThreads, 0, stream>>>(
          logits, bitmasks, temperatures, top_ks, top_ps, min_ps, seeds,
          offsets, eos_ids, next_tokens, finished, vocab_size, bm, num_eos);
  fused_sample_detail::tnd_check_kernel_launch(
      "fused_sample_kernel", __FILE__, __LINE__);
}

template void launch_fused_sample_T<float>(
    const float*, const uint32_t*, const float*, const int32_t*, const float*,
    const float*, const uint64_t*, const uint64_t*, const int32_t*, int32_t*,
    int32_t*, int, int, int, cudaStream_t, int);
template void launch_fused_sample_T<__half>(
    const __half*, const uint32_t*, const float*, const int32_t*, const float*,
    const float*, const uint64_t*, const uint64_t*, const int32_t*, int32_t*,
    int32_t*, int, int, int, cudaStream_t, int);
template void launch_fused_sample_T<__nv_bfloat16>(
    const __nv_bfloat16*, const uint32_t*, const float*, const int32_t*,
    const float*, const float*, const uint64_t*, const uint64_t*,
    const int32_t*, int32_t*, int32_t*, int, int, int, cudaStream_t, int);

}  // namespace tnd
