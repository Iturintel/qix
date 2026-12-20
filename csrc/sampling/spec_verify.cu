// Lossless GPU speculative verification kernel (greedy + one-hot rejection
// sampling + GPU EOS cut in a single launch).
//
// One 1024-thread block per request row, supporting ragged logit spans
// (logit_offsets[row]) and variable per-row draft counts spec_k[row] in
// [0, k_max]:
//
//   - Greedy (T == 0, top_k == 1, or top_p <= 0):
//       accept draft d_j iff d_j == argmax(logits[j]), early-exiting on the
//       first mismatch (zero HBM reads past the mismatch); emit bonus token
//       argmax(logits[k_row]) if all k_row drafts match.
//
//   - Lossless one-hot rejection sampling (T != 0; negative T samples unscaled
//     at T = 1.0 matching fused_sample.cu and python/tnd/sampler.py):
//       deterministic proposers (n-gram suffix matching, greedy draft heads)
//       have one-hot draft distribution q_j(x) = 1[x == d_j], requiring ZERO
//       draft probability tensors q[K, V]:
//         * compute filtered target distribution p_j (nan_to_num -> /T ->
//           softmax -> optional 2-pass radix top-k/top-p/min-p -> renorm);
//         * accept d_j iff u_j < p_j(d_j) with stateless Philox-4x32-10
//           u_j in [0, 1);
//         * on first rejection at j: sample recovery token from exact residual
//           p'_j(x) = norm(max(0, p_j(x) - one_hot(d_j))) (simply skipping
//           i == d_j in the kept exp-sum scan — zero extra HBM pass!) and
//           early-exit immediately;
//         * on all k_row drafts accepted: sample bonus token from p_{k_row}.
//
//   - GPU EOS cut:
//       truncates the emitted sequence at and including the first EOS id
//       (unless ignore_eos[row] != 0), zeros tail token slots, and writes
//       packed [B, k_max + 3] int32:
//         col 0              : accepted_count in [1, spec_k[row] + 1]
//         col 1 .. k_max + 1 : tokens[0 .. k_max]
//         col k_max + 2      : hit_eos (0 or 1)
//
// Static shared memory is ~4.4 KiB (zero dynamic smem), well within sm_120's
// 99 KiB and sm_90/sm_100's 227 KiB per-block limits.

#include "csrc/sampling/spec_verify.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace tnd {
namespace spec_verify_detail {

constexpr int kBlockThreads = 1024;
constexpr int kNumWarps = kBlockThreads / 32;
constexpr float kNegSentinel = -1e38f;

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

// Exact sequential warp-level inclusive scan in FP32 so
// warp_incl[lane] == warp_incl[lane - 1] + v[lane] bit-for-bit (strictly
// monotonic; zero zero-lane gaps and zero overlaps).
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
__global__ void spec_verify_kernel(
    const T* __restrict__ logits,               // [total_rows, V]
    const int32_t* __restrict__ logit_offsets,  // [B]
    const int32_t* __restrict__ draft_tokens,   // [B, k_max] (nullable if k_max==0)
    const int32_t* __restrict__ spec_k,         // [B]
    const float* __restrict__ temperatures,     // [B]
    const int32_t* __restrict__ top_ks,         // [B]
    const float* __restrict__ top_ps,           // [B]
    const float* __restrict__ min_ps,           // [B]
    const uint64_t* __restrict__ seeds,         // [B]
    const uint64_t* __restrict__ offsets,       // [B]
    const int32_t* __restrict__ ignore_eos,     // [B] (nullable => all 0)
    const int32_t* __restrict__ eos_ids,        // [num_eos] (nullable if num_eos==0)
    int32_t* __restrict__ packed_out,           // [B, k_max + 3]
    int total_rows, int V, int k_max, int num_eos) {
  __shared__ uint32_t s_hist_cnt[256];
  __shared__ float s_hist_mass[256];
  __shared__ uint32_t s_bin_min[256];
  __shared__ uint32_t s_bin_max[256];
  __shared__ float s_warp_f[kNumWarps];
  __shared__ int s_warp_i[kNumWarps];

  __shared__ float s_lmax_raw;
  __shared__ int s_argmax_idx;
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
  __shared__ int s_need_pick;
  __shared__ int s_stop;
  __shared__ int s_emitted_len;

  const int row = blockIdx.x;
  const int t = threadIdx.x;
  const int lane = t & 31;
  const int wid = t >> 5;

  int k_row = spec_k[row];
  if (k_row < 0) k_row = 0;
  if (k_row > k_max) k_row = k_max;

  const int base_row = logit_offsets[row];
  const int32_t* row_drafts =
      (k_max > 0 && draft_tokens != nullptr)
          ? (draft_tokens + static_cast<size_t>(row) * k_max)
          : nullptr;
  int32_t* out_row =
      packed_out + static_cast<size_t>(row) * spec_verify_packed_cols(k_max);

  const float raw_temp = temperatures[row];
  const int top_k = top_ks[row];
  const float top_p = top_ps[row];
  const float min_p = min_ps[row];

  // Match fused_sample.cu and python/tnd/sampler.py: only T == 0 is greedy;
  // negative T samples unscaled (T = 1.0f).
  const bool is_greedy = (raw_temp == 0.0f) || (top_k == 1) || (top_p <= 0.0f);

  if (t == 0) {
    s_emitted_len = 0;
    s_stop = 0;
  }
  __syncthreads();

  if (is_greedy) {
    // --- Greedy verification: 1 HBM pass per verified position, early exit ---
    for (int j = 0; j <= k_row; ++j) {
      if (s_stop) break;
      const int logit_row = base_row + j;
      if (logit_row < 0 || logit_row >= total_rows) {
        if (t == 0) s_stop = 1;
        __syncthreads();
        break;
      }
      const T* rl = logits + static_cast<size_t>(logit_row) * V;

      float best_val = kNegSentinel;
      int best_idx = V;
      for (int i = t; i < V; i += kBlockThreads) {
        const float x = sanitize_logit(to_float<T>(rl[i]));
        if (x > best_val || (x == best_val && i < best_idx)) {
          best_val = x;
          best_idx = i;
        }
      }
      warp_reduce_argmax(best_val, best_idx);
      if (lane == 0) {
        s_warp_f[wid] = best_val;
        s_warp_i[wid] = best_idx;
      }
      __syncthreads();

      if (wid == 0) {
        float v = s_warp_f[lane];
        int idx = s_warp_i[lane];
        warp_reduce_argmax(v, idx);
        if (lane == 0) {
          const int32_t tok = (idx < V) ? idx : 0;
          if (j < k_row) {
            const int32_t d_j = row_drafts[j];
            if (tok == d_j) {
              out_row[kSpecVerifyColTokensStart + j] = d_j;
              s_emitted_len = j + 1;
            } else {
              out_row[kSpecVerifyColTokensStart + j] = tok;
              s_emitted_len = j + 1;
              s_stop = 1;
            }
          } else {
            out_row[kSpecVerifyColTokensStart + k_row] = tok;
            s_emitted_len = k_row + 1;
            s_stop = 1;
          }
        }
      }
      __syncthreads();
    }
  } else {
    // --- Exact one-hot lossless rejection sampling (T != 0; T < 0 => T=1.0) ---
    const float eff_temp = (raw_temp > 0.0f) ? fmaxf(raw_temp, 1e-6f) : 1.0f;
    const float inv_temp = 1.0f / eff_temp;
    const bool need_topk = (top_k > 0 && top_k < V);
    const bool need_topp = (top_p > 0.0f && top_p < 1.0f);
    const float clamped_min_p = (min_p > 0.0f) ? fminf(min_p, 1.0f) : 0.0f;
    const uint32_t min_p_bits =
        (clamped_min_p > 0.0f) ? __float_as_uint(clamped_min_p) : 0u;
    const uint64_t seed = seeds[row];
    const uint64_t offset = offsets[row];

    constexpr int kShifts[4] = {22, 14, 6, 0};
    constexpr uint32_t kMasks[4] = {0xFFu, 0xFFu, 0xFFu, 0x3Fu};
    constexpr int kNBins[4] = {256, 256, 256, 64};

    for (int j = 0; j <= k_row; ++j) {
      if (s_stop) break;
      const int logit_row = base_row + j;
      if (logit_row < 0 || logit_row >= total_rows) {
        if (t == 0) s_stop = 1;
        __syncthreads();
        break;
      }
      const T* rl = logits + static_cast<size_t>(logit_row) * V;

      // Pass 1: sanitized row max + argmax
      float best_val = kNegSentinel;
      int best_idx = V;
      for (int i = t; i < V; i += kBlockThreads) {
        const float x = sanitize_logit(to_float<T>(rl[i]));
        if (x > best_val || (x == best_val && i < best_idx)) {
          best_val = x;
          best_idx = i;
        }
      }
      warp_reduce_argmax(best_val, best_idx);
      if (lane == 0) {
        s_warp_f[wid] = best_val;
        s_warp_i[wid] = best_idx;
      }
      __syncthreads();
      if (wid == 0) {
        float v = s_warp_f[lane];
        int idx = s_warp_i[lane];
        warp_reduce_argmax(v, idx);
        if (lane == 0) {
          s_lmax_raw = v;
          s_argmax_idx = (idx < V) ? idx : 0;
        }
      }
      __syncthreads();

      const float lmax_raw = s_lmax_raw;
      const int argmax_idx = s_argmax_idx;
      uint32_t te_bits = min_p_bits;

      // Optional 2-pass 256-bin smem radix histogram for top-k / top-p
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
              if (b_k < 0) s_active_k = 0;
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
              if (b_p < 0) s_active_p = 0;
            }

            if (s_active_k && s_active_p) {
              if (b_k > b_p) {
                s_active_p = 0;
              } else if (b_p > b_k) {
                s_active_k = 0;
              } else {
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

      // Single pass: compute per-thread kept exp mass (skipping d_j when
      // verifying a draft so the residual inverse-CDF scan is ready with ZERO
      // extra HBM pass on rejection; keeping all tokens for the bonus draw).
      const bool verifying_draft = (j < k_row);
      const int32_t d_j = verifying_draft ? row_drafts[j] : -1;

      float local = 0.0f;
      float res_best_val = kNegSentinel;
      int res_best_idx = V;
      for (int i = t; i < V; i += kBlockThreads) {
        if (verifying_draft && i == d_j) continue;
        const float x = sanitize_logit(to_float<T>(rl[i]));
        if (verifying_draft &&
            (x > res_best_val || (x == res_best_val && i < res_best_idx))) {
          res_best_val = x;
          res_best_idx = i;
        }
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
        const float M_scan = s_warp_f[kNumWarps - 1];
        if (verifying_draft) {
          float e_d_kept = 0.0f;
          if (d_j >= 0 && d_j < V) {
            const float xd = sanitize_logit(to_float<T>(rl[d_j]));
            const float ed = __expf((xd - lmax_raw) * inv_temp);
            if (ed > 0.0f && __float_as_uint(ed) >= te_bits) {
              e_d_kept = ed;
            }
          }
          const float M_total = M_scan + e_d_kept;
          const float p_draft = (M_total > 0.0f) ? (e_d_kept / M_total) : 0.0f;
          const float u_acc = tnd::sampling_rng::philox_uniform_f32(
              seed, offset, static_cast<uint32_t>(j), 0u);
          if (u_acc < p_draft) {
            // Accepted draft j: record and continue to j + 1.
            out_row[kSpecVerifyColTokensStart + j] = d_j;
            s_emitted_len = j + 1;
            s_need_pick = 0;
          } else {
            // Rejected draft j: sample recovery token from residual (M_scan).
            const float u_samp = tnd::sampling_rng::philox_uniform_f32(
                seed, offset, 0u, 1u);
            float tgt = (M_scan > 0.0f) ? (u_samp * M_scan) : 0.0f;
            if (M_scan > 0.0f && tgt >= M_scan) {
              tgt = __uint_as_float(__float_as_uint(M_scan) - 1u);
            }
            s_target = tgt;
            s_selected = -1;
            s_need_pick = (M_scan > 0.0f) ? 1 : 0;
            s_stop = 1;
          }
        } else {
          // Bonus draw at j == k_row (all k_row drafts accepted).
          const float u_samp = tnd::sampling_rng::philox_uniform_f32(
              seed, offset, 0u, 1u);
          float tgt = (M_scan > 0.0f) ? (u_samp * M_scan) : 0.0f;
          if (M_scan > 0.0f && tgt >= M_scan) {
            tgt = __uint_as_float(__float_as_uint(M_scan) - 1u);
          }
          s_target = tgt;
          s_selected = -1;
          s_need_pick = (M_scan > 0.0f) ? 1 : 0;
          s_stop = 1;
        }
      }
      __syncthreads();

      if (s_need_pick) {
        const float warp_base = (wid > 0) ? s_warp_f[wid - 1] : 0.0f;
        const float prev_incl = __shfl_up_sync(0xFFFFFFFFu, warp_incl, 1);
        const float warp_excl = (lane > 0) ? prev_incl : 0.0f;
        const float excl = warp_base + warp_excl;
        const float incl = warp_base + warp_incl;
        const float target = s_target;
        if (local > 0.0f && target >= excl && target < incl) {
          const float local_target = target - excl;
          float c = 0.0f;
          int picked = -1;
          int last_kept = -1;
          for (int i = t; i < V; i += kBlockThreads) {
            if (verifying_draft && i == d_j) continue;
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
      }

      if (s_stop) {
        int res_argmax = V;
        if (s_selected < 0 && verifying_draft) {
          warp_reduce_argmax(res_best_val, res_best_idx);
          if (lane == 0) {
            s_warp_f[wid] = res_best_val;
            s_warp_i[wid] = res_best_idx;
          }
          __syncthreads();
          if (wid == 0) {
            float rv = s_warp_f[lane];
            int ridx = s_warp_i[lane];
            warp_reduce_argmax(rv, ridx);
            if (lane == 0) {
              res_argmax = ridx;
            }
          }
          __syncthreads();
        }
        if (t == 0) {
          int sel = s_selected;
          if (sel < 0) {
            if (verifying_draft) {
              // Rejected draft d_j: NEVER emit d_j when V > 1; fall back to
              // highest-probability valid residual token tok != d_j.
              if (res_argmax >= 0 && res_argmax < V && res_argmax != d_j) {
                sel = res_argmax;
              } else if (V > 1) {
                sel = (d_j == 0) ? 1 : 0;
              } else {
                sel = 0;
              }
            } else {
              sel = argmax_idx;
            }
          }
          out_row[kSpecVerifyColTokensStart + j] = sel;
          s_emitted_len = j + 1;
        }
        __syncthreads();
        break;
      }
    }
  }

  // --- GPU EOS cut & packed write (thread 0) ---
  if (t == 0) {
    const int emitted_len = (s_emitted_len > 0) ? s_emitted_len : 1;
    int final_count = emitted_len;
    int hit_eos = 0;
    const bool row_ignore_eos =
        (ignore_eos != nullptr) && (ignore_eos[row] != 0);
    if (!row_ignore_eos && num_eos > 0 && eos_ids != nullptr) {
      for (int pos = 0; pos < emitted_len; ++pos) {
        const int32_t tok = out_row[kSpecVerifyColTokensStart + pos];
        for (int e = 0; e < num_eos; ++e) {
          if (tok == eos_ids[e]) {
            final_count = pos + 1;
            hit_eos = 1;
            break;
          }
        }
        if (hit_eos) break;
      }
    }
    for (int pos = final_count; pos <= k_max; ++pos) {
      out_row[kSpecVerifyColTokensStart + pos] = 0;
    }
    out_row[kSpecVerifyColAccepted] = final_count;
    out_row[k_max + 2] = hit_eos;
  }
}

}  // namespace spec_verify_detail

template <typename T>
void launch_spec_verify_T(
    const T* logits,
    const int32_t* logit_offsets,
    const int32_t* draft_tokens,
    const int32_t* spec_k,
    const float* temperatures,
    const int32_t* top_ks,
    const float* top_ps,
    const float* min_ps,
    const uint64_t* seeds,
    const uint64_t* offsets,
    const int32_t* ignore_eos,
    const int32_t* eos_ids,
    int32_t* packed_out,
    int batch_size,
    int total_rows,
    int vocab_size,
    int k_max,
    int num_eos,
    cudaStream_t stream) {
  if (batch_size <= 0 || vocab_size <= 0 || k_max < 0) return;
  spec_verify_detail::spec_verify_kernel<T>
      <<<batch_size, spec_verify_detail::kBlockThreads, 0, stream>>>(
          logits, logit_offsets, draft_tokens, spec_k, temperatures, top_ks,
          top_ps, min_ps, seeds, offsets, ignore_eos, eos_ids, packed_out,
          total_rows, vocab_size, k_max, num_eos);
  spec_verify_detail::tnd_check_kernel_launch(
      "spec_verify_kernel", __FILE__, __LINE__);
}

template void launch_spec_verify_T<float>(
    const float*, const int32_t*, const int32_t*, const int32_t*, const float*,
    const int32_t*, const float*, const float*, const uint64_t*,
    const uint64_t*, const int32_t*, const int32_t*, int32_t*, int, int, int,
    int, int, cudaStream_t);
template void launch_spec_verify_T<__half>(
    const __half*, const int32_t*, const int32_t*, const int32_t*, const float*,
    const int32_t*, const float*, const float*, const uint64_t*,
    const uint64_t*, const int32_t*, const int32_t*, int32_t*, int, int, int,
    int, int, cudaStream_t);
template void launch_spec_verify_T<__nv_bfloat16>(
    const __nv_bfloat16*, const int32_t*, const int32_t*, const int32_t*,
    const float*, const int32_t*, const float*, const float*, const uint64_t*,
    const uint64_t*, const int32_t*, const int32_t*, int32_t*, int, int, int,
    int, int, cudaStream_t);

}  // namespace tnd
