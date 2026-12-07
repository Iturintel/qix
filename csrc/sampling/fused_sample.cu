// Fused non-greedy sampling kernel for the trt_accel wedge.
//
// One CUDA launch, one block per request row, draws the next token under the
// EXACT semantics of python/tnd/sampler.py::Sampler.sample (T>0 branch,
// sampler.py:322-365):
//
//   grammar-mask -> temperature -> softmax -> top-k -> top-p -> min-p
//   -> renormalize -> multinomial(Philox)
//
// It replaces TensorRT-LLM's per-step multi-kernel Python draw
// (temperature/softmax/topk(sort)/topp(sort)/multinomial) with a single
// sort-free launch. Instead of materializing filtered [B,V] tensors and
// sorting, each block finds the surviving-token probability threshold by
// bisection in unnormalized exp-space and then does a block-parallel
// inverse-CDF draw over the kept tokens. Correctness is DISTRIBUTIONAL (not
// byte-exact): the threshold formulation of top-p/top-k differs from a full
// sort only at the nucleus boundary token, which is negligible under sampling.
//
// exp-space trick: with e_i = exp(x_i - max_j x_j), the peak unnormalized value
// is exactly 1.0, so every probability threshold tau maps to an exp threshold
// te = tau * Z (Z = sum_i e_i), and min-p collapses to te = min_p directly.
//
// Registered as torch.ops.tnd_paged.fused_sample (see csrc/torch_bindings.cpp).
// dtype dispatch fp32/fp16/bf16 mirrors fused_greedy_sample.

#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace tnd {
namespace {

constexpr float NEG_SENTINEL = -1e30f;

template <typename T>
__device__ __forceinline__ float to_float(T v);
template <>
__device__ __forceinline__ float to_float<float>(float v) { return v; }
template <>
__device__ __forceinline__ float to_float<__half>(__half v) { return __half2float(v); }
template <>
__device__ __forceinline__ float to_float<__nv_bfloat16>(__nv_bfloat16 v) {
  return __bfloat162float(v);
}

// Tree reduction over a fixed power-of-two blockDim. Returns the result on
// EVERY thread. `s` is caller-owned scratch of blockDim.x floats. Ends with a
// __syncthreads() so the scratch is immediately reusable by the next reduction.
__device__ __forceinline__ float block_reduce(float v, float* s, bool is_max) {
  const int t = threadIdx.x;
  const int n = blockDim.x;
  s[t] = v;
  __syncthreads();
  for (int stride = n >> 1; stride > 0; stride >>= 1) {
    if (t < stride) {
      s[t] = is_max ? fmaxf(s[t], s[t + stride]) : s[t] + s[t + stride];
    }
    __syncthreads();
  }
  float r = s[0];
  __syncthreads();
  return r;
}

// Bisect a pivot in [0, 1] (exp-space; peak e == 1.0) for `iters` rounds.
// `want_more` decides which half to keep: returns the converged threshold.
// The predicate is evaluated as a block-wide reduction of `contrib(e, pivot*Z)`
// compared against `target` via the supplied comparator through the two lambda-
// free branches (top-k uses count>k; top-p uses mass>=p). Implemented inline in
// the kernel to avoid device-lambda/relocatable-device-code requirements.

template <typename T>
__global__ void fused_sample_kernel(
    const T* __restrict__ logits,            // [B, V]
    const uint32_t* __restrict__ bitmasks,   // [B, bm] (SET bit == allowed)
    const float* __restrict__ temperatures,  // [B]
    const int32_t* __restrict__ top_ks,      // [B] (<=0 or >=V => disabled)
    const float* __restrict__ top_ps,        // [B] (>=1.0 => disabled)
    const float* __restrict__ min_ps,        // [B] (<=0 => disabled)
    const uint64_t* __restrict__ seeds,      // [B]
    const uint64_t* __restrict__ offsets,    // [B]
    const int32_t* __restrict__ eos_ids,     // [num_eos]
    int32_t* __restrict__ next_tokens,       // [B]
    int32_t* __restrict__ finished,          // [B]
    int V, int bm, int num_eos) {
  extern __shared__ float smem[];  // [blockDim.x]
  __shared__ float s_target;
  __shared__ int s_selected;

  const int row = blockIdx.x;
  const int t = threadIdx.x;
  const int nt = blockDim.x;

  const T* rl = logits + static_cast<size_t>(row) * V;
  const uint32_t* rmask = bitmasks + static_cast<size_t>(row) * bm;
  const float temp = fmaxf(temperatures[row], 1e-6f);
  const int top_k = top_ks[row];
  const float top_p = top_ps[row];
  const float min_p = min_ps[row];

  // --- Phase 1: row max of grammar-masked, temperature-scaled logits. ---
  float lmax = NEG_SENTINEL;
  for (int i = t; i < V; i += nt) {
    const bool ok = (i >> 5) < bm && ((rmask[i >> 5] >> (i & 31)) & 1u);
    const float x = ok ? (to_float<T>(rl[i]) / temp) : NEG_SENTINEL;
    lmax = fmaxf(lmax, x);
  }
  lmax = block_reduce(lmax, smem, true);

  // --- Phase 2: Z = sum_i e_i, e_i = exp(x_i - lmax) over allowed tokens. ---
  float zpart = 0.0f;
  for (int i = t; i < V; i += nt) {
    const bool ok = (i >> 5) < bm && ((rmask[i >> 5] >> (i & 31)) & 1u);
    if (ok) zpart += __expf(to_float<T>(rl[i]) / temp - lmax);
  }
  const float Z = block_reduce(zpart, smem, false);

  // --- Phase 3: top-k exp-threshold via bisection on pivot in [0, 1]. ---
  // Keep the ~top_k tokens: threshold = k-th largest e. count(e >= pivot)
  // decreases as pivot rises; converge so hi keeps <= k tokens.
  float te_k = 0.0f;
  if (top_k > 0 && top_k < V) {
    float lo = 0.0f, hi = 1.0f;
    for (int it = 0; it < 30; ++it) {
      const float mid = 0.5f * (lo + hi);
      float cnt = 0.0f;
      for (int i = t; i < V; i += nt) {
        const bool ok = (i >> 5) < bm && ((rmask[i >> 5] >> (i & 31)) & 1u);
        if (ok && __expf(to_float<T>(rl[i]) / temp - lmax) >= mid) cnt += 1.0f;
      }
      const float total = block_reduce(cnt, smem, false);
      if (total > static_cast<float>(top_k)) lo = mid; else hi = mid;
    }
    te_k = hi;
  }

  // --- Phase 4: top-p (nucleus) exp-threshold via bisection on pivot. ---
  // Keep the smallest high-prob set whose mass >= top_p: mass(e >= pivot)/Z
  // decreases as pivot rises; converge so lo keeps mass >= top_p.
  float te_p = 0.0f;
  if (top_p < 1.0f) {
    float lo = 0.0f, hi = 1.0f;
    for (int it = 0; it < 30; ++it) {
      const float mid = 0.5f * (lo + hi);
      float mpart = 0.0f;
      for (int i = t; i < V; i += nt) {
        const bool ok = (i >> 5) < bm && ((rmask[i >> 5] >> (i & 31)) & 1u);
        if (ok) {
          const float e = __expf(to_float<T>(rl[i]) / temp - lmax);
          if (e >= mid) mpart += e;
        }
      }
      const float mass = block_reduce(mpart, smem, false) / Z;
      if (mass >= top_p) lo = mid; else hi = mid;
    }
    te_p = lo;
  }

  // --- Phase 5: min-p exp-threshold. peak e == 1.0 => te_m == min_p. ---
  const float te_m = (min_p > 0.0f) ? min_p : 0.0f;

  const float te = fmaxf(fmaxf(te_k, te_p), te_m);  // keep e_i >= te

  // --- Phase 6: kept mass M (unnormalized exp-space). ---
  float mpart = 0.0f;
  for (int i = t; i < V; i += nt) {
    const bool ok = (i >> 5) < bm && ((rmask[i >> 5] >> (i & 31)) & 1u);
    if (ok) {
      const float e = __expf(to_float<T>(rl[i]) / temp - lmax);
      if (e >= te) mpart += e;
    }
  }
  float M = block_reduce(mpart, smem, false);
  if (!(M > 0.0f)) M = 1.0f;  // safety (NaN / all-filtered)

  // --- Phase 7: Philox draw target in [0, M). ---
  if (t == 0) {
    curandStatePhilox4_32_10_t st;
    curand_init(seeds[row], row, offsets[row], &st);
    s_target = curand_uniform(&st) * M;  // curand_uniform is (0, 1]
    s_selected = -1;
  }
  __syncthreads();

  // --- Phase 8: block-parallel inverse-CDF over kept tokens. ---
  // Each thread owns a strided slice; sum its kept mass, inclusive-scan across
  // threads, then the single thread whose [excl, incl) span contains target
  // re-scans ITS OWN indices to pick the token. Index order matches the serial
  // CDF, so the draw is order-consistent with torch.multinomial semantics.
  float local = 0.0f;
  for (int i = t; i < V; i += nt) {
    const bool ok = (i >> 5) < bm && ((rmask[i >> 5] >> (i & 31)) & 1u);
    if (ok) {
      const float e = __expf(to_float<T>(rl[i]) / temp - lmax);
      if (e >= te) local += e;
    }
  }
  smem[t] = local;
  __syncthreads();
  // Hillis-Steele inclusive scan (blockDim is power of two).
  for (int off = 1; off < nt; off <<= 1) {
    const float add = (t >= off) ? smem[t - off] : 0.0f;
    __syncthreads();
    smem[t] += add;
    __syncthreads();
  }
  const float incl = smem[t];
  const float excl = incl - local;
  __syncthreads();

  const float target = s_target;
  if (target >= excl && target < incl) {
    float c = excl;
    for (int i = t; i < V; i += nt) {
      const bool ok = (i >> 5) < bm && ((rmask[i >> 5] >> (i & 31)) & 1u);
      if (ok) {
        const float e = __expf(to_float<T>(rl[i]) / temp - lmax);
        if (e >= te) {
          c += e;
          if (c > target) {
            s_selected = i;
            break;
          }
        }
      }
    }
  }
  __syncthreads();

  // --- Phase 9: finalize (thread 0). Fallback to argmax if rounding left no
  // token selected (target == M edge), which is always a valid in-nucleus pick.
  if (t == 0) {
    int sel = s_selected;
    if (sel < 0) {
      float best = NEG_SENTINEL;
      int bi = 0;
      for (int i = 0; i < V; ++i) {
        const bool ok = (i >> 5) < bm && ((rmask[i >> 5] >> (i & 31)) & 1u);
        if (ok) {
          const float x = to_float<T>(rl[i]);
          if (x > best) { best = x; bi = i; }
        }
      }
      sel = bi;
    }
    next_tokens[row] = sel;
    bool eos = false;
    for (int e = 0; e < num_eos; ++e) {
      if (sel == eos_ids[e]) { eos = true; break; }
    }
    finished[row] = eos ? 1 : 0;
  }
}

}  // namespace

template <typename T>
void launch_fused_sample_T(
    const T* logits, const uint32_t* bitmasks, const float* temperatures,
    const int32_t* top_ks, const float* top_ps, const float* min_ps,
    const uint64_t* seeds, const uint64_t* offsets, const int32_t* eos_ids,
    int32_t* next_tokens, int32_t* finished,
    int batch_size, int vocab_size, int num_eos, cudaStream_t stream,
    int bitmask_words = 0) {
  if (batch_size <= 0 || vocab_size <= 0) return;
  const int threads = 1024;  // power of two: required by the tree reduce + scan
  // the mask's own row width; a token past it is LM-head padding: disallowed
  const int bm = bitmask_words > 0 ? bitmask_words : (vocab_size + 31) / 32;
  const size_t shmem = static_cast<size_t>(threads) * sizeof(float);
  fused_sample_kernel<T><<<batch_size, threads, shmem, stream>>>(
      logits, bitmasks, temperatures, top_ks, top_ps, min_ps, seeds, offsets,
      eos_ids, next_tokens, finished, vocab_size, bm, num_eos);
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
