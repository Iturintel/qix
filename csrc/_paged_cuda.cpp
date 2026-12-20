// tnd._paged_cuda — TORCH-FREE pybind11 module over the raw-pointer CUDA
// launchers (Phase 4 / 4a of the torch-free work). Replaces the torch.ops.tnd_paged.* shims
// in torch_bindings.cpp: reads args as DLPack capsules
// (csrc/core/dlpack_interop.h), runs the SAME dtype/head-size/block-size
// dispatch, and calls the existing torch-free launchers. Links NO libtorch.
//
// Convention: every op is OUT-PARAM style — the Python adapter
// (tnd/_cuda_ops.py) allocates ALL tensors (outputs + scratch, incl. any
// required init like the cascade max_logits=-inf fill) as torch tensors and
// passes them via __dlpack__(). So this TU never allocates, never returns
// tensors, never touches torch. `stream` is
// torch.cuda.current_stream().cuda_stream (an int).
#include <cstdint>
#include <stdexcept>
#include <string>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#ifdef TND_ENABLE_FP8
#include <cuda_fp8.h> // __nv_fp8_e4m3 for the fp8-cache v1 / reshape_and_cache paths
#endif
#include <pybind11/pybind11.h>

#include "csrc/core/cuda_graph_buffers.h"
#include "csrc/core/dlpack_interop.h"
#include "csrc/norm/rmsnorm.h" // tnd::norm::launch_rmsnorm, launch_fused_add_rmsnorm
#include "csrc/sampling/spec_verify.cuh" // tnd::launch_spec_verify_T

namespace py = pybind11;
using tnd::dl::TndTensorView;
using tnd::dl::view_from_dlpack;

// ---- launcher forward declarations (all in namespace tnd) -------------------
namespace tnd {
template <typename scalar_t, typename cache_t, int HEAD_SIZE, int BLOCK_SIZE,
          int NUM_THREADS>
void paged_attention_v1_launcher(scalar_t *, const scalar_t *, const cache_t *,
                                 const cache_t *, const int *, const int *,
                                 float, int, int, int, int, int, int, int,
                                 const float *, const float *, cudaStream_t);
template <typename scalar_t, typename cache_t, int HEAD_SIZE, int BLOCK_SIZE,
          int NUM_THREADS, int PARTITION_SIZE>
void paged_attention_v2_launcher(scalar_t *, float *, float *, scalar_t *,
                                 const scalar_t *, const cache_t *,
                                 const cache_t *, const int *, const int *,
                                 float, int, int, int, int, int, int, int, int,
                                 cudaStream_t);
template <typename scalar_t, typename cache_t, int HEAD_SIZE, int BLOCK_SIZE,
          int NUM_THREADS, int PARTITION_SIZE>
void paged_attention_tma_launcher(scalar_t *, float *, float *, scalar_t *,
                                  const scalar_t *, const cache_t *,
                                  const cache_t *, const int *, const int *,
                                  float, int, int, int, int, int, int, int, int,
                                  cudaStream_t,
                                  const float *k_scale_ptr = nullptr,
                                  const float *v_scale_ptr = nullptr);
template <typename scalar_t, typename cache_t, int HEAD_SIZE, int BLOCK_SIZE,
          int NUM_THREADS>
void paged_attention_cascade_launcher(scalar_t *, const scalar_t *,
                                      const cache_t *, const cache_t *,
                                      const int *, const int *, const int *,
                                      int, float, int, int, int, int, int, int,
                                      int, int, float *, float *, scalar_t *,
                                      cudaStream_t);

// TMA (v3) activation gate: ONE definition, in
// csrc/attention/paged_attention_tma.cu (declared in paged_attention_tma.cuh),
// shared with csrc/torch_bindings.cpp. This file previously carried its own
// static copy; the two drifted from their own comments, which claimed
// "Set TND_ENABLE_TMA=1 to opt in" while returning true unconditionally on
// SM90+ with nothing reading that variable.
//
// Declared rather than #included: this TU is host-compiled and the header
// pulls in CUTLASS device headers.
bool tnd_sm90_supported();
void tnd_tma_latch_off(cudaError_t err);
bool tnd_tma_latch_armed();
void tnd_tma_mark_live();

template <typename scalar_t, typename cache_t, int HEAD_SIZE, int BLOCK_SIZE,
          int NUM_THREADS>
void paged_attention_cascade_graph_launcher(
    scalar_t *, const scalar_t *, const cache_t *, const cache_t *, const int *,
    const int *, const int *, const int *, int, float, int, int, int, int, int,
    int, int, int, float *, float *, scalar_t *, cudaStream_t);
template <typename scalar_t, typename cache_t, int BLOCK_SIZE>
void reshape_and_cache_launcher(const scalar_t *, const scalar_t *, cache_t *,
                                cache_t *, const int *, const float *,
                                const float *, int, int, int, int, int,
                                cudaStream_t);
template <typename scalar_t, int BLOCK_SIZE>
void reshape_and_cache_mla_launcher(const scalar_t *, scalar_t *, const int *,
                                    int, int, int, cudaStream_t);
void block_table_to_csr_launcher(const int *, const int *, int, int, int, int *,
                                 int *, int *, cudaStream_t);
template <typename T>
void launch_fused_sample_T(const T *, const uint32_t *, const float *,
                           const int32_t *, const float *, const float *,
                           const uint64_t *, const uint64_t *, const int32_t *,
                           int32_t *, int32_t *, int, int, int, cudaStream_t,
                           int);
template <typename T>
void launch_fused_greedy_sample_T(const T *, const uint32_t *, const int32_t *,
                                  int *, int *, int, int, int, cudaStream_t, int);
void launch_fused_penalties(float *, const int *, const int *, const float *,
                            const float *, const float *, int, int, int,
                            cudaStream_t);
void launch_batched_sampling(const float *, int *, const uint64_t *,
                             const uint64_t *, int, int, cudaStream_t);
template <typename T>
void launch_apply_grammar_penalty_T(T *, const uint32_t *, int, int,
                                    cudaStream_t, int);
} // namespace tnd

// ---- helpers ----------------------------------------------------------------
namespace {
inline cudaStream_t as_stream(uintptr_t s) {
  return reinterpret_cast<cudaStream_t>(s);
}
inline const int32_t *as_i32p(uintptr_t p) {
  return reinterpret_cast<const int32_t *>(p);
}
inline int device_of(const void *p) {
  cudaPointerAttributes a{};
  return (p && cudaPointerGetAttributes(&a, p) == cudaSuccess) ? a.device : 0;
}
enum class DT { F16, BF16, F32 };
inline DT dtype_of(const TndTensorView &v) {
  if (v.is_f16())
    return DT::F16;
  if (v.is_bf16())
    return DT::BF16;
  if (v.is_f32())
    return DT::F32;
  throw std::runtime_error(
      "tnd._paged_cuda: unsupported dtype (need f16/bf16/f32)");
}
// scale ptr from an optional length-1 fp32 capsule (or nullptr).
inline const float *opt_scale(const py::object &o) {
  if (o.is_none())
    return nullptr;
  return view_from_dlpack(o.cast<py::capsule>()).ptr<float>();
}
#define VW(cap) view_from_dlpack(cap)
} // namespace

// ===== 1. paged_attention_v1 =================================================
void paged_attention_v1(py::capsule out, py::capsule query,
                        py::capsule key_cache, py::capsule value_cache,
                        py::capsule block_tables, py::capsule seq_lens,
                        double scale, int64_t block_size, uintptr_t stream,
                        py::object k_scale, py::object v_scale) {
  auto o = VW(out), q = VW(query), kc = VW(key_cache), vc = VW(value_cache),
       bt = VW(block_tables), sl = VW(seq_lens);
  cudaSetDevice(q.device_id);
  int ns = q.size(0), nh = q.size(1), hs = q.size(2), nkv = kc.size(1),
      mnb = bt.size(1);
  int qs = q.stride(0), kbs = kc.stride(0), khs = kc.stride(1);
  cudaStream_t st = as_stream(stream);
  float sc = static_cast<float>(scale);
  const float *ks = opt_scale(k_scale);
  const float *vs = opt_scale(v_scale);
  const int *btp = bt.ptr<int>();
  const int *slp = sl.ptr<int>();
#define V1(S, C, H, B)                                                         \
  tnd::paged_attention_v1_launcher<S, C, H, B, 256>(                           \
      o.ptr<S>(), q.ptr<S>(), kc.ptr<C>(), vc.ptr<C>(), btp, slp, sc, ns, nh,  \
      nkv, mnb, qs, kbs, khs, ks, vs, st)
#define V1_B(S, C, H)                                                          \
  switch ((int)block_size) {                                                   \
  case 8:                                                                      \
    V1(S, C, H, 8);                                                            \
    break;                                                                     \
  case 16:                                                                     \
    V1(S, C, H, 16);                                                           \
    break;                                                                     \
  case 32:                                                                     \
    V1(S, C, H, 32);                                                           \
    break;                                                                     \
  default:                                                                     \
    throw std::runtime_error("v1: block_size must be 8/16/32");                \
  }
#define V1_H(S, C)                                                             \
  switch (hs) {                                                                \
  case 64:                                                                     \
    V1_B(S, C, 64);                                                            \
    break;                                                                     \
  case 128:                                                                    \
    V1_B(S, C, 128);                                                           \
    break;                                                                     \
  case 256:                                                                    \
    V1_B(S, C, 256);                                                           \
    break;                                                                     \
  default:                                                                     \
    throw std::runtime_error("v1: head_size must be 64/128/256");              \
  }
  const bool fp8 = kc.is_fp8_e4m3();
  if (!fp8) {
    switch (dtype_of(q)) {
    case DT::F16:
      V1_H(__half, __half);
      break;
    case DT::BF16:
      V1_H(__nv_bfloat16, __nv_bfloat16);
      break;
    case DT::F32:
      if ((int)block_size != 16)
        throw std::runtime_error("v1 float: block_size must be 16");
      if (hs == 64)
        V1(float, float, 64, 16);
      else if (hs == 128)
        V1(float, float, 128, 16);
      else
        throw std::runtime_error("v1 float: head_size 64/128");
      break;
    }
  } else {
#ifdef TND_ENABLE_FP8
    if (ks == nullptr || vs == nullptr)
      throw std::runtime_error("v1 fp8: needs k/v_scale");
    switch (dtype_of(q)) {
    case DT::F16:
      V1_H(__half, __nv_fp8_e4m3);
      break;
    case DT::BF16:
      V1_H(__nv_bfloat16, __nv_fp8_e4m3);
      break;
    default:
      throw std::runtime_error("v1 fp8: query must be f16/bf16");
    }
#else
    throw std::runtime_error("v1: fp8 cache but TND_ENABLE_FP8 off");
#endif
  }
#undef V1
#undef V1_B
#undef V1_H
}

// ===== 2. paged_attention_v2 (scratch passed in) =============================
void paged_attention_v2(py::capsule out, py::capsule exp_sums,
                        py::capsule max_logits, py::capsule tmp_out,
                        py::capsule query, py::capsule key_cache,
                        py::capsule value_cache, py::capsule block_tables,
                        py::capsule seq_lens, double scale, int64_t block_size,
                        int64_t max_seq_len, uintptr_t stream) {
  auto o = VW(out), es = VW(exp_sums), ml = VW(max_logits), to = VW(tmp_out),
       q = VW(query), kc = VW(key_cache), vc = VW(value_cache),
       bt = VW(block_tables), sl = VW(seq_lens);
  cudaSetDevice(q.device_id);
  int ns = q.size(0), nh = q.size(1), hs = q.size(2), nkv = kc.size(1),
      mnb = bt.size(1);
  int qs = q.stride(0), kbs = kc.stride(0), khs = kc.stride(1);
  cudaStream_t st = as_stream(stream);
  float sc = static_cast<float>(scale);
  const int *btp = bt.ptr<int>();
  const int *slp = sl.ptr<int>();
#define V2(S, H, B)                                                            \
  do {                                                                         \
    bool _tnd_use_tma = tnd::tnd_sm90_supported();                             \
    if (_tnd_use_tma) {                                                        \
      tnd::paged_attention_tma_launcher<S, S, H, B, 256, 512>(                 \
          o.ptr<S>(), es.ptr<float>(), ml.ptr<float>(), to.ptr<S>(),           \
          q.ptr<S>(), kc.ptr<S>(), vc.ptr<S>(), btp, slp, sc, ns, nh, nkv,     \
          mnb, qs, kbs, khs, (int)max_seq_len, st);                            \
      /* Synchronous launch failure -> latch TMA off and re-issue THIS call */ \
      /* on v2, so the step yields correct output rather than leaving the */   \
      /* output buffer undefined. ALWAYS check cudaGetLastError — even when */ \
      /* forced (TND_ENABLE_TMA=1), a launch error must not log LIVE. */       \
      {                                                                        \
        cudaError_t _tnd_e = cudaGetLastError();                               \
        if (_tnd_e != cudaSuccess) {                                           \
          if (tnd::tnd_tma_latch_armed()) {                                    \
            tnd::tnd_tma_latch_off(_tnd_e);                                    \
            _tnd_use_tma = false;                                              \
          } else {                                                             \
            throw std::runtime_error(                                          \
                std::string("paged_attention_tma launch failed (forced): ") +  \
                cudaGetErrorString(_tnd_e));                                   \
          }                                                                    \
        }                                                                      \
      }                                                                        \
      if (_tnd_use_tma) {                                                      \
        tnd::tnd_tma_mark_live();                                              \
      }                                                                        \
    }                                                                          \
    if (!_tnd_use_tma) {                                                       \
      tnd::paged_attention_v2_launcher<S, S, H, B, 256, 512>(                  \
          o.ptr<S>(), es.ptr<float>(), ml.ptr<float>(), to.ptr<S>(),           \
          q.ptr<S>(), kc.ptr<S>(), vc.ptr<S>(), btp, slp, sc, ns, nh, nkv,     \
          mnb, qs, kbs, khs, (int)max_seq_len, st);                            \
    }                                                                          \
  } while (0)
#define V2_B(S, H)                                                             \
  switch ((int)block_size) {                                                   \
  case 16:                                                                     \
    V2(S, H, 16);                                                              \
    break;                                                                     \
  case 32:                                                                     \
    V2(S, H, 32);                                                              \
    break;                                                                     \
  default:                                                                     \
    throw std::runtime_error("v2: block_size must be 16/32");                  \
  }
#define V2_H(S)                                                                \
  switch (hs) {                                                                \
  case 64:                                                                     \
    V2_B(S, 64);                                                               \
    break;                                                                     \
  case 128:                                                                    \
    V2_B(S, 128);                                                              \
    break;                                                                     \
  case 256:                                                                    \
    V2_B(S, 256);                                                              \
    break;                                                                     \
  default:                                                                     \
    throw std::runtime_error("v2: head_size 64/128/256");                      \
  }
  switch (dtype_of(q)) {
  case DT::F16:
    V2_H(__half);
    break;
  case DT::BF16:
    V2_H(__nv_bfloat16);
    break;
  case DT::F32:
    if (hs == 128 && (int)block_size == 16)
      V2(float, 128, 16);
    else
      throw std::runtime_error("v2 float: only (head 128, block 16)");
    break;
  }
#undef V2
#undef V2_B
#undef V2_H
}

// ===== 3. paged_attention_cascade (scratch passed in) ========================
void paged_attention_cascade(py::capsule out, py::capsule exp_sums,
                             py::capsule max_logits, py::capsule tmp_out,
                             py::capsule query, py::capsule key_cache,
                             py::capsule value_cache, py::capsule block_tables,
                             py::capsule seq_lens,
                             py::capsule common_block_table,
                             int64_t num_cascade_blocks, double scale,
                             int64_t block_size, uintptr_t stream) {
  if ((int)block_size != 16)
    throw std::runtime_error("cascade: block_size must be 16");
  auto o = VW(out), es = VW(exp_sums), ml = VW(max_logits), to = VW(tmp_out),
       q = VW(query), kc = VW(key_cache), vc = VW(value_cache),
       bt = VW(block_tables), sl = VW(seq_lens), cbt = VW(common_block_table);
  cudaSetDevice(q.device_id);
  int ns = q.size(0), nh = q.size(1), hs = q.size(2), nkv = kc.size(1),
      mnb = bt.size(1);
  int qs = q.stride(0), kbs = kc.stride(0), khs = kc.stride(1);
  cudaStream_t st = as_stream(stream);
  float sc = static_cast<float>(scale);
#define CAS(S, H)                                                              \
  tnd::paged_attention_cascade_launcher<S, S, H, 16, 128>(                     \
      o.ptr<S>(), q.ptr<S>(), kc.ptr<S>(), vc.ptr<S>(), bt.ptr<int>(),         \
      sl.ptr<int>(), cbt.ptr<int>(), (int)num_cascade_blocks, sc, ns, nh, nkv, \
      mnb, qs, kbs, khs, 512, es.ptr<float>(), ml.ptr<float>(), to.ptr<S>(),   \
      st)
#define CAS_H(S)                                                               \
  switch (hs) {                                                                \
  case 64:                                                                     \
    CAS(S, 64);                                                                \
    break;                                                                     \
  case 128:                                                                    \
    CAS(S, 128);                                                               \
    break;                                                                     \
  default:                                                                     \
    throw std::runtime_error("cascade: head_size 64/128");                     \
  }
  switch (dtype_of(q)) {
  case DT::F16:
    CAS_H(__half);
    break;
  case DT::BF16:
    CAS_H(__nv_bfloat16);
    break;
  case DT::F32:
    CAS_H(float);
    break;
  }
#undef CAS
#undef CAS_H
}

// ===== 4. paged_attention_cascade_graph (device num_cascade_blocks) ==========
void paged_attention_cascade_graph(
    py::capsule out, py::capsule exp_sums, py::capsule max_logits,
    py::capsule tmp_out, py::capsule query, py::capsule key_cache,
    py::capsule value_cache, py::capsule block_tables, py::capsule seq_lens,
    py::capsule common_block_table, py::capsule num_cascade_blocks_dev,
    int64_t max_cascade_blocks, double scale, int64_t block_size,
    uintptr_t stream) {
  if ((int)block_size != 16)
    throw std::runtime_error("cascade_graph: block_size must be 16");
  auto o = VW(out), es = VW(exp_sums), ml = VW(max_logits), to = VW(tmp_out),
       q = VW(query), kc = VW(key_cache), vc = VW(value_cache),
       bt = VW(block_tables), sl = VW(seq_lens), cbt = VW(common_block_table),
       ncb = VW(num_cascade_blocks_dev);
  cudaSetDevice(q.device_id);
  int ns = q.size(0), nh = q.size(1), hs = q.size(2), nkv = kc.size(1),
      mnb = bt.size(1);
  int qs = q.stride(0), kbs = kc.stride(0), khs = kc.stride(1);
  cudaStream_t st = as_stream(stream);
  float sc = static_cast<float>(scale);
#define CASG(S, H)                                                             \
  tnd::paged_attention_cascade_graph_launcher<S, S, H, 16, 128>(               \
      o.ptr<S>(), q.ptr<S>(), kc.ptr<S>(), vc.ptr<S>(), bt.ptr<int>(),         \
      sl.ptr<int>(), cbt.ptr<int>(), ncb.ptr<int>(), (int)max_cascade_blocks,  \
      sc, ns, nh, nkv, mnb, qs, kbs, khs, 512, es.ptr<float>(),                \
      ml.ptr<float>(), to.ptr<S>(), st)
#define CASG_H(S)                                                              \
  switch (hs) {                                                                \
  case 64:                                                                     \
    CASG(S, 64);                                                               \
    break;                                                                     \
  case 128:                                                                    \
    CASG(S, 128);                                                              \
    break;                                                                     \
  default:                                                                     \
    throw std::runtime_error("cascade_graph: head_size 64/128");               \
  }
  switch (dtype_of(q)) {
  case DT::F16:
    CASG_H(__half);
    break;
  case DT::BF16:
    CASG_H(__nv_bfloat16);
    break;
  case DT::F32:
    CASG_H(float);
    break;
  }
#undef CASG
#undef CASG_H
}

// ===== 5. reshape_and_cache ==================================================
void reshape_and_cache(py::capsule key, py::capsule value,
                       py::capsule key_cache, py::capsule value_cache,
                       py::capsule slot_mapping, uintptr_t stream,
                       py::object k_scale, py::object v_scale) {
  auto k = VW(key), v = VW(value), kc = VW(key_cache), vc = VW(value_cache),
       sm = VW(slot_mapping);
  cudaSetDevice(k.device_id);
  int nt = k.size(0), nkv = k.size(1), hs = k.size(2), bsz = kc.size(2);
  int ks_ = k.stride(0), vs_ = v.stride(0);
  cudaStream_t st = as_stream(stream);
  const float *ksc = opt_scale(k_scale);
  const float *vsc = opt_scale(v_scale);
  const int *smp = sm.ptr<int>();
#define RC(S, C, B)                                                            \
  tnd::reshape_and_cache_launcher<S, C, B>(k.ptr<S>(), v.ptr<S>(),             \
                                           kc.ptr<C>(), vc.ptr<C>(), smp, ksc, \
                                           vsc, nt, nkv, hs, ks_, vs_, st)
#define RC_B(S, C)                                                             \
  switch (bsz) {                                                               \
  case 8:                                                                      \
    RC(S, C, 8);                                                               \
    break;                                                                     \
  case 16:                                                                     \
    RC(S, C, 16);                                                              \
    break;                                                                     \
  case 32:                                                                     \
    RC(S, C, 32);                                                              \
    break;                                                                     \
  default:                                                                     \
    throw std::runtime_error("reshape_and_cache: block_size 8/16/32");         \
  }
  const bool fp8 = kc.is_fp8_e4m3();
  if (!fp8) {
    switch (dtype_of(k)) {
    case DT::F16:
      RC_B(__half, __half);
      break;
    case DT::BF16:
      RC_B(__nv_bfloat16, __nv_bfloat16);
      break;
    case DT::F32:
      if (bsz == 16)
        RC(float, float, 16);
      else if (bsz == 32)
        RC(float, float, 32);
      else
        throw std::runtime_error("reshape_and_cache float: block 16/32");
      break;
    }
  } else {
#ifdef TND_ENABLE_FP8
    if (ksc == nullptr || vsc == nullptr)
      throw std::runtime_error("reshape fp8: needs k/v_scale");
    switch (dtype_of(k)) {
    case DT::F16:
      RC_B(__half, __nv_fp8_e4m3);
      break;
    case DT::BF16:
      RC_B(__nv_bfloat16, __nv_fp8_e4m3);
      break;
    default:
      throw std::runtime_error("reshape fp8: in f16/bf16");
    }
#else
    throw std::runtime_error(
        "reshape_and_cache: fp8 cache but TND_ENABLE_FP8 off");
#endif
  }
#undef RC
#undef RC_B
}

// ===== 6. reshape_and_cache_mla ==============================================
void reshape_and_cache_mla(py::capsule latent, py::capsule latent_cache,
                           py::capsule slot_mapping, uintptr_t stream) {
  auto l = VW(latent), lc = VW(latent_cache), sm = VW(slot_mapping);
  cudaSetDevice(l.device_id);
  int nt = l.size(0), ld = l.size(1), bsz = lc.size(1), lstride = l.stride(0);
  cudaStream_t st = as_stream(stream);
  const int *smp = sm.ptr<int>();
#define RCM(S, B)                                                              \
  tnd::reshape_and_cache_mla_launcher<S, B>(l.ptr<S>(), lc.ptr<S>(), smp, nt,  \
                                            ld, lstride, st)
#define RCM_B(S)                                                               \
  switch (bsz) {                                                               \
  case 8:                                                                      \
    RCM(S, 8);                                                                 \
    break;                                                                     \
  case 16:                                                                     \
    RCM(S, 16);                                                                \
    break;                                                                     \
  case 32:                                                                     \
    RCM(S, 32);                                                                \
    break;                                                                     \
  default:                                                                     \
    throw std::runtime_error("mla: block_size 8/16/32");                       \
  }
  switch (dtype_of(l)) {
  case DT::F16:
    RCM_B(__half);
    break;
  case DT::BF16:
    RCM_B(__nv_bfloat16);
    break;
  default:
    throw std::runtime_error("mla: latent f16/bf16 only");
  }
#undef RCM
#undef RCM_B
}

// ===== 7. block_table_to_csr (outputs passed in) ============================
void block_table_to_csr(py::capsule block_table, py::capsule seq_lens,
                        py::capsule indptr, py::capsule indices,
                        py::capsule last_page_len, int64_t page_size,
                        uintptr_t stream) {
  auto bt = VW(block_table), sl = VW(seq_lens), ip = VW(indptr),
       ix = VW(indices), lp = VW(last_page_len);
  cudaSetDevice(bt.device_id);
  int ns = bt.size(0), mbps = bt.size(1);
  tnd::block_table_to_csr_launcher(bt.ptr<int>(), sl.ptr<int>(), (int)page_size,
                                   ns, mbps, ip.ptr<int>(), ix.ptr<int>(),
                                   lp.ptr<int>(), as_stream(stream));
}

// ===== 8. fused_sample =======================================================
void fused_sample(py::capsule logits, py::capsule bitmasks,
                  py::capsule temperatures, py::capsule top_ks,
                  py::capsule top_ps, py::capsule min_ps, py::capsule seeds,
                  py::capsule offsets, py::capsule eos_ids,
                  py::capsule next_tokens, py::capsule finished,
                  uintptr_t stream) {
  auto lg = VW(logits), bm = VW(bitmasks), tp = VW(temperatures),
       tk = VW(top_ks), pp = VW(top_ps), mp = VW(min_ps), sd = VW(seeds),
       of = VW(offsets), eo = VW(eos_ids), nt = VW(next_tokens),
       fi = VW(finished);
  cudaSetDevice(lg.device_id);
  int bs = lg.size(0), vocab = lg.size(1), neos = eo.size(0);
  int bmw = bm.ndim == 2 ? static_cast<int>(bm.size(1)) : 0; // mask row width
  cudaStream_t st = as_stream(stream);
#define FS(T)                                                                  \
  tnd::launch_fused_sample_T<T>(                                               \
      lg.ptr<T>(), bm.ptr<uint32_t>(), tp.ptr<float>(), tk.ptr<int32_t>(),     \
      pp.ptr<float>(), mp.ptr<float>(), sd.ptr<uint64_t>(),                    \
      of.ptr<uint64_t>(), eo.ptr<int32_t>(), nt.ptr<int32_t>(),                \
      fi.ptr<int32_t>(), bs, vocab, neos, st, bmw)
  switch (dtype_of(lg)) {
  case DT::F32:
    FS(float);
    break;
  case DT::F16:
    FS(__half);
    break;
  case DT::BF16:
    FS(__nv_bfloat16);
    break;
  }
#undef FS
}

// ===== 9. fused_greedy_sample ===============================================
void fused_greedy_sample(py::capsule logits, py::capsule bitmasks,
                         py::capsule eos_ids, py::capsule next_tokens,
                         py::capsule finished, uintptr_t stream) {
  auto lg = VW(logits), bm = VW(bitmasks), eo = VW(eos_ids),
       nt = VW(next_tokens), fi = VW(finished);
  cudaSetDevice(lg.device_id);
  int bs = lg.size(0), vocab = lg.size(1), neos = eo.size(0);
  int bmw = bm.ndim == 2 ? static_cast<int>(bm.size(1)) : 0; // mask row width
  cudaStream_t st = as_stream(stream);
#define FG(T)                                                                  \
  tnd::launch_fused_greedy_sample_T<T>(lg.ptr<T>(), bm.ptr<uint32_t>(),        \
                                       eo.ptr<int32_t>(), nt.ptr<int>(),       \
                                       fi.ptr<int>(), bs, vocab, neos, st, bmw)
  switch (dtype_of(lg)) {
  case DT::F32:
    FG(float);
    break;
  case DT::F16:
    FG(__half);
    break;
  case DT::BF16:
    FG(__nv_bfloat16);
    break;
  }
#undef FG
}

// ===== 10. fused_penalties (fp32 logits, in-place) ==========================
void fused_penalties(py::capsule logits, py::capsule output_tokens,
                     py::capsule output_lens, py::capsule rep, py::capsule freq,
                     py::capsule pres, uintptr_t stream) {
  auto lg = VW(logits), ot = VW(output_tokens), ol = VW(output_lens),
       rp = VW(rep), fq = VW(freq), pr = VW(pres);
  cudaSetDevice(lg.device_id);
  int ns = lg.size(0), vocab = lg.size(1), mol = ot.size(1);
  tnd::launch_fused_penalties(lg.ptr<float>(), ot.ptr<int>(), ol.ptr<int>(),
                              rp.ptr<float>(), fq.ptr<float>(), pr.ptr<float>(),
                              ns, vocab, mol, as_stream(stream));
}

// ===== 11. batched_sampling (output passed in) ==============================
void batched_sampling(py::capsule probs, py::capsule sampled, py::capsule seeds,
                      py::capsule offsets, uintptr_t stream) {
  auto pr = VW(probs), sp = VW(sampled), sd = VW(seeds), of = VW(offsets);
  cudaSetDevice(pr.device_id);
  int ns = pr.size(0), vocab = pr.size(1);
  tnd::launch_batched_sampling(pr.ptr<float>(), sp.ptr<int>(),
                               sd.ptr<uint64_t>(), of.ptr<uint64_t>(), ns,
                               vocab, as_stream(stream));
}

// ===== 12. apply_grammar_penalty (in-place) =================================
void apply_grammar_penalty(py::capsule logits, py::capsule bitmasks,
                           uintptr_t stream) {
  auto lg = VW(logits), bm = VW(bitmasks);
  cudaSetDevice(lg.device_id);
  int bs = lg.size(0), vocab = lg.size(1);
  int bmw = bm.ndim == 2 ? static_cast<int>(bm.size(1)) : 0; // mask row width
  cudaStream_t st = as_stream(stream);
#define AGP(T)                                                                 \
  tnd::launch_apply_grammar_penalty_T<T>(lg.ptr<T>(), bm.ptr<uint32_t>(), bs,  \
                                         vocab, st, bmw)
  switch (dtype_of(lg)) {
  case DT::F32:
    AGP(float);
    break;
  case DT::F16:
    AGP(__half);
    break;
  case DT::BF16:
    AGP(__nv_bfloat16);
    break;
  }
#undef AGP
}

// ===== 12b. spec_verify =====================================================
namespace {
bool is_view_contiguous(const TndTensorView &v) {
  if (v.strides == nullptr) return true;
  int64_t expected = 1;
  for (int d = v.ndim - 1; d >= 0; --d) {
    if (v.size(d) > 1 && v.strides[d] != expected) return false;
    expected *= v.size(d);
  }
  return true;
}
} // namespace

void spec_verify(py::capsule logits, py::capsule logit_offsets,
                 py::capsule draft_tokens, py::capsule spec_k,
                 py::capsule temperatures, py::capsule top_ks,
                 py::capsule top_ps, py::capsule min_ps, py::capsule seeds,
                 py::capsule offsets, py::capsule ignore_eos,
                 py::capsule eos_ids, py::capsule packed_out,
                 uintptr_t stream) {
  auto lg = VW(logits), lo = VW(logit_offsets), dt = VW(draft_tokens),
       sk = VW(spec_k), tp = VW(temperatures), tk = VW(top_ks),
       pp = VW(top_ps), mp = VW(min_ps), sd = VW(seeds), of = VW(offsets),
       ig = VW(ignore_eos), eo = VW(eos_ids), po = VW(packed_out);
  if (lg.ndim != 2 || !is_view_contiguous(lg)) {
    throw std::runtime_error("spec_verify: logits must be 2D contiguous CUDA");
  }
  if (dt.ndim != 2 || !dt.is_i32() || !is_view_contiguous(dt)) {
    throw std::runtime_error(
        "spec_verify: draft_tokens must be [B, K_max] contiguous int32 CUDA");
  }
  cudaSetDevice(lg.device_id);
  const int bs = static_cast<int>(dt.size(0));
  const int kmax = static_cast<int>(dt.size(1));
  const int total_rows = static_cast<int>(lg.size(0));
  const int vocab = static_cast<int>(lg.size(1));
  if (po.ndim != 2 || !po.is_i32() || !is_view_contiguous(po) ||
      po.size(0) != bs || po.size(1) != tnd::spec_verify_packed_cols(kmax)) {
    throw std::runtime_error(
        "spec_verify: packed_out must be [B, K_max + 3] contiguous int32 CUDA");
  }
  auto check_1d_row = [&](const TndTensorView &v, const char *name,
                          bool dtype_ok) {
    if (v.ndim != 1 || v.size(0) != bs || !is_view_contiguous(v) || !dtype_ok) {
      throw std::runtime_error(std::string("spec_verify: ") + name +
                               " must be 1D contiguous CUDA of length " +
                               std::to_string(bs));
    }
  };
  check_1d_row(lo, "logit_offsets", lo.is_i32());
  check_1d_row(sk, "spec_k", sk.is_i32());
  check_1d_row(tp, "temperatures", tp.is_f32());
  check_1d_row(tk, "top_ks", tk.is_i32());
  check_1d_row(pp, "top_ps", pp.is_f32());
  check_1d_row(mp, "min_ps", mp.is_f32());
  check_1d_row(sd, "seeds",
               (sd.dtype.code == tnd::dl::kDLInt ||
                sd.dtype.code == tnd::dl::kDLUInt) &&
                   sd.dtype.bits == 64);
  check_1d_row(of, "offsets",
               (of.dtype.code == tnd::dl::kDLInt ||
                of.dtype.code == tnd::dl::kDLUInt) &&
                   of.dtype.bits == 64);
  const bool has_ign = (ig.ndim > 0 && ig.size(0) > 0);
  if (has_ign) {
    check_1d_row(ig, "ignore_eos", ig.is_i32());
  }
  const int neos = (eo.ndim > 0) ? static_cast<int>(eo.size(0)) : 0;
  if (neos > 0 && (eo.ndim != 1 || !eo.is_i32() || !is_view_contiguous(eo))) {
    throw std::runtime_error(
        "spec_verify: eos_ids must be 1D contiguous int32 CUDA");
  }
  const int32_t *draft_ptr = kmax > 0 ? dt.ptr<int32_t>() : nullptr;
  const int32_t *ign_ptr = has_ign ? ig.ptr<int32_t>() : nullptr;
  const int32_t *eos_ptr = neos > 0 ? eo.ptr<int32_t>() : nullptr;
  cudaStream_t st = as_stream(stream);
#define SV(T)                                                                  \
  tnd::launch_spec_verify_T<T>(                                                \
      lg.ptr<T>(), lo.ptr<int32_t>(), draft_ptr, sk.ptr<int32_t>(),            \
      tp.ptr<float>(), tk.ptr<int32_t>(), pp.ptr<float>(), mp.ptr<float>(),    \
      sd.ptr<uint64_t>(), of.ptr<uint64_t>(), ign_ptr, eos_ptr,                \
      po.ptr<int32_t>(), bs, total_rows, vocab, kmax, neos, st)
  switch (dtype_of(lg)) {
  case DT::F32:
    SV(float);
    break;
  case DT::F16:
    SV(__half);
    break;
  case DT::BF16:
    SV(__nv_bfloat16);
    break;
  }
#undef SV
}

// ===== 13. rmsnorm / fused_add_rmsnorm (output passed in) ====================
namespace {
tnd::norm::DType norm_dtype(const TndTensorView &v) {
  switch (dtype_of(v)) {
  case DT::F32:
    return tnd::norm::DType::kF32;
  case DT::F16:
    return tnd::norm::DType::kF16;
  case DT::BF16:
    return tnd::norm::DType::kBF16;
  }
  throw std::runtime_error("tnd._paged_cuda: unsupported norm dtype");
}

void check_norm_launch(cudaError_t err, const char *op) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("tnd._paged_cuda.") + op +
                             ": launch failed: " + cudaGetErrorString(err));
  }
}
} // namespace

// x is [n_rows, n_cols] (contiguous); weight is [n_cols]; y has weight's dtype.
void rmsnorm(py::capsule x, py::capsule weight, py::capsule y, double eps,
             uintptr_t stream) {
  auto xv = VW(x), wv = VW(weight), yv = VW(y);
  cudaSetDevice(xv.device_id);
  const int64_t n_cols = xv.size(xv.ndim - 1);
  int64_t n_rows = 1;
  for (int d = 0; d < xv.ndim - 1; ++d) {
    n_rows *= xv.size(d);
  }
  check_norm_launch(
      tnd::norm::launch_rmsnorm(xv.data, norm_dtype(xv), wv.data,
                                norm_dtype(wv), yv.data, n_rows,
                                static_cast<int>(n_cols),
                                static_cast<float>(eps), as_stream(stream)),
      "rmsnorm");
}

// out and residual_out are separate buffers of x's shape and dtype.
void fused_add_rmsnorm(py::capsule x, py::capsule residual, py::capsule weight,
                       py::capsule out, py::capsule residual_out, double eps,
                       uintptr_t stream) {
  auto xv = VW(x), rv = VW(residual), wv = VW(weight), ov = VW(out),
       rov = VW(residual_out);
  cudaSetDevice(xv.device_id);
  const int64_t n_cols = xv.size(xv.ndim - 1);
  int64_t n_rows = 1;
  for (int d = 0; d < xv.ndim - 1; ++d) {
    n_rows *= xv.size(d);
  }
  check_norm_launch(
      tnd::norm::launch_fused_add_rmsnorm(
          xv.data, rv.data, norm_dtype(xv), wv.data,
          norm_dtype(wv), ov.data, rov.data, n_rows,
          static_cast<int>(n_cols), static_cast<float>(eps), as_stream(stream)),
      "fused_add_rmsnorm");
}

PYBIND11_MODULE(_paged_cuda, m) {
  m.doc() = "TND torch-free CUDA ops (DLPack boundary)";
  m.def("paged_attention_v1", &paged_attention_v1);
  m.def("paged_attention_v2", &paged_attention_v2);
  m.def("paged_attention_cascade", &paged_attention_cascade);
  m.def("paged_attention_cascade_graph", &paged_attention_cascade_graph);
  m.def("reshape_and_cache", &reshape_and_cache);
  m.def("reshape_and_cache_mla", &reshape_and_cache_mla);
  m.def("block_table_to_csr", &block_table_to_csr);
  m.def("fused_sample", &fused_sample);
  m.def("fused_greedy_sample", &fused_greedy_sample);
  m.def("fused_penalties", &fused_penalties);
  m.def("batched_sampling", &batched_sampling);
  m.def("apply_grammar_penalty", &apply_grammar_penalty);
  m.def("spec_verify", &spec_verify);
  m.def("rmsnorm", &rmsnorm);
  m.def("fused_add_rmsnorm", &fused_add_rmsnorm);

  // ---- CUDAGraphBuffers (Phase 4 / 4c) — torch-free graph-input buffers
  // ------- Getters export DLPack "dltensor" capsules → torch.from_dlpack
  // yields writable borrowed views aliasing the C++-owned device buffers
  // (populate/populate_cascade take HOST int32 pointers — Python passes
  // cpu_tensor.data_ptr() — + a stream int).
  using tnd::CUDAGraphBuffers;
  namespace dl = tnd::dl;
  auto i32cap = [](int32_t *p, std::vector<int64_t> shape) {
    return dl::make_cuda_dlpack(p, std::move(shape), dl::kDLInt, 32,
                                device_of(p));
  };
  py::class_<CUDAGraphBuffers>(m, "CUDAGraphBuffers")
      .def(py::init<int32_t, int32_t, int32_t, int32_t>(),
           py::arg("max_batch_size"), py::arg("max_blocks_per_seq"),
           py::arg("block_size"), py::arg("vocab_size") = 0)
      .def("token_ids",
           [i32cap](CUDAGraphBuffers &b) {
             return i32cap(b.token_ids(), {b.max_batch_size()});
           })
      .def("positions",
           [i32cap](CUDAGraphBuffers &b) {
             return i32cap(b.positions(), {b.max_batch_size()});
           })
      .def("slot_mapping",
           [i32cap](CUDAGraphBuffers &b) {
             return i32cap(b.slot_mapping(), {b.max_batch_size()});
           })
      .def("block_table",
           [i32cap](CUDAGraphBuffers &b) {
             return i32cap(b.block_table(),
                           {b.max_batch_size(), b.max_blocks_per_seq()});
           })
      .def("seq_lens",
           [i32cap](CUDAGraphBuffers &b) {
             return i32cap(b.seq_lens(), {b.max_batch_size()});
           })
      .def("query_start_loc",
           [i32cap](CUDAGraphBuffers &b) {
             return i32cap(b.query_start_loc(), {b.max_batch_size() + 1});
           })
      .def("sample_indices",
           [i32cap](CUDAGraphBuffers &b) {
             return i32cap(b.sample_indices(), {b.max_batch_size()});
           })
      .def("logit_bitmasks",
           [](CUDAGraphBuffers &b) {
             int32_t bm =
                 (b.vocab_size() + 31) /
                 32; // exported as int32 (matches the old torch getter)
             return dl::make_cuda_dlpack(b.logit_bitmasks(),
                                         {b.max_batch_size(), bm}, dl::kDLInt,
                                         32, device_of(b.logit_bitmasks()));
           })
      .def("num_cascade_blocks",
           [i32cap](CUDAGraphBuffers &b) {
             return i32cap(b.num_cascade_blocks(), {1});
           })
      .def("common_block_table",
           [i32cap](CUDAGraphBuffers &b) {
             return i32cap(b.common_block_table(), {b.max_blocks_per_seq()});
           })
      .def("max_batch_size", &CUDAGraphBuffers::max_batch_size)
      .def("max_blocks_per_seq", &CUDAGraphBuffers::max_blocks_per_seq)
      .def("block_size", &CUDAGraphBuffers::block_size)
      .def("vocab_size", &CUDAGraphBuffers::vocab_size)
      .def("populate",
           [](CUDAGraphBuffers &b, uintptr_t token_ids, uintptr_t positions,
              uintptr_t slot_mapping, uintptr_t block_table, uintptr_t seq_lens,
              uintptr_t query_start_loc, uintptr_t sample_indices,
              uintptr_t logit_bitmasks, int32_t num_reqs, uintptr_t stream) {
             b.populate(as_i32p(token_ids), as_i32p(positions),
                        as_i32p(slot_mapping), as_i32p(block_table),
                        as_i32p(seq_lens), as_i32p(query_start_loc),
                        as_i32p(sample_indices),
                        reinterpret_cast<const uint32_t *>(logit_bitmasks),
                        num_reqs, as_stream(stream));
           })
      .def("populate_cascade",
           [](CUDAGraphBuffers &b, uintptr_t common_bt, int32_t ncb,
              uintptr_t stream) {
             b.populate_cascade(as_i32p(common_bt), ncb, as_stream(stream));
           })
      .def("zero", [](CUDAGraphBuffers &b, uintptr_t stream) {
        b.zero(as_stream(stream));
      });
}
