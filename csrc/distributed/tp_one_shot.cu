// One-shot all-reduce over peer-mapped buffers: see tp_one_shot.h.
#ifdef TND_ENABLE_TP
#include "csrc/distributed/tp_one_shot.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace tnd {
namespace {

constexpr int kThreads = 512;
constexpr int kMaxBlocks = 128;
constexpr int kMaxWorld = 8;
constexpr size_t kFlagOffset = 0;  // relative to the end of the two slots

#define TND_OS_CUDA(expr, what)                                                 \
  do {                                                                          \
    const cudaError_t e_ = (expr);                                              \
    if (e_ != cudaSuccess) {                                                    \
      throw std::runtime_error(std::string("tnd_tp one-shot: ") + (what) +     \
                               ": " + cudaGetErrorString(e_));                  \
    }                                                                           \
  } while (0)

__device__ __forceinline__ void st_release_sys(volatile uint64_t *p, uint64_t v) {
  __threadfence_system();
  *p = v;
  __threadfence_system();
}

__device__ __forceinline__ uint64_t ld_acquire_sys(volatile uint64_t *p) {
  const uint64_t v = *p;
  __threadfence_system();
  return v;
}

// 16-byte vectors: 8 bf16 / 8 fp16 / 4 fp32 per lane per step.
template <typename T> struct Vec;
template <> struct Vec<__nv_bfloat16> {
  static constexpr int N = 8;
  __device__ static void load(const void *p, float *f) {
    const uint4 u = *reinterpret_cast<const uint4 *>(p);
    const __nv_bfloat162 *h = reinterpret_cast<const __nv_bfloat162 *>(&u);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 x = __bfloat1622float2(h[i]);
      f[2 * i] = x.x;
      f[2 * i + 1] = x.y;
    }
  }
  __device__ static void store(void *p, const float *f) {
    uint4 u;
    __nv_bfloat162 *h = reinterpret_cast<__nv_bfloat162 *>(&u);
#pragma unroll
    for (int i = 0; i < 4; ++i) h[i] = __float22bfloat162_rn(make_float2(f[2 * i], f[2 * i + 1]));
    *reinterpret_cast<uint4 *>(p) = u;
  }
};
template <> struct Vec<__half> {
  static constexpr int N = 8;
  __device__ static void load(const void *p, float *f) {
    const uint4 u = *reinterpret_cast<const uint4 *>(p);
    const __half2 *h = reinterpret_cast<const __half2 *>(&u);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 x = __half22float2(h[i]);
      f[2 * i] = x.x;
      f[2 * i + 1] = x.y;
    }
  }
  __device__ static void store(void *p, const float *f) {
    uint4 u;
    __half2 *h = reinterpret_cast<__half2 *>(&u);
#pragma unroll
    for (int i = 0; i < 4; ++i) h[i] = __float22half2_rn(make_float2(f[2 * i], f[2 * i + 1]));
    *reinterpret_cast<uint4 *>(p) = u;
  }
};
template <> struct Vec<float> {
  static constexpr int N = 4;
  __device__ static void load(const void *p, float *f) {
    const float4 u = *reinterpret_cast<const float4 *>(p);
    f[0] = u.x; f[1] = u.y; f[2] = u.z; f[3] = u.w;
  }
  __device__ static void store(void *p, const float *f) {
    *reinterpret_cast<float4 *>(p) = make_float4(f[0], f[1], f[2], f[3]);
  }
};

// One call. `count` is a multiple of Vec<T>::N (the host pads the tail by
// falling back to NCCL when it is not).
template <typename T>
__global__ void __launch_bounds__(kThreads)
one_shot_kernel(T *x, size_t count, void **peers, int rank, int world,
                size_t slot_bytes, uint64_t *seq_ptr, uint32_t *done) {
  constexpr int VN = Vec<T>::N;
  const uint64_t seq = *seq_ptr;
  const size_t slot_off = (seq & 1) ? slot_bytes : 0;
  const size_t flag_off = 2 * slot_bytes + kFlagOffset;
  char *mine = reinterpret_cast<char *>(peers[rank]);
  const size_t nvec = count / VN;
  const size_t tid = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  const size_t stride = (size_t)gridDim.x * blockDim.x;

  // 1. my payload -> my slot
  {
    const uint4 *src = reinterpret_cast<const uint4 *>(x);
    uint4 *dst = reinterpret_cast<uint4 *>(mine + slot_off);
    for (size_t v = tid; v < nvec; v += stride) dst[v] = src[v];
  }
  __threadfence_system();
  __syncthreads();
  // 2. the last block to finish copying publishes my flag
  if (threadIdx.x == 0) {
    const uint32_t before = atomicAdd(&done[0], 1u);
    if (before == gridDim.x - 1) {
      done[0] = 0;
      st_release_sys(reinterpret_cast<volatile uint64_t *>(mine + flag_off), seq + 1);
    }
  }
  // 3. wait for every rank's flag (my own included: it proves my copy is whole)
  if (threadIdx.x < world) {
    volatile uint64_t *f = reinterpret_cast<volatile uint64_t *>(
        reinterpret_cast<char *>(peers[threadIdx.x]) + flag_off);
    while (ld_acquire_sys(f) < seq + 1) {
    }
  }
  __syncthreads();
  // 4. sum the N slots in rank order, fp32, back into x
  for (size_t v = tid; v < nvec; v += stride) {
    float acc[VN];
#pragma unroll
    for (int i = 0; i < VN; ++i) acc[i] = 0.0f;
    for (int r = 0; r < world; ++r) {
      float f[VN];
      Vec<T>::load(reinterpret_cast<const char *>(peers[r]) + slot_off + v * 16, f);
#pragma unroll
      for (int i = 0; i < VN; ++i) acc[i] += f[i];
    }
    Vec<T>::store(reinterpret_cast<char *>(x) + v * 16, acc);
  }
  // 5. the last block to finish advances the call counter
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    const uint32_t before = atomicAdd(&done[1], 1u);
    if (before == gridDim.x - 1) {
      done[1] = 0;
      *seq_ptr = seq + 1;
      __threadfence();
    }
  }
}

} // namespace

TpOneShot::TpOneShot(int32_t world, int32_t rank, ncclComm_t comm, size_t max_bytes,
                     cudaStream_t stream)
    : world_(world), rank_(rank), max_bytes_(max_bytes) {
  if (world < 2 || world > kMaxWorld)
    throw std::runtime_error("tnd_tp one-shot: world must be 2..8, got " + std::to_string(world));
  slot_bytes_ = (max_bytes_ + 255) / 256 * 256;
  const size_t total = 2 * slot_bytes_ + 256;
  TND_OS_CUDA(cudaMalloc(&buf_, total), "cudaMalloc(buffer)");
  TND_OS_CUDA(cudaMemset(buf_, 0, total), "cudaMemset(buffer)");
  TND_OS_CUDA(cudaMalloc(&seq_, sizeof(uint64_t)), "cudaMalloc(seq)");
  TND_OS_CUDA(cudaMemset(seq_, 0, sizeof(uint64_t)), "cudaMemset(seq)");
  TND_OS_CUDA(cudaMalloc(&done_, 2 * sizeof(uint32_t)), "cudaMalloc(done)");
  TND_OS_CUDA(cudaMemset(done_, 0, 2 * sizeof(uint32_t)), "cudaMemset(done)");

  // the handle exchange: one all-gather of 64-byte handles through NCCL
  cudaIpcMemHandle_t mine;
  TND_OS_CUDA(cudaIpcGetMemHandle(&mine, buf_), "cudaIpcGetMemHandle");
  void *send = nullptr, *recv = nullptr;
  TND_OS_CUDA(cudaMalloc(&send, sizeof(cudaIpcMemHandle_t)), "cudaMalloc(handle send)");
  TND_OS_CUDA(cudaMalloc(&recv, sizeof(cudaIpcMemHandle_t) * world_), "cudaMalloc(handle recv)");
  TND_OS_CUDA(cudaMemcpy(send, &mine, sizeof(mine), cudaMemcpyHostToDevice), "handle H2D");
  const ncclResult_t nr = ncclAllGather(send, recv, sizeof(cudaIpcMemHandle_t), ncclUint8, comm, stream);
  if (nr != ncclSuccess) {
    cudaFree(send); cudaFree(recv);
    throw std::runtime_error(std::string("tnd_tp one-shot: ncclAllGather(handles): ") +
                             ncclGetErrorString(nr));
  }
  TND_OS_CUDA(cudaStreamSynchronize(stream), "handle gather sync");
  cudaIpcMemHandle_t all[kMaxWorld];
  TND_OS_CUDA(cudaMemcpy(all, recv, sizeof(cudaIpcMemHandle_t) * world_, cudaMemcpyDeviceToHost), "handles D2H");
  cudaFree(send);
  cudaFree(recv);
  for (int r = 0; r < world_; ++r) {
    if (r == rank_) {
      peers_host_[r] = buf_;
      continue;
    }
    void *p = nullptr;
    TND_OS_CUDA(cudaIpcOpenMemHandle(&p, all[r], cudaIpcMemLazyEnablePeerAccess),
                "cudaIpcOpenMemHandle(peer)");
    peers_host_[r] = p;
    opened_[r] = true;
  }
  TND_OS_CUDA(cudaMalloc(&peers_dev_, sizeof(void *) * kMaxWorld), "cudaMalloc(peers)");
  TND_OS_CUDA(cudaMemcpy(peers_dev_, peers_host_, sizeof(void *) * kMaxWorld, cudaMemcpyHostToDevice),
              "peers H2D");
  std::fprintf(stderr,
               "[TND-ENGAGE][core] tnd_tp one-shot all-reduce READY rank %d/%d: payloads <= %zu bytes "
               "sum over peer-mapped buffers; larger ones stay on NCCL\n",
               rank_, world_, max_bytes_);
  std::fflush(stderr);
}

TpOneShot::~TpOneShot() {
  for (int r = 0; r < kMaxWorld; ++r)
    if (opened_[r] && peers_host_[r] != nullptr) cudaIpcCloseMemHandle(peers_host_[r]);
  if (peers_dev_) cudaFree(peers_dev_);
  if (done_) cudaFree(done_);
  if (seq_) cudaFree(seq_);
  if (buf_) cudaFree(buf_);
}

void TpOneShot::all_reduce(void *x, size_t count, ncclDataType_t dtype, cudaStream_t stream) {
  const int vn = (dtype == ncclFloat32) ? 4 : 8;
  const size_t nvec = count / vn;
  const int blocks = static_cast<int>(std::min<size_t>(kMaxBlocks, (nvec + kThreads - 1) / kThreads));
  const int nb = blocks < 1 ? 1 : blocks;
  switch (dtype) {
  case ncclBfloat16:
    one_shot_kernel<__nv_bfloat16><<<nb, kThreads, 0, stream>>>(
        static_cast<__nv_bfloat16 *>(x), count, peers_dev_, rank_, world_, slot_bytes_, seq_, done_);
    break;
  case ncclFloat16:
    one_shot_kernel<__half><<<nb, kThreads, 0, stream>>>(
        static_cast<__half *>(x), count, peers_dev_, rank_, world_, slot_bytes_, seq_, done_);
    break;
  default:
    one_shot_kernel<float><<<nb, kThreads, 0, stream>>>(
        static_cast<float *>(x), count, peers_dev_, rank_, world_, slot_bytes_, seq_, done_);
    break;
  }
}

} // namespace tnd
#endif // TND_ENABLE_TP
