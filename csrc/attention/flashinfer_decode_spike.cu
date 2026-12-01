// Phase-0 spike: run FlashInfer v0.6.13 paged batch-decode from C++
// with RAW device pointers and ZERO libtorch. Reads inputs dumped by
// flashinfer_parity_ref.py, writes out_harness.bin. HEAD_DIM=128, fp16, NONE.
//
// Build (A100): nvcc -std=c++17 --expt-relaxed-constexpr -arch=sm_80 \
//   -I flashinfer-src/include -o spike flashinfer_decode_spike.cu
// Links only libcudart — prove torch-free: ldd spike | grep -c libtorch == 0.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <flashinfer/allocator.h>
#include <flashinfer/attention/decode.cuh>
#include <flashinfer/attention/scheduler.cuh>
#include <flashinfer/attention/variants.cuh>
#include <flashinfer/layout.cuh>
#include <flashinfer/page.cuh>
#include <flashinfer/pos_enc.cuh>

using namespace flashinfer;

#define CK(x)                                                                      \
  do {                                                                             \
    cudaError_t _e = (x);                                                          \
    if (_e != cudaSuccess) {                                                       \
      fprintf(stderr, "CUDA err %s:%d: %s\n", __FILE__, __LINE__,                  \
              cudaGetErrorString(_e));                                             \
      exit(1);                                                                     \
    }                                                                              \
  } while (0)

// Hand-written Params — verbatim from batch_decode_customize_config.jinja with
// the vanilla-decode additional_params_decl (maybe_alibi_slopes + 4 doubles).
struct Params {
  using DTypeQ = half;
  using DTypeKV = half;
  using DTypeO = half;
  using IdType = int32_t;

  DTypeQ* q;
  paged_kv_t<DTypeKV, IdType> paged_kv;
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

static std::vector<char> slurp(const std::string& p, size_t bytes) {
  FILE* f = fopen(p.c_str(), "rb");
  if (!f) { fprintf(stderr, "cannot open %s\n", p.c_str()); exit(1); }
  std::vector<char> buf(bytes);
  size_t got = fread(buf.data(), 1, bytes, f);
  fclose(f);
  if (got != bytes) { fprintf(stderr, "short read %s: %zu != %zu\n", p.c_str(), got, bytes); exit(1); }
  return buf;
}

template <typename T>
static T* to_device(const std::vector<char>& host, size_t bytes) {
  T* d = nullptr; CK(cudaMalloc(&d, bytes)); CK(cudaMemcpy(d, host.data(), bytes, cudaMemcpyHostToDevice));
  return d;
}

int main(int argc, char** argv) {
  std::string dir = argc > 1 ? argv[1] : "/tmp/fi_parity";

  int N, HQ, HKV, D, P, NB, TOTIDX; double scale;
  {
    FILE* f = fopen((dir + "/dims.txt").c_str(), "r");
    if (!f) { fprintf(stderr, "no dims.txt in %s\n", dir.c_str()); return 1; }
    if (fscanf(f, "%d %d %d %d %d %d %d %lf", &N, &HQ, &HKV, &D, &P, &NB, &TOTIDX, &scale) != 8) {
      fprintf(stderr, "bad dims.txt\n"); return 1;
    }
    fclose(f);
  }
  constexpr uint32_t HEAD_DIM = 128;
  constexpr uint32_t GROUP_SIZE = 8;  // HQ/HKV = 16/2
  if (D != (int)HEAD_DIM || HQ / HKV != (int)GROUP_SIZE) {
    fprintf(stderr, "spike hardcoded HEAD_DIM=128 GROUP_SIZE=8; got D=%d HQ=%d HKV=%d\n", D, HQ, HKV);
    return 1;
  }
  printf("[spike] N=%d HQ=%d HKV=%d D=%d P=%d NB=%d TOTIDX=%d scale=%.6f\n",
         N, HQ, HKV, D, P, NB, TOTIDX, scale);

  const size_t qsz = (size_t)N * HQ * D * sizeof(half);
  const size_t ksz = (size_t)NB * HKV * P * D * sizeof(half);
  const size_t osz = qsz;

  half* dq = to_device<half>(slurp(dir + "/q.bin", qsz), qsz);
  half* dk = to_device<half>(slurp(dir + "/k.bin", ksz), ksz);
  half* dv = to_device<half>(slurp(dir + "/v.bin", ksz), ksz);
  int32_t* d_indptr = to_device<int32_t>(slurp(dir + "/indptr.bin", (N + 1) * sizeof(int32_t)), (N + 1) * sizeof(int32_t));
  int32_t* d_indices = to_device<int32_t>(slurp(dir + "/indices.bin", (size_t)TOTIDX * sizeof(int32_t)), (size_t)TOTIDX * sizeof(int32_t));
  int32_t* d_last = to_device<int32_t>(slurp(dir + "/last.bin", N * sizeof(int32_t)), N * sizeof(int32_t));
  half* d_o = nullptr; CK(cudaMalloc(&d_o, osz));

  // Host indptr copy — DecodePlan/WorkEstimation read it on the CPU.
  std::vector<int32_t> h_indptr(N + 1);
  { auto b = slurp(dir + "/indptr.bin", (N + 1) * sizeof(int32_t)); memcpy(h_indptr.data(), b.data(), b.size()); }

  // Workspaces (sizes match flashinfer/decode.py: float 128MB, int 8MB, pinned 8MB).
  const size_t FLOAT_WS = 128ull << 20, INT_WS = 8ull << 20;
  void *float_buf = nullptr, *int_buf = nullptr, *pinned_int = nullptr;
  CK(cudaMalloc(&float_buf, FLOAT_WS));
  CK(cudaMalloc(&int_buf, INT_WS));
  CK(cudaMallocHost(&pinned_int, INT_WS));

  cudaStream_t stream = 0;

  // paged_kv_t contiguous ctor: (num_heads, page_size, head_dim, batch_size,
  // layout, k_data, v_data, indices, indptr, last_page_len). HND stride_page = HKV*P*D.
  paged_kv_t<half, int32_t> paged_kv((uint32_t)HKV, (uint32_t)P, HEAD_DIM, (uint32_t)N,
                                     QKVLayout::kHND, dk, dv, d_indices, d_indptr, d_last);

  using Variant = DefaultAttention</*mask=*/false, /*sliding=*/false, /*softcap=*/false, /*alibi=*/false>;
  constexpr PosEncodingMode POS = PosEncodingMode::kNone;

  DecodePlanInfo plan_info;
  auto wef = BatchDecodeWithPagedKVCacheWorkEstimationDispatched<GROUP_SIZE, HEAD_DIM, POS, Variant, Params>;
  cudaError_t st = DecodePlan<HEAD_DIM, POS, Variant, Params>(
      float_buf, FLOAT_WS, int_buf, pinned_int, INT_WS, plan_info, h_indptr.data(),
      (uint32_t)N, (uint32_t)HQ, (uint32_t)P, /*enable_cuda_graph=*/false, stream, wef);
  if (st != cudaSuccess) { fprintf(stderr, "DecodePlan failed: %s\n", cudaGetErrorString(st)); return 1; }
  printf("[spike] DecodePlan OK: padded_batch=%ld split_kv=%d\n",
         (long)plan_info.padded_batch_size, (int)plan_info.split_kv);

  Params params{};
  params.q = dq; params.paged_kv = paged_kv; params.o = d_o; params.lse = nullptr;
  params.maybe_alibi_slopes = nullptr; params.logits_soft_cap = 0.0;
  params.sm_scale = scale; params.rope_rcp_scale = 0.0; params.rope_rcp_theta = 0.0;
  params.num_qo_heads = (uint32_t)HQ;
  params.q_stride_n = HQ * (int)HEAD_DIM;  // q [N,HQ,D] contiguous
  params.q_stride_h = (int)HEAD_DIM;
  params.window_left = -1; params.enable_pdl = false; params.partition_kv = false;

  params.request_indices = GetPtrFromBaseOffset<int32_t>(int_buf, plan_info.request_indices_offset);
  params.kv_tile_indices = GetPtrFromBaseOffset<int32_t>(int_buf, plan_info.kv_tile_indices_offset);
  params.o_indptr = GetPtrFromBaseOffset<int32_t>(int_buf, plan_info.o_indptr_offset);
  params.kv_chunk_size_ptr = GetPtrFromBaseOffset<int32_t>(int_buf, plan_info.kv_chunk_size_ptr_offset);
  half* tmp_v = nullptr; float* tmp_s = nullptr;
  if (plan_info.split_kv) {
    tmp_v = GetPtrFromBaseOffset<half>(float_buf, plan_info.v_offset);
    tmp_s = GetPtrFromBaseOffset<float>(float_buf, plan_info.s_offset);
    if (plan_info.enable_cuda_graph)
      params.block_valid_mask = GetPtrFromBaseOffset<bool>(int_buf, plan_info.block_valid_mask_offset);
  }
  params.padded_batch_size = plan_info.padded_batch_size;

  st = BatchDecodeWithPagedKVCacheDispatched<HEAD_DIM, POS, Variant>(params, tmp_v, tmp_s, /*enable_pdl=*/false, stream);
  if (st != cudaSuccess) { fprintf(stderr, "Decode kernel failed: %s\n", cudaGetErrorString(st)); return 1; }
  CK(cudaDeviceSynchronize());
  printf("[spike] decode kernel OK\n");

  std::vector<half> h_out(N * HQ * D);
  CK(cudaMemcpy(h_out.data(), d_o, osz, cudaMemcpyDeviceToHost));
  FILE* of = fopen((dir + "/out_harness.bin").c_str(), "wb");
  fwrite(h_out.data(), sizeof(half), h_out.size(), of);
  fclose(of);
  printf("[spike] wrote %s/out_harness.bin (%zu elems)\n", dir.c_str(), h_out.size());
  return 0;
}
