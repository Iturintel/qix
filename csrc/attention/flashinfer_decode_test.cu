// Phase-1 verification: drive the REUSABLE tnd::flashinfer_paged_decode
// entry against the parity-ref inputs, write out_harness.bin. Same inputs/compare
// as the Phase-0 spike, but through the shipping function (built against a VENDORED
// CCCL, not flashinfer-python's bundled copy). Torch-free.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "csrc/attention/flashinfer_decode.h"

#define CK(x)                                                                   \
  do {                                                                          \
    cudaError_t _e = (x);                                                       \
    if (_e != cudaSuccess) { fprintf(stderr, "CUDA %s:%d %s\n", __FILE__,       \
        __LINE__, cudaGetErrorString(_e)); return 1; }                         \
  } while (0)

static std::vector<char> slurp(const std::string& p, size_t bytes) {
  FILE* f = fopen(p.c_str(), "rb");
  if (!f) { fprintf(stderr, "open %s\n", p.c_str()); exit(1); }
  std::vector<char> b(bytes);
  if (fread(b.data(), 1, bytes, f) != bytes) { fprintf(stderr, "short %s\n", p.c_str()); exit(1); }
  fclose(f); return b;
}
template <typename T> static T* dev(const std::vector<char>& h, size_t bytes) {
  T* d = nullptr; cudaMalloc(&d, bytes); cudaMemcpy(d, h.data(), bytes, cudaMemcpyHostToDevice); return d;
}

int main(int argc, char** argv) {
  std::string dir = argc > 1 ? argv[1] : "/tmp/fi_parity";
  int N, HQ, HKV, D, P, NB, TOTIDX; double scale;
  FILE* f = fopen((dir + "/dims.txt").c_str(), "r");
  if (!f || fscanf(f, "%d %d %d %d %d %d %d %lf", &N, &HQ, &HKV, &D, &P, &NB, &TOTIDX, &scale) != 8) {
    fprintf(stderr, "bad dims.txt\n"); return 1;
  }
  fclose(f);
  printf("[test] N=%d HQ=%d HKV=%d D=%d P=%d NB=%d TOTIDX=%d scale=%.6f\n", N, HQ, HKV, D, P, NB, TOTIDX, scale);

  size_t qsz = (size_t)N * HQ * D * sizeof(half), ksz = (size_t)NB * HKV * P * D * sizeof(half);
  half* dq = dev<half>(slurp(dir + "/q.bin", qsz), qsz);
  half* dk = dev<half>(slurp(dir + "/k.bin", ksz), ksz);
  half* dv = dev<half>(slurp(dir + "/v.bin", ksz), ksz);
  int32_t* d_indptr = dev<int32_t>(slurp(dir + "/indptr.bin", (N + 1) * 4), (N + 1) * 4);
  int32_t* d_indices = dev<int32_t>(slurp(dir + "/indices.bin", (size_t)TOTIDX * 4), (size_t)TOTIDX * 4);
  int32_t* d_last = dev<int32_t>(slurp(dir + "/last.bin", N * 4), N * 4);
  half* d_o = nullptr; CK(cudaMalloc(&d_o, qsz));
  std::vector<int32_t> h_indptr(N + 1);
  { auto b = slurp(dir + "/indptr.bin", (N + 1) * 4); memcpy(h_indptr.data(), b.data(), b.size()); }

  tnd::FiDecodeWorkspace ws;
  if (tnd::fi_decode_workspace_create(ws) != 0) { fprintf(stderr, "ws create failed\n"); return 1; }

  int rc = tnd::flashinfer_paged_decode(
      D, tnd::FiDtype::kF16, dq, dk, dv, d_o, d_indptr, d_indices, d_last, h_indptr.data(),
      N, HQ, HKV, P, HQ * D, D, scale, ws, /*stream=*/0);
  if (rc != 0) { fprintf(stderr, "flashinfer_paged_decode rc=%d (%s)\n", rc, cudaGetErrorString((cudaError_t)rc)); return 1; }
  CK(cudaDeviceSynchronize());
  printf("[test] tnd::flashinfer_paged_decode OK\n");

  std::vector<half> out(N * HQ * D);
  CK(cudaMemcpy(out.data(), d_o, qsz, cudaMemcpyDeviceToHost));
  FILE* of = fopen((dir + "/out_harness.bin").c_str(), "wb");
  fwrite(out.data(), sizeof(half), out.size(), of); fclose(of);
  printf("[test] wrote out_harness.bin (%zu elems)\n", out.size());
  tnd::fi_decode_workspace_destroy(ws);
  return 0;
}
