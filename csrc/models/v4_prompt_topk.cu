// V4 prompt top-k for wide rows: one 1,024-thread block per score row.
// plan
//
// Adapted from SGLang 0.5.23 (Apache-2.0): sglang/kernels/jit/csrc/deepseek_v4/topk_v2.cuh and
// sglang/kernels/jit/include/sgl_kernel/deepseek_v4/topk_impl.cuh (`TopKStreaming`, `handle_tie`,
// `refine_ties`, `radix_tie_select`; those credit vLLM's csrc/persistent_topk.cuh and FlashInfer's topk.cuh).
//
// What one row computes (row b, its first n = min(n_vis[b], Kc) scores visible, k <= 2,048 picks):
//   the k entries with the largest scores, ties to the LOWER entry, -0.0 equal to +0.0; written in
//   ENTRY order as `entry + offset`, or -1 where the picked score is +-inf; `ent` = flat[entry] or -1.
//   That is `tnd.kernels.v4_index_score._topk_entries_chain` with `valid = arange(Kc) < n_vis`, id for
//   id (`topk_entries`' contract). A row with n <= k takes every visible entry, then -1s.
//
// How (two reads of the row, as SGLang's streaming path):
//   pass 1  a 4,096-bin histogram of each score's coarse bin: its fp16 rounding (-0 folded onto +0),
//           12 bits of the order key; NaN in the two end bins by its sign.
//   scan    the bin that holds the k-th largest score.
//   pass 2  an entry in a higher bin is a pick (written at an atomic slot, unordered); an entry in that
//           bin is a tie candidate, staged as (key, entry) with its exact 32-bit order key.
//   ties    the candidates ranked by (key desc, entry asc): warp ranking up to 128 candidates, else a
//           radix select over the 56-bit (key, 2^24 - 1 - entry); more than 2,048 candidates first
//           narrow the bin by key with up to three more reads of the row; more than 2,048 entries of
//           ONE key take the lowest entries by a block scan in entry order.
//   finish  each pick's slot = the picks below it (a bitmap of the row in shared memory, one block
//           scan), then the sentinel and `flat`. Rows wider than 131,072 entries sort (bitonic).
// Changes from SGLang's kernel: the key is TND's (`_order_key`: -0.0 = +0.0, -NaN below -inf, +NaN
// above +inf); pass 2 classifies by the same coarse bin as pass 1 (SGLang compares against fp32 bin
// bounds), so the counts always agree; equal keys break to the lower entry on every path (SGLang's
// radix and refine paths leave them in arrival order); bf16 scores are read in place; the output is in
// entry order with the sentinel and the arena rows.
// The shared device code (order key, histogram, ties, `select_row`, `write_entry_order`) is in
// csrc/models/v4_topk_rows.cuh, which the decode cluster op (csrc/models/v4_decode_topk.cu) also uses.
#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

#include "v4_topk_rows.cuh"

namespace tnd {
namespace {

using namespace v4topk;

template <typename T>
__global__ __launch_bounds__(kBlock, 2) void v4_prompt_topk_kernel(
    const T* __restrict__ score, int64_t stride, const int32_t* __restrict__ n_vis, uint32_t Kc, uint32_t k,
    int64_t offset, const void* __restrict__ flat, int64_t flat_stride, bool flat64, int64_t* __restrict__ sel,
    int64_t* __restrict__ ent) {
    __shared__ Smem s;
    const uint32_t tx = threadIdx.x;
    const int64_t b = blockIdx.x;
    const T* row = score + b * stride;
    const uint32_t n = static_cast<uint32_t>(min(max(n_vis[b], 0), static_cast<int32_t>(Kc)));
    int64_t* sel_row = sel + b * k;
    int64_t* ent_row = ent == nullptr ? nullptr : ent + b * k;
    // `pick`: e is a filled slot's entry (< n). A slot no path filled holds kNoPick and is written -1.
    auto write = [&](uint32_t i, uint32_t e, bool pick) {
        bool keep = pick;
        if (pick) {
            const float v = to_f(row[e]);
            keep = !isinf(v);                              // -1 where the picked score is +-inf
        }
        sel_row[i] = keep ? static_cast<int64_t>(e) + offset : -1;
        if (ent_row != nullptr) {
            int64_t r = -1;
            if (keep)
                r = flat64 ? static_cast<const int64_t*>(flat)[e * flat_stride]
                           : static_cast<int64_t>(static_cast<const int32_t*>(flat)[e * flat_stride]);
            ent_row[i] = r;
        }
    };
    if (n <= k) {                                          // every visible entry, then the -inf picks
        for (uint32_t i = tx; i < k; i += kBlock) write(i, i, i < n);
        return;
    }
    select_row(row, n, k, &s);
    write_entry_order(&s, n, k, write);
}

}  // namespace

// score [B, >= Kc] fp32 or bf16 (unit column stride, any row stride), n_vis [B] int32 (each row's
// visible count), sel [B, k] int64 out, flat [>= Kc] int32/int64 arena rows (optional), ent [B, k] int64
// out (with flat). k = sel.size(1) <= 2,048; Kc = score.size(1) < 2^24.
void v4_prompt_topk(torch::Tensor score, torch::Tensor n_vis, int64_t offset, std::optional<torch::Tensor> flat,
                    torch::Tensor sel, std::optional<torch::Tensor> ent) {
    TORCH_CHECK(score.is_cuda() && score.dim() == 2 && score.stride(1) == 1,
                "v4_prompt_topk: score must be a CUDA [B, Kc] tensor with unit column stride");
    TORCH_CHECK(score.scalar_type() == at::kFloat || score.scalar_type() == at::kBFloat16,
                "v4_prompt_topk: score must be fp32 or bf16");
    const int64_t B = score.size(0), Kc = score.size(1);
    TORCH_CHECK(Kc < (int64_t{1} << kIdxBits), "v4_prompt_topk: rows wider than 2^24 entries");
    TORCH_CHECK(n_vis.scalar_type() == at::kInt && n_vis.is_contiguous() && n_vis.numel() == B,
                "v4_prompt_topk: n_vis must be a contiguous int32 [B]");
    TORCH_CHECK(sel.scalar_type() == at::kLong && sel.is_contiguous() && sel.dim() == 2 && sel.size(0) == B,
                "v4_prompt_topk: sel must be a contiguous int64 [B, k]");
    const int64_t k = sel.size(1);
    TORCH_CHECK(k >= 1 && k <= kMaxK && k <= Kc, "v4_prompt_topk: 1 <= k <= min(2048, Kc), got k=", k);
    const void* fp = nullptr;
    int64_t fs = 0;
    bool f64 = false;
    int64_t* ep = nullptr;
    if (flat.has_value()) {
        TORCH_CHECK(ent.has_value(), "v4_prompt_topk: flat needs ent");
        TORCH_CHECK(flat->dim() == 1 && flat->size(0) >= Kc &&
                        (flat->scalar_type() == at::kInt || flat->scalar_type() == at::kLong),
                    "v4_prompt_topk: flat must be int32/int64 [>= Kc]");
        TORCH_CHECK(ent->scalar_type() == at::kLong && ent->is_contiguous() && ent->sizes() == sel.sizes(),
                    "v4_prompt_topk: ent must be a contiguous int64 like sel");
        fp = flat->data_ptr();
        fs = flat->stride(0);
        f64 = flat->scalar_type() == at::kLong;
        ep = ent->data_ptr<int64_t>();
    }
    if (B == 0) return;
    auto st = at::cuda::getCurrentCUDAStream();
    if (score.scalar_type() == at::kFloat)
        v4_prompt_topk_kernel<float><<<B, kBlock, 0, st>>>(
            score.data_ptr<float>(), score.stride(0), n_vis.data_ptr<int32_t>(), Kc, k, offset, fp, fs, f64,
            sel.data_ptr<int64_t>(), ep);
    else
        v4_prompt_topk_kernel<__nv_bfloat16><<<B, kBlock, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(score.data_ptr()), score.stride(0), n_vis.data_ptr<int32_t>(),
            Kc, k, offset, fp, fs, f64, sel.data_ptr<int64_t>(), ep);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace tnd

#ifdef TND_V4_TOPK_PROTO
#define TND_V4_TOPK_NS tnd_v4_topk_proto
#else
#define TND_V4_TOPK_NS tnd_paged
#endif
#define TND_V4_TOPK_FRAG(ns, m) TORCH_LIBRARY_FRAGMENT(ns, m)
#define TND_V4_TOPK_IMPL(ns, k, m) TORCH_LIBRARY_IMPL(ns, k, m)
TND_V4_TOPK_FRAG(TND_V4_TOPK_NS, m) {
    m.def("v4_prompt_topk(Tensor score, Tensor n_vis, int offset, Tensor? flat, Tensor(a!) sel, "
          "Tensor(b!)? ent) -> ()");
}
TND_V4_TOPK_IMPL(TND_V4_TOPK_NS, CUDA, m) { m.impl("v4_prompt_topk", &tnd::v4_prompt_topk); }
