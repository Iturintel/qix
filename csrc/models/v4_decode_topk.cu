// V4 decode top-k for wide lanes: one thread-block cluster per score row, one launch per layer.
// plan: (row G3)
//
// Design from SGLang 0.5.23 (Apache-2.0): `topk_small_batch_cluster_kernel` and `TopKCluster` in
// sglang/kernels/jit/csrc/deepseek_v4/topk_v2.cuh and sglang/kernels/jit/include/sgl_kernel/deepseek_v4/
// topk_impl.cuh (those credit vLLM's csrc/persistent_topk.cuh and FlashInfer's topk.cuh).
//
// What one row computes (row b, its first n = min(n_vis[b], Kc) scores visible, k <= 2,048 picks): the
// k entries with the largest scores, ties to the LOWER entry, -0.0 equal to +0.0 (`order_key`); written
// in ENTRY order as int32 flat ids into the attention arena, bt[b, e * ratio / block_size] * epb +
// e % epb, or -1 where the picked score is +-inf or the block is past the table. A row with n <= k takes
// every visible entry, then -1s. That is `tnd.kernels.v4_index_score.topk_flat_wide` (FlashInfer's
// radix top-k, `.long()`, `_order_flat_kernel`: three launches) id for id, in one launch.
//
// How. A cluster of C CTAs (1,024 threads each) shares one row; rank r owns the r-th of C equal,
// 16-entry-aligned parts of [0, n).
//   pass 1   each rank: a 4,096-bin histogram of its part's coarse bins (`coarse_bin_fast`).
//   merge    the peers add their non-zero bins into rank 0's histogram through distributed shared
//            memory (DSMEM); rank 0 finds the bin of the k-th largest score (`find_bin`).
//   pass 2   each rank reads its part again (from L2): an entry above that bin is a pick, an entry in
//            it a tie candidate with its exact 32-bit key. Rank 0 appends to its own arrays; a peer
//            stages its own, reserves a range in rank 0's with one atomic, and copies.
//   finish   rank 0 ranks the tie candidates (`handle_tie`) and writes the k picks in entry order
//            (`write_entry_order`).
// Two cases leave the cluster path: a row holding a NaN (the coarse bins of a NaN need the exact
// recount) and a threshold bin of more than 2,048 entries (the refine reads). Rank 0 then selects the
// whole row alone with the prompt op's `select_row`, which handles both; the result is the same.
// Changes from SGLang's kernel: TND's order key and tie rule on every path (SGLang caps the tie
// candidates at 2,048 and drops the rest); pass 2 classifies by the same coarse bin as pass 1 (SGLang
// compares against fp32 bin bounds), so the counts always agree; bf16 scores are read in place; the
// visible count comes from `n_vis`, so no masking pass runs before it; the output is in entry order
// with the sentinel, mapped through the block table.
//
// Cluster size C (the host picks it, `tnd.kernels.v4_index_score.decode_topk_cluster`): about one CTA
// per 12,288 entries of the lane, at most 8, and fewer when the rows outnumber the clusters of that
// size the device runs at once (`v4_decode_topk_clusters`). C = 1 is one CTA per row, the prompt op's
// shape. 16 is allowed (non-portable; the device must hold one). PDL: the kernel's first global read follows `griddepcontrol.wait`; launched with
// the programmatic-serialization attribute when `pdl` is true. Needs sm_90+ (clusters, DSMEM,
// griddepcontrol); on older targets the kernel body is empty and the host refuses the call.
#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <mutex>

#include "v4_topk_rows.cuh"

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
#include <cooperative_groups.h>
#define TND_V4_CLUSTER_BODY 1
#endif

namespace tnd {
namespace {

using namespace v4topk;

constexpr uint32_t kMaxCluster = 16;

// Rank 0's `s` is the row's: the merged histogram, then every pick and tie candidate. A peer's `s` holds
// its own histogram, then stages its picks (`s.out`) and tie candidates (`s.u.t.ties`).
struct ClusterSmem {
    Smem s;
    uint32_t fallback;            // rank 0: 1 when rank 0 selects the row alone (`select_row`)
    uint32_t tie_lo;              // rank 0: the lowest coarse bin of the tie candidates
    uint32_t local_gt, local_eq;  // a peer: its pass-2 picks and tie candidates
    uint32_t start_gt, start_eq;  // a peer: where they go in rank 0's arrays
};

#ifdef TND_V4_CLUSTER_BODY
__device__ __forceinline__ void cluster_arrive_release() {
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
}
__device__ __forceinline__ void cluster_arrive_relaxed() {
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
}
__device__ __forceinline__ void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
#endif

// grid (B, C), cluster (1, C, 1), kBlock threads. score [B, >= Kc] (row stride `stride`), n_vis [B] int32
// or int64 (`nv64`, element stride `nv_stride`; null: every row sees Kc), bt [B, n_cols] (row stride
// `bt_stride`) int32 or int64, out [B, k] int32 (row stride `out_stride`).
template <typename T, typename BT>
__global__ __launch_bounds__(kBlock, 1) void v4_decode_topk_kernel(
    const T* __restrict__ score, int64_t stride, const void* __restrict__ n_vis, int64_t nv_stride, bool nv64,
    uint32_t Kc, uint32_t k,
    const BT* __restrict__ bt, int64_t bt_stride, uint32_t n_cols, uint32_t ratio, uint32_t block_size,
    uint32_t epb, int32_t* __restrict__ out, int64_t out_stride) {
#ifdef TND_V4_CLUSTER_BODY
    namespace cg = cooperative_groups;
    __shared__ ClusterSmem cs;
    Smem* s = &cs.s;
    const cg::cluster_group cluster = cg::this_cluster();
    const uint32_t C = cluster.num_blocks();
    const uint32_t rank = cluster.block_rank();
    const uint32_t tx = threadIdx.x;
    const int64_t b = blockIdx.x;
#pragma unroll
    for (uint32_t i = 0; i < kHistItems; ++i) s->u.hist[tx * kHistItems + i] = 0;
    if (tx == 0) {
        s->count_gt = s->count_eq = 0;
        cs.local_gt = cs.local_eq = 0;
    }
    __syncthreads();
    // bar-0: rank 0's zeroed histogram and counters are visible to the peers that add into them
    if (rank == 0) cluster_arrive_release(); else cluster_arrive_relaxed();
    pdl_wait();                                            // before the first global read
    const T* row = score + b * stride;
    int64_t nv = Kc;
    if (n_vis != nullptr)
        nv = nv64 ? static_cast<const int64_t*>(n_vis)[b * nv_stride]
                  : static_cast<int64_t>(static_cast<const int32_t*>(n_vis)[b * nv_stride]);
    const uint32_t n = static_cast<uint32_t>(min(max(nv, int64_t{0}), static_cast<int64_t>(Kc)));
    int32_t* out_row = out + b * out_stride;
    const BT* bt_row = bt + b * bt_stride;
    // `pick`: e is a picked entry (< n). Not a pick, or an infinite score, or a block past the table: -1.
    auto write = [&](uint32_t i, uint32_t e, bool pick) {
        int32_t v = -1;
        if (pick) {
            const uint64_t bi = static_cast<uint64_t>(e) * ratio / block_size;
            if (!isinf(to_f(row[e])) && bi < n_cols)
                v = static_cast<int32_t>(static_cast<int64_t>(bt_row[bi]) * epb + e % epb);
        }
        out_row[i] = v;
    };
    if (n <= k) {                                          // every visible entry, then the -inf picks
        cluster_wait();                                    // bar-0
        if (rank == 0)
            for (uint32_t i = tx; i < k; i += kBlock) write(i, i, i < n);
        return;
    }
    // this rank's part [lo, hi) of the row
    const uint32_t part = ((n + C - 1) / C + 15u) & ~15u;
    const uint32_t lo = min(n, rank * part), hi = min(n, lo + part);
    auto each = [&](auto&& fn) { for_each(row + lo, hi - lo, [&](float x, uint32_t e) { fn(x, lo + e); }); };
    each([&](float x, uint32_t) { atomicAdd(&s->u.hist[coarse_bin_fast(x)], 1u); });
    cluster_wait();                                        // bar-0
    __syncthreads();                                       // this rank's histogram is complete
    ClusterSmem* c0 = cluster.map_shared_rank(&cs, 0);
    if (rank != 0) {
#pragma unroll
        for (uint32_t i = 0; i < kHistItems; ++i) {
            const uint32_t bin = tx * kHistItems + i;
            const uint32_t c = s->u.hist[bin];
            if (c != 0) atomicAdd(&c0->s.u.hist[bin], c);
        }
        cluster_arrive_release();                          // bar-1: the peers' counts are in rank 0's
    } else {
        cluster_arrive_relaxed();
    }
    cluster_wait();                                        // bar-1
    if (rank == 0) {
        const bool has_nan = s->u.hist[kNaNBin] != 0;       // the same answer in every thread
        __syncthreads();
        if (!has_nan && tx == 0) {                         // -0 rounders share +0's bin
            s->u.hist[kZeroBin] += s->u.hist[kNegZeroBin];
            s->u.hist[kNegZeroBin] = 0;
        }
        __syncthreads();
        if (!has_nan) find_bin<kHistItems>(s->u.hist, n, k, s->warp_sum, &s->thr, &s->thr_above, &s->thr_equal);
        if (tx == 0) {
            cs.fallback = has_nan || s->thr_equal > kMaxTie;
            cs.tie_lo = s->thr == kZeroBin ? kNegZeroBin : s->thr;
        }
        for (uint32_t i = tx; i < k; i += kBlock) s->out[i] = kNoPick;
        __syncthreads();
        cluster_arrive_release();                          // bar-2: thr, tie_lo, fallback published
    } else {
        cluster_arrive_relaxed();
    }
    cluster_wait();                                        // bar-2
    const bool fallback = c0->fallback;
    if (!fallback) {
        const uint32_t thr = c0->s.thr, tie_lo = c0->tie_lo;
        uint32_t* gt = rank == 0 ? &s->count_gt : &cs.local_gt;
        uint32_t* eq = rank == 0 ? &s->count_eq : &cs.local_eq;
        // the counts equal pass 1's, so `gt` stays below k and `eq` at most kMaxTie on every rank
        each([&](float x, uint32_t e) {
            const uint32_t bin = coarse_bin_fast(x);
            if (bin > thr) {
                s->out[atomicAdd(gt, 1u)] = e;
            } else if (bin >= tie_lo) {
                s->u.t.ties[atomicAdd(eq, 1u)] = Tie{order_key(x), e};
            }
        });
        __syncthreads();
        if (rank != 0) {
            if (tx == 0) {
                cs.start_gt = atomicAdd(&c0->s.count_gt, cs.local_gt);
                cs.start_eq = atomicAdd(&c0->s.count_eq, cs.local_eq);
            }
            __syncthreads();
            const uint32_t ng = cs.local_gt, ne = cs.local_eq, sg = cs.start_gt, se = cs.start_eq;
            for (uint32_t t = tx; t < ng; t += kBlock) c0->s.out[sg + t] = s->out[t];
            for (uint32_t t = tx; t < ne; t += kBlock) c0->s.u.t.ties[se + t] = s->u.t.ties[t];
        }
    }
    // bar-3: every pick and tie candidate is in rank 0's arrays; no CTA touches another's memory after it
    if (rank != 0) cluster_arrive_release(); else cluster_arrive_relaxed();
    cluster_wait();
    if (rank != 0) return;
    if (fallback) {
        select_row(row, n, k, s);
    } else {
        const uint32_t g = s->count_gt, e = s->count_eq;
        handle_tie(s->u.t.ties, s->out, g, e, k - min(g, k), &s->u.t.th);
        __syncthreads();
    }
    write_entry_order(s, n, k, write);
#endif
}

template <typename T, typename BT>
void launch(const torch::Tensor& score, const std::optional<torch::Tensor>& n_vis, const torch::Tensor& bt, int64_t ratio,
            int64_t block_size, int64_t epb, torch::Tensor& out, int64_t C, bool pdl, cudaStream_t st) {
    auto* kern = &v4_decode_topk_kernel<T, BT>;
    if (C > 8) {
        static std::once_flag once;
        std::call_once(once, [&] {
            C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
        });
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(static_cast<unsigned>(score.size(0)), static_cast<unsigned>(C), 1);
    cfg.blockDim = dim3(kBlock, 1, 1);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = st;
    cudaLaunchAttribute attr[2];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 1;
    attr[0].val.clusterDim.y = static_cast<unsigned>(C);
    attr[0].val.clusterDim.z = 1;
    attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[1].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = pdl ? 2 : 1;
    const T* sp = reinterpret_cast<const T*>(score.data_ptr());
    const void* nv = n_vis.has_value() ? n_vis->data_ptr() : nullptr;
    const int64_t nvs = n_vis.has_value() ? n_vis->stride(0) : 0;
    const bool nv64 = n_vis.has_value() && n_vis->scalar_type() == at::kLong;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, sp, static_cast<int64_t>(score.stride(0)), nv, nvs, nv64,
                                      static_cast<uint32_t>(score.size(1)),
                                      static_cast<uint32_t>(out.size(1)), bt.data_ptr<BT>(),
                                      static_cast<int64_t>(bt.stride(0)), static_cast<uint32_t>(bt.size(1)),
                                      static_cast<uint32_t>(ratio), static_cast<uint32_t>(block_size),
                                      static_cast<uint32_t>(epb), out.data_ptr<int32_t>(),
                                      static_cast<int64_t>(out.stride(0))));
}

// How many clusters of C CTAs of this kernel the device runs at once (cudaOccupancyMaxActiveClusters;
// 0 when a cluster of C does not fit). A cluster's CTAs sit in one GPC, so a B200 holds fewer clusters
// of 8 or 16 than its 148 SMs suggest.
int64_t active_clusters(int64_t C) {
    auto* kern = &v4_decode_topk_kernel<float, int32_t>;
    if (C > 8 && cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(1, static_cast<unsigned>(C), 1);
    cfg.blockDim = dim3(kBlock, 1, 1);
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 1;
    attr[0].val.clusterDim.y = static_cast<unsigned>(C);
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    int clusters = 0;
    if (cudaOccupancyMaxActiveClusters(&clusters, kern, &cfg) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    return clusters;
}

}  // namespace

// How many clusters of C CTAs (a power of two in [1, 16]) the device of `like` runs at once: 0 below
// sm_90 or when a cluster of C does not fit; for C = 1, the SM count.
int64_t v4_decode_topk_clusters(torch::Tensor like, int64_t C) {
    TORCH_CHECK(like.is_cuda(), "v4_decode_topk_clusters: a CUDA tensor names the device");
    TORCH_CHECK(C >= 1 && C <= kMaxCluster && (C & (C - 1)) == 0,
                "v4_decode_topk_clusters: C must be a power of two in [1, 16], got ", C);
    const c10::cuda::CUDAGuard guard(like.device());
    const int dev = like.get_device();
    int major = 0, sms = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    if (major < 9) return 0;
    return C == 1 ? sms : active_clusters(C);
}

// score [B, >= Kc] fp32 or bf16 (unit column stride, any row stride), n_vis [B] int32 or int64, any stride
// (each row's visible count; None: Kc), bt [B, n_cols] int32 or int64 (unit column stride), out [B, k] int32 (unit column stride), k <=
// min(2048, Kc), Kc < 2^24. cluster: the CTAs per row, a power of two in [1, 16] that
// `v4_decode_topk_clusters` says the device holds. pdl: launch with programmatic stream serialization.
void v4_decode_topk(torch::Tensor score, std::optional<torch::Tensor> n_vis, torch::Tensor bt, int64_t ratio,
                    int64_t block_size, int64_t epb, torch::Tensor out, int64_t cluster, bool pdl) {
    TORCH_CHECK(score.is_cuda() && score.dim() == 2 && score.stride(1) == 1,
                "v4_decode_topk: score must be a CUDA [B, Kc] tensor with unit column stride");
    TORCH_CHECK(score.scalar_type() == at::kFloat || score.scalar_type() == at::kBFloat16,
                "v4_decode_topk: score must be fp32 or bf16");
    const int64_t B = score.size(0), Kc = score.size(1);
    TORCH_CHECK(Kc < (int64_t{1} << kIdxBits), "v4_decode_topk: rows wider than 2^24 entries");
    TORCH_CHECK(!n_vis.has_value() ||
                    (n_vis->dim() == 1 && n_vis->size(0) == B &&
                     (n_vis->scalar_type() == at::kInt || n_vis->scalar_type() == at::kLong) &&
                     n_vis->device() == score.device()),
                "v4_decode_topk: n_vis must be an int32/int64 [B] on the score's device");
    TORCH_CHECK(bt.dim() == 2 && bt.size(0) == B && bt.stride(1) == 1 &&
                    (bt.scalar_type() == at::kInt || bt.scalar_type() == at::kLong),
                "v4_decode_topk: bt must be an int32/int64 [B, n_cols] with unit column stride");
    TORCH_CHECK(out.scalar_type() == at::kInt && out.dim() == 2 && out.size(0) == B && out.stride(1) == 1,
                "v4_decode_topk: out must be an int32 [B, k] with unit column stride");
    const int64_t k = out.size(1);
    TORCH_CHECK(k >= 1 && k <= kMaxK && k <= Kc, "v4_decode_topk: 1 <= k <= min(2048, Kc), got k=", k);
    TORCH_CHECK(cluster >= 1 && cluster <= kMaxCluster && (cluster & (cluster - 1)) == 0,
                "v4_decode_topk: cluster must be a power of two in [1, 16], got ", cluster);
    TORCH_CHECK(ratio >= 1 && block_size >= 1 && epb >= 1, "v4_decode_topk: ratio, block_size, epb >= 1");
    TORCH_CHECK(score.device() == bt.device() &&
                    score.device() == out.device(),
                "v4_decode_topk: every tensor on one device");
    if (B == 0) return;
    const c10::cuda::CUDAGuard guard(score.device());
    int major = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, score.get_device()));
    TORCH_CHECK(major >= 9, "v4_decode_topk: needs sm_90+ (thread-block clusters)");
    auto st = at::cuda::getCurrentCUDAStream();
    const bool f32 = score.scalar_type() == at::kFloat, b32 = bt.scalar_type() == at::kInt;
    if (f32 && b32) launch<float, int32_t>(score, n_vis, bt, ratio, block_size, epb, out, cluster, pdl, st);
    else if (f32) launch<float, int64_t>(score, n_vis, bt, ratio, block_size, epb, out, cluster, pdl, st);
    else if (b32) launch<__nv_bfloat16, int32_t>(score, n_vis, bt, ratio, block_size, epb, out, cluster, pdl, st);
    else launch<__nv_bfloat16, int64_t>(score, n_vis, bt, ratio, block_size, epb, out, cluster, pdl, st);
}

}  // namespace tnd

#ifdef TND_V4_TOPK_PROTO
#define TND_V4_DTOPK_NS tnd_v4_topk_proto
#else
#define TND_V4_DTOPK_NS tnd_paged
#endif
#define TND_V4_DTOPK_FRAG(ns, m) TORCH_LIBRARY_FRAGMENT(ns, m)
#define TND_V4_DTOPK_IMPL(ns, k, m) TORCH_LIBRARY_IMPL(ns, k, m)
TND_V4_DTOPK_FRAG(TND_V4_DTOPK_NS, m) {
    m.def("v4_decode_topk(Tensor score, Tensor? n_vis, Tensor bt, int ratio, int block_size, int epb, "
          "Tensor(a!) out, int cluster, bool pdl) -> ()");
    m.def("v4_decode_topk_clusters(Tensor like, int C) -> int");
}
TND_V4_DTOPK_IMPL(TND_V4_DTOPK_NS, CUDA, m) {
    m.impl("v4_decode_topk", &tnd::v4_decode_topk);
    m.impl("v4_decode_topk_clusters", &tnd::v4_decode_topk_clusters);
}
