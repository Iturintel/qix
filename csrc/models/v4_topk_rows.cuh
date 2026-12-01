// Shared device code of the V4 indexer top-k ops: the order key, the coarse histogram, the tie
// handling, one block's selection of a row, and the entry-order write.
// plan: (the one-block-per-row prompt op
// csrc/models/v4_prompt_topk.cu) and (the cluster
// decode op, csrc/models/v4_decode_topk.cu).
//
// Adapted from SGLang 0.5.23 (Apache-2.0): sglang/kernels/jit/csrc/deepseek_v4/topk_v2.cuh and
// sglang/kernels/jit/include/sgl_kernel/deepseek_v4/topk_impl.cuh (`TopKStreaming`, `handle_tie`,
// `refine_ties`, `radix_tie_select`; those credit vLLM's csrc/persistent_topk.cuh and FlashInfer's topk.cuh).
// What each function computes and how is described where it is defined; the contract both ops share:
// the k entries with the largest scores, ties to the LOWER entry, -0.0 equal to +0.0, NaN ordered by
// `order_key`.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace tnd {
namespace v4topk {
namespace {   // internal linkage: each op's translation unit has its own copy


constexpr uint32_t kBlock = 1024;
constexpr uint32_t kWarps = kBlock / 32;
constexpr uint32_t kMaxK = 2048;          // picks per row
constexpr uint32_t kMaxTie = 2048;        // tie candidates staged at once
constexpr uint32_t kHistBits = 12;
constexpr uint32_t kHist = 1u << kHistBits;
constexpr uint32_t kHistItems = kHist / kBlock;
constexpr uint32_t kRefineBits = 12;
constexpr uint32_t kRefine = 1u << kRefineBits;
constexpr uint32_t kRefineItems = kRefine / kBlock;
constexpr uint32_t kRadix = 256;
constexpr uint32_t kIdxBits = 24;         // entries per row < 2^24
constexpr uint32_t kIdxMask = (1u << kIdxBits) - 1u;
constexpr uint32_t kNoPick = 0xFFFFFFFFu;  // an `out` slot no path has filled: sorts last, written -1

struct Tie {
    uint32_t key;
    uint32_t idx;
};

struct TieSmem {
    uint32_t counter;
    uint32_t counter_final;
    uint32_t m_bin, m_above, m_equal;
    uint32_t warp_sum[kWarps];
    uint32_t hist[2][kRadix];
};

struct Smem {
    uint32_t count_gt;
    uint32_t count_eq;
    uint32_t thr;                                  // the bin of the k-th largest score
    uint32_t thr_above, thr_equal;
    uint32_t warp_sum[kWarps];
    union {
        uint32_t hist[kHist];                      // pass 1; dead once `thr` is published
        struct {
            union {
                Tie ties[kMaxTie];
                uint32_t refine_hist[kRefine];     // refine: re-stages the ties after it
            };
            TieSmem th;
        } t;
    } u;
    uint32_t out[kMaxK];                           // the picks' entries, in no order
    uint32_t prefix[kBlock];                       // finish: picks before each thread's bitmap words
};

// TND's order key (`_order_key`, `tnd.dsa_index.low_index_key`'s high word with the sign bit flipped):
// unsigned order = score order, -0.0 folded onto +0.0, a -NaN below -inf, a +NaN above +inf.
__device__ __forceinline__ uint32_t order_key(float x) {
    uint32_t b = __float_as_uint(x);
    b = (b == 0x80000000u) ? 0u : b;
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// 12-bit coarse bin, monotone in `order_key`: the fp16 rounding's ordered bits, -0 folded onto +0 (so
// every score that rounds to a zero shares +0's bin). The conversion makes every NaN +NaN (0x7FFF, the
// last bin; checked on a B200); a -NaN is put in bin 0. fp16's NaN codes own bins 0..62 and 4,033..
// 4,095, so no number shares a NaN's bin. The refine reads and rows holding a NaN use it.
__device__ __forceinline__ uint32_t coarse_bin(float x) {
    const uint32_t h0 = __half_as_ushort(__float2half_rn(x));
    const uint32_t h = (h0 == 0x8000u) ? 0u : h0;
    const uint32_t bin = ((h & 0x8000u) ? (~h & 0xFFFFu) : (h | 0x8000u)) >> (16 - kHistBits);
    return __float_as_uint(x) > 0xFF800000u ? 0u : bin;
}

constexpr uint32_t kNegZeroBin = 0x7FFu;   // `coarse_bin_fast` of a score that rounds to fp16 -0
constexpr uint32_t kZeroBin = 0x800u;      // +0's bin
constexpr uint32_t kNaNBin = kHist - 1u;   // every NaN's `coarse_bin_fast`

// The hot loops' bin (SGLang's `extract_coarse_bin`): `coarse_bin` without its two selects. It differs
// only where `coarse_bin` folds: a score that rounds to fp16 -0 lands in kNegZeroBin (merged into
// kZeroBin once, on the histogram), and every NaN in kNaNBin (a row with one re-counts on `coarse_bin`).
// The two selects in both passes cost 154 against 118 us at 1,820 x 36,864 (B200).
__device__ __forceinline__ uint32_t coarse_bin_fast(float x) {
    const uint32_t b = static_cast<uint32_t>(__half_as_ushort(__float2half_rn(x))) << 16;
    const uint32_t s = static_cast<uint32_t>(static_cast<int32_t>(b) >> 31);
    return (b ^ (s | 0x80000000u)) >> (32 - kHistBits);
}

__device__ __forceinline__ uint32_t warp_inclusive_sum(uint32_t v, uint32_t lane) {
#pragma unroll
    for (uint32_t o = 1; o < 32; o <<= 1) {
        const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, v, o);
        if (lane >= o) v += n;
    }
    return v;
}

__device__ __forceinline__ uint32_t warp_reduce_sum(uint32_t v) {
#pragma unroll
    for (uint32_t o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    return v;
}

__device__ __forceinline__ uint32_t warp_count(bool p) { return __popc(__ballot_sync(0xFFFFFFFFu, p)); }

template <typename T> __device__ __forceinline__ float to_f(T v);
template <> __device__ __forceinline__ float to_f<float>(float v) { return v; }
template <> __device__ __forceinline__ float to_f<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }

// fn(score, entry) for every entry of [0, n), each once: 16-byte loads strided over the block with the
// next vector in flight, a scalar head up to the first 16-byte boundary and a scalar tail.
template <typename T, typename F>
__device__ __forceinline__ void for_each(const T* __restrict__ row, uint32_t n, F&& fn) {
    constexpr uint32_t V = 16 / sizeof(T);
    const uint32_t tx = threadIdx.x;
    const uint32_t mis = static_cast<uint32_t>((reinterpret_cast<uintptr_t>(row) / sizeof(T)) % V);
    const uint32_t head = mis ? min(n, V - mis) : 0u;
    if (tx < head) fn(to_f(row[tx]), tx);
    const uint4* body = reinterpret_cast<const uint4*>(row + head);
    const uint32_t nvec = (n - head) / V;
    uint32_t vi = tx;
    if (vi < nvec) {
        uint4 next = __ldg(body + vi);
#pragma unroll 1
        do {
            const uint4 cur = next;
            const uint32_t base = head + vi * V;
            vi += kBlock;
            if (vi < nvec) next = __ldg(body + vi);
            const uint32_t w[4] = {cur.x, cur.y, cur.z, cur.w};
            if constexpr (sizeof(T) == 4) {
#pragma unroll
                for (uint32_t j = 0; j < 4; ++j) fn(__uint_as_float(w[j]), base + j);
            } else {
#pragma unroll
                for (uint32_t j = 0; j < 4; ++j) {
                    fn(__uint_as_float(w[j] << 16), base + 2 * j);
                    fn(__uint_as_float(w[j] & 0xFFFF0000u), base + 2 * j + 1);
                }
            }
        } while (vi < nvec);
    }
    const uint32_t t0 = head + nvec * V;
    if (t0 + tx < n) fn(to_f(row[t0 + tx]), t0 + tx);
}

// The bin of `hist` (kItems contiguous bins per thread, ascending) holding the element `rank` places
// from the bottom: published as (bin, elements in higher bins, elements in the bin). Ends with a barrier.
template <uint32_t kItems>
__device__ __forceinline__ void find_bin(const uint32_t* hist, uint32_t total, uint32_t remain,
                                         uint32_t* warp_sum, uint32_t* m_bin, uint32_t* m_above,
                                         uint32_t* m_equal) {
    const uint32_t tx = threadIdx.x, lane = tx % 32, warp = tx / 32;
    uint32_t c[kItems];
    uint32_t local = 0;
#pragma unroll
    for (uint32_t i = 0; i < kItems; ++i) {
        c[i] = hist[tx * kItems + i];
        local += c[i];
    }
    const uint32_t inc = warp_inclusive_sum(local, lane);
    if (lane == 31) warp_sum[warp] = inc;
    __syncthreads();
    uint32_t prefix = warp_reduce_sum(lane < warp ? warp_sum[lane] : 0u) + inc - local;
#pragma unroll
    for (uint32_t i = 0; i < kItems; ++i) {
        prefix += c[i];
        const uint32_t above = total - prefix;            // elements in bins above this one
        if (above < remain && above + c[i] >= remain) {   // exactly one bin
            *m_bin = tx * kItems + i;
            *m_above = above;
            *m_equal = c[i];
        }
    }
    __syncthreads();
}

__device__ __forceinline__ bool tie_greater(const Tie& a, const Tie& b) {
    return a.key > b.key || (a.key == b.key && a.idx < b.idx);
}

// Exact select of the best `need` of `num` staged candidates (more than 128) into out[base ..]: radix
// rounds of 8 bits over the 56-bit (key, kIdxMask - entry), so no two candidates compare equal.
// `__noinline__` here and on `refine_ties` (both rare): inlined, they cost the hot loops ~4 us of 127 at
// 1,820 x 36,864 (B200), through register allocation at the 32-register cap of two 1,024-thread CTAs per SM.
template <uint32_t kItems>
__device__ __noinline__ void radix_tie_select(const Tie* ties, uint32_t* out, uint32_t base, uint32_t num,
                                              uint32_t need, TieSmem* s) {
    const uint32_t tx = threadIdx.x, lane = tx % 32, warp = tx / 32;
    bool active[kItems];
    uint64_t c[kItems];
    uint32_t idx[kItems], wpos[kItems];
#pragma unroll
    for (uint32_t i = 0; i < kItems; ++i) {
        const uint32_t t = tx + i * kBlock;
        active[i] = t < num;
        const Tie v = active[i] ? ties[t] : Tie{0u, 0u};
        c[i] = (static_cast<uint64_t>(v.key) << kIdxBits) | (kIdxMask - (v.idx & kIdxMask));
        idx[i] = v.idx;
        wpos[i] = need;
    }
    uint32_t remain = need, total = num;
    if (tx < kRadix) s->hist[0][tx] = 0;
    if (tx == kRadix) s->counter = s->counter_final = 0;
    __syncthreads();
    constexpr int kRounds = (32 + kIdxBits) / 8;   // 7
#pragma unroll 1
    for (int round = 0; round < kRounds; ++round) {
        const uint32_t shift = 8 * (kRounds - 1 - round);
        uint32_t* h = s->hist[round % 2];
#pragma unroll
        for (uint32_t i = 0; i < kItems; ++i)
            if (active[i]) atomicAdd(&h[(c[i] >> shift) & 0xFFu], 1u);
        if (round + 1 < kRounds && tx < kRadix) s->hist[(round + 1) % 2][tx] = 0;
        __syncthreads();
        uint32_t val = 0, inc = 0;
        if (tx < kRadix) {
            val = h[tx];
            inc = warp_inclusive_sum(val, lane);
            if (lane == 31) s->warp_sum[warp] = inc;
        }
        __syncthreads();
        if (tx < kRadix) {
            const uint32_t prefix = warp_reduce_sum(lane < warp ? s->warp_sum[lane] : 0u) + inc;
            const uint32_t above = total - prefix;
            if (above < remain && above + val >= remain) {
                s->m_bin = tx;
                s->m_above = above;
                s->m_equal = val;
            }
        }
        __syncthreads();
        const uint32_t thr = s->m_bin, above = s->m_above, equal = s->m_equal;
        total = equal;
        remain -= above;
#pragma unroll
        for (uint32_t i = 0; i < kItems; ++i) {
            if (!active[i]) continue;
            const uint32_t bin = (c[i] >> shift) & 0xFFu;
            if (bin > thr) {
                wpos[i] = atomicAdd(&s->counter, 1u);
                active[i] = false;
            } else if (bin < thr) {
                active[i] = false;
            } else if (round == kRounds - 1) {         // unique: the last one taken
                wpos[i] = need - remain + atomicAdd(&s->counter_final, 1u);
            }
        }
        if (remain == 0) break;
    }
#pragma unroll
    for (uint32_t i = 0; i < kItems; ++i)
        if (wpos[i] < need) out[base + wpos[i]] = idx[i];
}

// The best `need` of the `num` staged candidates into out[base ..] (SGLang's `handle_tie`, ranked by
// (key desc, entry asc)). Block-wide.
__device__ void handle_tie(const Tie* ties, uint32_t* out, uint32_t base, uint32_t num, uint32_t need,
                           TieSmem* s) {
    const uint32_t tx = threadIdx.x, lane = tx % 32, warp = tx / 32;
    if (need == 0) return;
    if (num <= need) {
        for (uint32_t t = tx; t < num; t += kBlock) out[base + t] = ties[t].idx;
    } else if (num <= 32) {                                // one warp per candidate, one lane per rival
        if (lane >= num || warp >= num) return;
        const uint32_t mask = static_cast<uint32_t>((1ull << num) - 1u);
        const Tie me = ties[lane], target = ties[warp];
        const uint32_t rank = __popc(__ballot_sync(mask, tie_greater(me, target)));
        if (lane == 0 && rank < need) out[base + rank] = target.idx;
    } else if (num <= 128) {                               // each warp ranks up to 4 candidates
        const Tie inv{0u, 0xFFFFFFFFu};                    // below every real candidate
        Tie mine[4], target[4];
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
            mine[j] = lane + j * 32 < num ? ties[lane + j * 32] : inv;
            target[j] = warp + j * 32 < num ? ties[warp + j * 32] : inv;
        }
#pragma unroll
        for (uint32_t i = 0; i < 4; ++i) {
            if (warp + i * 32 >= num) break;
            uint32_t rank = 0;
#pragma unroll
            for (uint32_t j = 0; j < 4; ++j) rank += warp_count(tie_greater(mine[j], target[i]));
            if (lane == 0 && rank < need) out[base + rank] = target[i].idx;
        }
    } else if (num <= kBlock) {
        radix_tie_select<1>(ties, out, base, num, need, s);
    } else {
        radix_tie_select<2>(ties, out, base, num, need, s);
    }
}

// More than kMaxTie scores share the threshold bin. Narrow it by the exact key (12-bit radix rounds,
// one read of the row each) until at most kMaxTie candidates remain or one key is left; then emit what
// lies above and stage the rest. One key with more than kMaxTie entries: its lowest entries are taken
// in entry order by a block scan. Leaves count_gt / count_eq for `handle_tie`.
// A candidate is what pass 2 staged: `coarse_bin_fast` in [tie_lo, thr] on a row without NaN (the merged
// zero bin holds the fp16 subnormals -1..-15 units too, which `coarse_bin` keeps one bin lower), else
// `coarse_bin` == thr. Classifying here by `coarse_bin` alone left slots of `out` unwritten when the
// threshold sat in the zero bin with more than kMaxTie ties (B200 server warm-up: a stale slot indexed
// shared memory out of range, cudaErrorInvalidAddressSpace).
template <typename T>
__device__ __noinline__ void refine_ties(const T* __restrict__ row, uint32_t n, uint32_t k, bool has_nan,
                                         uint32_t tie_lo, Smem* s) {
    const uint32_t tx = threadIdx.x, lane = tx % 32, warp = tx / 32;
    const uint32_t thr = s->thr;
    auto candidate = [&](float x) {
        if (has_nan) return coarse_bin(x) == thr;
        const uint32_t b = coarse_bin_fast(x);
        return b >= tie_lo && b <= thr;
    };
    TieSmem* th = &s->u.t.th;
    uint32_t* hist = s->u.t.refine_hist;
    uint32_t remain = k - s->count_gt;                     // count_gt < k: the bin holds the k-th
    uint32_t active = s->count_eq;
    uint32_t lo_key = 0, mask = 0xFFFFFFFFu;
    uint32_t lo = 32;
#pragma unroll 1
    for (uint32_t round = 0; round < 3; ++round) {
        lo = (round + 1) * kRefineBits < 32 ? 32 - (round + 1) * kRefineBits : 0;
#pragma unroll
        for (uint32_t i = 0; i < kRefineItems; ++i) hist[tx * kRefineItems + i] = 0;
        __syncthreads();
        for_each(row, n, [&](float x, uint32_t) {
            if (!candidate(x)) return;
            const uint32_t d = order_key(x) - lo_key;
            if (d <= mask) atomicAdd(&hist[d >> lo], 1u);
        });
        __syncthreads();
        find_bin<kRefineItems>(hist, active, remain, th->warp_sum, &th->m_bin, &th->m_above, &th->m_equal);
        lo_key |= th->m_bin << lo;
        mask = lo ? (1u << lo) - 1u : 0u;
        remain -= th->m_above;
        active = th->m_equal;
        __syncthreads();                                   // everyone has read the match
        if (lo == 0 || active <= kMaxTie) break;
    }
    const uint64_t hi_key = static_cast<uint64_t>(lo_key) + mask + 1u;
    if (tx == 0) s->count_eq = 0;
    __syncthreads();
    const bool one_key = active > kMaxTie;                 // lo == 0: every candidate has key lo_key
    for_each(row, n, [&](float x, uint32_t e) {
        if (!candidate(x)) return;
        const uint32_t key = order_key(x);
        if (key >= hi_key) {
            s->out[atomicAdd(&s->count_gt, 1u)] = e;
        } else if (!one_key && key >= lo_key) {
            s->u.t.ties[atomicAdd(&s->count_eq, 1u)] = Tie{key, e};
        }
    });
    __syncthreads();
    if (!one_key) return;
    // the first `remain` entries of key lo_key, in entry order
    const uint32_t base = s->count_gt;
    uint32_t taken = 0;
#pragma unroll 1
    for (uint32_t b0 = 0; b0 < n && taken < remain; b0 += kBlock) {
        const uint32_t e = b0 + tx;
        bool f = false;
        if (e < n) {
            const float x = to_f(row[e]);
            f = candidate(x) && order_key(x) == lo_key;
        }
        const uint32_t inc = warp_inclusive_sum(f ? 1u : 0u, lane);
        if (lane == 31) s->warp_sum[warp] = inc;
        __syncthreads();
        const uint32_t before = warp_reduce_sum(lane < warp ? s->warp_sum[lane] : 0u);
        const uint32_t all = warp_reduce_sum(s->warp_sum[lane]);
        const uint32_t rank = taken + before + inc - (f ? 1u : 0u);
        if (f && rank < remain) s->out[base + rank] = e;
        taken += all;
        __syncthreads();
    }
    if (tx == 0) {
        s->count_gt = k;
        s->count_eq = 0;
    }
    __syncthreads();
}


// The top k of row[0, n) (n > k) into s->out[0, k), in no order, ties to the lower entry: one block,
// two reads of the row (pass 1 histogram, pass 2 collect), the tie paths after. Ends with a barrier.
template <typename T>
__device__ __forceinline__ void select_row(const T* __restrict__ row, uint32_t n, uint32_t k, Smem* s) {
    const uint32_t tx = threadIdx.x;
#pragma unroll
    for (uint32_t i = 0; i < kHistItems; ++i) s->u.hist[tx * kHistItems + i] = 0;
    for (uint32_t i = tx; i < k; i += kBlock) s->out[i] = kNoPick;
    if (tx == 0) s->count_gt = s->count_eq = 0;
    __syncthreads();
    for_each(row, n, [&](float x, uint32_t) { atomicAdd(&s->u.hist[coarse_bin_fast(x)], 1u); });
    __syncthreads();
    const bool has_nan = s->u.hist[kNaNBin] != 0;           // the same answer in every thread
    __syncthreads();
    if (has_nan) {                                          // count again on the exact bins
#pragma unroll
        for (uint32_t i = 0; i < kHistItems; ++i) s->u.hist[tx * kHistItems + i] = 0;
        __syncthreads();
        for_each(row, n, [&](float x, uint32_t) { atomicAdd(&s->u.hist[coarse_bin(x)], 1u); });
    } else if (tx == 0) {                                   // -0 rounders share +0's bin
        s->u.hist[kZeroBin] += s->u.hist[kNegZeroBin];
        s->u.hist[kNegZeroBin] = 0;
    }
    __syncthreads();
    find_bin<kHistItems>(s->u.hist, n, k, s->warp_sum, &s->thr, &s->thr_above, &s->thr_equal);
    const uint32_t thr = s->thr;
    auto collect = [&](float x, uint32_t e, uint32_t bin, uint32_t tie_lo) {
        if (bin > thr) {
            s->out[atomicAdd(&s->count_gt, 1u)] = e;        // fewer than k: the bin holds the k-th
        } else if (bin >= tie_lo) {
            const uint32_t slot = atomicAdd(&s->count_eq, 1u);
            if (slot < kMaxTie) s->u.t.ties[slot] = Tie{order_key(x), e};
        }
    };
    if (has_nan) {
        for_each(row, n, [&](float x, uint32_t e) { collect(x, e, coarse_bin(x), thr); });
    } else {                                                // kNegZeroBin is part of kZeroBin
        const uint32_t tie_lo = thr == kZeroBin ? kNegZeroBin : thr;
        for_each(row, n, [&](float x, uint32_t e) { collect(x, e, coarse_bin_fast(x), tie_lo); });
    }
    __syncthreads();
    if (s->count_eq > kMaxTie)
        refine_ties(row, n, k, has_nan, has_nan ? thr : (thr == kZeroBin ? kNegZeroBin : thr), s);
    const uint32_t gt = s->count_gt, eq = s->count_eq;
    handle_tie(s->u.t.ties, s->out, gt, eq, k - min(gt, k), &s->u.t.th);
    __syncthreads();
}

// The k picks of s->out (entries < n; a slot no path filled holds kNoPick) written in ENTRY order:
// write(slot, entry, true) for each pick, write(slot, 0, false) for the slots after the last pick. A
// pick's slot is the count of picks below it: a bitmap of the picks over the row in the free histogram
// space, each thread's popcount of its words scanned once, then per pick its thread's prefix plus the
// bits below it. Four barriers; a bitonic sort of 512 picks took 45 and cost 46 of 190 us at 1,820 rows
// x 36,864 entries (B200). Rows wider than the bitmap (131,072 entries) sort.
template <typename W>
__device__ __forceinline__ void write_entry_order(Smem* s, uint32_t n, uint32_t k, W&& write) {
    const uint32_t tx = threadIdx.x;
    const uint32_t W_ = (n + 31) >> 5;
    if (W_ <= kHist) {
        uint32_t* bm = s->u.hist;
        for (uint32_t i = tx; i < W_; i += kBlock) bm[i] = 0;
        __syncthreads();
        for (uint32_t i = tx; i < k; i += kBlock) {
            const uint32_t e = s->out[i];
            if (e < n) atomicOr(&bm[e >> 5], 1u << (e & 31));
        }
        __syncthreads();
        const uint32_t c = (W_ + kBlock - 1) / kBlock;     // words per thread, <= kHistItems
        const uint32_t lane = tx % 32, warp = tx / 32;
        uint32_t cnt = 0;
        for (uint32_t j = 0; j < c; ++j) {
            const uint32_t w = tx * c + j;
            if (w < W_) cnt += __popc(bm[w]);
        }
        const uint32_t inc = warp_inclusive_sum(cnt, lane);
        if (lane == 31) s->warp_sum[warp] = inc;
        __syncthreads();
        s->prefix[tx] = warp_reduce_sum(lane < warp ? s->warp_sum[lane] : 0u) + inc - cnt;
        const uint32_t picks = warp_reduce_sum(s->warp_sum[lane]);   // == k when every slot was filled
        __syncthreads();
        for (uint32_t i = tx; i < k; i += kBlock) {
            const uint32_t e = s->out[i];
            if (e >= n) continue;
            const uint32_t w = e >> 5, g = w / c;
            uint32_t pos = s->prefix[g] + __popc(bm[w] & ((1u << (e & 31)) - 1u));
            for (uint32_t j = g * c; j < w; ++j) pos += __popc(bm[j]);
            write(pos, e, true);
        }
        for (uint32_t i = picks + tx; i < k; i += kBlock) write(i, 0u, false);
        return;
    }
    // bitonic sort of the k picks, padded to a power of two with entries past every row
    uint32_t N = 1;
    while (N < k) N <<= 1;
    for (uint32_t i = k + tx; i < N; i += kBlock) s->out[i] = kNoPick;
    __syncthreads();
#pragma unroll 1
    for (uint32_t size = 2; size <= N; size <<= 1) {
#pragma unroll 1
        for (uint32_t half = size >> 1; half > 0; half >>= 1) {
            for (uint32_t i = tx; i < N / 2; i += kBlock) {
                const uint32_t lo = 2 * half * (i / half) + (i % half), hi = lo + half;
                const uint32_t a = s->out[lo], c = s->out[hi];
                if ((a > c) == ((lo & size) == 0)) {
                    s->out[lo] = c;
                    s->out[hi] = a;
                }
            }
            __syncthreads();
        }
    }
    for (uint32_t i = tx; i < k; i += kBlock) write(i, s->out[i], s->out[i] < n);
}

}  // namespace
}  // namespace v4topk
}  // namespace tnd
