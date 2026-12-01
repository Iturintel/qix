// V4 mHC step (hc_post, then hc_pre + the block's RMSNorm) in two CUDA launches.
// plan
//
// What one step computes, per row (token), with hc = 4 copies of a D-wide stream:
//   new_k  = post[k] * x + sum_j comb[j, k] * res_j            (bf16; the hc_post half)
//   mix    = fn @ concat(new_0..new_3)  (24 logits), sq = sum(new^2)
//   pre, post', comb' = split + Sinkhorn(mix / rms(sq))         (the hc_pre half)
//   y      = sum_k pre[k] * new_k  (bf16), out = y * rsqrt(mean(y^2) + eps) * norm_weight
// The arithmetic follows the Triton pair it replaces (`v4_mhc_fused.py`): the same fp32 expressions in
// the same fused-multiply-add order, div.full / ex2.approx / rsqrt.approx (that pair's PTX), the bf16
// rounding points, and bf16 x bf16 products summed in fp32 on tensor cores (8 MMAs deep, then fp32 adds).
// Only the order of the long fp32 sums differs.
//
// Launch 1, `mhc_pre_kernel` -- grid (row blocks x nsplit), the split fastest. A CTA owns 64 rows and one
// 512-column split of every copy. Rows are the MMA's M (16 per warp), the 24 logits its N (3 tiles of 8),
// the split's 4 x 512 columns its K. Each 32-column chunk is staged in shared memory with cp.async: a
// thread's own res/x (its two rows) and the CTA's fn slice for the chunk. The new stream is written and
// fed to the MMA from the same registers. Each CTA writes its rows' logit and sum-of-squares partials.
// Launch 2, `mhc_norm_kernel` -- a CTA of 8 warps owns 8-32 rows: one thread per row sums the nsplit
// partials in split order and runs Sinkhorn, then one warp per row computes y, stores its bf16 into
// `out` with the row's sum of squares, and rescales `out` in place. Rows run last-written first.
// The split count and the summation order of a row do not depend on the batch, so a token's result is
// the same at any row count.
#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace tnd {
namespace {

constexpr int SW = 512;                 // hidden columns per split
constexpr int MIX = 24;                 // (2 + hc) * hc logits, hc = 4
constexpr int NCH = SW / 32;            // 32-column chunks per split
constexpr int FN_SLOTS = 4 * MIX * 4;   // 16-byte pieces of one chunk's fn: [copy][logit][4 x 8 columns]
// launch 1's tile: 4 warps (64 rows) per CTA, 3 cp.async stages. On a B300 (2026-11-04, per call, CUDA
// graphs) 4x3 was the fastest of {1, 2, 4} warps x {3, 4, 5} stages from 2,048 rows up (8,192 rows:
// 0.180 ms against 0.183-0.220) and within 3 % of the fastest below.
constexpr int kWarps = 4, kStages = 3;

__device__ __forceinline__ void mma16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    __trap();                                                // the host refuses below sm_80
#else
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ float2 bf2f(uint32_t w) {
    __nv_bfloat162 h = *reinterpret_cast<__nv_bfloat162*>(&w);
    return __bfloat1622float2(h);
}
__device__ __forceinline__ uint32_t f2bf(float a, float b) {
    __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ void cp16(void* smem, const void* gmem, bool ok) {
    unsigned sa = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    int n = ok ? 16 : 0;                                    // 0: zero-fill, nothing read
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    __trap();
#else
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(sa), "l"(gmem), "r"(n));
#endif
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
__device__ __forceinline__ void cp_commit() {}
template <int N> __device__ __forceinline__ void cp_wait() {}
#else
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }
#endif
// The Triton pair's PTX for `/`, exp and rsqrt. All three are branch-free; IEEE `/` is not, and its
// slow-path branch kept a Sinkhorn pass's 16 divisions from overlapping (measured ~1 us per pass).
__device__ __forceinline__ float divf(float a, float b) {
    float r; asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r;
}
__device__ __forceinline__ float exp_tr(float x) {
    float r; asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(x * 1.4426950408889634f)); return r;
}
__device__ __forceinline__ float rsqrt_tr(float x) {
    float r; asm("rsqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(x)); return r;
}

template <int W, bool POST>
constexpr int stage_bytes() { return W * 32 * 2 * (POST ? 5 : 4) * 16 + FN_SLOTS * 16; }

// Split + Sinkhorn for one row from its summed logits `m` and sum of squares `sqt`
// (`_hc_reduce_norm_tiled_kernel`'s arithmetic; reference `hc_split_sinkhorn`).
__device__ __forceinline__ void sinkhorn_row(const float (&m)[MIX], float sqt, float HD, const float* hc_scale,
                                             const float* hc_base, int iters, float norm_eps, float hc_eps,
                                             float (&pr)[4], float (&po)[4], float (&cc)[4][4]) {
    const float rs = rsqrt_tr(divf(sqt, HD) + norm_eps);
    const float s0 = hc_scale[0], s1 = hc_scale[1], s2 = hc_scale[2];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        pr[h] = divf(1.f, 1.f + exp_tr(-((m[h] * rs) * s0 + hc_base[h]))) + hc_eps;
        po[h] = 2.f * divf(1.f, 1.f + exp_tr(-((m[4 + h] * rs) * s1 + hc_base[4 + h])));
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float mx = -INFINITY;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            cc[j][k] = (m[8 + 4 * j + k] * rs) * s2 + hc_base[8 + 4 * j + k];
            mx = fmaxf(mx, cc[j][k]);
        }
        float sm = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) { cc[j][k] = exp_tr(cc[j][k] - mx); sm += cc[j][k]; }
#pragma unroll
        for (int k = 0; k < 4; ++k) cc[j][k] = divf(cc[j][k], sm) + hc_eps;
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {                                   // one column pass
        const float cs = cc[0][k] + cc[1][k] + cc[2][k] + cc[3][k] + hc_eps;
#pragma unroll
        for (int j = 0; j < 4; ++j) cc[j][k] = divf(cc[j][k], cs);
    }
    for (int it = 1; it < iters; ++it) {                            // iters - 1 x (row, column)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float rsum = cc[j][0] + cc[j][1] + cc[j][2] + cc[j][3] + hc_eps;
#pragma unroll
            for (int k = 0; k < 4; ++k) cc[j][k] = divf(cc[j][k], rsum);
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float cs = cc[0][k] + cc[1][k] + cc[2][k] + cc[3][k] + hc_eps;
#pragma unroll
            for (int j = 0; j < 4; ++j) cc[j][k] = divf(cc[j][k], cs);
        }
    }
}

template <int W, bool POST, int ST>
__global__ void __launch_bounds__(W * 32)
mhc_pre_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ res,
               const float* __restrict__ post, const float* __restrict__ comb,
               const __nv_bfloat16* __restrict__ fn, __nv_bfloat16* __restrict__ stream,
               float* __restrict__ pmix, float* __restrict__ psq, int B, int D, int nsplit) {
    constexpr int NS = POST ? 5 : 4;                 // 16-byte slots per row per chunk: res x4 (+ x)
    constexpr int T = W * 32;
    constexpr int R = 16 * W;
    constexpr int SB = stage_bytes<W, POST>() / 16;  // uint4 per stage
    extern __shared__ uint4 smem[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, c = lane & 3;
    const int s = blockIdx.x % nsplit;
    const long rb = blockIdx.x / nsplit;
    const long row0 = rb * R + warp * 16;
    const long HD = 4L * D;
    const long rows[2] = {row0 + g, row0 + g + 8};
    const bool ok[2] = {rows[0] < B, rows[1] < B};
    auto own = [&](int st, int r, int j) { return smem + st * SB + (r * NS + j) * T + threadIdx.x; };
    auto fns = [&](int st) { return smem + st * SB + 2 * NS * T; };
    auto issue = [&](int ch) {
        if (ch < NCH) {
            const long col = (long)s * SW + ch * 32;
            const int st = ch % ST;
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const long rr = ok[r] ? rows[r] : 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) cp16(own(st, r, j), res + rr * HD + (long)j * D + col + 8 * c, ok[r]);
                if (POST) cp16(own(st, r, 4), x + rr * D + col + 8 * c, ok[r]);
            }
            uint4* f = fns(st);
            for (int i = threadIdx.x; i < FN_SLOTS; i += T) {
                const int k = i / (MIX * 4), m = (i / 4) % MIX, p = i % 4;
                cp16(f + i, fn + (long)m * HD + (long)k * D + col + 8 * p, true);
            }
        }
        cp_commit();                                 // an empty group past the end keeps the count uniform
    };
    float q[2][4], cm[2][16];
    if (POST) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const long rr = ok[r] ? rows[r] : 0;
            const float4 p = *reinterpret_cast<const float4*>(post + rr * 4);
            q[r][0] = p.x; q[r][1] = p.y; q[r][2] = p.z; q[r][3] = p.w;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 t = *reinterpret_cast<const float4*>(comb + rr * 16 + 4 * i);
                cm[r][4 * i] = t.x; cm[r][4 * i + 1] = t.y; cm[r][4 * i + 2] = t.z; cm[r][4 * i + 3] = t.w;
            }
        }
    }
    float acc[3][4];
#pragma unroll
    for (int t = 0; t < 3; ++t)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[t][i] = 0.f;
    float sq[2] = {0.f, 0.f};
#pragma unroll
    for (int i = 0; i < ST - 1; ++i) issue(i);
#pragma unroll 1
    for (int ch = 0; ch < NCH; ++ch) {
        cp_wait<ST - 2>();               // this thread's copies for chunk ch have landed
        __syncthreads();                 // ...and everyone's (the shared fn pieces); every warp is also
                                         // done with chunk ch - 1, whose stage `issue` refills next
        issue(ch + ST - 1);
        const int stc = ch % ST;
        const long col = (long)s * SW + ch * 32 + 8 * c;
        uint4 nwv[2][4];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            uint4 rr4[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) rr4[j] = *own(stc, r, j);
            if (POST) {
                const uint4 xx = *own(stc, r, 4);
                const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xx);
                float xf[8], rf[4][8];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float2 t = bf2f(xw[e]); xf[2 * e] = t.x; xf[2 * e + 1] = t.y;
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t* rw = reinterpret_cast<const uint32_t*>(&rr4[j]);
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float2 t = bf2f(rw[e]); rf[j][2 * e] = t.x; rf[j][2 * e + 1] = t.y;
                    }
                }
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float o[8];
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        // new_k = post[k] * x + sum_j comb[j, k] * res_j (column contraction), in the
                        // order LLVM contracts the Triton expression: fma(c3,r3, fma(c2,r2, fma(c1,r1,
                        // fma(post,x, c0*r0)))) -- bit-equal stream
                        float t = cm[r][0 * 4 + k] * rf[0][e];
                        t = fmaf(q[r][k], xf[e], t);
                        t = fmaf(cm[r][1 * 4 + k], rf[1][e], t);
                        t = fmaf(cm[r][2 * 4 + k], rf[2][e], t);
                        t = fmaf(cm[r][3 * 4 + k], rf[3][e], t);
                        o[e] = t;
                    }
                    nwv[r][k] = make_uint4(f2bf(o[0], o[1]), f2bf(o[2], o[3]), f2bf(o[4], o[5]), f2bf(o[6], o[7]));
                    if (ok[r]) *reinterpret_cast<uint4*>(stream + rows[r] * HD + (long)k * D + col) = nwv[r][k];
                }
            } else {
#pragma unroll
                for (int k = 0; k < 4; ++k) nwv[r][k] = rr4[k];
            }
            float cs = 0.f;                  // this chunk's 32 squares first: a short chain per add
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t* w = reinterpret_cast<const uint32_t*>(&nwv[r][k]);
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float2 t = bf2f(w[e]);
                    cs = fmaf(t.x, t.x, cs);
                    cs = fmaf(t.y, t.y, cs);
                }
            }
            sq[r] += cs;
        }
        // mix += new @ fn^T on tensor cores. A (rows g, g+8): this thread's 8 columns [8c, 8c+8) of the
        // chunk, words x,y for k-step 0 and z,w for k-step 1; B (logit 8t+g): the same 8 columns of fn.
        // A and B use one column map, so the k order inside a step is a permutation of the sum's terms.
        // Each chunk's 8 MMAs accumulate into a fresh fragment that is then added to `acc` in fp32: the
        // MMA's own accumulation truncates, and over a split's 128 MMAs that drift reached 1e-5 of the
        // logits (post off by 1.7e-5 against the tiled pair's 2.3e-6 from its torch twin).
        const uint4* f = fns(stc);
        float part[3][4];
#pragma unroll
        for (int t = 0; t < 3; ++t)
#pragma unroll
            for (int i = 0; i < 4; ++i) part[t][i] = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint4 a = nwv[0][k], b = nwv[1][k];
#pragma unroll
            for (int t = 0; t < 3; ++t) {
                const uint4 fv = f[(k * MIX + 8 * t + g) * 4 + c];
                mma16816(part[t], a.x, b.x, a.y, b.y, fv.x, fv.y);
                mma16816(part[t], a.z, b.z, a.w, b.w, fv.z, fv.w);
            }
        }
#pragma unroll
        for (int t = 0; t < 3; ++t)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[t][i] += part[t][i];
    }
    cp_wait<0>();
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        sq[r] += __shfl_xor_sync(0xffffffff, sq[r], 1);
        sq[r] += __shfl_xor_sync(0xffffffff, sq[r], 2);
        if (c == 0 && ok[r]) psq[rows[r] * nsplit + s] = sq[r];
        if (!ok[r]) continue;
        // C fragment of tile t: {C[g][2c], C[g][2c+1], C[g+8][2c], C[g+8][2c+1]}, C[row][n] = logit 8t+n
        float* pm = pmix + (rows[r] * nsplit + s) * MIX + 2 * c;
#pragma unroll
        for (int t = 0; t < 3; ++t)
            *reinterpret_cast<float2*>(pm + 8 * t) = make_float2(acc[t][2 * r], acc[t][2 * r + 1]);
    }
}

// Launch 2: per row, the nsplit partials summed in split order and Sinkhorn (the CTA's 8 rows, one
// thread each, after one cooperative load of their partials), then y = sum_k pre_k * stream_k (bf16)
// and the weighted RMSNorm, one warp per row. Pass 1 stores bf16 y into `out` and sums its squares;
// pass 2 reads back what this lane stored and rescales it. Rows run last-written first.
template <int RPC>
__global__ void __launch_bounds__(256, 2)
mhc_norm_kernel(const __nv_bfloat16* __restrict__ stream, const float* __restrict__ pmix,
                const float* __restrict__ psq, const float* __restrict__ hc_scale,
                const float* __restrict__ hc_base, const __nv_bfloat16* __restrict__ nw,
                __nv_bfloat16* __restrict__ out, float* __restrict__ post2, float* __restrict__ comb2,
                float* __restrict__ pre2, int B, int D, int nsplit, int iters, float norm_eps, float hc_eps) {
    constexpr int MAXS = 8;                          // nsplit bound, D <= 4,096 (the host checks)
    __shared__ float part[RPC][MAXS][MIX + 1];
    __shared__ float4 spre[RPC];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const long top = (long)B - 1 - (long)blockIdx.x * RPC;   // this CTA's rows: top, top-1, ..., top-7
    // every (row, split) partial in one round trip
    for (int t = threadIdx.x; t < RPC * nsplit; t += 256) {
        const int i = t / nsplit, q = t % nsplit;
        const long row = top - i;
        if (row < 0) continue;
        const float4* pm = reinterpret_cast<const float4*>(pmix + (row * nsplit + q) * MIX);
#pragma unroll
        for (int j = 0; j < MIX / 4; ++j) {
            const float4 v = pm[j];
            part[i][q][4 * j] = v.x; part[i][q][4 * j + 1] = v.y; part[i][q][4 * j + 2] = v.z; part[i][q][4 * j + 3] = v.w;
        }
        part[i][q][MIX] = psq[row * nsplit + q];
    }
    __syncthreads();
    if (threadIdx.x < RPC && top - threadIdx.x >= 0) {
        const int i = threadIdx.x;
        const long row = top - i;
        float m[MIX], sqt = 0.f;
#pragma unroll
        for (int j = 0; j < MIX; ++j) m[j] = 0.f;
        for (int q = 0; q < nsplit; ++q) {           // split order, every launch
#pragma unroll
            for (int j = 0; j < MIX; ++j) m[j] += part[i][q][j];
            sqt += part[i][q][MIX];
        }
        float pr[4], po[4], cc[4][4];
        sinkhorn_row(m, sqt, 4.f * D, hc_scale, hc_base, iters, norm_eps, hc_eps, pr, po, cc);
        spre[i] = make_float4(pr[0], pr[1], pr[2], pr[3]);
        *reinterpret_cast<float4*>(post2 + row * 4) = make_float4(po[0], po[1], po[2], po[3]);
        *reinterpret_cast<float4*>(pre2 + row * 4) = make_float4(pr[0], pr[1], pr[2], pr[3]);
#pragma unroll
        for (int j = 0; j < 4; ++j)
            *reinterpret_cast<float4*>(comb2 + row * 16 + 4 * j) = make_float4(cc[j][0], cc[j][1], cc[j][2], cc[j][3]);
    }
    __syncthreads();
  for (int wr = warp; wr < RPC; wr += 8) {
    const long row = top - wr;
    if (row < 0) break;
    const float4 p = spre[wr];
    const __nv_bfloat16* sr = stream + row * 4L * D;
    __nv_bfloat16* orow = out + row * D;
    const int npc = D / 256;                         // 8-column pieces per lane
    float ss = 0.f;
    for (int b0 = 0; b0 < npc; b0 += 4) {
        uint4 v[4][4];
#pragma unroll
        for (int u = 0; u < 4; ++u)
#pragma unroll
            for (int k = 0; k < 4; ++k)
                v[u][k] = (b0 + u < npc) ? __ldcs(reinterpret_cast<const uint4*>(sr + (long)k * D + (b0 + u) * 256 + lane * 8))
                                         : make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            if (b0 + u >= npc) break;
            uint32_t yw[4];
            float ps = 0.f;                  // this piece's 8 squares first
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float2 a0 = bf2f(reinterpret_cast<const uint32_t*>(&v[u][0])[e]);
                const float2 a1 = bf2f(reinterpret_cast<const uint32_t*>(&v[u][1])[e]);
                const float2 a2 = bf2f(reinterpret_cast<const uint32_t*>(&v[u][2])[e]);
                const float2 a3 = bf2f(reinterpret_cast<const uint32_t*>(&v[u][3])[e]);
                // the Triton expression p0*s0 + p1*s1 + p2*s2 + p3*s3, as LLVM contracts it
                float y0 = p.y * a1.x; y0 = fmaf(p.x, a0.x, y0); y0 = fmaf(p.z, a2.x, y0); y0 = fmaf(p.w, a3.x, y0);
                float y1 = p.y * a1.y; y1 = fmaf(p.x, a0.y, y1); y1 = fmaf(p.z, a2.y, y1); y1 = fmaf(p.w, a3.y, y1);
                yw[e] = f2bf(y0, y1);
                const float2 yr = bf2f(yw[e]);
                ps = fmaf(yr.x, yr.x, ps);
                ps = fmaf(yr.y, yr.y, ps);
            }
            ss += ps;
            *reinterpret_cast<uint4*>(orow + (b0 + u) * 256 + lane * 8) = make_uint4(yw[0], yw[1], yw[2], yw[3]);
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
    const float rn = rsqrt_tr(divf(ss, (float)D) + norm_eps);
    for (int b = 0; b < npc; ++b) {
        const long col = b * 256 + lane * 8;
        const uint4 yv = *reinterpret_cast<const uint4*>(orow + col);
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(nw + col));
        uint32_t ow[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float2 a = bf2f(reinterpret_cast<const uint32_t*>(&yv)[e]);
            const float2 w = bf2f(reinterpret_cast<const uint32_t*>(&wv)[e]);
            ow[e] = f2bf(a.x * rn * w.x, a.y * rn * w.y);
        }
        *reinterpret_cast<uint4*>(orow + col) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    }
  }
}

// THE SMALL-ROW PAIR. Launch 1's tile owns 64 rows, so at a decode step of a few
// rows the two launches above run nsplit CTAs and one 8-row CTA. DeepGEMM's `mega_mhc` takes 14.4 us a call at 4 rows in
// the served V4-Flash graph on 1x B200; SGLang 0.5.23's TileLang pair takes 10.1 (5.1 + 5.3, nsys 2026-11-23). This pair
// splits the step where SGLang does:
//   `mhc_pre_small_kernel`: grid (rows, nsplit, logit tiles), 256 threads, two columns a thread. Each CTA recomputes its
//     columns' new stream (launch 1's fmaf order: the same bits), CTA tile 0 stores it and the split's sum of squares,
//     and every CTA sums its tile's logits as fp32 FMAs of bf16 x bf16 products (exact products; another sum order).
//   `mhc_norm_ws_kernel`: one CTA per row. The partials are summed in split order (launch 2's order). Then warp 0 runs
//     post and the Sinkhorn passes, a lane per matrix element (the same expressions as `sinkhorn_row`: same bits), while
//     the other warps compute pre (no Sinkhorn input), y = sum pre * stream (launch 2's fmaf order) and the weighted
//     RMSNorm with a sum of squares over those warps. Launch 2 ran all of `sinkhorn_row` on one thread before y.
// Both wait with griddepcontrol.wait first and trigger dependents after their last global load (PDL, when `pdl`).
__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;" :::);
#endif
}
constexpr int kSmallThreads = 256;
constexpr int kSmallMaxRows = 64;        // the host refuses more: launch 1 and 2 serve those
constexpr int kYWarps = 8;               // warps forming y in `mhc_norm_ws_kernel`, after warp 0
static_assert(SW == 2 * kSmallThreads, "mhc_pre_small_kernel: two columns a thread cover one split");

template <bool POST, int TN>
__global__ void __launch_bounds__(kSmallThreads)
mhc_pre_small_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ res,
                     const float* __restrict__ post, const float* __restrict__ comb,
                     const __nv_bfloat16* __restrict__ fn, __nv_bfloat16* __restrict__ stream,
                     float* __restrict__ pmix, float* __restrict__ psq, int D, int nsplit) {
    constexpr int NW = kSmallThreads / 32;
    __shared__ float red[NW][TN + 1];
    pdl_wait();                                                   // nothing is read before it
    const int b = blockIdx.x, s = blockIdx.y, tile = blockIdx.z;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const long HD = 4L * D;
    const long col = (long)s * SW + 2 * threadIdx.x;
    float rf[4][2];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 t = bf2f(*reinterpret_cast<const uint32_t*>(res + b * HD + (long)j * D + col));
        rf[j][0] = t.x; rf[j][1] = t.y;
    }
    float fv[TN][4][2];
#pragma unroll
    for (int t = 0; t < TN; ++t) {
        const int o = tile * TN + t;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = make_float2(0.f, 0.f);
            if (o < MIX) f = bf2f(*reinterpret_cast<const uint32_t*>(fn + (long)o * HD + (long)k * D + col));
            fv[t][k][0] = f.x; fv[t][k][1] = f.y;
        }
    }
    float nv[4][2];
    if (POST) {
        const float2 xx = bf2f(*reinterpret_cast<const uint32_t*>(x + (long)b * D + col));
        const float xf[2] = {xx.x, xx.y};
        const float* q = post + b * 4L;
        const float* cm = comb + b * 16L;
        float qv[4], cv[16];
#pragma unroll
        for (int i = 0; i < 4; ++i) qv[i] = q[i];
#pragma unroll
        for (int i = 0; i < 16; ++i) cv[i] = cm[i];
        pdl_trigger();                                            // every global load is issued
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float o[2];
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                float t = cv[0 * 4 + k] * rf[0][e];               // launch 1's order: the same bits
                t = fmaf(qv[k], xf[e], t);
                t = fmaf(cv[1 * 4 + k], rf[1][e], t);
                t = fmaf(cv[2 * 4 + k], rf[2][e], t);
                t = fmaf(cv[3 * 4 + k], rf[3][e], t);
                o[e] = t;
            }
            const uint32_t w = f2bf(o[0], o[1]);
            if (tile == 0) *reinterpret_cast<uint32_t*>(stream + b * HD + (long)k * D + col) = w;
            const float2 r = bf2f(w);
            nv[k][0] = r.x; nv[k][1] = r.y;
        }
    } else {
        pdl_trigger();
#pragma unroll
        for (int k = 0; k < 4; ++k) { nv[k][0] = rf[k][0]; nv[k][1] = rf[k][1]; }
    }
    float acc[TN + 1];
#pragma unroll
    for (int t = 0; t < TN; ++t) {
        float a = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            a = fmaf(fv[t][k][0], nv[k][0], a);
            a = fmaf(fv[t][k][1], nv[k][1], a);
        }
        acc[t] = a;
    }
    float sq = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) { sq = fmaf(nv[k][0], nv[k][0], sq); sq = fmaf(nv[k][1], nv[k][1], sq); }
    acc[TN] = sq;
#pragma unroll
    for (int t = 0; t <= TN; ++t)
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc[t] += __shfl_xor_sync(0xffffffff, acc[t], o);
    if (lane == 0)
#pragma unroll
        for (int t = 0; t <= TN; ++t) red[warp][t] = acc[t];
    __syncthreads();
    if (threadIdx.x <= TN) {
        const int t = threadIdx.x;
        float v = 0.f;
#pragma unroll
        for (int w = 0; w < NW; ++w) v += red[w][t];
        if (t < TN) {
            const int o = tile * TN + t;
            if (o < MIX) pmix[((long)b * nsplit + s) * MIX + o] = v;
        } else if (tile == 0) {
            psq[(long)b * nsplit + s] = v;
        }
    }
}

__global__ void __launch_bounds__((kYWarps + 1) * 32)
mhc_norm_ws_kernel(const __nv_bfloat16* __restrict__ stream, const float* __restrict__ pmix,
                   const float* __restrict__ psq, const float* __restrict__ hc_scale,
                   const float* __restrict__ hc_base, const __nv_bfloat16* __restrict__ nw,
                   __nv_bfloat16* __restrict__ out, float* __restrict__ post2, float* __restrict__ comb2,
                   float* __restrict__ pre2, int D, int nsplit, int iters, float norm_eps, float hc_eps) {
    __shared__ float sm[MIX + 1];
    __shared__ float red[kYWarps];
    pdl_wait();
    const long row = blockIdx.x;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (tid <= MIX) {                                             // 24 logits + the sum of squares
        const float* src = tid < MIX ? pmix + row * nsplit * MIX + tid : psq + row * nsplit;
        const int stride = tid < MIX ? MIX : 1;
        float a = 0.f;
        for (int q = 0; q < nsplit; ++q) a += src[(long)q * stride];   // split order, as launch 2
        sm[tid] = a;
    }
    __syncthreads();
    const float rs = rsqrt_tr(divf(sm[MIX], 4.f * D) + norm_eps);
    if (warp == 0) {
        // post (lanes 0-3) and the comb matrix, lane l = 4 j + k (lanes 16-31 mirror 0-15 for the shuffles)
        pdl_trigger();
        const int l = lane & 15, j = l >> 2, k = l & 3;
        if (lane < 4)
            post2[row * 4 + lane] = 2.f * divf(1.f, 1.f + exp_tr(-((sm[4 + lane] * rs) * hc_scale[1] + hc_base[4 + lane])));
        float c = (sm[8 + l] * rs) * hc_scale[2] + hc_base[8 + l];
        auto at = [&](float v, int src) { return __shfl_sync(0xffffffffu, v, src); };
        float mx = -INFINITY;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) mx = fmaxf(mx, at(c, 4 * j + kk));
        c = exp_tr(c - mx);
        float rsum = 0.f;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) rsum += at(c, 4 * j + kk);
        c = divf(c, rsum) + hc_eps;
        float cs = at(c, k) + at(c, 4 + k) + at(c, 8 + k) + at(c, 12 + k) + hc_eps;   // one column pass
        c = divf(c, cs);
        for (int it = 1; it < iters; ++it) {                      // iters - 1 x (row, column)
            const float r = at(c, 4 * j) + at(c, 4 * j + 1) + at(c, 4 * j + 2) + at(c, 4 * j + 3) + hc_eps;
            c = divf(c, r);
            const float q = at(c, k) + at(c, 4 + k) + at(c, 8 + k) + at(c, 12 + k) + hc_eps;
            c = divf(c, q);
        }
        if (lane < 16) comb2[row * 16 + l] = c;
        return;
    }
    // warps 1..kYWarps: pre, y, the weighted RMSNorm
    float4 p;
    {
        float pr[4];
#pragma unroll
        for (int h = 0; h < 4; ++h)
            pr[h] = divf(1.f, 1.f + exp_tr(-((sm[h] * rs) * hc_scale[0] + hc_base[h]))) + hc_eps;
        p = make_float4(pr[0], pr[1], pr[2], pr[3]);
        if (tid == 32) *reinterpret_cast<float4*>(pre2 + row * 4) = p;
    }
    const int yt = tid - 32;
    constexpr int YT = kYWarps * 32;
    constexpr int MAXP = 2;                                       // 8-column pieces a thread, D <= 4,096
    const int npc = D / (8 * YT);
    const __nv_bfloat16* sr = stream + row * 4L * D;
    __nv_bfloat16* orow = out + row * D;
    uint4 v[MAXP][4];
    uint4 wv[MAXP];
#pragma unroll
    for (int u = 0; u < MAXP; ++u) {
        if (u >= npc) break;
        const long c0 = (long)(u * YT + yt) * 8;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) v[u][kk] = __ldcs(reinterpret_cast<const uint4*>(sr + (long)kk * D + c0));
        wv[u] = __ldg(reinterpret_cast<const uint4*>(nw + c0));
    }
    pdl_trigger();
    uint32_t yw[MAXP][4];
    float ss = 0.f;
#pragma unroll
    for (int u = 0; u < MAXP; ++u) {
        if (u >= npc) break;
        float ps = 0.f;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float2 a0 = bf2f(reinterpret_cast<const uint32_t*>(&v[u][0])[e]);
            const float2 a1 = bf2f(reinterpret_cast<const uint32_t*>(&v[u][1])[e]);
            const float2 a2 = bf2f(reinterpret_cast<const uint32_t*>(&v[u][2])[e]);
            const float2 a3 = bf2f(reinterpret_cast<const uint32_t*>(&v[u][3])[e]);
            float y0 = p.y * a1.x; y0 = fmaf(p.x, a0.x, y0); y0 = fmaf(p.z, a2.x, y0); y0 = fmaf(p.w, a3.x, y0);
            float y1 = p.y * a1.y; y1 = fmaf(p.x, a0.y, y1); y1 = fmaf(p.z, a2.y, y1); y1 = fmaf(p.w, a3.y, y1);
            yw[u][e] = f2bf(y0, y1);
            const float2 yr = bf2f(yw[u][e]);
            ps = fmaf(yr.x, yr.x, ps);
            ps = fmaf(yr.y, yr.y, ps);
        }
        ss += ps;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) red[warp - 1] = ss;
    asm volatile("bar.sync 1, %0;" :: "r"(YT) : "memory");      // the y warps only: warp 0 never waits here
    float tot = 0.f;
#pragma unroll
    for (int w = 0; w < kYWarps; ++w) tot += red[w];
    const float rn = rsqrt_tr(divf(tot, (float)D) + norm_eps);
#pragma unroll
    for (int u = 0; u < MAXP; ++u) {
        if (u >= npc) break;
        const long c0 = (long)(u * YT + yt) * 8;
        uint32_t ow[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float2 a = bf2f(yw[u][e]);
            const float2 w = bf2f(reinterpret_cast<const uint32_t*>(&wv[u])[e]);
            ow[e] = f2bf(a.x * rn * w.x, a.y * rn * w.y);
        }
        *reinterpret_cast<uint4*>(orow + c0) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    }
}

template <bool P>
void launch_pre(dim3 grid, cudaStream_t st, const __nv_bfloat16* x, const __nv_bfloat16* res, const float* post,
                const float* comb, const __nv_bfloat16* fn, __nv_bfloat16* stream, float* pmix, float* psq,
                int B, int D, int nsplit) {
    constexpr int W = kWarps, STG = kStages;
    constexpr int smem = STG * stage_bytes<W, P>();
    static uint64_t done = 0;                       // one bit per device: the attribute is per device
    int dev = 0;
    cudaGetDevice(&dev);
    if (!(done >> dev & 1)) {
        cudaFuncSetAttribute(mhc_pre_kernel<W, P, STG>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        done |= 1ull << dev;
    }
    mhc_pre_kernel<W, P, STG><<<grid, W * 32, smem, st>>>(x, res, post, comb, fn, stream, pmix, psq, B, D, nsplit);
}

}  // namespace

// x / post / comb are ignored when do_post is false (the step's first layer: the stream is `res`).
// `stream` is written only when do_post. pmix [B, nsplit, 24] and psq [B, nsplit] are scratch.
void v4_mhc_step(torch::Tensor x, torch::Tensor res, torch::Tensor post, torch::Tensor comb, torch::Tensor fn,
                 torch::Tensor hc_scale, torch::Tensor hc_base, torch::Tensor norm_weight, torch::Tensor stream,
                 torch::Tensor out, torch::Tensor post2, torch::Tensor comb2, torch::Tensor pre2, torch::Tensor pmix,
                 torch::Tensor psq, bool do_post, int64_t iters, double norm_eps, double hc_eps) {
    TORCH_CHECK(res.dim() == 3 && res.size(1) == 4 && res.scalar_type() == at::kBFloat16 && res.is_contiguous(),
                "v4_mhc_step: res must be a contiguous bf16 [B, 4, D]");
    const int B = res.size(0), D = res.size(2);
    TORCH_CHECK(D % SW == 0 && D / SW <= 8, "v4_mhc_step: D must be a multiple of 512, at most 4,096; got ", D);
    const int nsplit = D / SW;
    TORCH_CHECK(fn.scalar_type() == at::kBFloat16 && fn.is_contiguous() && fn.size(0) == MIX && fn.size(1) == 4L * D,
                "v4_mhc_step: fn must be a contiguous bf16 [24, 4*D]");
    TORCH_CHECK(pmix.numel() >= (int64_t)B * nsplit * MIX && psq.numel() >= (int64_t)B * nsplit, "v4_mhc_step: scratch too small");
    if (B == 0) return;
    const auto* prop = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(prop->major >= 8, "v4_mhc_step needs sm_80 or newer (bf16 mma.sync, cp.async)");
    auto st = at::cuda::getCurrentCUDAStream();
    auto bf = [](const torch::Tensor& t) { return reinterpret_cast<__nv_bfloat16*>(t.data_ptr()); };
    const float* pp = do_post ? post.data_ptr<float>() : nullptr;
    const float* cp = do_post ? comb.data_ptr<float>() : nullptr;
    const __nv_bfloat16* xp = do_post ? bf(x) : nullptr;
    const int nb = (B + 16 * kWarps - 1) / (16 * kWarps);
    dim3 grid(nb * nsplit);
    const __nv_bfloat16* rp = bf(res);
    if (do_post) launch_pre<true>(grid, st, xp, rp, pp, cp, bf(fn), bf(stream), pmix.data_ptr<float>(),
                                  psq.data_ptr<float>(), B, D, nsplit);
    else launch_pre<false>(grid, st, xp, rp, pp, cp, bf(fn), bf(stream), pmix.data_ptr<float>(),
                           psq.data_ptr<float>(), B, D, nsplit);
    // rows per CTA: each CTA pays its Sinkhorn prologue once, with the memory idle, so the grid is
    // kept near one wave (2 CTAs per SM): 8 rows up to ~2,400 rows, then 16, then 32
    int sms = 148;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, res.get_device());
    const long per = (long)B / (2L * sms);
#define TND_MHC_NORM(RP) mhc_norm_kernel<RP><<<(B + RP - 1) / RP, 256, 0, st>>>(do_post ? bf(stream) : bf(res), \
        pmix.data_ptr<float>(), psq.data_ptr<float>(), hc_scale.data_ptr<float>(), hc_base.data_ptr<float>(), \
        bf(norm_weight), bf(out), post2.data_ptr<float>(), comb2.data_ptr<float>(), pre2.data_ptr<float>(), B, D, \
        nsplit, (int)iters, (float)norm_eps, (float)hc_eps)
    if (per >= 24) TND_MHC_NORM(32); else if (per >= 12) TND_MHC_NORM(16); else TND_MHC_NORM(8);
#undef TND_MHC_NORM
}


// The small-row pair (see `mhc_pre_small_kernel`): the same arguments as `v4_mhc_step`, at most `kSmallMaxRows` rows,
// D a multiple of 2,048 and at most 4,096. `pdl`: launch both kernels with programmatic stream serialization.
void v4_mhc_step_small(torch::Tensor x, torch::Tensor res, torch::Tensor post, torch::Tensor comb, torch::Tensor fn,
                       torch::Tensor hc_scale, torch::Tensor hc_base, torch::Tensor norm_weight, torch::Tensor stream,
                       torch::Tensor out, torch::Tensor post2, torch::Tensor comb2, torch::Tensor pre2,
                       torch::Tensor pmix, torch::Tensor psq, bool do_post, int64_t iters, double norm_eps,
                       double hc_eps, bool pdl) {
    TORCH_CHECK(res.dim() == 3 && res.size(1) == 4 && res.scalar_type() == at::kBFloat16 && res.is_contiguous(),
                "v4_mhc_step_small: res must be a contiguous bf16 [B, 4, D]");
    const int B = res.size(0), D = res.size(2);
    TORCH_CHECK(B <= kSmallMaxRows, "v4_mhc_step_small: at most ", kSmallMaxRows, " rows, got ", B);
    TORCH_CHECK(D % (8 * kYWarps * 32) == 0 && D / (8 * kYWarps * 32) <= 2 && D % SW == 0,
                "v4_mhc_step_small: D must be 2,048 or 4,096; got ", D);
    const int nsplit = D / SW;
    TORCH_CHECK(fn.scalar_type() == at::kBFloat16 && fn.is_contiguous() && fn.size(0) == MIX && fn.size(1) == 4L * D,
                "v4_mhc_step_small: fn must be a contiguous bf16 [24, 4*D]");
    TORCH_CHECK(pmix.numel() >= (int64_t)B * nsplit * MIX && psq.numel() >= (int64_t)B * nsplit,
                "v4_mhc_step_small: scratch too small");
    if (B == 0) return;
    auto st = at::cuda::getCurrentCUDAStream();
    auto bf = [](const torch::Tensor& t) { return reinterpret_cast<__nv_bfloat16*>(t.data_ptr()); };
    const float* pp = do_post ? post.data_ptr<float>() : nullptr;
    const float* cp = do_post ? comb.data_ptr<float>() : nullptr;
    const __nv_bfloat16* xp = do_post ? bf(x) : nullptr;
    const __nv_bfloat16* rp = bf(res);
    const __nv_bfloat16* fp = bf(fn);
    __nv_bfloat16* sp = bf(stream);
    float* mp = pmix.data_ptr<float>();
    float* qp = psq.data_ptr<float>();
    cudaLaunchConfig_t cfg = {};
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.stream = st;
    cfg.attrs = attr;
    cfg.numAttrs = pdl ? 1 : 0;
    cfg.blockDim = dim3(kSmallThreads, 1, 1);
    // fewer than 8 rows: 2 logits a CTA (12 tiles); more: 3 (8 tiles)
#define TND_MHC_SMALL(P, TN) do { cfg.gridDim = dim3(B, nsplit, (MIX + TN - 1) / TN); \
        C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, mhc_pre_small_kernel<P, TN>, xp, rp, pp, cp, fp, sp, mp, qp, D, nsplit)); \
    } while (0)
    if (do_post) { if (B < 8) TND_MHC_SMALL(true, 2); else TND_MHC_SMALL(true, 3); }
    else { if (B < 8) TND_MHC_SMALL(false, 2); else TND_MHC_SMALL(false, 3); }
#undef TND_MHC_SMALL
    cfg.gridDim = dim3(B, 1, 1);
    cfg.blockDim = dim3((kYWarps + 1) * 32, 1, 1);
    const __nv_bfloat16* srcp = do_post ? sp : rp;
    const __nv_bfloat16* nwp = bf(norm_weight);
    const float* mpc = mp;
    const float* qpc = qp;
    const float* scp = hc_scale.data_ptr<float>();
    const float* bsp = hc_base.data_ptr<float>();
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, mhc_norm_ws_kernel, srcp, mpc, qpc, scp, bsp, nwp, bf(out),
                                      post2.data_ptr<float>(), comb2.data_ptr<float>(), pre2.data_ptr<float>(), D, nsplit,
                                      (int)iters, (float)norm_eps, (float)hc_eps));
}
}  // namespace tnd

#ifdef TND_MHC_PROTO
#define TND_MHC_NS tnd_mhc_proto
#else
#define TND_MHC_NS tnd_paged
#endif
#define TND_MHC_FRAG(ns, m) TORCH_LIBRARY_FRAGMENT(ns, m)
#define TND_MHC_IMPL(ns, k, m) TORCH_LIBRARY_IMPL(ns, k, m)
TND_MHC_FRAG(TND_MHC_NS, m) {
    m.def("v4_mhc_step(Tensor x, Tensor res, Tensor post, Tensor comb, Tensor fn, Tensor hc_scale, Tensor hc_base, "
          "Tensor norm_weight, Tensor(a!) stream, Tensor(b!) out, Tensor(c!) post2, Tensor(d!) comb2, Tensor(e!) pre2, "
          "Tensor(f!) pmix, Tensor(g!) psq, bool do_post, int iters, float norm_eps, float hc_eps) -> ()");
    m.def("v4_mhc_step_small(Tensor x, Tensor res, Tensor post, Tensor comb, Tensor fn, Tensor hc_scale, Tensor hc_base, "
          "Tensor norm_weight, Tensor(a!) stream, Tensor(b!) out, Tensor(c!) post2, Tensor(d!) comb2, Tensor(e!) pre2, "
          "Tensor(f!) pmix, Tensor(g!) psq, bool do_post, int iters, float norm_eps, float hc_eps, bool pdl) -> ()");
}
TND_MHC_IMPL(TND_MHC_NS, CUDA, m) {
    m.impl("v4_mhc_step", &tnd::v4_mhc_step);
    m.impl("v4_mhc_step_small", &tnd::v4_mhc_step_small);
}
