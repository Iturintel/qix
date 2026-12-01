// V4 decode: the per-head RMS + RoPE of the query and the de-rotation + FP8 quantisation of the attention
// output, one warp per (row, head). plan: (row 1).
//
// Layout from SGLang 0.5.23 (Apache-2.0): `fused_q_norm_rope` in
// sglang/kernels/jit/csrc/deepseek_v4/main_norm_rope.cuh -- one warp per (token, head), 8 warps a CTA, the
// head's sum of squares reduced with warp shuffles, no shared memory, no block barrier.
//
// What each kernel replaces, bit for bit (tests/test_v4_heads_rope_cuda_gpu.py checks every byte):
//
//   v4_heads_norm_rope    `tnd.kernels.v4_decode_fused._heads_rope_kernel` (Triton, one 128-thread program per
//                         (row, head)): optional unweighted RMS over the 512 dims, the scale rounded to bf16,
//                         x * scale rounded to bf16, then RoPE on the last 64 dims at the row's position
//                         (conjugated when `inverse`). The q path of every decode step (norm on) and the
//                         o path of the bf16 wo_a route (norm off, inverse).
//   v4_heads_rope_fp8_dg  `_heads_rope_fp8_dg_kernel` / `_heads_rope_fp8_dg_tiled_kernel`: the de-rotation,
//                         the bf16 round, then one power-of-two scale per 128 values and e4m3, in the
//                         activation layout DeepGEMM's sm_100 FP8 kernels read (the int32 scale word of
//                         head h of row b at [h, b] of a [H, A_M] store, A_M = rows rounded up to 4; the
//                         pad rows get zero words). The o path of the DeepGEMM wo_a route.
//
// HOW THE BITS ARE KEPT. The Triton kernels were read in their PTX (Triton 3.6, num_warps 4, sm_100a):
//   * the sum of squares: Triton thread t holds dims 4t..4t+3 and forms fma(x3,x3, fma(x2,x2, fma(x0,x0,
//     x1*x1))); each warp of 32 threads adds with butterfly shuffles xor 16, 8, 4, 2, 1; the four warp sums
//     are added as (w0 + w2) + (w1 + w3). Here each lane holds the dims of four Triton threads, forms
//     their four partials and runs the same butterflies on them (`heads_norm_rope_kernel`), so every
//     addition has the same operands in the same order.
//   * the scale: div.full.f32 by 512, add eps, rsqrt.approx.ftz.f32, round to bf16 -- the same PTX
//     instructions, written as inline asm so nvcc cannot pick others.
//   * the rotation: Triton's layout gives each thread pair p (dims 2p, 2p+1) and pair p + 128; it folded
//     cos = 1, sin = 0 into the first, which is never a RoPE pair at 512 / 64, and kept the general form for
//     the second. The two forms round a signed zero differently (+0 against -0), so each pair here takes
//     the form its Triton thread took: q kernel, pair < 128: (fma(im, -0, 0) + re, re * 0 + im); fp8
//     kernel, pair < 128: (fma(im, -0, re), fma(re, 0, im)); pair >= 128, both: (fma(re, c, -(s * im)),
//     fma(im, c, s * re)) with (c, s) = (1, 0) outside the RoPE tail and -(s * im) computed as fma(-s, im, 0)
//     in the q kernel.
//   * the quantisation: max |y| per 128 (order-free), max(., 1e-4) * (1/448 as an fp32 constant), the
//     exponent rounded up from the bits, then y / 2^e (Triton: ex2.approx.ftz and div.full.f32; here the
//     product with 2^-e, the same value for a power-of-two divisor), clamp to +-448,
//     cvt.rn.satfinite.e4m3x2.f32.
//
// PDL: the first statement of each kernel is griddepcontrol.wait (sm_90+); the host launches with the
// programmatic-serialization attribute when `pdl` is true. Each kernel triggers its dependents after its
// last global load, as SGLang's do: the next kernel's launch and prologue overlap this one's math and
// stores, and its own griddepcontrol.wait still returns only after this grid has completed. Every kernel
// TND launches with the attribute waits before its first read (`tnd.kernels.pdl`), so the trigger moves
// no read earlier.
#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace tnd {
namespace {

constexpr int kHD = 512;        // head dim (DeepSeek-V4-Flash and -Pro)
constexpr int kRD = 64;         // RoPE dims, the last kRD of a head
constexpr int kWarps = 8;       // heads per CTA
constexpr unsigned kFull = 0xffffffffu;

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
// Lets the next kernel on the stream launch while this one finishes. Called after the last global load:
// the dependent still runs griddepcontrol.wait, which returns only when this grid has completed and its
// stores are visible, so the trigger moves the dependent's launch and prologue, never its reads.
__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;" :::);
#endif
}
__device__ __forceinline__ float div_full(float a, float b) {
    float r;
    asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
__device__ __forceinline__ float rsqrt_ftz(float a) {
    float r;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
    return r;
}
__device__ __forceinline__ float ex2_ftz(float a) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
    return r;
}
__device__ __forceinline__ float bf16r(float a) { return __bfloat162float(__float2bfloat16_rn(a)); }
__device__ __forceinline__ void unpack4(uint2 u, float* v) {
    const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&u.x);
    const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&u.y);
    v[0] = __low2float(a);
    v[1] = __high2float(a);
    v[2] = __low2float(b);
    v[3] = __high2float(b);
}
__device__ __forceinline__ uint32_t pack2(float lo, float hi) {
    const __nv_bfloat162 p = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&p);
}

// q kernel's first pair form (pair < 128, never rotated): Triton folded cos 1, sin 0 into it
__device__ __forceinline__ void pair_a_q(float& re, float& im) {
    const float ore = __fadd_rn(__fmaf_rn(im, -0.0f, 0.0f), re);
    const float oim = __fadd_rn(__fmul_rn(re, 0.0f), im);
    re = ore;
    im = oim;
}
// fp8 kernel's first pair form
__device__ __forceinline__ void pair_a_fp8(float& re, float& im) {
    const float ore = __fmaf_rn(im, -0.0f, re);
    const float oim = __fmaf_rn(re, 0.0f, im);
    re = ore;
    im = oim;
}
// the general form (pair >= 128); kNegFma: -(s * im) as fma(-s, im, 0) (the q kernel's PTX)
template <bool kNegFma>
__device__ __forceinline__ void pair_b(float& re, float& im, float c, float s) {
    const float t = kNegFma ? __fmaf_rn(-s, im, 0.0f) : -__fmul_rn(s, im);
    const float ore = __fmaf_rn(re, c, t);
    const float oim = __fmaf_rn(im, c, __fmul_rn(s, re));
    re = ore;
    im = oim;
}

// One warp per (row, head) of x [n_rows, H, 512] bf16 (row stride sxb, heads contiguous) -> out (row stride
// sob). freqs: [P, 32, 2] fp32 (cos, sin) per RoPE pair; pos [n_rows].
//
// Lane l reads two 16-byte vectors: half k (0, 1) holds dims 256 k + 8 l .. + 7, i.e. Triton threads
// t = 2 l + j (j = 0, 1) of Triton warp 2 k + (l >= 16), relabelled 2 (l mod 16) + j inside it. Triton's
// butterfly over a warp's 32 threads (xor 16, 8, 4, 2, 1 on t) is then xor 8, 4, 2, 1 on the lane (inside
// each half-warp of 16 lanes) and, last, the sum of the lane's two partials (t xor 1 = the other j). After
// it, lanes 0..15 hold Triton warps 0 (half 0) and 2 (half 1), lanes 16..31 warps 1 and 3; one shuffle
// xor 16 gives every lane (w0 + w2) + (w1 + w3), Triton's cross-warp order.
template <typename PosT, bool kNorm, bool kInverse>
__global__ __launch_bounds__(kWarps * 32) void heads_norm_rope_kernel(
    const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out, const float* __restrict__ freqs,
    const PosT* __restrict__ pos, int n_rows, int H, int64_t sxb, int64_t sob, float eps) {
    pdl_wait();
    const int lane = threadIdx.x & 31;
    // 32-bit index math (the host checks n_rows * H < 2^31): a 64-bit division is ~70 instructions
    const uint32_t work = blockIdx.x * kWarps + (threadIdx.x >> 5);
    if (work >= static_cast<uint32_t>(n_rows) * static_cast<uint32_t>(H)) return;
    const uint32_t bu = work / static_cast<uint32_t>(H);
    const int h = static_cast<int>(work - bu * static_cast<uint32_t>(H));
    const int64_t b = bu;
    const __nv_bfloat16* xp = x + b * sxb + static_cast<int64_t>(h) * kHD + 8 * lane;
    __nv_bfloat16* op = out + b * sob + static_cast<int64_t>(h) * kHD + 8 * lane;
    const uint4 r0 = *reinterpret_cast<const uint4*>(xp);
    const uint4 r1 = *reinterpret_cast<const uint4*>(xp + 256);
    // the RoPE tail is half 1, lanes 24..31: pairs 224 + 4 (lane - 24) .. + 3
    float4 fa = make_float4(1.0f, 0.0f, 1.0f, 0.0f), fb = fa;
    if (lane >= 24) {
        const float4* f = reinterpret_cast<const float4*>(freqs + static_cast<int64_t>(pos[b]) * kRD + 8 * (lane - 24));
        fa = f[0];
        fb = f[1];
        if (kInverse) {        // Triton's unary minus is 0 - x (+0 for a zero sine)
            fa.y = 0.0f - fa.y;
            fa.w = 0.0f - fa.w;
            fb.y = 0.0f - fb.y;
            fb.w = 0.0f - fb.w;
        }
    }
    pdl_trigger();
    float v[2][8];
    unpack4(make_uint2(r0.x, r0.y), v[0]);
    unpack4(make_uint2(r0.z, r0.w), v[0] + 4);
    unpack4(make_uint2(r1.x, r1.y), v[1]);
    unpack4(make_uint2(r1.z, r1.w), v[1] + 4);
    if (kNorm) {
        // p[k][j]: Triton thread 2 l + j's fma(x3,x3, fma(x2,x2, fma(x0,x0, x1*x1))) in half k
        float p[2][2];
#pragma unroll
        for (int k = 0; k < 2; ++k) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const float* e = v[k] + 4 * j;
                p[k][j] = __fmaf_rn(e[3], e[3], __fmaf_rn(e[2], e[2], __fmaf_rn(e[0], e[0], __fmul_rn(e[1], e[1]))));
            }
        }
#pragma unroll
        for (int off = 8; off >= 1; off >>= 1) {
#pragma unroll
            for (int k = 0; k < 2; ++k) {
#pragma unroll
                for (int j = 0; j < 2; ++j) p[k][j] = __fadd_rn(p[k][j], __shfl_xor_sync(kFull, p[k][j], off));
            }
        }
        const float wa = __fadd_rn(p[0][0], p[0][1]);     // Triton warp (l >= 16)
        const float wb = __fadd_rn(p[1][0], p[1][1]);     // Triton warp 2 + (l >= 16)
        const float mine = __fadd_rn(wa, wb);             // (w0 + w2) in lanes 0..15, (w1 + w3) above
        const float ss = __fadd_rn(mine, __shfl_xor_sync(kFull, mine, 16));
        const float r = bf16r(rsqrt_ftz(__fadd_rn(div_full(ss, 512.0f), eps)));
#pragma unroll
        for (int k = 0; k < 2; ++k) {
#pragma unroll
            for (int i = 0; i < 8; ++i) v[k][i] = bf16r(__fmul_rn(v[k][i], r));
        }
    }
    // half 0: pairs 4 l .. 4 l + 3 (< 128, the first form); half 1: pairs 128 + 4 l .. (the general form)
#pragma unroll
    for (int j = 0; j < 4; ++j) pair_a_q(v[0][2 * j], v[0][2 * j + 1]);
    pair_b<true>(v[1][0], v[1][1], fa.x, fa.y);
    pair_b<true>(v[1][2], v[1][3], fa.z, fa.w);
    pair_b<true>(v[1][4], v[1][5], fb.x, fb.y);
    pair_b<true>(v[1][6], v[1][7], fb.z, fb.w);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        uint4 o;
        o.x = pack2(v[k][0], v[k][1]);
        o.y = pack2(v[k][2], v[k][3]);
        o.z = pack2(v[k][4], v[k][5]);
        o.w = pack2(v[k][6], v[k][7]);
        *reinterpret_cast<uint4*>(op + 256 * k) = o;
    }
}

// One warp per (row, head): x [n_rows, H, 512] bf16 contiguous -> q [n_rows, H * 512] e4m3 and the scale
// words s [H, a_m] int32 (head h's four UE8M0 bytes, group g in byte g). Warps of rows n_rows .. a_m - 1
// write zero words. Lane l holds dims 16 l .. 16 l + 15; group g (dims 128 g ..) is lanes 8 g .. 8 g + 7.
template <typename PosT, bool kInverse>
__global__ __launch_bounds__(kWarps * 32) void heads_rope_fp8_dg_kernel(
    const __nv_bfloat16* __restrict__ x, uint8_t* __restrict__ q, int32_t* __restrict__ s,
    const float* __restrict__ freqs, const PosT* __restrict__ pos, int n_rows, int H, int a_m) {
    pdl_wait();
    const int lane = threadIdx.x & 31;
    const uint32_t work = blockIdx.x * kWarps + (threadIdx.x >> 5);     // 32-bit: a_m * H < 2^31
    if (work >= static_cast<uint32_t>(a_m) * static_cast<uint32_t>(H)) return;
    const uint32_t bu = work / static_cast<uint32_t>(H);
    const int h = static_cast<int>(work - bu * static_cast<uint32_t>(H));
    const int64_t b = bu;
    if (b >= n_rows) {
        if (lane == 0) s[static_cast<int64_t>(h) * a_m + b] = 0;
        return;
    }
    const int64_t base = (b * H + h) * kHD + 16 * lane;
    const uint4 r0 = *reinterpret_cast<const uint4*>(x + base);
    const uint4 r1 = *reinterpret_cast<const uint4*>(x + base + 8);
    float v[16];
    unpack4(make_uint2(r0.x, r0.y), v);
    unpack4(make_uint2(r0.z, r0.w), v + 4);
    unpack4(make_uint2(r1.x, r1.y), v + 8);
    unpack4(make_uint2(r1.z, r1.w), v + 12);
    // pairs 8 lane .. 8 lane + 7; < 128 for lanes 0..15; the tail (>= 224) is lanes 28..31
    float4 fr[4];
    if (lane >= 28) {
        const float4* f = reinterpret_cast<const float4*>(freqs + static_cast<int64_t>(pos[b]) * kRD + 16 * (lane - 28));
#pragma unroll
        for (int j = 0; j < 4; ++j) fr[j] = f[j];
    }
    pdl_trigger();
    if (lane < 16) {
#pragma unroll
        for (int j = 0; j < 8; ++j) pair_a_fp8(v[2 * j], v[2 * j + 1]);
    } else if (lane < 28) {
#pragma unroll
        for (int j = 0; j < 8; ++j) pair_b<false>(v[2 * j], v[2 * j + 1], 1.0f, 0.0f);
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            pair_b<false>(v[4 * j], v[4 * j + 1], fr[j].x, kInverse ? (0.0f - fr[j].y) : fr[j].y);
            pair_b<false>(v[4 * j + 2], v[4 * j + 3], fr[j].z, kInverse ? (0.0f - fr[j].w) : fr[j].w);
        }
    }
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        v[i] = bf16r(v[i]);
        amax = fmaxf(amax, fabsf(v[i]));
    }
#pragma unroll
    for (int off = 4; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(kFull, amax, off));
    const float a = __fmul_rn(fmaxf(amax, 1e-4f), __int_as_float(0x3B124925));   // * (1 / 448)
    const int e = static_cast<int>((static_cast<uint32_t>(__float_as_int(a)) + 0x7FFFFFu) >> 23) - 127;
    // y / 2^e as y * 2^-e: div.full.f32 by a power of two is that product (its reciprocal is exact);
    // tests/test_v4_heads_rope_cuda_gpu.py compares every byte with the Triton kernel's div.full
    const float inv = ex2_ftz(static_cast<float>(-e));
    uint32_t pk[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float y[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) y[k] = fminf(fmaxf(__fmul_rn(v[4 * i + k], inv), -448.0f), 448.0f);
        const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(y[0], y[1]), __NV_SATFINITE, __NV_E4M3);
        const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(make_float2(y[2], y[3]), __NV_SATFINITE, __NV_E4M3);
        pk[i] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
    }
    *reinterpret_cast<uint4*>(q + base) = make_uint4(pk[0], pk[1], pk[2], pk[3]);
    // the head's scale word: byte g = e of group g + 127, from lanes 0, 8, 16, 24
    const uint32_t byte = static_cast<uint32_t>(e + 127) & 0xFFu;
    const uint32_t b1 = __shfl_sync(kFull, byte, 8), b2 = __shfl_sync(kFull, byte, 16),
                   b3 = __shfl_sync(kFull, byte, 24);
    if (lane == 0) s[static_cast<int64_t>(h) * a_m + b] = static_cast<int32_t>(byte | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

template <typename Kern, typename... Args>
void launch(Kern kern, int64_t warps, bool pdl, cudaStream_t st, Args... args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(static_cast<unsigned>((warps + kWarps - 1) / kWarps), 1, 1);
    cfg.blockDim = dim3(kWarps * 32, 1, 1);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = st;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = pdl ? 1 : 0;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, args...));
}

void check_common(const torch::Tensor& x, const torch::Tensor& freqs, const torch::Tensor& positions,
                  const char* name) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() == 3 && x.size(2) == kHD &&
                    x.stride(2) == 1 && x.stride(1) == kHD && x.stride(0) % 8 == 0 &&
                    reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0,
                name, ": x must be a 16-byte aligned CUDA bf16 [B, H, 512] tensor with contiguous heads and a "
                "row stride divisible by 8");
    TORCH_CHECK(freqs.is_cuda() && freqs.scalar_type() == at::kFloat && freqs.is_contiguous() &&
                    freqs.numel() % kRD == 0 && reinterpret_cast<uintptr_t>(freqs.data_ptr()) % 16 == 0,
                name, ": freqs must be a contiguous, 16-byte aligned fp32 [P, 32, 2] table (cos, sin per pair)");
    TORCH_CHECK(positions.is_cuda() && positions.dim() == 1 && positions.size(0) == x.size(0) &&
                    positions.is_contiguous() &&
                    (positions.scalar_type() == at::kLong || positions.scalar_type() == at::kInt),
                name, ": positions must be a contiguous int32/int64 [B] tensor");
    TORCH_CHECK(x.device() == freqs.device() && x.device() == positions.device(), name, ": one device");
    TORCH_CHECK(x.size(1) >= 1 && x.size(1) <= (1 << 20), name, ": 1 <= heads <= 2^20");
}

}  // namespace

// x [B, H, 512] bf16 (contiguous heads, any row stride) -> out [B, H, 512] bf16 (contiguous heads, any row
// stride): `_heads_rope_kernel`'s bits. freqs [P, 32, 2] fp32, positions [B] int32/int64 on the device.
void v4_heads_norm_rope(torch::Tensor x, torch::Tensor out, torch::Tensor freqs, torch::Tensor positions,
                        double eps, bool norm, bool inverse, bool pdl) {
    check_common(x, freqs, positions, "v4_heads_norm_rope");
    TORCH_CHECK(out.is_cuda() && out.scalar_type() == at::kBFloat16 && out.dim() == 3 &&
                    out.sizes() == x.sizes() && out.stride(2) == 1 && out.stride(1) == kHD && out.stride(0) % 8 == 0 &&
                    reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0 && out.device() == x.device(),
                "v4_heads_norm_rope: out must match x's shape, with contiguous heads");
    const int64_t B = x.size(0), H = x.size(1);
    if (B == 0) return;
    TORCH_CHECK(B * H < (int64_t{1} << 31), "v4_heads_norm_rope: B * H < 2^31");
    const c10::cuda::CUDAGuard guard(x.device());
    auto st = at::cuda::getCurrentCUDAStream();
    const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    auto* opp = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    const float* fp = freqs.data_ptr<float>();
    const int nb = static_cast<int>(B), nh = static_cast<int>(H);
    const float e = static_cast<float>(eps);
    const bool p64 = positions.scalar_type() == at::kLong;
#define TND_HNR(PT, N, I)                                                                                      \
    launch(&heads_norm_rope_kernel<PT, N, I>, B * H, pdl, st, xp, opp, fp, positions.data_ptr<PT>(), nb, nh,     \
           static_cast<int64_t>(x.stride(0)), static_cast<int64_t>(out.stride(0)), e)
    if (p64) {
        if (norm) { if (inverse) TND_HNR(int64_t, true, true); else TND_HNR(int64_t, true, false); }
        else { if (inverse) TND_HNR(int64_t, false, true); else TND_HNR(int64_t, false, false); }
    } else {
        if (norm) { if (inverse) TND_HNR(int32_t, true, true); else TND_HNR(int32_t, true, false); }
        else { if (inverse) TND_HNR(int32_t, false, true); else TND_HNR(int32_t, false, false); }
    }
#undef TND_HNR
}

// x [B, H, 512] bf16 contiguous -> q [B, H * 512] e4m3 (uint8 or float8_e4m3fn view), scales [H, a_m] int32
// (a_m >= B, a multiple of 4; rows B .. a_m - 1 written 0): `_heads_rope_fp8_dg_kernel`'s bytes.
void v4_heads_rope_fp8_dg(torch::Tensor x, torch::Tensor q, torch::Tensor scales, torch::Tensor freqs,
                          torch::Tensor positions, bool inverse, bool pdl) {
    check_common(x, freqs, positions, "v4_heads_rope_fp8_dg");
    TORCH_CHECK(x.is_contiguous(), "v4_heads_rope_fp8_dg: x must be contiguous");
    const int64_t B = x.size(0), H = x.size(1);
    TORCH_CHECK(q.is_cuda() && q.is_contiguous() && q.element_size() == 1 && q.numel() == B * H * kHD &&
                    q.device() == x.device(),
                "v4_heads_rope_fp8_dg: q must be a contiguous 1-byte [B, H * 512] tensor");
    TORCH_CHECK(scales.is_cuda() && scales.scalar_type() == at::kInt && scales.dim() == 2 && scales.size(0) == H &&
                    scales.is_contiguous() && scales.size(1) >= B && scales.size(1) % 4 == 0 &&
                    scales.device() == x.device(),
                "v4_heads_rope_fp8_dg: scales must be a contiguous int32 [H, a_m] tensor, a_m >= B, a_m % 4 == 0");
    const int64_t a_m = scales.size(1);
    if (a_m == 0) return;
    TORCH_CHECK(a_m * H < (int64_t{1} << 31), "v4_heads_rope_fp8_dg: a_m * H < 2^31");
    const c10::cuda::CUDAGuard guard(x.device());
    auto st = at::cuda::getCurrentCUDAStream();
    const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    auto* qp = reinterpret_cast<uint8_t*>(q.data_ptr());
    auto* sp = scales.data_ptr<int32_t>();
    const float* fp = freqs.data_ptr<float>();
    const int nb = static_cast<int>(B), nh = static_cast<int>(H), am = static_cast<int>(a_m);
    if (positions.scalar_type() == at::kLong) {
        const auto* pp = positions.data_ptr<int64_t>();
        if (inverse) launch(&heads_rope_fp8_dg_kernel<int64_t, true>, a_m * H, pdl, st, xp, qp, sp, fp, pp, nb, nh, am);
        else launch(&heads_rope_fp8_dg_kernel<int64_t, false>, a_m * H, pdl, st, xp, qp, sp, fp, pp, nb, nh, am);
    } else {
        const auto* pp = positions.data_ptr<int32_t>();
        if (inverse) launch(&heads_rope_fp8_dg_kernel<int32_t, true>, a_m * H, pdl, st, xp, qp, sp, fp, pp, nb, nh, am);
        else launch(&heads_rope_fp8_dg_kernel<int32_t, false>, a_m * H, pdl, st, xp, qp, sp, fp, pp, nb, nh, am);
    }
}

}  // namespace tnd

TORCH_LIBRARY_FRAGMENT(tnd_paged, m) {
    m.def("v4_heads_norm_rope(Tensor x, Tensor(a!) out, Tensor freqs, Tensor positions, float eps, bool norm, "
          "bool inverse, bool pdl) -> ()");
    m.def("v4_heads_rope_fp8_dg(Tensor x, Tensor(a!) q, Tensor(b!) scales, Tensor freqs, Tensor positions, "
          "bool inverse, bool pdl) -> ()");
}
TORCH_LIBRARY_IMPL(tnd_paged, CUDA, m) {
    m.impl("v4_heads_norm_rope", &tnd::v4_heads_norm_rope);
    m.impl("v4_heads_rope_fp8_dg", &tnd::v4_heads_rope_fp8_dg);
}
