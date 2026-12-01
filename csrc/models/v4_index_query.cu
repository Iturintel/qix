// V4 decode: the lightning indexer's query, and its head weights, in one launch, one warp per (token, head).
// plan: (row 2).
//
// Layout from SGLang 0.5.23 (Apache-2.0): `fused_q_indexer_rope_hadamard_quant` in
// sglang/kernels/jit/csrc/deepseek_v4/main_norm_rope.cuh -- a warp per (token, head), 4 dims a lane, the
// 128-point Hadamard as two in-lane passes and five shuffle passes, the head weight scaled in the same
// launch. SGLang quantises to FP8 for its FP8 keys; TND's keys are FP4-rounded bf16 (or MXFP4), so the
// quantiser here is the reference's FP4 round trip.
//
// What one warp computes for token t, head h (the reference chain of `V4Indexer.decode_query`:
// `fp4_act_quant(rotate_activation(cat(q[:, :-64], apply_rotary_emb(q[:, -64:], f))), 32)`):
//   1. RoPE on dims 64..127 at the token's position, fp32 pairs (fma(re, c, -(im * s)), fma(im, c, re * s),
//      torch's complex multiply), rounded to bf16; dims 0..63 pass through.
//   2. the Walsh-Hadamard transform in fp32, Sylvester order: passes h = 1, 2, 4, ..., 64, each pair (j, j + h)
//      becoming (a + b, a - b) -- `tnd.kernels.v4_rotate.hadamard_transform`'s adds, in its order. Passes 1
//      and 2 run inside a lane (4 dims), 4..64 across lanes (shuffle xor 1..16).
//   3. times 128^-0.5 (fp32), rounded to bf16.
//   4. FP4 per 32 dims: amax (8 lanes), floored at 6 * 2^-126, scale 2^ceil(log2(amax / 6)) (from amax's
//      bits: the same scale torch's division, log2f, ceil and exp2f give a bf16 amax), value / scale rounded
//      to the e2m1 grid (nearest, ties to the even code), times the scale, bf16.
// and, given the raw head-weight row (`weights_proj(x)`, bf16), w[t, h] = float(bf16(w_raw * scale)): what
// `V4Indexer.head_weights(x).float()` gives, without its two launches.
//
// Numerics. Steps 1-4 are torch's operations in torch's order, so the output equals the torch chain bit for
// bit (tests/test_v4_index_query_cuda_gpu.py). The Triton kernel it replaces (`_index_query_kernel`) runs
// step 2 as a tensor-core product, whose fp32 sums take another order: it differs from the torch chain on
// about one value in 10^7 (its docstring), and so from this kernel.
//
// PDL: the first statement is griddepcontrol.wait (sm_90+); launched with the programmatic-serialization
// attribute when `pdl` is true; the dependents are triggered after the last global load (v4_heads_rope.cu).
#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace tnd {
namespace {

constexpr int kD = 128;          // index head dim
constexpr int kRD = 64;          // RoPE dims, the last kRD
constexpr int kWarps = 8;        // (token, head) pairs per CTA
constexpr unsigned kFull = 0xffffffffu;

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_trigger() {     // after the last global load (v4_heads_rope.cu)
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;" :::);
#endif
}
__device__ __forceinline__ float bf16r(float a) { return __bfloat162float(__float2bfloat16_rn(a)); }

// `round_to_e2m1` on a value already divided by its scale and clamped to [-6, 6]: the nearest of
// {0, .5, 1, 1.5, 2, 3, 4, 6}, ties to the even code -- rint at the grid's spacing lands on the even codes.
__device__ __forceinline__ float e2m1(float v) {
    const float m = fabsf(v);
    const float q = m < 2.0f ? rintf(m * 2.0f) * 0.5f : (m < 4.0f ? rintf(m) : rintf(m * 0.5f) * 2.0f);
    return copysignf(q, v);
}

// q [T, H * 128] bf16 (row stride sq) -> out [T, H * 128] bf16 (contiguous). hw_in [T, H] bf16 (row stride
// shw) -> hw_out [T, H] fp32 when kHW. freqs [P, 32, 2] fp32, pos [T].
template <typename PosT, bool kHW>
__global__ __launch_bounds__(kWarps * 32) void index_query_kernel(
    const __nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ out, const float* __restrict__ freqs,
    const PosT* __restrict__ pos, int n_rows, int H, int64_t sq, const __nv_bfloat16* __restrict__ hw_in,
    int64_t shw, float hw_scale, float* __restrict__ hw_out) {
    pdl_wait();
    const int lane = threadIdx.x & 31;
    const uint32_t wu = blockIdx.x * kWarps + (threadIdx.x >> 5);     // 32-bit: T * H < 2^31
    if (wu >= static_cast<uint32_t>(n_rows) * static_cast<uint32_t>(H)) return;
    const uint32_t tu = wu / static_cast<uint32_t>(H);
    const int h = static_cast<int>(wu - tu * static_cast<uint32_t>(H));
    const int64_t t = tu, work = wu;
    const uint2 raw = *reinterpret_cast<const uint2*>(q + t * sq + static_cast<int64_t>(h) * kD + 4 * lane);
    float v[4];
    {
        const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
        const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
        v[0] = __low2float(a);
        v[1] = __high2float(a);
        v[2] = __low2float(b);
        v[3] = __high2float(b);
    }
    float w = 0.0f;
    if (kHW && lane == 0) w = __bfloat162float(hw_in[t * shw + h]);
    float4 f = make_float4(1.0f, 0.0f, 1.0f, 0.0f);
    if (lane >= 16) f = *reinterpret_cast<const float4*>(freqs + static_cast<int64_t>(pos[t]) * kRD + 4 * (lane - 16));
    pdl_trigger();
    // 1. RoPE: lanes 16..31 hold dims 64..127, pairs 2 (lane - 16) and the next
    if (lane >= 16) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float re = v[2 * j], im = v[2 * j + 1];
            const float c = j ? f.z : f.x, s = j ? f.w : f.y;
            v[2 * j] = bf16r(__fmaf_rn(re, c, -__fmul_rn(im, s)));
            v[2 * j + 1] = bf16r(__fmaf_rn(im, c, __fmul_rn(re, s)));
        }
    }
    // 2. Hadamard, h = 1, 2 in the lane
    {
        const float a0 = __fadd_rn(v[0], v[1]), a1 = __fsub_rn(v[0], v[1]);
        const float a2 = __fadd_rn(v[2], v[3]), a3 = __fsub_rn(v[2], v[3]);
        v[0] = __fadd_rn(a0, a2);
        v[2] = __fsub_rn(a0, a2);
        v[1] = __fadd_rn(a1, a3);
        v[3] = __fsub_rn(a1, a3);
    }
    // h = 4 .. 64: dims j (lane bit clear) and j + h (bit set): a + b in the lower lane, a - b in the upper
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
        const bool upper = lane & m;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float o = __shfl_xor_sync(kFull, v[i], m);
            v[i] = upper ? __fsub_rn(o, v[i]) : __fadd_rn(v[i], o);
        }
    }
    // 3. orthonormal scale, bf16
    const float hs = 0.08838834764831845f;                 // 128 ** -0.5 as fp32
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = bf16r(__fmul_rn(v[i], hs));
    // 4. FP4 round trip per 32 dims (lanes 8 g .. 8 g + 7)
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
    for (int m = 4; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(kFull, amax, m));
    amax = fmaxf(amax, 6.0f * 1.1754943508222875e-38f);
    // 2^ceil(log2(amax / 6)) from amax's bits. amax = 1.m * 2^E is a bf16 value (step 3 rounded
    // it), so amax / 6 = (1.m / 1.5) * 2^(E - 2): at most 1 when 1.m <= 1.5 (the exponent stays
    // E - 2), above 1 otherwise (E - 1). The nearest bf16 above 1.5 * 2^E puts log2(amax / 6) 0.0075
    // above the integer, far past log2f's error, so torch's log2f / ceil / exp2f give the same scale
    // (0 of 33.5M values apart, tests/test_v4_index_query_cuda_gpu.py). The floor 6 * 2^-126 gives
    // E = -124, the scale 2^-126; v / sc is v * 2^-k, exact for a power of two.
    const uint32_t ab = static_cast<uint32_t>(__float_as_int(amax));
    const int k = static_cast<int>(ab >> 23) - 127 - 2 + ((ab & 0x7FFFFFu) > 0x400000u ? 1 : 0);
    const float sc = __int_as_float((k + 127) << 23);
    const float inv = __int_as_float((127 - k) << 23);
    uint2 o;
    {
        float y[4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
            y[i] = __fmul_rn(e2m1(fminf(fmaxf(__fmul_rn(v[i], inv), -6.0f), 6.0f)), sc);
        const __nv_bfloat162 a = __floats2bfloat162_rn(y[0], y[1]);
        const __nv_bfloat162 b = __floats2bfloat162_rn(y[2], y[3]);
        o.x = *reinterpret_cast<const uint32_t*>(&a);
        o.y = *reinterpret_cast<const uint32_t*>(&b);
    }
    *reinterpret_cast<uint2*>(out + work * kD + 4 * lane) = o;
    if (kHW && lane == 0) hw_out[work] = bf16r(__fmul_rn(w, hw_scale));
}

}  // namespace

// q [T, H * 128] bf16 (unit column stride, any row stride, 8-byte aligned rows) -> out [T, H * 128] bf16
// contiguous. positions [T] int32/int64; freqs [P, 32, 2] fp32. hw_in [T, H] bf16 (unit column stride) and
// hw_out [T, H] fp32 contiguous, both or neither.
void v4_index_query(torch::Tensor q, torch::Tensor out, torch::Tensor freqs, torch::Tensor positions,
                    std::optional<torch::Tensor> hw_in, std::optional<torch::Tensor> hw_out, double hw_scale,
                    bool pdl) {
    TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kBFloat16 && q.dim() == 2 && q.stride(1) == 1 &&
                    q.size(1) % kD == 0 && q.stride(0) % 4 == 0,
                "v4_index_query: q must be a CUDA bf16 [T, H * 128] tensor, unit column stride, row stride % 4");
    const int64_t T = q.size(0), H = q.size(1) / kD;
    TORCH_CHECK(out.is_cuda() && out.scalar_type() == at::kBFloat16 && out.is_contiguous() && out.numel() == T * H * kD,
                "v4_index_query: out must be a contiguous bf16 tensor of T * H * 128 values");
    TORCH_CHECK(freqs.is_cuda() && freqs.scalar_type() == at::kFloat && freqs.is_contiguous() && freqs.numel() % kRD == 0 &&
                    reinterpret_cast<uintptr_t>(freqs.data_ptr()) % 16 == 0,
                "v4_index_query: freqs must be a contiguous, 16-byte aligned fp32 [P, 32, 2] table");
    TORCH_CHECK(positions.is_cuda() && positions.dim() == 1 && positions.size(0) == T && positions.is_contiguous() &&
                    (positions.scalar_type() == at::kLong || positions.scalar_type() == at::kInt),
                "v4_index_query: positions must be a contiguous int32/int64 [T] tensor");
    TORCH_CHECK(hw_in.has_value() == hw_out.has_value(), "v4_index_query: hw_in and hw_out go together");
    if (hw_in.has_value()) {
        TORCH_CHECK(hw_in->is_cuda() && hw_in->scalar_type() == at::kBFloat16 && hw_in->dim() == 2 &&
                        hw_in->size(0) == T && hw_in->size(1) == H && hw_in->stride(1) == 1,
                    "v4_index_query: hw_in must be a bf16 [T, H] tensor with unit column stride");
        TORCH_CHECK(hw_out->is_cuda() && hw_out->scalar_type() == at::kFloat && hw_out->is_contiguous() &&
                        hw_out->numel() == T * H,
                    "v4_index_query: hw_out must be a contiguous fp32 tensor of T * H values");
    }
    if (T == 0) return;
    TORCH_CHECK(T * H < (int64_t{1} << 31), "v4_index_query: T * H < 2^31");
    const c10::cuda::CUDAGuard guard(q.device());
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(static_cast<unsigned>((T * H + kWarps - 1) / kWarps), 1, 1);
    cfg.blockDim = dim3(kWarps * 32, 1, 1);
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = pdl ? 1 : 0;
    const auto* qp = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr());
    auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    const float* fp = freqs.data_ptr<float>();
    const auto* hip = hw_in.has_value() ? reinterpret_cast<const __nv_bfloat16*>(hw_in->data_ptr()) : nullptr;
    const int64_t shw = hw_in.has_value() ? hw_in->stride(0) : 0;
    float* hop = hw_out.has_value() ? hw_out->data_ptr<float>() : nullptr;
    const int nt = static_cast<int>(T), nh = static_cast<int>(H);
    const float hs = static_cast<float>(hw_scale);
    const int64_t sq = q.stride(0);
    if (positions.scalar_type() == at::kLong) {
        const auto* pp = positions.data_ptr<int64_t>();
        if (hip) C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, &index_query_kernel<int64_t, true>, qp, op, fp, pp, nt, nh, sq, hip, shw, hs, hop));
        else C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, &index_query_kernel<int64_t, false>, qp, op, fp, pp, nt, nh, sq, hip, shw, hs, hop));
    } else {
        const auto* pp = positions.data_ptr<int32_t>();
        if (hip) C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, &index_query_kernel<int32_t, true>, qp, op, fp, pp, nt, nh, sq, hip, shw, hs, hop));
        else C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, &index_query_kernel<int32_t, false>, qp, op, fp, pp, nt, nh, sq, hip, shw, hs, hop));
    }
}

}  // namespace tnd

TORCH_LIBRARY_FRAGMENT(tnd_paged, m) {
    m.def("v4_index_query(Tensor q, Tensor(a!) out, Tensor freqs, Tensor positions, Tensor? hw_in, "
          "Tensor(b!)? hw_out, float hw_scale, bool pdl) -> ()");
}
TORCH_LIBRARY_IMPL(tnd_paged, CUDA, m) {
    m.impl("v4_index_query", &tnd::v4_index_query);
}
