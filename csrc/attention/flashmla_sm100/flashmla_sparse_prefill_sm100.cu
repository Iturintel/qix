// TND's launcher for FlashMLA's SM100 head-64 sparse prefill (d_qk = 512).
//
// The kernel itself is vendored under flashmla/ (MIT, see flashmla/README.md
// for the commit and TND's one change, the fp8 epilogue). This file does what FlashMLA's
// csrc/api/sparse_prefill.cpp does for its own Python binding, minus the
// tensor handling, which lives in torch_bindings.cpp: it fills
// SparseAttnFwdParams and calls run_sparse_fwd_phase1_kernel.
//
// No Torch header here: the TU compiles as C++20 against CUTLASS 4.3.5-dev,
// and Torch headers would drag in <Python.h> (the trap that broke the sm_90a
// TU's first builds).

#include "csrc/attention/flashmla_sm100/flashmla_sparse_prefill.h"

#include <stdexcept>
#include <string>
#include <type_traits> // params.h uses std::conditional_t and does not include it

#include "kernels/params.h"
#include "kernels/sm100/prefill/sparse/fwd/head64/phase1.h"

namespace tnd {

namespace {

// log2(e). The kernel works in base 2 (exp2f), so it takes the softmax scale
// twice: as is, and multiplied by log2(e). FlashMLA's api/common.h uses the
// same constant.
constexpr float kLog2E = 1.44269504f;

void require(bool ok, const char *what) {
  if (!ok) {
    throw std::invalid_argument(
        std::string("flashmla_sparse_prefill_sm100: ") + what);
  }
}

} // namespace

void flashmla_sparse_prefill_sm100(const FlashMlaSparsePrefillArgs &a) {
  // The head-64 kernel's own run() asserts the same four facts; checking them
  // here first gives the message a TND name instead of a file:line in kerutils.
  require(a.h_q == 64, "h_q must be 64 (the head-64 kernel)");
  require(a.d_qk == 512 && a.d_v == 512, "d_qk and d_v must be 512 (DeepSeek-V4)");
  require(a.topk >= 128 && a.topk % 64 == 0,
          "topk must be a multiple of 64 and at least 128");
  require(a.s_q > 0 && a.s_kv > 0, "s_q and s_kv must be positive");

  SparseAttnFwdParams p{};
  p.s_q = a.s_q;
  p.s_kv = a.s_kv;
  p.h_q = a.h_q;
  p.h_kv = 1;
  p.d_qk = a.d_qk;
  p.d_v = a.d_v;
  p.topk = a.topk;
  p.sm_scale = a.sm_scale;
  p.sm_scale_div_log2 = a.sm_scale * kLog2E;

  p.q = reinterpret_cast<cutlass::bfloat16_t *>(const_cast<void *>(a.q));
  p.kv = reinterpret_cast<cutlass::bfloat16_t *>(const_cast<void *>(a.kv));
  p.indices = const_cast<int *>(reinterpret_cast<const int *>(a.indices));
  p.attn_sink = const_cast<float *>(a.attn_sink);
  p.topk_length = const_cast<int *>(reinterpret_cast<const int *>(a.topk_length));

  p.stride_q_s_q = a.stride_q_s;
  p.stride_q_h_q = a.stride_q_h;
  p.stride_kv_s_kv = a.stride_kv_s;
  // One KV head: the head stride is never stepped, but it is one row.
  p.stride_kv_h_kv = a.d_qk;
  p.stride_indices_s_q = a.stride_indices_s;
  p.stride_indices_h_kv = a.topk;

  p.out = reinterpret_cast<cutlass::bfloat16_t *>(a.out);
  p.max_logits = a.max_logits;
  p.lse = a.lse;
  p.out_fp8 = static_cast<uint8_t *>(a.out_fp8);
  p.out_sf = static_cast<uint8_t *>(a.out_sf);
  p.rope_freqs = a.rope_freqs;
  p.rope_pos = a.rope_pos;
  p.sf_ld = a.sf_ld;

  // The head-64 kernel hands rows to CTAs with cluster launch control and
  // never reads num_sm.
  p.num_sm = 0;
  p.stream = a.stream;

  sm100::prefill::sparse_fwd::head64::run_sparse_fwd_phase1_kernel<
      SparseAttnFwdMode::Prefill, 512>(p);
}

} // namespace tnd
