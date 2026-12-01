#include <optional>
#include <torch/extension.h>
#include <vector>

// Entry points live in namespace tnd -- the SAME contract
// csrc/torch_bindings.cpp links against (see _shim_w4a16.cpp).
// marlin_w4a16_linear_torch falls back to w4a16_linear_torch, so both
// csrc/quant/marlin_w4a16.cu AND csrc/quant/w4a16_gemm.cu must be co-compiled
// into this extension.
namespace tnd {
std::vector<at::Tensor> w4a16_quantize_torch(at::Tensor w, int64_t group_size);
at::Tensor w4a16_linear_torch(at::Tensor x, at::Tensor w_packed,
                              at::Tensor scales, std::optional<at::Tensor> bias,
                              int64_t group_size);
// Production signature (csrc/torch_bindings.cpp:1551 / marlin_w4a16.cu:676):
// the optional weight_fp16 sits BEFORE bias. When present it forces the M>1
// path to stock at::linear (the anti-regression fallback, marlin_w4a16.cu:748);
// when absent (nullopt) the M>1 path launches the real mma kernel
// (marlin_w4a16.cu:755).
at::Tensor marlin_w4a16_linear_torch(at::Tensor x, at::Tensor w_packed,
                                     at::Tensor scales,
                                     std::optional<at::Tensor> weight_fp16,
                                     std::optional<at::Tensor> bias,
                                     int64_t group_size);
} // namespace tnd

// Shared engagement hooks: reference W4A16 is idx 6; Marlin fast launch is
// idx 7.
extern "C" void engage_mark_w4a16() {}
extern "C" void engage_mark_marlin_w4a16() {}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("w4a16_quantize", &tnd::w4a16_quantize_torch);
  m.def("w4a16_linear", &tnd::w4a16_linear_torch);
  // Keep the harness's historical 5-arg call site (x, w_packed, scales, bias,
  // group_size) and ALWAYS pass weight_fp16=nullopt so Gate 1/Gate 2 exercise
  // the actual mma kernel at M>1 -- never the at::linear anti-regression
  // fallback (which would silently benchmark stock cuBLAS as a false ~1.0x
  // win).
  m.def("marlin_w4a16_linear",
        [](at::Tensor x, at::Tensor w_packed, at::Tensor scales,
           std::optional<at::Tensor> bias, int64_t group_size) {
          return tnd::marlin_w4a16_linear_torch(x, w_packed, scales,
                                                /*weight_fp16=*/std::nullopt,
                                                bias, group_size);
        });
}
