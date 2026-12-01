#include <torch/extension.h>
#include <vector>

// Entry points live in namespace tnd — the SAME contract csrc/torch_bindings.cpp
// links against. Binding them here namespace-qualified means the harness fails
// exactly where the release verify step would (dlopen undefined-symbol parity).
namespace tnd {
std::vector<at::Tensor> int8_quantize_rows_torch(at::Tensor src);
at::Tensor int8_w8a8_linear_torch(at::Tensor x, at::Tensor w_s8, at::Tensor w_scale, std::optional<at::Tensor> bias);
}  // namespace tnd

extern "C" void engage_mark_int8_w8a8() {}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("int8_quantize_rows", &tnd::int8_quantize_rows_torch);
  m.def("int8_w8a8_linear", &tnd::int8_w8a8_linear_torch);
}
