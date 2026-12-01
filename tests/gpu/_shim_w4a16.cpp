#include <torch/extension.h>
#include <vector>

// Entry points live in namespace tnd — the SAME contract csrc/torch_bindings.cpp
// links against (see _shim_int8.cpp note).
namespace tnd {
std::vector<at::Tensor> w4a16_quantize_torch(at::Tensor w, int64_t group_size);
at::Tensor w4a16_linear_torch(at::Tensor x, at::Tensor w_packed, at::Tensor scales, std::optional<at::Tensor> bias, int64_t group_size);
}  // namespace tnd

extern "C" void engage_mark_w4a16() {}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("w4a16_quantize", &tnd::w4a16_quantize_torch);
  m.def("w4a16_linear", &tnd::w4a16_linear_torch);
}
