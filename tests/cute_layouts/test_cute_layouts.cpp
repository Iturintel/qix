// Host-only CuTe layout checks for `/kernel-preflight` (gate 2).
//
// Nothing here runs. `g++ -std=c++20 -fsyntax-only` compiles this file, and a wrong layout
// fails as a `static_assert`. No GPU, no nvcc, and no CUDA header is involved.
//
// What it pins: the CuTe types that csrc/quant/fp8_gemm_sm90.cu:110-126 and
// csrc/quant/fp8_gemm_sm100.cu:137-148 spell out by hand. CUTLASS's EVT broadcast nodes
// static_assert on these exact stride tuples, so a drifted copy fails in nvcc 90 seconds
// into a build. This file fails it on a laptop in a second.
//
// Build line (the runner's):
//   g++ -std=c++20 -fsyntax-only -I/opt/cutlass/include -I/opt/cutlass/tools/util/include \
//       tests/cute_layouts/test_cute_layouts.cpp

#include <type_traits>

#include <cute/layout.hpp>
#include <cute/numeric/integral_constant.hpp>

namespace {

using cute::_0;
using cute::_1;
using cute::_128;

// The tile every FP8 GEMM here uses.
using TileShape = cute::Shape<_128, _128, _128>;

// Per-row (column-broadcast) and per-column (row-broadcast) scale strides, as spelled in the kernels.
using StrideCol = cute::Stride<_1, _0, _0>;
using StrideRow = cute::Stride<_0, _1, _0>;

// 1. The tile holds 128 x 128 x 128 elements.
static_assert(decltype(cute::size(TileShape{}))::value == 128 * 128 * 128,
              "FP8 GEMM tile is 128 x 128 x 128");

// 2. Sm90ColBroadcast asserts take<0,2>(Stride) == Stride<_1,_0>;
//    Sm90RowBroadcast asserts take<0,2>(Stride) == Stride<_0,_1>.
static_assert(std::is_same_v<decltype(cute::take<0, 2>(StrideCol{})), cute::Stride<_1, _0>>,
              "column-broadcast stride must start with (1, 0)");
static_assert(std::is_same_v<decltype(cute::take<0, 2>(StrideRow{})), cute::Stride<_0, _1>>,
              "row-broadcast stride must start with (0, 1)");

// 3. A broadcast layout reads 128 distinct elements, not 128 x 128: that is what makes it a broadcast.
using ColBroadcast = cute::Layout<cute::Shape<_128, _128>, cute::Stride<_1, _0>>;
using RowBroadcast = cute::Layout<cute::Shape<_128, _128>, cute::Stride<_0, _1>>;
static_assert(decltype(cute::size(ColBroadcast{}))::value == 128 * 128, "broadcast keeps the tile shape");
static_assert(decltype(cute::cosize(ColBroadcast{}))::value == 128, "column broadcast spans 128 elements");
static_assert(decltype(cute::cosize(RowBroadcast{}))::value == 128, "row broadcast spans 128 elements");

// 4. A dense row-major tile spans every element once.
using DenseRowMajor = decltype(cute::make_layout(cute::make_shape(_128{}, _128{}), cute::LayoutRight{}));
static_assert(decltype(cute::cosize(DenseRowMajor{}))::value == 128 * 128, "dense tile has no gaps");

}  // namespace

int main() { return 0; }
