# Vendored: FlashMLA SM100 head-64 sparse prefill

These files are copied from FlashMLA. They are the SM100
(Blackwell) sparse-attention prefill kernel for 64 query heads, plus the headers
it includes. qix compiles them into one object library
(`../CMakeLists.txt`, `tnd_flashmla_sm100_obj`) and exposes one op,
`tnd_paged::flashmla_sparse_prefill` (`csrc/torch_bindings.cpp`).

qix changes one thing: the fp8 epilogue. `params.h` gains five `SparseAttnFwdParams`
fields (`out_fp8`, `out_sf`, `rope_freqs`, `rope_pos`, `sf_ld`, all marked "qix"),
`config.h`'s `TmaParams` gains `tensor_map_o_fp8`, and `phase1.cuh` gains the branch that
uses them (`if (params.out_fp8 != nullptr)`, before the bf16 store loop) plus that map's
encode in `run()`. With `out_fp8` unset the kernel writes what upstream's writes. A
refresh copies upstream over these files and re-applies that branch.

## Where they come from

| Item | Value |
|---|---|
| Repository | https://github.com/vllm-project/FlashMLA (vLLM's fork of https://github.com/deepseek-ai/FlashMLA) |
| Commit | `0eee43b12f034b657133cf2afca6a72ebb6efccf` (2026-09-14, "Don't let nvcc 13.0 instantiate discarded `if constexpr` branches (#24)") |
| Why this commit | vLLM 0.30.0 builds exactly this commit: `cmake/external_projects/flashmla.cmake`, `GIT_TAG 0eee43b12f034b657133cf2afca6a72ebb6efccf` |
| Upstream sync point | The fork's README says it tracks deepseek-ai/FlashMLA through `07a1089857b63e74e3133630c02b083b75e8d4b2`. Of the files here, the fork changed only `csrc/kernels/params.h` and `csrc/kernels/sm100/helpers.h` (NVFP4 decode additions the prefill kernel does not use). |
| CUTLASS | Not vendored. FlashMLA's `csrc/cutlass` submodule pins NVIDIA/cutlass `147f5673d0c1c3dcf66f78d677fd647e4a020219` (CUTLASS 4.3.5-dev). The root `CMakeLists.txt` downloads that commit's tarball, SHA-256 `9f6c53320a85b4a570975e557918cde65168cd311f081920446c238437347dc6` (the same pin SGLang's `sgl-kernel/cmake/flashmla.cmake` uses). |
| License | MIT, Copyright (c) 2025 DeepSeek. The full text is `LICENSE` in this directory and the `debian/copyright` stanza for this path. |

## What is here, and what is not

Kept: the files the head-64, `d_qk = 512` prefill kernel includes, and nothing
else.

| Path | Role |
|---|---|
| `csrc/kernels/sm100/prefill/sparse/fwd/head64/phase1.h` | Declaration of `run_sparse_fwd_phase1_kernel` |
| `csrc/kernels/sm100/prefill/sparse/fwd/head64/phase1.cuh` | The kernel and its host launcher |
| `csrc/kernels/sm100/prefill/sparse/fwd/head64/config.h` | Tile sizes, shared-memory plan, MMA atoms |
| `csrc/kernels/sm100/prefill/sparse/fwd/head64/instantiations/phase1_h64_k512.cu` | The one instantiation qix compiles |
| `csrc/kernels/params.h`, `defines.h`, `utils.h` | `SparseAttnFwdParams` and shared helpers |
| `csrc/kernels/sm100/helpers.h`, `common_subroutine.h` | SM100 device helpers the kernel calls |
| `csrc/kerutils/include/kerutils/{kerutils.cuh,host,common,device}` | FlashMLA's kernel utilities (TMA, UMMA, cluster launch control) |

Left out:
- every decode kernel, the head-128 and small-top-k prefill kernels, the
  `d_qk = 576` (V3.2) instantiation, the fused norm/rope prefill, the dense
  kernels and the SM90 kernels;
- `csrc/api/**` and `kerutils/supplemental/**`: FlashMLA's Torch stable-ABI
  binding. qix binds the kernel in `csrc/torch_bindings.cpp` and
  `../flashmla_sparse_prefill_sm100.cu` instead;
- the Python package, tests and benchmarks.

`tests/test_v4_flashmla_prefill.py` checks that every `#include "..."` here
resolves to a file in this directory, so a refresh that needs a new header fails
on the CPU, not in nvcc.

## How to refresh

1. Read the FlashMLA commit the target vLLM release pins in
   `cmake/external_projects/flashmla.cmake`.
2. Check out that commit and copy the paths in the table above over these
   files, then re-apply the fp8 epilogue (above).
3. Read the commit's `csrc/cutlass` submodule pin. If it moved, update the URL
   and SHA-256 in the root `CMakeLists.txt` (`TND_FLASHMLA_CUTLASS_URL`,
   `TND_FLASHMLA_CUTLASS_SHA256`).
4. Update the commit in this file and anywhere else that records the pinned
   FlashMLA commit.
5. Run `tests/test_v4_flashmla_prefill.py` (CPU), then the Build & Package
   workflow and `tests/test_v4_flashmla_prefill_gpu.py` on a Blackwell node.
