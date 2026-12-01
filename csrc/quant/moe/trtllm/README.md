# Vendored: TensorRT-LLM's SM90 mixed-input grouped-GEMM collective

Six headers, copied verbatim from FlashInfer's vendored TensorRT-LLM tree. They are the Hopper
mainloop that multiplies a **narrow weight** (MXFP4 `e2m1`, or INT4) by a **16-bit activation**,
one GEMM per expert, with a scale every 32 values of K.

qix builds one object library from them (`../../sm90/CMakeLists.txt`, `tnd_moe_gemm_sm90_obj`)
and exposes one op, `tnd_paged::moe_grouped_gemm_w4a16_sm90` (`csrc/torch_bindings.cpp`).
**Nothing here is modified.** A refresh copies upstream over these files; there is no patch to
re-apply.

## Why these and not CUTLASS's own

CUTLASS 4.5.0 ships `sm90_mma_array_tma_gmma_rs_warpspecialized_mixed_input.hpp`, the collective
behind its example 69. qix used it first (`33ed83dc`) and it cannot run gpt-oss:

| | CUTLASS stock | this collective |
|---|---|---|
| scale group | must divide the K tile (`can_implement`: `chunk_size % TileK == 0`) | fixed at 32 for `e2m1` (`DefaultWeightScaleGroupSize`), independent of the K tile |
| smallest K tile | `static_assert(K_BLOCK_MAX >= 4)` → 4 × 16 = **64** for bf16 MMA | 128: its scales are read in 64 × 128 fold blocks (`static_assert`, "TileShapeK to be a multiple of 128") |
| both together | a group of 32 forces a K tile of 32, which fails that assert | one K tile covers 4 scale groups |

MXFP4 has one scale per 32 values, so the stock collective's two rules cannot both hold. The
`/kernel-preflight` run of 2026-11-15 failed exactly there:

```
sm90_mma_array_tma_gmma_rs_warpspecialized_mixed_input.hpp(949): error: static assertion failed
  with "Consider increasing TileShapeK"  static_assert(K_BLOCK_MAX >= 4, ...)
```

This collective splits the K tile into 32-wide chunks, keeps one accumulator per chunk
(`NumChunksPerTileK`), and applies each chunk's scale after its MMAs. The scale stays a raw E8M0
byte (`cutlass::float_ue8m0_t`), so nothing converts it at load.

## Where they come from

| Item | Value |
|---|---|
| Repository | https://github.com/flashinfer-ai/flashinfer (which vendors them from NVIDIA/TensorRT-LLM) |
| Commit | `0132cbc015787b0fcb04f2357ee31d405dc2b9c5` (2026-11-14) |
| Path there | `csrc/nv_internal/tensorrt_llm/cutlass_extensions/include/cutlass_extensions/` |
| Why this source | SGLang serves gpt-oss on sm_90 through FlashInfer's `cutlass_fused_moe(use_w4_group_scaling=True)`, which is this collective. Taking the headers takes the kernel SGLang runs, not a re-implementation of it. |
| Licence | Apache-2.0, NVIDIA copyright headers kept as they are |
| CUTLASS | Not vendored. These headers include only `cutlass/`, `cute/` and each other, and compile against the repository's CUTLASS 4.x checkout (`TND_CUTLASS_SM100_TAG`, v4.5.0), the same tree the two FP8 TMA kernels use. |

## The six files

| File | Lines | What it is |
|---|---:|---|
| `gemm/collective/collective_builder_mixed_input.hpp` | 42 | `CollectiveBuilderMixedInput`, the builder qix calls |
| `gemm/collective/builders/sm90_gmma_builder_mixed_input.inl` | 303 | its SM90 specialisation, and the stage count that reserves room for the folded scales |
| `gemm/collective/collective_mma_array_mixed_input.hpp` | 75 | `MixedInputScaleMode` (`kPostMma`, `kPreMmaE8M0`) and the mainloop declaration |
| `gemm/collective/sm90_mma_array_tma_gmma_rs_warpspecialized_mixed_input_.hpp` | 1406 | **the one qix builds**: `kPostMma`, scale applied per 32-wide chunk after the MMA |
| `gemm/collective/sm90_mma_array_tma_gmma_rs_warpspecialized_mixed_input_prescale.hpp` | 1310 | `kPreMmaE8M0`, MXFP4 × FP8 with the scale folded before the MMA. Not built today; it is included by the header above's own include list, so removing it would be a modification. |
| `detail/collective/mixed_input_utils.hpp` | 1324 | `DefaultWeightScaleGroupSize` (32 for `e2m1`), the FP4→BF16 lookup table, the smem layouts |

## What the collective needs from its caller

Three things, all learned on the first GPU run (2026-11-20, 2x H100, where `can_implement`
refused every gpt-oss shape before they were in place):

| need | where qix provides it |
|---|---|
| **Prebuilt TMA descriptors.** For a grouped kernel `can_implement` refuses null `ptr_A_prebuilt_tma_desc` / `ptr_B_prebuilt_tma_descs`. The mainloop never builds its own: it loads weights through one 3D descriptor indexed by the group (`a_l_coord = current_group_idx_`) and activations through `ptr_B_prebuilt_tma_descs + group`. | `build_tma_descriptors` in `../moe_grouped_gemm.cuh`: a device kernel, one warp per expert, patches the adapter's own template descriptors (address, extents, strides) and publishes them with a release fence. No host sync, so a CUDA graph captures it. |
| **Fold-block scales.** Scales are bulk-copied in 64-row × 128-K blocks of 256 bytes, byte `fm*16 + ms*4 + g` holding row `16*ms + fm`, group `g` (`SmemLayoutWeightScaleExpanded`). | `prepare_mxfp4_for_sm90` in `python/tnd/kernels/moe_gemm.py`, once at load. |
| **K and N in multiples of 128.** `can_implement` wants `K % 128 == 0` and `N % TileM == 0`. | The same load step zero-pads the weights (gpt-oss: 2880 → 2944); x keeps 2880 and TMA zero-fills the rest. |

TensorRT-LLM's launcher also uses `GemmUniversalPrecomputedScheduler`. qix uses CUTLASS's stock
`cutlass::gemm::kernel::GemmUniversal` instead: this collective reuses CUTLASS's own dispatch-policy
tag (`MainloopSm90ArrayTmaGmmaWarpSpecializedMixedInput`), so the stock grouped kernel accepts it, and
the stock kernel calls the collective's `tensors_perform_update` and `tensormaps_fence_acquire` on
every group change. Whether the precomputed scheduler is worth vendoring too is a question for G2b,
with a measurement.
