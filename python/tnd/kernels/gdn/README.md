# `tnd.kernels.gdn`: Gated DeltaNet forward kernels from flash-linear-attention

This package holds the Triton forward kernels of the Gated DeltaNet linear-attention layers that
Qwen3-Next, Qwen3.5 and Qwen3.6 use. They are copied from flash-linear-attention. No model calls
them yet: a later change wires prefill, and one after it wires decode.

## Upstream

| field | value |
|---|---|
| repository | https://github.com/fla-org/flash-linear-attention |
| commit | `fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5` (`main` on 2026-12-10; the repository has no releases, so the commit is the version) |
| license | MIT, Copyright (c) 2023-2026 Songlin Yang, Yu Zhang, Zhiyuan Li. The full licence text is in `NOTICE` at the root of this repository. `layernorm_gated.py` also carries Copyright (c) 2024, Tri Dao |

Every file keeps the upstream header and adds the commit and what changed.

## What each file holds

| file | upstream file | kept |
|---|---|---|
| `chunk.py` | `fla/ops/gated_delta_rule/chunk.py`, `chunk_fwd.py` | `chunk_gated_delta_rule`: the prefill entry and its four-stage pipeline |
| `chunk_fwd_intra.py` | `fla/ops/gated_delta_rule/chunk_fwd_intra.py`, `fla/ops/utils/solve_tril.py` | the 64-token intra-chunk solve and the w/u products |
| `chunk_delta_h.py` | `fla/ops/common/chunk_delta_h.py` | the state recurrence across chunks |
| `chunk_o.py` | `fla/ops/common/chunk_o.py` | the output of each chunk |
| `gate.py` | `fla/ops/common/gate.py` | the fused gate `-exp(A_log) * softplus(g + dt_bias)` with the chunk cumsum; beta sigmoid |
| `cumsum.py` | `fla/ops/utils/cumsum.py` | the chunk-local cumsum of a precomputed gate |
| `fused_recurrent.py` | `fla/ops/gated_delta_rule/fused_recurrent.py` | `fused_recurrent_gated_delta_rule`: the decode entry |
| `l2norm.py` | `fla/modules/norm/l2norm.py` | `l2norm_fwd` |
| `layernorm_gated.py` | `fla/modules/norm/layernorm_gated.py` | `layer_norm_fwd`, plus `rmsnorm_gated`, a thin entry with Qwen's order |
| `index.py`, `op.py`, `softplus.py` | `fla/ops/utils/` | the helpers the kernels call |
| `_utils.py` | `fla/utils/` | device flags, `input_guard` |
| `configs.py` | none (qix) | the fixed launch config of each kernel; see below |

## What was dropped

- Every backward kernel, every `torch.autograd.Function`, and the `nn.Module` wrappers. The entries
  run under `torch.no_grad()` and record no autograd graph.
- `chunk_size` 16 and 32. Only 64 is kept; it is upstream's default and the path the Qwen torch
  reference uses.
- Context parallelism (`cp_context`), `disable_recompute`, the Intel, AMD and Ascend branches, the
  backend dispatcher (`fla.backends.dispatch`) and the FlashQLA backend.
- Environment switches: `FLA_TRIL_PRECISION`, `FLA_USE_FAST_OPS`, `FLA_USE_TMA`,
  `FLA_DISABLE_BACKEND_DISPATCH`. qix sets no kernel behaviour from the environment.
- Upstream's `tensor_cache` on the chunk-index builders. A caller that runs many layers on one
  `cu_seqlens` builds `chunk_indices` once and passes it in (or passes `cu_seqlens_cpu`).

The package imports with neither `fla` nor Triton installed. `tnd/kernels/gdn/__init__.py` loads
each kernel module only when its name is first used.

## Autotune: replaced by one fixed config per kernel

Upstream autotunes seven kernels (`fla_cache_autotune` or `triton.autotune`). An autotuner
benchmarks every candidate config the first time it sees a new key. When that first call happens
inside CUDA-graph capture, the benchmark launches land in the graph or break the capture. Keys
that look stable (`H`, `K`, `V`, `BT`) do not help: the first call with them still benchmarks.

So no kernel here autotunes. `configs.py` picks one config per kernel at launch, from the GPU's
compute capability and shared memory and the head dims. These are fixed for the life of a process,
so capture and replay always launch the same compiled kernel. Each picked config is one that
upstream's own candidate list holds for that GPU class.

The first launch of a shape still JIT-compiles the kernel. Run each captured shape once before
capture, as qix's graph warm-up already does.

### Values to measure

None of these values is measured by qix. Each is UNMEASURED. Measure each on sm_90 (H100/H200),
sm_100/sm_103 (B200/B300) and sm_120 at the Qwen3.6 shapes (16 key heads, 32 value heads, head dims
128), against upstream's autotuned best for the same shape on the same GPU. Replace the value in
`configs.py` with the measured best and name the run in the comment.

| kernel | function in `configs.py` | value now |
|---|---|---|
| `l2norm_fwd_kernel` | `l2norm` | BT=16, 4 warps |
| `l2norm_fwd_kernel_row` (D > 512) | `l2norm_row` | 8 warps |
| `chunk_local_cumsum_scalar_kernel`, `chunk_gate_cumsum_fwd_scalar_kernel` | `cumsum_scalar` | 1 warp |
| `chunk_gated_delta_rule_fwd_kernel_intra_sub_chunk` | `intra_sub_chunk` | BK=64, 1 warp, 2 stages |
| `chunk_gated_delta_rule_fwd_kernel_inter_solve` | `inter_solve` | BK=BV=64, 4 warps, 2 stages (>= A100 shared memory); BK=BV=32, 2 warps, 2 stages below |
| `chunk_gated_delta_rule_fwd_kernel_h_blockdim64` | `fwd_h` | BV=32, 4 warps, 2 stages; 2 warps on Blackwell with Triton < 3.8 (upstream's race rule) |
| `chunk_fwd_kernel_o` | `fwd_o` | BK=BV=64, 4 warps, 3 stages (>= Ada shared memory); BK=BV=32, 2 warps, 3 stages below |
| `fused_recurrent_gated_delta_rule_fwd_kernel` | `fused_recurrent` | upstream's rule, unchanged: BV=16 on Hopper, else 8; 1 warp, 3 stages |

## Other changes to upstream code

- `chunk_delta_h.py`: the chunk loop variable is cast with `tl.cast(i_t, tl.int64)` instead of
  `i_t.to(tl.int64)`. Compiled, the two are the same operation. Under `TRITON_INTERPRET=1` the loop
  variable is a Python int, which has no `.to`.
- `softplus.py`: the inline-PTX softplus runs only on an NVIDIA GPU outside the interpreter. The
  interpreter cannot run inline assembly and takes the `tl.log(1 + tl.exp(x))` form.
- `chunk_fwd_intra.py`: the precision rule is upstream's default without the environment
  override. With Triton 3.4.0 (torch 2.8.0's pin, `setup.py:118`) it solves the 16x16 diagonal
  blocks by IEEE forward substitution and runs the off-diagonal products in TF32.

## Differences from the torch path in `qwen3_5_moe.py` to know before wiring

- `rmsnorm_gated` computes `rmsnorm(x) * w * silu(z)` in fp32 and casts once. The torch
  `GatedRMSNorm` casts `rmsnorm(x)` to the model dtype before multiplying by `w`. In bf16 the two
  differ by one rounding of the normalised value.
- Upstream registers `triton.set_allocator` on Blackwell, because Triton can emit global scratch
  memory for some kernels there (triton #10002). This package does not, and no qix module sets an
  allocator today. L2/L3 must check the kernels on sm_100 before relying on them there.
- `prepare_chunk_indices` on a CUDA `cu_seqlens` reads the chunk count on the host (one device
  sync). Pass `cu_seqlens_cpu`, or use `use_graph=True` with a padded `cu_seqlens`, on the hot path.

## Tests

`tests/test_gdn_kernels.py` runs each kernel under the Triton interpreter on CPU tensors (fp32) and
compares it with the torch reference copied from `qwen3_5_moe.py`: the chunked prefill (packed
prompts, initial states, GVA, both gate forms), the recurrent decode (step by step) and the two
norms. It skips where Triton is not installed (macOS). `/kernel-preflight` runs it in its
container.
