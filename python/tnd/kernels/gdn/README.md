# `tnd.kernels.gdn`: Gated DeltaNet forward kernels from flash-linear-attention

This package holds the Triton forward kernels of the Gated DeltaNet linear-attention layers that
Qwen3-Next, Qwen3.5 and Qwen3.6 use. They are copied from flash-linear-attention.
`python/tnd/models/qwen3_x_moe.py` calls them on CUDA (`_gdn_kernels`): the chunk kernel for each
prompt row (`0d6b000d9`) and the fused recurrent kernel for decode rows, reading and writing state
slots in place (`c37312ecb`). Since 2026-12-17 the decode rows run in two kernels: qix's own
`conv_decode.py` (the causal conv window update), then the recurrent kernel with the gates computed
inside it (plan W3.6a/b, `docs/models/plans/plan-2026-12-15-hopper-win-qwen36-gptoss.md`).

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
| `conv_decode.py` | none: written by qix | `conv_decode_update`: one decode step of the depthwise causal conv. It reads each row's window from slot `read` (a `fresh == 0` row reads nothing), appends the step's column, applies conv and SiLU, writes the window to slot `write`, and writes q, k and v as three contiguous blocks. A row whose slot already holds its position (`applied == pos`) keeps its window and is flagged `done`. vLLM's equivalent is `causal_conv1d_update` |
| `fused_decode.py` | none: written by qix (the decode pair of SGLang's `gdn_backend.py` is the reference) | `fused_gdn_decode`: a decode step's gates, delta rule, state update, bf16 cast, gated RMSNorm and `applied` store in one kernel. It reads z, b and a in place from the merged projection |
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
| `_fused_gdn_decode_kernel` | `fused_decode.launch_config` | BV = V (one program per row and value head); num_warps = min(8, K*V / 2,048): 8 at K = V = 128. UNMEASURED |

## Other changes to upstream code

- `chunk_delta_h.py`: the chunk loop variable is cast with `tl.cast(i_t, tl.int64)` instead of
  `i_t.to(tl.int64)`. Compiled, the two are the same operation. Under `TRITON_INTERPRET=1` the loop
  variable is a Python int, which has no `.to`.
- `fused_recurrent.py`: three added arguments, `state_read_indices`, `state_write_indices` and
  `state_keep`. All default to `None`, and then the kernel is upstream's. With the indices,
  `initial_state` is a pool `[slots, HV, K, V]` and `inplace_final_state=True`: sequence `i` reads
  slot `read[i]` times `keep[i]` (`0` skips the load and starts from zero) and stores slot
  `write[i]`, as vLLM's `fused_recurrent_gated_delta_rule` does with `ssm_state_indices`. A negative
  index skips the sequence and leaves its output unwritten. The programs run in no order, so no
  sequence's write slot may be another sequence's read slot. The decode branch of `qwen3_x_moe.py`
  calls it this way and does no gather, `* fresh` or scatter of the state. A fourth argument,
  `row_frozen` (2026-12-17), runs a flagged sequence with decay 0 and beta 0: its state is stored back
  unchanged and its output reads the stored state. The decode branch passes the `done` flags of
  `conv_decode_update` there, for a step that is run again after this layer already advanced.
- `softplus.py`: the inline-PTX softplus runs only on an NVIDIA GPU outside the interpreter. The
  interpreter cannot run inline assembly and takes the `tl.log(1 + tl.exp(x))` form.
- `layernorm_gated.py`: the masked load of the gate `g` passes `other=0.`. Upstream passes none, so with
  `is_rms_norm=False` and `norm_before_gate=False` the lanes past `D` (when `D` is not a power of two)
  enter the mean through the undefined gate values. The one caller, `rmsnorm_gated`, runs with
  `is_rms_norm=True`, which masks those lanes before the variance, so no served path changes.
- `chunk_fwd_intra.py`: the precision rule is upstream's default without the environment
  override. With Triton 3.4.0 (torch 2.8.0's pin, `setup.py:118`) it solves the 16x16 diagonal
  blocks by IEEE forward substitution and runs the off-diagonal products in TF32.

## Differences from the torch path in `qwen3_x_moe.py` to know before wiring

- `rmsnorm_gated` computes `rmsnorm(x) * w * silu(z)` in fp32 and casts once. The torch
  `GatedRMSNorm` casts `rmsnorm(x)` to the model dtype before multiplying by `w`. In bf16 the two
  differ by one rounding of the normalised value.
- Upstream registers `triton.set_allocator` on Blackwell, because Triton can emit global scratch
  memory for some kernels there (triton #10002). This package does not, and no qix module sets an
  allocator today. L2/L3 must check the kernels on sm_100 before relying on them there.
- `prepare_chunk_indices` on a CUDA `cu_seqlens` reads the chunk count on the host (one device
  sync). Pass `cu_seqlens_cpu`, or use `use_graph=True` with a padded `cu_seqlens`, on the hot path.

## Tuple verify

`verify_tuples.py` is qix's own (not vendored). A speculative verify step runs `T` draft tokens
through a layer's recurrence and must not write the layer's state, because most draft tokens can be
rejected. Storing one `[HV, K, V]` state per draft position costs `K * V` values a value head (16,384
at K = V = 128). So the verify stores, per position and value head, the corrected value
`u = beta * (v - S^T k)` (`V` values), the L2-normalised key (`K` values) and the log-decay `g` (one
value): 257 at K = V = 128. A later replay applies only the accepted positions to the state slot.

| function | what it does |
|---|---|
| `fused_recurrent_verify_tuples(q, k, v, g, beta, scale, ssm, slots, u_out, k_out, g_out, ...)` | `q, k [N, T, H, K]`, `v [N, T, HV, V]`, `g, beta [N, T, HV]`. Row `i` starts from `ssm[slots[i]]` and `ssm` is never written. Returns `o [N, T, HV, V]`, the output of `fused_recurrent_gated_delta_rule` for the same rows. Writes `u_out [R, T, HV, V]`, `k_out [R, T, HV, K]` and `g_out [R, T, HV]` in fp32, tuple row `i` for row `i`. Every row has the same `T`: a caller pads shorter rows, and the replay stops at `steps[i]`. A slot below 0 or past the pool is a pad row: nothing is read or written. It takes the gate and beta sigmoid in kernel, as `fused_recurrent` does; beta is one per value head |
| `replay_verify_tuples(ssm, u, k, g, slots, rows, steps, dest=None)` | For request `i`, applies positions `0..steps[i]` of tuple row `rows[i]` to `ssm[slots[i]]` and stores the result in `ssm[dest[i]]`, or in place without `dest`. A request with `steps[i] < 0`, or a slot, destination or row index out of range, is skipped (a `-1` pad). The requests run in no order: the caller keeps the slots distinct, and no `dest[i]` equal to another request's slot |

`ssm` is one layer's view `[slots, HV, K, V]` of the store's `ssm [layers, slots + 1, HV, K, V]`:
fp32, contiguous, K outer and V inner, the layout `fused_recurrent` uses with `state_v_first=False`.

**Bit-identity contract.** Replaying positions `0..a` of the tuples gives the state the verify
recurrence holds after `a + 1` tokens, bit for bit. Both apply one function to the same stored `u`,
`k` and `g`: `decay_rank1_update`, `h = fma(k outer u, h * exp(g))` with the product `h * exp(g)`
rounded before the fma. On NVIDIA the kernels spell it as inline PTX, `mul.rn.f32` then `fma.rn.f32`,
so LLVM cannot contract across the two. The interpreter and any other target round the add as well;
verify and replay still agree with each other. The reference (`decay_rank1_update` in torch) computes
the add in fp64 and rounds once, which equals an fp32 fma except when the fp64 sum lands exactly on an
fp32 rounding tie.

`fused_recurrent`'s own state update compiles to the same pair of instructions: its sm_90 PTX at
K = V = 128, 1 warp and `BV = 16` holds 80 multiplies and 196 fmas, as this kernel's does (Triton
3.4.0, checked 2026-12-19). Bit equality between the replayed state and `fused_recurrent`'s state on a
GPU is not measured yet. Under the Triton interpreter they are equal (3 rows, `T = 4`, checked
2026-12-19).

**Backends.** `backend='auto'` runs the Triton kernel for a CUDA `ssm` when Triton imports, and a
pure-torch reference otherwise. The reference is `reference_recurrence` plus a loop over requests that
share `decay_rank1_update`. `backend='kernel'` and `'reference'` force one.

**Launch configs.** The verify kernel takes `configs.fused_recurrent`'s config (the same tile and warps
give `tl.sum` the same order of additions as `fused_recurrent`). The replay has no reduction, so its
tile cannot change a result. `replay_launch_config` picks `BV = min(32, next_pow2(V))` and `num_warps`
for 32 fp32 state values a thread (4 at K = V = 128). UNMEASURED. Measure on sm_90, sm_100/103 and
sm_120: `BV` in {16, 32, 64, 128} by `num_warps` in {1, 2, 4, 8} at K = V = 128 and `T` in {2, 4, 8},
against the same replay as `T` launches of `fused_recurrent`.

**Source.** The three stored values, the replay and its PTX rounding rule come from qvac-grid
`patches/sglang/0005-gdn-lossless-tuple-verify.patch` (https://github.com/tetherto/qvac-grid,
Apache-2.0). qix reimplements them for the `[K, V]` layout; the patch uses V first.

**Tests.** `tests/test_gdn_verify_tuples.py` has three tests: replay equals the recurrence prefix
(`torch.equal`), verify leaves `ssm` unchanged and matches a float64 delta rule, and pad or
out-of-range requests touch nothing. They run the reference on CPU tensors. Where Triton can run (a
CUDA GPU, or CPU tensors under `TRITON_INTERPRET=1`) they also run the kernels and compare them with
the reference.

## Tests

`tests/test_gdn_kernels.py` runs each kernel under the Triton interpreter on CPU tensors (fp32) and
compares it with the torch reference copied from `qwen3_x_moe.py`: the chunked prefill (packed
prompts, initial states, GVA, both gate forms), the recurrent decode (step by step) and the two
norms. It skips where Triton is not installed (macOS). `/kernel-preflight` runs it in its
container.
