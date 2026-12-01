#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cstdint>

namespace tnd {

// Philox counter-based RNG for deterministic batched sampling.
// One kernel generates all random numbers — no per-request generator objects.
__global__ void batched_philox_sample(
    const float* __restrict__ probs,         // [num_seqs, vocab_size] (after softmax)
    int* __restrict__ sampled_tokens,        // [num_seqs]
    const uint64_t* __restrict__ seeds,      // [num_seqs]
    const uint64_t* __restrict__ offsets,    // [num_seqs]
    const int vocab_size
) {
    const int seq_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (seq_idx >= gridDim.x * blockDim.x) return;

    // Philox RNG — deterministic, no state mutation
    curandStatePhilox4_32_10_t state;
    curand_init(seeds[seq_idx], seq_idx, offsets[seq_idx], &state);
    float rand_val = curand_uniform(&state);

    // CDF-based sampling
    const float* seq_probs = probs + seq_idx * vocab_size;
    float cumsum = 0.0f;
    int selected = vocab_size - 1; // Default to last token

    for (int i = 0; i < vocab_size; ++i) {
        cumsum += seq_probs[i];
        if (cumsum >= rand_val) {
            selected = i;
            break;
        }
    }

    sampled_tokens[seq_idx] = selected;
}

// Launcher for batched sampling
void launch_batched_sampling(
    const float* probs,
    int* sampled_tokens,
    const uint64_t* seeds,
    const uint64_t* offsets,
    int num_seqs,
    int vocab_size,
    cudaStream_t stream
) {
    const int threads = 256;
    const int blocks = (num_seqs + threads - 1) / threads;

    batched_philox_sample<<<blocks, threads, 0, stream>>>(
        probs, sampled_tokens, seeds, offsets, vocab_size);
}

} // namespace tnd
