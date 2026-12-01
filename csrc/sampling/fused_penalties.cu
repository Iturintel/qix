#include <cuda_runtime.h>

namespace tnd {

// Fused repetition + frequency + presence penalty kernel.
// Replaces 3 separate Python tensor ops with 1 kernel launch.
__global__ void fused_penalties_kernel(
    float* __restrict__ logits,             // [num_seqs, vocab_size]
    const int* __restrict__ output_tokens,  // [num_seqs, max_output_len]
    const int* __restrict__ output_lens,    // [num_seqs]
    const float* __restrict__ rep_penalties, // [num_seqs]
    const float* __restrict__ freq_penalties,// [num_seqs]
    const float* __restrict__ pres_penalties,// [num_seqs]
    const int vocab_size,
    const int max_output_len
) {
    const int seq_idx = blockIdx.x;
    const int vocab_idx = blockIdx.y * blockDim.x + threadIdx.x;
    if (vocab_idx >= vocab_size) return;

    float logit = logits[seq_idx * vocab_size + vocab_idx];

    // Count occurrences of this token in output
    const int output_len = output_lens[seq_idx];
    const int* tokens = output_tokens + seq_idx * max_output_len;

    int count = 0;
    for (int i = 0; i < output_len; ++i) {
        count += (tokens[i] == vocab_idx);
    }

    if (count > 0) {
        const float rep = rep_penalties[seq_idx];
        const float freq = freq_penalties[seq_idx];
        const float pres = pres_penalties[seq_idx];

        // Repetition penalty: divide if positive, multiply if negative
        logit = (logit > 0.0f) ? logit / rep : logit * rep;
        // Frequency penalty: proportional to count
        logit -= freq * static_cast<float>(count);
        // Presence penalty: binary (applied once if token appeared)
        logit -= pres;
    }

    logits[seq_idx * vocab_size + vocab_idx] = logit;
}

// Launcher
void launch_fused_penalties(
    float* logits,
    const int* output_tokens,
    const int* output_lens,
    const float* rep_penalties,
    const float* freq_penalties,
    const float* pres_penalties,
    int num_seqs,
    int vocab_size,
    int max_output_len,
    cudaStream_t stream
) {
    const int threads = 256;
    dim3 grid(num_seqs, (vocab_size + threads - 1) / threads);
    dim3 block(threads);

    fused_penalties_kernel<<<grid, block, 0, stream>>>(
        logits, output_tokens, output_lens,
        rep_penalties, freq_penalties, pres_penalties,
        vocab_size, max_output_len);
}

} // namespace tnd
