#include "csrc/core/cuda_graph_buffers.h"

#include <cuda_runtime.h>
#include <cstring>
#include <stdexcept>
#include <string>

namespace tnd {

namespace {

inline void check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::string msg = std::string("CUDAGraphBuffers: ") + what + ": "
                          + cudaGetErrorString(err);
        throw std::runtime_error(msg);
    }
}

}  // namespace

CUDAGraphBuffers::CUDAGraphBuffers(int32_t max_batch_size,
                                   int32_t max_blocks_per_seq,
                                   int32_t block_size,
                                   int32_t vocab_size)
    : max_batch_size_(max_batch_size),
      max_blocks_per_seq_(max_blocks_per_seq),
      block_size_(block_size),
      vocab_size_(vocab_size),
      bitmask_size_(vocab_size > 0 ? (vocab_size + 31) / 32 : 0) {
    if (max_batch_size <= 0 || max_blocks_per_seq <= 0 || block_size <= 0) {
        throw std::invalid_argument("CUDAGraphBuffers: sizes must be > 0");
    }

    const size_t bs      = static_cast<size_t>(max_batch_size);
    const size_t mbs     = static_cast<size_t>(max_blocks_per_seq);
    const size_t sz_1    = bs * sizeof(int32_t);
    const size_t sz_bt   = bs * mbs * sizeof(int32_t);
    const size_t sz_qsl  = (bs + 1) * sizeof(int32_t);

    check(cudaMalloc(&d_token_ids_,        sz_1),   "cudaMalloc token_ids");
    check(cudaMalloc(&d_positions_,        sz_1),   "cudaMalloc positions");
    check(cudaMalloc(&d_slot_mapping_,     sz_1),   "cudaMalloc slot_mapping");
    check(cudaMalloc(&d_block_table_,      sz_bt),  "cudaMalloc block_table");
    check(cudaMalloc(&d_seq_lens_,         sz_1),   "cudaMalloc seq_lens");
    check(cudaMalloc(&d_query_start_loc_,  sz_qsl), "cudaMalloc query_start_loc");
    check(cudaMalloc(&d_sample_indices_,   sz_1),   "cudaMalloc sample_indices");
    check(cudaMalloc(&d_num_cascade_blocks_, sizeof(int32_t)), "cudaMalloc num_cascade_blocks");
    check(cudaMalloc(&d_common_block_table_, mbs * sizeof(int32_t)), "cudaMalloc common_block_table");

    if (bitmask_size_ > 0) {
        const size_t sz_bm = bs * static_cast<size_t>(bitmask_size_) * sizeof(uint32_t);
        check(cudaMalloc(&d_logit_bitmasks_, sz_bm), "cudaMalloc logit_bitmasks");
        check(cudaMemset(d_logit_bitmasks_, 0xFF, sz_bm), "memset logit_bitmasks (all bits set)");
    }

    // Zero everything so padded positions decode as no-op (seq_lens=0 → kernel early-exit).
    check(cudaMemset(d_token_ids_,        0, sz_1),   "memset token_ids");
    check(cudaMemset(d_positions_,        0, sz_1),   "memset positions");
    check(cudaMemset(d_slot_mapping_,     0, sz_1),   "memset slot_mapping");
    check(cudaMemset(d_block_table_,      0, sz_bt),  "memset block_table");
    check(cudaMemset(d_seq_lens_,         0, sz_1),   "memset seq_lens");
    check(cudaMemset(d_query_start_loc_,  0, sz_qsl), "memset query_start_loc");
    check(cudaMemset(d_sample_indices_,   0, sz_1),   "memset sample_indices");
    check(cudaMemset(d_num_cascade_blocks_, 0, sizeof(int32_t)), "memset num_cascade_blocks");
    check(cudaMemset(d_common_block_table_, 0, mbs * sizeof(int32_t)), "memset common_block_table");
}

CUDAGraphBuffers::~CUDAGraphBuffers() {
    if (d_token_ids_)        cudaFree(d_token_ids_);
    if (d_positions_)        cudaFree(d_positions_);
    if (d_slot_mapping_)     cudaFree(d_slot_mapping_);
    if (d_block_table_)      cudaFree(d_block_table_);
    if (d_seq_lens_)         cudaFree(d_seq_lens_);
    if (d_query_start_loc_)  cudaFree(d_query_start_loc_);
    if (d_sample_indices_)   cudaFree(d_sample_indices_);
    if (d_logit_bitmasks_)   cudaFree(d_logit_bitmasks_);
    if (d_num_cascade_blocks_) cudaFree(d_num_cascade_blocks_);
    if (d_common_block_table_) cudaFree(d_common_block_table_);
}

void CUDAGraphBuffers::populate(
    const int32_t* src_token_ids,
    const int32_t* src_positions,
    const int32_t* src_slot_mapping,
    const int32_t* src_block_table,
    const int32_t* src_seq_lens,
    const int32_t* src_query_start_loc,
    const int32_t* src_sample_indices,
    const uint32_t* src_logit_bitmasks,
    int32_t num_reqs,
    cudaStream_t stream,
    int32_t bt_cols) {

    if (num_reqs <= 0) return;
    if (num_reqs > max_batch_size_) {
        throw std::invalid_argument(
            "CUDAGraphBuffers::populate: num_reqs > max_batch_size");
    }

    const size_t n        = static_cast<size_t>(num_reqs);
    const size_t sz_1     = n * sizeof(int32_t);
    const size_t sz_bt    = n * static_cast<size_t>(max_blocks_per_seq_) * sizeof(int32_t);
    const size_t sz_qsl   = (n + 1) * sizeof(int32_t);

    // Fuse H2D copies onto the same stream. The src pointers are host memory
    // (BatchAssembler pinned buffers) — if pinned, copies overlap with prior work.
    check(cudaMemcpyAsync(d_token_ids_,       src_token_ids,       sz_1,   cudaMemcpyHostToDevice, stream), "memcpy token_ids");
    check(cudaMemcpyAsync(d_positions_,       src_positions,       sz_1,   cudaMemcpyHostToDevice, stream), "memcpy positions");
    check(cudaMemcpyAsync(d_slot_mapping_,    src_slot_mapping,    sz_1,   cudaMemcpyHostToDevice, stream), "memcpy slot_mapping");
    if (bt_cols > 0 && bt_cols < max_blocks_per_seq_) {
        // Only the columns the step reads: n rows of bt_cols ints, strided by the full row.
        const size_t pitch = static_cast<size_t>(max_blocks_per_seq_) * sizeof(int32_t);
        check(cudaMemcpy2DAsync(d_block_table_, pitch, src_block_table, pitch,
                                static_cast<size_t>(bt_cols) * sizeof(int32_t), n,
                                cudaMemcpyHostToDevice, stream),
              "memcpy2D block_table");
    } else {
        check(cudaMemcpyAsync(d_block_table_, src_block_table, sz_bt, cudaMemcpyHostToDevice, stream), "memcpy block_table");
    }
    check(cudaMemcpyAsync(d_seq_lens_,        src_seq_lens,        sz_1,   cudaMemcpyHostToDevice, stream), "memcpy seq_lens");
    check(cudaMemcpyAsync(d_query_start_loc_, src_query_start_loc, sz_qsl, cudaMemcpyHostToDevice, stream), "memcpy query_start_loc");
    check(cudaMemcpyAsync(d_sample_indices_,  src_sample_indices,  sz_1,   cudaMemcpyHostToDevice, stream), "memcpy sample_indices");

    if (bitmask_size_ > 0 && src_logit_bitmasks) {
        const size_t sz_bm = n * static_cast<size_t>(bitmask_size_) * sizeof(uint32_t);
        check(cudaMemcpyAsync(d_logit_bitmasks_, src_logit_bitmasks, sz_bm, cudaMemcpyHostToDevice, stream), "memcpy logit_bitmasks");
    }

    // Pad the rows beyond num_reqs so a bucket's dummy rows are no-ops. Replays
    // always refill rows 0..num_reqs-1, so the tail holds whatever the previous,
    // larger step put there. Two kernels decide "is this row live" from two
    // different columns, and both must read a dead row:
    //   * the paged attention kernels early-exit on seq_lens == 0;
    //   * the V4 runner (deepseek_v4_runner._decode_paged) tests
    //     slot_mapping >= 0 -- a stale slot there made the tail rows write a
    //     dummy token's KV into a LIVE sequence's window slot and re-apply the
    //     compressor's pooled update to its block (found 2026-09-14).
    // slot_mapping's tail is set to -1 (every byte 0xFF); token_ids and
    // positions to 0 so a dead row also embeds token 0 at position 0 rather
    // than an old token at an old position. block_table's tail is left alone:
    // both consumers ignore it once the row is dead, and it is the large one.
    if (num_reqs < max_batch_size_) {
        const size_t tail = (max_batch_size_ - num_reqs) * sizeof(int32_t);
        check(cudaMemsetAsync(d_seq_lens_ + num_reqs, 0, tail, stream),
              "memset seq_lens tail");
        check(cudaMemsetAsync(d_slot_mapping_ + num_reqs, 0xFF, tail, stream),
              "memset slot_mapping tail (-1)");
        check(cudaMemsetAsync(d_token_ids_ + num_reqs, 0, tail, stream),
              "memset token_ids tail");
        check(cudaMemsetAsync(d_positions_ + num_reqs, 0, tail, stream),
              "memset positions tail");
        
        // Reset the bitmask tail to all ones, but only on a step that copied bitmasks: a step that
        // skips the copy (the caller found no grammar and the device buffer already all ones,
        // `cuda_graph.CUDAGraphRunner._bitmask_to_copy`) leaves an all-ones buffer as it is.
        if (bitmask_size_ > 0 && src_logit_bitmasks) {
            const size_t tail_bm = (max_batch_size_ - num_reqs) * static_cast<size_t>(bitmask_size_) * sizeof(uint32_t);
            check(cudaMemsetAsync(d_logit_bitmasks_ + (num_reqs * bitmask_size_), 0xFF, tail_bm, stream), "memset logit_bitmasks tail");
        }
    }
}

void CUDAGraphBuffers::zero(cudaStream_t stream) {
    const size_t bs      = static_cast<size_t>(max_batch_size_);
    const size_t mbs     = static_cast<size_t>(max_blocks_per_seq_);
    const size_t sz_1    = bs * sizeof(int32_t);
    const size_t sz_bt   = bs * mbs * sizeof(int32_t);
    const size_t sz_qsl  = (bs + 1) * sizeof(int32_t);

    check(cudaMemsetAsync(d_token_ids_,        0, sz_1,   stream), "memsetAsync token_ids");
    check(cudaMemsetAsync(d_positions_,        0, sz_1,   stream), "memsetAsync positions");
    check(cudaMemsetAsync(d_slot_mapping_,     0, sz_1,   stream), "memsetAsync slot_mapping");
    check(cudaMemsetAsync(d_block_table_,      0, sz_bt,  stream), "memsetAsync block_table");
    check(cudaMemsetAsync(d_seq_lens_,         0, sz_1,   stream), "memsetAsync seq_lens");
    check(cudaMemsetAsync(d_query_start_loc_,  0, sz_qsl, stream), "memsetAsync query_start_loc");
    check(cudaMemsetAsync(d_sample_indices_,   0, sz_1,   stream), "memsetAsync sample_indices");
    check(cudaMemsetAsync(d_num_cascade_blocks_, 0, sizeof(int32_t), stream), "memsetAsync num_cascade_blocks");
    check(cudaMemsetAsync(d_common_block_table_, 0, mbs * sizeof(int32_t), stream), "memsetAsync common_block_table");
    
    if (bitmask_size_ > 0) {
        const size_t sz_bm = bs * static_cast<size_t>(bitmask_size_) * sizeof(uint32_t);
        check(cudaMemsetAsync(d_logit_bitmasks_, 0xFF, sz_bm, stream), "memsetAsync logit_bitmasks");
    }
}

void CUDAGraphBuffers::populate_cascade(const int32_t* src_common_bt, int32_t ncb, cudaStream_t stream) {
    if (ncb < 0 || ncb > max_blocks_per_seq_) {
        throw std::invalid_argument("populate_cascade: invalid ncb size");
    }
    if (ncb > 0 && src_common_bt != nullptr) {
        check(cudaMemcpyAsync(d_common_block_table_, src_common_bt, ncb * sizeof(int32_t), cudaMemcpyHostToDevice, stream),
              "memcpy common_block_table");
    }
    check(cudaMemcpyAsync(d_num_cascade_blocks_, &ncb, sizeof(int32_t), cudaMemcpyHostToDevice, stream),
          "memcpy num_cascade_blocks");
}

}  // namespace tnd
