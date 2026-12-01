#pragma once

// Host-visible header for CUDA graph static input buffers.
// Implementation lives in csrc/core/cuda_graph_buffers.cu (compiled into
// tnd_paged_cuda).
//
// Purpose: own the GPU memory that backs CUDA-graph static inputs so that
//   1. Memory addresses are stable across replays (required by cudaGraphLaunch)
//   2. Lifetime is owned in C++ (not tied to Python refcount)
//   3. Population (H2D copies) is fused into one C++ call per step
//
// Design follows vLLM/SGLang: pre-allocate max-sized buffers once, copy
// sub-slices from the BatchAssembler's pinned buffers per step.

#include <cstdint>

// Forward-declare cuda types so this header is includable from non-CUDA TUs.
struct CUstream_st;
typedef struct CUstream_st *cudaStream_t;

namespace tnd {

class CUDAGraphBuffers {
public:
  CUDAGraphBuffers(int32_t max_batch_size, int32_t max_blocks_per_seq,
                   int32_t block_size, int32_t vocab_size = 0);
  ~CUDAGraphBuffers();

  CUDAGraphBuffers(const CUDAGraphBuffers &) = delete;
  CUDAGraphBuffers &operator=(const CUDAGraphBuffers &) = delete;

  // Raw device pointers (int32 buffers).
  int32_t *token_ids() const { return d_token_ids_; }
  int32_t *positions() const { return d_positions_; }
  int32_t *slot_mapping() const { return d_slot_mapping_; }
  int32_t *block_table() const {
    return d_block_table_;
  } // [max_bs, max_blocks_per_seq]
  int32_t *seq_lens() const { return d_seq_lens_; }
  int32_t *query_start_loc() const {
    return d_query_start_loc_;
  } // [max_bs + 1]
  int32_t *sample_indices() const { return d_sample_indices_; }
  uint32_t *logit_bitmasks() const { return d_logit_bitmasks_; }
  int32_t *num_cascade_blocks() const { return d_num_cascade_blocks_; }
  int32_t *common_block_table() const { return d_common_block_table_; }

  int32_t max_batch_size() const { return max_batch_size_; }
  int32_t max_blocks_per_seq() const { return max_blocks_per_seq_; }
  int32_t block_size() const { return block_size_; }
  int32_t vocab_size() const { return vocab_size_; }

  // Copy a sub-batch of size `num_reqs` from host-resident pinned buffers
  // into the GPU static buffers. Async on `stream`; caller syncs if needed.
  //
  // src_* pointers must be int32 host buffers (pinned or pageable).
  // num_reqs <= max_batch_size. query_start_loc src length = num_reqs + 1.
  // Rows past num_reqs are made dead for every consumer: seq_lens = 0 (the
  // paged attention kernels early-exit), slot_mapping = -1 (the V4 runner's
  // liveness test; a stale slot here wrote into live blocks), token_ids and
  // positions = 0. block_table's tail keeps its previous rows.
  //
  // bt_cols: the columns of each block-table row to copy. src_block_table is
  // always [num_reqs, max_blocks_per_seq] (the assembler's width). A value in
  // 1..max_blocks_per_seq-1 copies only the first bt_cols columns of each row
  // (one 2-D copy); the columns past them keep what earlier steps wrote, which
  // is valid block ids or 0 (BlockManager::write_block_table_row leaves a row's
  // tail stale). Only a caller whose model reads no column past a row's last
  // block except under a mask may narrow (model_runner.narrow_bt_on). Any other
  // value, including the default -1, copies every column.
  void populate(const int32_t *src_token_ids, const int32_t *src_positions,
                const int32_t *src_slot_mapping, const int32_t *src_block_table,
                const int32_t *src_seq_lens, const int32_t *src_query_start_loc,
                const int32_t *src_sample_indices, const uint32_t *src_logit_bitmasks,
                int32_t num_reqs, cudaStream_t stream, int32_t bt_cols = -1);

  void populate_cascade(const int32_t* src_common_bt, int32_t ncb, cudaStream_t stream);

  // Zero all buffers (useful for fresh capture).
  void zero(cudaStream_t stream);

private:
  int32_t max_batch_size_;
  int32_t max_blocks_per_seq_;
  int32_t block_size_;
  int32_t vocab_size_;
  int32_t bitmask_size_;

  int32_t *d_token_ids_ = nullptr;       // [max_bs]
  int32_t *d_positions_ = nullptr;       // [max_bs]
  int32_t *d_slot_mapping_ = nullptr;    // [max_bs]
  int32_t *d_block_table_ = nullptr;     // [max_bs * max_blocks_per_seq]
  int32_t *d_seq_lens_ = nullptr;        // [max_bs]
  int32_t *d_query_start_loc_ = nullptr; // [max_bs + 1]
  int32_t *d_sample_indices_ = nullptr;  // [max_bs]
  uint32_t *d_logit_bitmasks_ = nullptr; // [max_bs * bitmask_size]
  int32_t *d_num_cascade_blocks_ = nullptr; // [1]
  int32_t *d_common_block_table_ = nullptr; // [max_blocks_per_seq]
};

} // namespace tnd
