#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "csrc/core/block_manager.h"
#include "csrc/core/graph_planner.h"
#include "csrc/core/scheduler_core.h"

#ifdef TND_HAS_CUDA
#include <cuda_runtime.h>
#endif

namespace tnd {

// Buffer that attempts pinned (page-locked) allocation for faster GPU DMA.
// Falls back to regular heap if CUDA is unavailable or allocation fails.
class PinnedBuffer {
public:
    PinnedBuffer() = default;

    void allocate(size_t count) {
        free();
        size_ = count;
#ifdef TND_HAS_CUDA
        if (cudaMallocHost(&data_, count * sizeof(int32_t)) == cudaSuccess) {
            pinned_ = true;
            std::memset(data_, 0, count * sizeof(int32_t));
            return;
        }
#endif
        data_ = static_cast<int32_t*>(std::calloc(count, sizeof(int32_t)));
        pinned_ = false;
    }

    void free() {
        if (!data_) return;
#ifdef TND_HAS_CUDA
        if (pinned_) { cudaFreeHost(data_); data_ = nullptr; return; }
#endif
        std::free(data_);
        data_ = nullptr;
    }

    ~PinnedBuffer() { free(); }

    // Non-copyable, movable
    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;
    PinnedBuffer(PinnedBuffer&& o) noexcept : data_(o.data_), size_(o.size_), pinned_(o.pinned_) {
        o.data_ = nullptr; o.size_ = 0;
    }
    PinnedBuffer& operator=(PinnedBuffer&& o) noexcept {
        free(); data_ = o.data_; size_ = o.size_; pinned_ = o.pinned_;
        o.data_ = nullptr; o.size_ = 0; return *this;
    }

    int32_t* data() { return data_; }
    const int32_t* data() const { return data_; }
    int32_t& operator[](size_t i) { return data_[i]; }
    const int32_t& operator[](size_t i) const { return data_[i]; }
    size_t size() const { return size_; }
    bool is_pinned() const { return pinned_; }

private:
    int32_t* data_ = nullptr;
    size_t size_ = 0;
    bool pinned_ = false;
};

// Assembles GPU-ready tensors from schedule results.
// All buffers are pre-allocated and reused across iterations.
class BatchAssembler {
public:
    // EP Phase 1 convoy pad-row sentinel (plan-ep-phase1 §6.4). Pad rows are
    // inert by construction: slot_mapping -1 (no K/V write — the
    // TaskType::EMBED precedent, scheduler_core.h:20-26), outputs dropped at
    // fan-out, and they never allocate/free BlockManager blocks (they are not
    // in the ScheduleResult at all — only appended here, post-schedule).
    // Pad req_ids descend from kPadReqIdSentinel by batch row so they never
    // collide with the serve driver's sequential-from-1 real ids.
    static constexpr uint64_t kPadReqIdSentinel = 0xFFFFFFFFFFFFFFFFULL;
    // True iff rid is a pad-row sentinel for a batch of at most max_rows rows.
    // Pass the batch's row capacity (max_rows()), not max_num_seqs: a pad row
    // can sit past max_num_seqs.
    static bool is_pad_req_id(uint64_t rid, int32_t max_rows) {
        return rid >= kPadReqIdSentinel - static_cast<uint64_t>(max_rows);
    }

    BatchAssembler(int32_t max_num_seqs, int32_t max_blocks_per_seq,
                   int32_t max_num_tokens, int32_t block_size,
                   int32_t vocab_size = 0,
                   int cascade_mode = 0,
                   int cascade_min_prefix_blocks = 48,
                   int cascade_min_seqs = 4,
                   int cascade_max_seqs = 64);

    struct AssembledBatch {
        int32_t* block_table;       // [num_reqs * max_blocks_per_seq]
        // Window planes (BlockManager::plane_of of each block_table entry, -1 for
        // none), same shape as block_table. nullptr when planes are off.
        int32_t* window_plane_table = nullptr;
        // Window ring (BlockManager::enable_window_ring): the window layers'
        // KV pool, ids in [0, max_seqs * window_ring_blocks). All three are
        // nullptr when the ring is off; the arrays above do not change either
        // way.
        //  * window_block_table [num_reqs * window_ring_blocks]: the ring
        //    blocks each row reads, oldest first, padded with 0.
        //  * window_seq_lens [num_reqs]: tokens the row sees in the ring, from
        //    the start of its first listed block; <= W + B - 1 for a decode row.
        //  * window_slot_mapping [num_tokens]: ring slot of each new token;
        //    -1 for EMBED rows, pad rows, and tokens of a row longer than the
        //    ring's step bound that the ring no longer holds at the step's end.
        int32_t* window_block_table = nullptr;
        int32_t* window_seq_lens = nullptr;
        int32_t* window_slot_mapping = nullptr;
        int32_t window_ring_blocks = 0;  // row stride of window_block_table; 0 = ring off
        // [num_tokens]; -1 for EMBED rows (skip K/V write) and, with the window
        // ring, for positions of a prefix hit's refill span
        // (BlockManager::window_ring_refill_end): their KV is in cached blocks.
        int32_t* slot_mapping;
        int32_t* seq_lens;          // [num_reqs]
        int32_t* query_start_loc;   // [num_reqs + 1]
        int32_t* token_ids;         // [num_tokens]
        int32_t* positions;         // [num_tokens] — absolute position per token
        int32_t* sample_indices;    // [num_reqs] — index of last token per request

        // Embedding-request indices. Only populated for EMBED requests whose
        // prefill COMPLETES this step (chunked-prefill earlier chunks emit
        // nothing). Slices into the flat-token output, post-reorder.
        int32_t* embed_token_starts; // [num_embed_reqs] — flat-token offset (inclusive)
        int32_t* embed_token_ends;   // [num_embed_reqs] — flat-token offset (exclusive)
        int32_t* embed_req_indices;  // [num_embed_reqs] — row in batch (post-reorder)
        uint64_t* embed_req_ids;     // [num_embed_reqs] — request ids (post-reorder)

        uint64_t* req_ids;          // [num_reqs] — reordered request IDs
        // [num_reqs] 1 when this row's input token is not on the host: a
        // single-token row whose request already has a step in flight (async
        // serve loop, overlap mode). Its token_ids slot is left as is; the
        // forward reads the token from the device-side last-token store.
        // Always 0 on the synchronous path.
        uint8_t* row_token_in_flight;
        // [num_reqs] draft tokens at the end of each row (ScheduleResult::spec_k,
        // reordered with the rows). 0 for a row without drafts and for pad rows.
        int32_t* spec_k = nullptr;
        // [num_reqs] row of the model's speculative state (the request's
        // RequestState::spec_slot, reordered with the rows): [0, max_num_seqs)
        // for a drafting request, -1 for any other row and for pad rows. Not
        // the request index: that grows past max_num_seqs.
        int32_t* spec_slots = nullptr;
        // [num_reqs] 1 for a verify row scheduled behind a verify frame on the
        // async loop with drafting requests (SchedulerCore::set_spec_overlap_ok).
        // Its positions and
        // slots here are the lower bound; on the device the row moves by the
        // drafts the frame kept (A4's fix-up, read from the shift carry).
        // nullptr on every other step: the sync loop and the plain async loop.
        uint8_t* row_shift_from_carry = nullptr;
        int32_t* req_indices;       // [num_reqs] — reordered request internal C++ indices
        // [num_reqs] ScheduleResult::req_slot in row order: the row of
        // per-request model state, in [0, max_num_seqs). -1 on pad rows. Null
        // unless set_request_slots(true).
        int32_t* req_slot;
        // [slot_owner_len] the key KV block each request slot is bound to, -1
        // for none (set_slot_owner_table). A row's key block is the
        // block-table entry of its last token this step. Rows of the step
        // bind their slots; every other slot keeps its block unless a row of
        // this step took that block, which clears it (a finished request's
        // block can be the next request's). Null unless enabled. The hybrid
        // linear-attention model copies it to the device (LinearStateStore).
        int32_t* slot_owner = nullptr;
        int32_t slot_owner_len = 0;  // max_num_seqs when slot_owner is set
        // [num_reqs] ScheduleResult::restore_plane in row order: the state
        // checkpoint plane the row's slot gets before the forward (a prefix
        // hit's first step), -1 for none and on pad rows. Null unless the
        // block manager has state checkpoints on.
        int32_t* ckpt_restore_plane = nullptr;
        // [num_reqs] ScheduleResult::save_plane in row order: the plane the
        // row's slot is copied into before the forward (the request's last
        // prompt row ended on this row's first position, a block edge), -1
        // for none and on pad rows. Null unless state checkpoints are on.
        int32_t* ckpt_save_plane = nullptr;
        uint32_t* logit_bitmasks;   // [num_reqs * bitmask_size]
        // Rows of this step whose mask came from a grammar. Every
        // other row's mask is all ones, so with 0 a reader can skip the mask.
        int32_t num_grammar_rows = 0;
        // Gap 3: cascade-attention metadata. common_block_table holds the block
        // ids shared by ALL co-decoding requests (the prefix); num_cascade_blocks
        // is its length (0 = no cascade, run standard paged attention). A
        // downstream cascade kernel runs one pass over this shared prefix plus
        // per-request tail passes.
        int32_t* common_block_table; // [num_cascade_blocks]

        int32_t num_reqs;
        int32_t num_tokens;
        int32_t num_decodes;
        int32_t num_prefills;
        // Token rows of the decode region: query_start_loc[num_decodes]. Equals
        // num_decodes while every decode row holds one token.
        int32_t num_decode_tokens = 0;
        // Decode rows of more than one token: the verify rows (spec_k > 0)
        // and, under set_pad_decode_rows, the padded rows. They are the last
        // num_spec_rows rows of the decode region.
        int32_t num_spec_rows = 0;
        int32_t num_embed_reqs;     // count for the embed_* arrays
        // The largest position count any row can reach on the device:
        // max(seq_lens), or a verify row's upper end (seq_len + spec_k behind
        // a verify frame) on an async verify step (mark_async_row).
        // Precomputed to avoid a GPU sync.
        int32_t max_seq_len;
        int32_t num_cascade_blocks; // shared-prefix block count across decodes
        int32_t should_cascade;     // whether cascade attention should be run

        // EP convoy agreement for this step, set by the serve loop right after
        // the padded assemble and forwarded to Python as batch["ep_lockstep"]
        // (python/tnd/_ep_runner.py). assemble() value-initializes the struct,
        // so every non-convoy batch carries ep_lockstep_valid == 0.
        int32_t ep_lockstep_valid = 0;
        int32_t ep_group_tokens = 0;      // rows the batch was padded to
        int32_t ep_group_multi_rows = 0;  // max over ranks of multi-token rows
        int32_t ep_group_has_single = 0;  // any rank has a 1-token row
        int32_t ep_group_has_prefill = 0; // any rank prefills
        // Convoy wire v7: the most context
        // forwards any rank runs, and rank 0's lockstep route for the step
        // (tnd::kLockstepRoute*; 0 = none, each rank keeps its token rule).
        int32_t ep_group_context_rows = 0;
        int32_t ep_lockstep_route = 0;

        // CUDA-graph plan of this step (graphs::GraphPlanner::plan_step), in the
        // buffer set: plan->version 0 when no planner is attached. row_plans
        // holds plan->n_row_plans entries, one per multi-token row after the
        // draft rows (`plan_step`'s `num_draft_rows`).
        graphs::StepPlan* plan = nullptr;
        graphs::RowPlan* row_plans = nullptr;

        // Host tier (BlockManager::enable_host_tier): the GPU <-> host copies
        // this step needs before its forward (HostTierCopies states the order).
        // nullptr when the tier is off.
        const HostTierCopies* host_copies = nullptr;
    };

    // Build all attention metadata from schedule result + block manager state.
    // Reorders requests: decodes first, then prefills.
    //
    // EP Phase 1 convoy padding (defaults keep every existing call site
    // byte-identical): when pad_to_tokens exceeds the schedule's real token
    // count, append inert pad rows AFTER the real region so every rank's
    // batch reaches the group-agreed T_group (plan §6.4 — the LOCKSTEP-M
    // invariant needs one M = T_group*k on every rank). Pad shape keys on
    // pad_as_prefill (= the rendezvous's group_has_prefill):
    //   * false (group decode-only): pads are 1-token DECODE rows appended at
    //     [num_decodes, ...). group_has_prefill == false implies this rank has
    //     zero local prefills, so no real prefill rows ever need shifting.
    //     num_prefills stays 0 on every rank -> the whole group unanimously
    //     passes the runner's `use_graph on num_prefills == 0` gate
    //     (scheduler_core.h:243-246) and replays the T_group bucket.
    //   * true (some rank prefills): pads are PREFILL-shaped rows (up to
    //     max_blocks_per_seq * block_size tokens each) appended at the tail.
    //     Every rank's batch then carries num_prefills > 0 -> the group
    //     unanimously de-graphs to eager, so the capacity-fixed EP a2a carrier
    //     (C = max_tokens*k eager vs bucket*k captured, ep_dispatcher.h:39-48)
    //     can never mismatch across ranks mid-step.
    // Pad rows: seq_len 1 (decode) or chunk (prefill), block_table row zeroed
    // (attention reads block 0 — a valid pool slot, garbage-in-garbage-out,
    // contained per-row), slot_mapping -1 (no K/V write), token 0, all-ones
    // logit bitmask, sentinel req_id, req_index -1. They never touch the
    // BlockManager. The batch has max_rows() = max_num_seqs +
    // max_prefill_pad_rows() rows, so a schedule of max_num_seqs real rows
    // always has room for its pads:
    //   * decode-shaped pads fill the batch to exactly T_group rows (every row
    //     of a decode-only step is one token), and T_group there is a capture
    //     bucket no larger than max_num_seqs: convoy_config_from_env always
    //     keeps max_num_seqs in the list, and a decode-only round's t_max is at
    //     most max_num_seqs (under speculation the list may go past it, up to
    //     convoy_bucket_cap, for rounds of verify rows, which are prefill-class). A
    //     decode-shaped batch past max_num_seqs rows throws: the decode graphs
    //     hold max_num_seqs rows;
    //   * prefill-shaped pads take pad_rows(deficit, true, ...) rows on top of
    //     the real ones, at most max_prefill_pad_rows(): the deficit is at most
    //     max_num_tokens, and a larger T_group throws.
    // Until 2026-11-24 the batch had max_num_seqs rows and the scheduler kept
    // the pad rows free, so a full rank served max_num_seqs - 1 requests
    // (4x B300 EP4 c512: 127 running, 1 waiting per rank). Before 2026-11-23
    // nothing kept them free and a full rank aborted here at 129 rows.
    // The throws stay as tripwires (composition rule 6).
    AssembledBatch assemble(const ScheduleResult& sched,
                            const BlockManager& block_mgr,
                            const SchedulerCore& scheduler,
                            int32_t pad_to_tokens = 0,
                            bool pad_as_prefill = false);

    // The pad rows assemble() appends for `deficit` tokens: one 1-token row
    // per token when decode-shaped, else one row per `row_tokens` tokens
    // (max_blocks_per_seq * block_size, the most a row's block table covers).
    static int32_t pad_rows(int32_t deficit, bool pad_as_prefill, int32_t row_tokens) {
        if (deficit <= 0) return 0;
        if (!pad_as_prefill) return deficit;
        return (deficit + row_tokens - 1) / row_tokens;
    }
    // The most prefill-shaped pad rows one step can append: a deficit is at
    // most max_num_tokens (the assembler refuses a larger T_group), and each
    // pad row holds at most max_blocks_per_seq * block_size tokens. Decode-
    // shaped pads need no extra row: they only fill a decode round up to
    // T_group, and the coordinator caps that at max_num_seqs. At least 1;
    // 64-bit so a large geometry cannot overflow.
    int32_t max_prefill_pad_rows() const {
        const int64_t cap = static_cast<int64_t>(max_blocks_per_seq_) * block_size_;
        if (cap <= 0) return 1;
        return static_cast<int32_t>(
            std::max<int64_t>(1, (static_cast<int64_t>(max_num_tokens_) + cap - 1) / cap));
    }
    // Rows every buffer of the batch holds: max_num_seqs request rows plus
    // max_prefill_pad_rows() pad rows. The scheduler still puts at most
    // max_num_seqs requests in a step; the extra rows only ever carry pads.
    // Per-row arrays a caller sizes for one batch (the serve loop's outputs,
    // is_pad_req_id's bound) use this, not max_num_seqs.
    int32_t max_rows() const { return max_rows_; }

    // DeepSeek-V4 MTP (K = 1): a 1-token decode row gets a dead second position
    // (token 0, slot -1, ring slot -1, position 0: a CUDA-graph dummy's), so
    // every decode row has two. seq_len and spec_k stay; it samples its first
    // position. On an EP convoy batch (pad_to_tokens > 0) too: the padded rows
    // come first in the decode region and the convoy's own pad rows after every
    // real row; the rank's report counts the dead positions in T_r
    // (csrc/server/ep_row_shape.h). Off by default.
    void set_pad_decode_rows(bool on) { pad_decode_rows_ = on; }

    // Alternate between two buffer sets (async serve loop). Allocates the
    // second set on first use. Off by default: one set, the original layout.
    void set_double_buffered(bool on);
    bool double_buffered() const { return double_buffered_; }

    // The planner whose published table plan_step reads (nullptr: none). The
    // caller keeps it alive while it is attached.
    void set_graph_planner(graphs::GraphPlanner* p) {
        planner_.store(p, std::memory_order_release);
    }

    // The model's trash block: one KV block past the pool, where a write that
    // must land nowhere live is sent (DeepSeek-V4: V4ForCausalLM._trash_block,
    // the pool's block count). -1 (the default): none. On an async verify step
    // (SchedulerCore::set_spec_overlap_ok) each verify row gets this id in the
    // first block-table column past its block list (see mark_async_row).
    // Pool growth does not move the id. Call before the first step.
    void set_trash_block(int32_t id) { trash_block_ = id; }
    int32_t trash_block() const { return trash_block_; }

    // EP convoy (graph planner phase 5): the decode plan of the NEXT padded
    // assemble, built from rank 0's answer (GraphPlanner::convoy_plan). The
    // next assemble with pad_to_tokens > 0 attaches it when the batch is
    // decode-only and its decode rows equal sp.decode_n, then forgets it; any
    // other padded batch carries no plan (the runner's one-bucket rule).
    void set_convoy_plan(const graphs::StepPlan& sp) {
        convoy_plan_ = sp;
        convoy_plan_set_ = true;
    }

    // Export each row's request slot (AssembledBatch::req_slot). Off: the
    // pointer stays null and no consumer sees the field.
    void set_request_slots(bool enable) { export_req_slots_ = enable; }

    // Export the slot owner table (AssembledBatch::slot_owner), built from
    // each row's request slot. Needs set_request_slots(true): without slots
    // every row is -1 and the table stays empty. Off: no work per step and
    // the pointer stays null.
    void set_slot_owner_table(bool enable) { export_slot_owner_ = enable; }

    // Accessors for buffer sizes
    int32_t max_num_seqs() const { return max_num_seqs_; }
    int32_t max_blocks_per_seq() const { return max_blocks_per_seq_; }
    int32_t max_num_tokens() const { return max_num_tokens_; }

private:
    int32_t max_num_seqs_;
    int32_t max_blocks_per_seq_;
    int32_t max_num_tokens_;
    int32_t block_size_;
    int32_t max_rows_;      // max_rows(): max_num_seqs + max_prefill_pad_rows()
    bool pad_decode_rows_ = false;  // see set_pad_decode_rows
    int32_t vocab_size_;
    int32_t bitmask_size_;  // (vocab_size + 31) / 32
    int32_t block_shift_;   // log2(block_size) for fast division
    int32_t block_mask_;    // block_size - 1 for fast modulo

    int cascade_mode_;
    int cascade_min_prefix_blocks_;
    int cascade_min_seqs_;
    int cascade_max_seqs_;

    // One set of per-step output buffers. assemble() writes the CURRENT set and
    // the AssembledBatch it returns points into it. With double buffering on
    // (set_double_buffered), assemble() alternates between two sets, so the
    // batch of step k stays intact while step k+1 is assembled -- the async
    // serve loop launches step k+1 before it collects and folds step k.
    struct BufferSet {
        PinnedBuffer block_table;
        PinnedBuffer window_plane_table;
        // [max_num_seqs] this step's copy of slot_owner_ (set_slot_owner_table).
        PinnedBuffer slot_owner;
        // [max_rows] AssembledBatch::ckpt_restore_plane.
        PinnedBuffer ckpt_restore_plane;
        // [max_rows] AssembledBatch::ckpt_save_plane.
        PinnedBuffer ckpt_save_plane;
        // Window ring: allocated on the first assemble that sees the ring on
        // (ensure_ring_buffers), sized for ring_blocks blocks per row.
        PinnedBuffer window_block_table;
        PinnedBuffer window_seq_lens;
        PinnedBuffer window_slot_mapping;
        int32_t ring_blocks = 0;
        PinnedBuffer common_block_table;
        PinnedBuffer slot_mapping;
        PinnedBuffer seq_lens;
        PinnedBuffer query_start_loc;
        PinnedBuffer token_ids;
        PinnedBuffer positions;
        PinnedBuffer sample_indices;
        PinnedBuffer spec_k;
        PinnedBuffer spec_slots;
        PinnedBuffer logit_bitmasks;
        // Per row of this set: 1 when the row's mask is not all ones (a
        // grammar wrote it). Such a row is reset to all ones the next time the
        // set gives the row to a request with no grammar, so the
        // mask is written only for grammar rows and the rows they leave.
        std::vector<uint8_t> mask_dirty;
        PinnedBuffer embed_token_starts;
        PinnedBuffer embed_token_ends;
        PinnedBuffer embed_req_indices;
        std::vector<uint64_t> embed_req_ids;
        std::vector<uint64_t> reordered_req_ids;
        std::vector<int32_t> reordered_req_indices;
        std::vector<int32_t> row_req_slot;
        std::vector<uint8_t> row_token_in_flight;
        std::vector<uint8_t> row_shift_from_carry;
        std::vector<graphs::StepPlan> plan;     // [1]
        std::vector<graphs::RowPlan> row_plans; // [max_rows]
        HostTierCopies host_copies;
    };
    void allocate_set(BufferSet& set);
    // Size set's window-ring buffers for ring_blocks blocks per row.
    void ensure_ring_buffers(BufferSet& set, int32_t ring_blocks);

    // Pieces of assemble(), one rule each.
    //
    // Fills reorder_indices_: 1-token decode rows, decode rows with drafts,
    // prefill rows. Returns the decode row count.
    int32_t reorder_rows(const ScheduleResult& sched);
    //
    // Writes 0 into a multi-token row's token slots past its real tokens
    // (a verify row's draft slots), so none holds a stale id.
    static void zero_draft_slots(int32_t* row_tokens, int32_t num_sched_tokens,
                                 int32_t copy_count);
    // Fills a verify row's draft slots from ScheduleResult::spec_draft_tokens
    // when a C++ speculative proposer is attached (sched.has_cpp_drafts &&
    // sched.spec_k[sched_idx] > 0), zeroing any tail; otherwise delegates to
    // zero_draft_slots so MTP / external proposers stay bit-identical.
    static void write_draft_slots(int32_t* row_tokens, int32_t num_sched_tokens,
                                  int32_t copy_count, const ScheduleResult& sched,
                                  int32_t sched_idx);
    // One row of an async verify step (SchedulerCore::set_spec_overlap_ok).
    // A verify row gets the trash block in the block-table column at index =
    // its block-list length (when that column is inside the row) and its
    // row_shift_from_carry flag; any other row gets flag 0 and nothing else.
    // Returns the highest position count the row can reach on the device:
    // seq_len + spec_k behind a verify frame, else seq_len.
    int32_t mark_async_row(BufferSet& S, int32_t out_idx, const ScheduleResult& sched,
                           int32_t sched_idx, const BlockManager& block_mgr,
                           int32_t seq_len) const;
    // Writes S.spec_slots for the first n_rows rows (pads included) from
    // their requests; returns the buffer.
    static int32_t* place_spec_slots(BufferSet& S, const SchedulerCore& scheduler,
                                     int32_t n_rows);
    // Positions and sample indices of the first n_rows rows (the decode
    // region, pads included); raises max_seq_len. Returns the rows with
    // spec_k > 0.
    static int32_t place_decode_rows(BufferSet& S, int32_t n_rows,
                                     int32_t& max_seq_len);
    // Cascade metadata of the decode region (num_cascade_blocks,
    // should_cascade); writes S.common_block_table.
    struct Cascade {
        int32_t num_blocks = 0;
        int32_t should = 0;
    };
    Cascade cascade_for(BufferSet& S, const BlockManager& block_mgr,
                        int32_t num_decodes, int32_t num_spec_rows,
                        bool padded) const;
    bool cascade_engages(int32_t num_decodes, int32_t num_blocks) const;
    // The step's CUDA-graph plan, into S.plan and S.row_plans.
    void plan_graphs(BufferSet& S, int32_t one_token_decodes, int32_t draft_rows,
                     int32_t total_rows, int32_t max_seq_len, int32_t pad_to_tokens,
                     bool convoy_fits);
    // Updates slot_owner_ from the first n_rows rows of S (rows with a
    // request slot; num_tokens bounds positions) and copies it into
    // S.slot_owner.
    void place_slot_owner(BufferSet& S, int32_t n_rows, int32_t num_tokens);

    BufferSet sets_[2];
    int cur_ = 0;
    bool double_buffered_ = false;
    int32_t trash_block_ = -1;  // see set_trash_block
    // Scratch, never returned: one copy is enough.
    std::vector<int32_t> reorder_indices_;
    std::atomic<graphs::GraphPlanner*> planner_{nullptr};
    graphs::StepPlan convoy_plan_{};   // set_convoy_plan; driver thread only
    bool convoy_plan_set_ = false;
    bool export_req_slots_ = false;
    bool export_slot_owner_ = false;
    // set_slot_owner_table: the slot -> key block table, carried from one
    // assemble to the next in assemble order (each BufferSet keeps its
    // step's copy). Scratch: the step's (slot, key) pairs and sorted keys.
    std::vector<int32_t> slot_owner_;
    std::vector<int32_t> slot_owner_slots_;
    std::vector<int32_t> slot_owner_keys_;
    std::vector<int32_t> slot_owner_sorted_;
};

} // namespace tnd
