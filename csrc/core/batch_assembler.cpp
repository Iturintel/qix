#include "csrc/core/batch_assembler.h"
#include "csrc/sampling/grammar_state.h"

#include <algorithm>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>

namespace tnd {

// Compute log2 for powers of 2 (block_size is always a power of 2)
static int32_t log2_pow2(int32_t v) {
    int32_t r = 0;
    while (v > 1) { v >>= 1; ++r; }
    return r;
}

// Pad mode on a convoy batch (set_pad_decode_rows, pad_to_tokens > 0): the
// rank's report counted each padded row's dead position in T_r and called the
// row prefill-class (csrc/server/ep_row_shape.h). Two misreports are caught
// here, loudly: a batch wider than the group's width (T_r left the dead
// positions out), and decode-shaped pads beside a decode row of two positions
// (a pair the report did not call prefill-class).
static void check_pad_mode_width(int32_t real_tokens, int32_t num_scheduled,
                                 int32_t num_prefills, int32_t pad_to_tokens,
                                 bool pad_as_prefill) {
    if (real_tokens > pad_to_tokens) {
        throw std::runtime_error(
            "tnd convoy pad: pad mode assembled " + std::to_string(real_tokens) +
            " real tokens, past the pad target " + std::to_string(pad_to_tokens) +
            " -- this rank's T_r left out its padded rows' dead positions "
            "(ep_row_shape), or the caller passed a pad target below T_group; "
            "abort loudly (composition rule 6)");
    }
    const bool decode_pads = !pad_as_prefill && pad_to_tokens > real_tokens;
    // With no prefill row, every real row is a decode row; a row of more than
    // one token is then a pair (a verify row or a padded row).
    const bool holds_a_pair = num_prefills == 0 && real_tokens > num_scheduled;
    if (decode_pads && holds_a_pair) {
        throw std::runtime_error(
            "tnd convoy pad: decode-shaped pads requested beside decode rows of "
            "two positions under pad mode -- a padded or verify row must make "
            "the group prefill-shaped (ep_row_shape); abort loudly "
            "(composition rule 6)");
    }
}

BatchAssembler::BatchAssembler(int32_t max_num_seqs, int32_t max_blocks_per_seq,
                               int32_t max_num_tokens, int32_t block_size,
                               int32_t vocab_size,
                               int cascade_mode,
                               int cascade_min_prefix_blocks,
                               int cascade_min_seqs,
                               int cascade_max_seqs)
    : max_num_seqs_(max_num_seqs),
      max_blocks_per_seq_(max_blocks_per_seq),
      max_num_tokens_(max_num_tokens),
      block_size_(block_size),
      vocab_size_(vocab_size),
      bitmask_size_(vocab_size > 0 ? (vocab_size + 31) / 32 : 0),
      block_shift_(log2_pow2(block_size)),
      block_mask_(block_size - 1),
      cascade_mode_(cascade_mode),
      cascade_min_prefix_blocks_(cascade_min_prefix_blocks),
      cascade_min_seqs_(cascade_min_seqs),
      cascade_max_seqs_(cascade_max_seqs) {
    // The batch's rows: every request row the scheduler can fill, plus the
    // prefill-shaped pad rows the EP convoy can append on top of them.
    // Off the convoy the extra rows
    // are never written.
    max_rows_ = max_num_seqs_ + max_prefill_pad_rows();
    allocate_set(sets_[0]);
    reorder_indices_.resize(max_num_seqs, 0);  // real rows only
    slot_owner_.assign(static_cast<size_t>(max_num_seqs), -1);
}

void BatchAssembler::allocate_set(BufferSet& set) {
    // Per-row buffers hold max_rows_ rows (request rows + pad rows); the
    // per-token ones hold max_num_tokens (pads fill a batch to T_group tokens,
    // which is at most max_num_tokens).
    const size_t rows = static_cast<size_t>(max_rows_);
    const size_t cols = static_cast<size_t>(max_blocks_per_seq_);
    const int32_t max_num_tokens = max_num_tokens_;
    set.block_table.allocate(rows * cols);
    set.window_plane_table.allocate(rows * cols);
    set.slot_owner.allocate(static_cast<size_t>(max_num_seqs_));
    set.ckpt_restore_plane.allocate(rows);
    set.ckpt_save_plane.allocate(rows);
    set.common_block_table.allocate(cols);
    set.slot_mapping.allocate(max_num_tokens);
    set.seq_lens.allocate(rows);
    set.query_start_loc.allocate(rows + 1);
    set.token_ids.allocate(max_num_tokens);
    set.positions.allocate(max_num_tokens);
    set.sample_indices.allocate(rows);
    // spec_k and spec_slots are per row: a pad row writes spec_k 0 (fill_pad_row)
    // and gets slot -1 (place_spec_slots walks every row, pads included).
    set.spec_k.allocate(rows);
    set.spec_slots.allocate(rows);
    // EMBED entries come from real rows only.
    set.embed_token_starts.allocate(max_num_seqs_);
    set.embed_token_ends.allocate(max_num_seqs_);
    set.embed_req_indices.allocate(max_num_seqs_);
    set.embed_req_ids.assign(max_num_seqs_, 0);
    if (bitmask_size_ > 0) {
        // All ones once, here; afterwards only grammar rows, and the rows they
        // leave, are written. Sized by rows: pad rows past
        // max_num_seqs carry a mask row too.
        set.logit_bitmasks.allocate(rows * static_cast<size_t>(bitmask_size_));
        std::memset(set.logit_bitmasks.data(), 0xFF,
                    static_cast<size_t>(rows) * bitmask_size_ * sizeof(uint32_t));
        set.mask_dirty.assign(rows, 0);
    }
    set.reordered_req_ids.resize(rows, 0);
    set.reordered_req_indices.resize(rows, 0);
    set.row_req_slot.assign(rows, -1);
    set.row_token_in_flight.assign(rows, 0);
    set.row_shift_from_carry.assign(rows, 0);
    set.plan.assign(1, graphs::StepPlan{});
    set.row_plans.assign(rows, graphs::RowPlan{});
}

void BatchAssembler::ensure_ring_buffers(BufferSet& set, int32_t ring_blocks) {
    if (set.ring_blocks == ring_blocks) return;
    set.window_block_table.allocate(static_cast<size_t>(max_rows_) * ring_blocks);
    set.window_seq_lens.allocate(max_rows_);
    set.window_slot_mapping.allocate(max_num_tokens_);
    set.ring_blocks = ring_blocks;
}

void BatchAssembler::set_double_buffered(bool on) {
    if (on && sets_[1].token_ids.data() == nullptr)
        allocate_set(sets_[1]);
    double_buffered_ = on;
    if (!on)
        cur_ = 0;
}

BatchAssembler::AssembledBatch BatchAssembler::assemble(
    const ScheduleResult& sched,
    const BlockManager& block_mgr,
    const SchedulerCore& scheduler,
    int32_t pad_to_tokens,
    bool pad_as_prefill) {
    BufferSet& S = sets_[cur_];
    // Window ring: a second block table, sequence lengths and slot mapping
    // for the window layers' KV pool. Off: nothing below touches them.
    const bool ring_on = block_mgr.window_ring_enabled();
    const int32_t ring_blocks = ring_on ? block_mgr.window_ring_blocks() : 0;
    if (ring_on) ensure_ring_buffers(S, ring_blocks);

    // Step 1: Reorder — 1-token decodes, then decodes with drafts, then prefills
    const int32_t num_decodes = reorder_rows(sched);
    const int32_t num_prefills = sched.num_scheduled - num_decodes;

    // An async verify step: overlap mode with drafting requests.
    // Read once; on the
    // sync loop and the plain async loop it is false and each row pays one
    // branch on it. async_upper: the highest position count any row can reach
    // on the device (mark_async_row).
    const bool async_spec = scheduler.overlap_mode() && scheduler.spec_overlap_ok();
    int32_t async_upper = 0;

    int32_t num_grammar_rows = 0;  // rows whose token mask a grammar wrote
    // Step 2: Build all tensors in reordered sequence
    int32_t token_offset = 0;
    S.query_start_loc[0] = 0;
    // set_pad_decode_rows: a 1-token decode row takes a dead second position,
    // on a convoy batch (pad_to_tokens > 0) too. The padded rows are real rows:
    // real_tokens below counts their dead positions, and the convoy's own pad
    // rows go after them. A rank's report counts the same dead positions in
    // its T_r (ep_row_shape.h), so real_tokens <= T_group on every rank.
    const bool mtp_pad = pad_decode_rows_;

    for (int32_t out_idx = 0; out_idx < sched.num_scheduled; ++out_idx) {
        int32_t sched_idx = reorder_indices_[out_idx];
        uint64_t req_id = sched.req_ids[sched_idx];
        S.reordered_req_ids[out_idx] = req_id;
        S.reordered_req_indices[out_idx] = sched.req_indices[sched_idx];
        S.spec_k[out_idx] = sched.spec_k[sched_idx];
        int32_t num_sched_tokens = sched.num_scheduled_tokens[sched_idx];
        const int32_t row_tokens =
            num_sched_tokens + (mtp_pad && out_idx < num_decodes && num_sched_tokens == 1);
        // The row's start, from the schedule. Every per-row value below
        // (seq_len, slots, token copy, positions) is built from it, never from
        // RequestState::num_computed_tokens: behind a verify frame the
        // schedule writes c + 1 while the request still holds c, until the
        // frame's fold (SchedulerCore row_ahead).
        int32_t num_computed = sched.num_computed_tokens[sched_idx];
        int32_t total_seq_len = num_computed + num_sched_tokens;
        S.row_req_slot[out_idx] = sched.req_slot[sched_idx];
        if (block_mgr.state_checkpoints_enabled()) {
            S.ckpt_restore_plane[out_idx] = sched.restore_plane[sched_idx];
            S.ckpt_save_plane[out_idx] = sched.save_plane[sched_idx];
        }

        // EMBED requests skip K/V writeback. We still allocate blocks (so
        // scheduler accounting stays consistent) but write -1 sentinels into
        // slot_mapping; reshape_and_cache_kernel skips slot < 0.
        const RequestState& req_for_slot =
            scheduler.get_request_by_index(sched.req_indices[sched_idx]);
        const bool skip_kv_write = (req_for_slot.task == TaskType::EMBED);

        // Block table row.
        // BUG FIX: BlockManager::write_block_table_row indexes req_entries_ by the
        // scheduler's INTERNAL request slot (the key allocate_slots/req_entries_
        // are built under), NOT the dense schedule-array position. Every other
        // per-request read in this loop already uses sched.req_indices[sched_idx]
        // (the request lookup L84, token-ids L129, S.reordered_req_indices L75) —
        // only this call used the raw sched_idx. The two coincide ONLY when the
        // schedule emits requests in slot order with no reorder (single-request /
        // sequential arrival), so it silently filled a row from ANOTHER live
        // request's blocks whenever (a) verify rows (num_new=K+1>1 → is_prefill)
        // trigger the reorder, or (b) free_indices_ recycled a slot after any
        // request finished → req_indices != [0,1,2,...]. That mis-fetched (but
        // valid, in-use) block list made attention read a wrong KV prefix AND the
        // slot_mapping below write KV into the wrong request's blocks → coherent
        // but divergent output for the mis-attributed rows. Affects the non-spec
        // mixed-batch path too; spec-decode just forces it on every concurrent
        // verify. (Reference correct usage: tests/test_scheduler_core.cpp:654.)
        block_mgr.write_block_table_row(
            sched.req_indices[sched_idx],
            S.block_table.data() + out_idx * max_blocks_per_seq_,
            max_blocks_per_seq_);
        if (block_mgr.window_planes_enabled()) {
            block_mgr.write_plane_table_row(
                sched.req_indices[sched_idx],
                S.window_plane_table.data() + out_idx * max_blocks_per_seq_,
                max_blocks_per_seq_);
        }
        // Before the slot mapping below, which reads the block-table row: a
        // position past the block list then maps into the trash block.
        if (async_spec) {
            async_upper = std::max(async_upper,
                                   mark_async_row(S, out_idx, sched, sched_idx,
                                                  block_mgr, total_seq_len));
        }

        // Sequence length
        S.seq_lens[out_idx] = total_seq_len;

        // Query start locations
        S.query_start_loc[out_idx + 1] = token_offset + row_tokens;

        // Slot mapping — chunk by block
        if (num_sched_tokens == 1) {
            if (skip_kv_write) {
                S.slot_mapping[token_offset] = -1;
            } else {
                int32_t block_idx = num_computed >> block_shift_;
                int32_t block_offset = num_computed & block_mask_;
                int32_t block_id = S.block_table[out_idx * max_blocks_per_seq_ + block_idx];
                S.slot_mapping[token_offset] = (block_id << block_shift_) + block_offset;
            }
        } else if (skip_kv_write) {
            std::fill_n(S.slot_mapping.data() + token_offset, num_sched_tokens, -1);
        } else {
            int32_t t = 0;
            while (t < num_sched_tokens) {
                int32_t pos = num_computed + t;
                int32_t block_idx = pos >> block_shift_;
                int32_t block_offset = pos & block_mask_;
                int32_t block_id = S.block_table[out_idx * max_blocks_per_seq_ + block_idx];
                int32_t base_slot = (block_id << block_shift_) + block_offset;
                int32_t tokens_in_block = std::min(num_sched_tokens - t, block_size_ - block_offset);

                std::iota(S.slot_mapping.data() + token_offset + t,
                          S.slot_mapping.data() + token_offset + t + tokens_in_block,
                          base_slot);
                t += tokens_in_block;
            }
        }

        // Window ring row: the ring blocks this row reads, how many tokens it
        // sees there, and the ring slot of each new token.
        if (ring_on) {
            int32_t* wslots = S.window_slot_mapping.data() + token_offset;
            const int32_t wlen = block_mgr.write_window_ring_row(
                sched.req_indices[sched_idx], num_computed, num_sched_tokens,
                S.window_block_table.data() + out_idx * ring_blocks, wslots);
            if (wlen < 0) {
                // allocate_slots gives every admitted request a ring and only
                // free_request takes it back, so a scheduled row always has one.
                throw std::logic_error(
                    "tnd window ring: scheduled request index " +
                    std::to_string(sched.req_indices[sched_idx]) + " holds no ring");
            }
            if (skip_kv_write) std::fill_n(wslots, num_sched_tokens, -1);
            S.window_seq_lens[out_idx] = wlen;
            // Hit back-off: positions before the refill end are re-run only
            // to fill the ring. Their full-layer KV is already in the cached
            // (shared) blocks, so the full layers write nothing there (slot
            // -1) and read the cached values.
            const int32_t refill_end =
                block_mgr.window_ring_refill_end(sched.req_indices[sched_idx]);
            if (num_computed < refill_end)
                std::fill_n(S.slot_mapping.data() + token_offset,
                            std::min(num_sched_tokens, refill_end - num_computed), -1);
        }

        // Token IDs — copy from request state
        const RequestState& req = scheduler.get_request_by_index(sched.req_indices[sched_idx]);
        int32_t copy_start = num_computed;
        int32_t copy_count = std::min(num_sched_tokens,
                                       static_cast<int32_t>(req.token_ids.size()) - copy_start);
        // A row with nothing left to copy has its first input token in flight:
        // the async serve loop scheduled this request again before folding the
        // step that produces that token. A one-token row, or a verify row
        // behind a frame. The
        // forward reads that token from the device-side last-token store into
        // the row's first slot. Every other row copies at least one token, so
        // prompt rows and rows of the sync loop are not flagged.
        S.row_token_in_flight[out_idx] = copy_count <= 0 ? 1 : 0;
        if (copy_count == 1) {
            S.token_ids[token_offset] = req.token_ids[copy_start];
        } else if (copy_count > 0) {
            std::memcpy(S.token_ids.data() + token_offset,
                        req.token_ids.data() + copy_start,
                        copy_count * sizeof(int32_t));
        }
        write_draft_slots(S.token_ids.data() + token_offset, num_sched_tokens,
                          copy_count, sched, sched_idx);
        // The pad position writes no KV and reads token 0.
        if (row_tokens > num_sched_tokens) {
            if (token_offset + 1 >= max_num_tokens_)
                throw std::logic_error("tnd pad decode rows: the pad position does not "
                                       "fit the batch's max_num_tokens token buffers");
            S.slot_mapping[token_offset + 1] = -1;
            S.token_ids[token_offset + 1] = 0;
            if (ring_on) S.window_slot_mapping[token_offset + 1] = -1;
        }

        // The token mask: a grammar row is filled; any other row
        // already holds all ones unless a grammar row used it last in this set.
        if (bitmask_size_ > 0) {
            uint32_t* row_ptr = reinterpret_cast<uint32_t*>(S.logit_bitmasks.data()) + out_idx * bitmask_size_;
            if (req.grammar_state) {
                req.grammar_state->fill_next_token_bitmask(row_ptr, vocab_size_);
                S.mask_dirty[out_idx] = 1;
                ++num_grammar_rows;
            } else if (S.mask_dirty[out_idx]) [[unlikely]] {
                std::memset(row_ptr, 0xFF, bitmask_size_ * sizeof(uint32_t));
                S.mask_dirty[out_idx] = 0;
            }
        }

        token_offset += row_tokens;
    }

    // --- EP Phase 1 convoy pad rows (plan §6.4; defaults => zero rows) ---
    // Pad rows ALWAYS append at rows [sched.num_scheduled, ...): decode pads
    // imply num_prefills == 0 (pad_as_prefill is the rendezvous's
    // group_has_prefill = OR over ranks of the local prefill counts, so a
    // local prefill would force pad_as_prefill), hence num_scheduled ==
    // num_decodes and no real row ever moves. Prefill pads append at the tail
    // of the prefill region for the same reason. No shifting anywhere.
    //
    // Under set_pad_decode_rows real_tokens holds the padded rows' dead
    // positions, and a padded row is prefill-class in the rank's report
    // (ep_row_shape.h), so its round pads prefill-shaped (check_pad_mode_width).
    const int32_t real_tokens = token_offset;
    if (mtp_pad && pad_to_tokens > 0)
        check_pad_mode_width(real_tokens, sched.num_scheduled, num_prefills,
                             pad_to_tokens, pad_as_prefill);
    const int32_t deficit =
        (pad_to_tokens > real_tokens) ? (pad_to_tokens - real_tokens) : 0;
    int32_t n_decode_pads = 0;
    int32_t n_prefill_pads = 0;
    if (deficit > 0 && !pad_as_prefill) {
        if (num_prefills > 0) {
            throw std::runtime_error(
                "tnd convoy pad: decode-shaped pads requested with " +
                std::to_string(num_prefills) +
                " local prefill rows — group_has_prefill was misreported "
                "(coordinator bug; abort loudly, composition rule 6)");
        }
        n_decode_pads = pad_rows(deficit, false, 1);  // 1-token rows
    } else if (deficit > 0) {
        // Prefill-shaped pad rows. Cap each row's seq_len at the block-table
        // row length so attention's block_table reads (ceil(seq_len /
        // block_size) entries) stay inside the zeroed row — a longer row
        // would over-read into the NEXT row's stale block ids (OOB KV read).
        n_prefill_pads =
            pad_rows(deficit, true, max_blocks_per_seq_ * block_size_);
    }
    // First: a T_group past max_num_tokens is what would take more than
    // max_prefill_pad_rows() pad rows.
    if (real_tokens + deficit > max_num_tokens_) {
        throw std::runtime_error(
            "tnd convoy pad: padded tokens " +
            std::to_string(real_tokens + deficit) + " exceed max_num_tokens " +
            std::to_string(max_num_tokens_) +
            " — T_group must be <= max_num_batched_tokens; abort loudly");
    }
    const int32_t total_rows =
        sched.num_scheduled + n_decode_pads + n_prefill_pads;
    // Decode-shaped pads fill a decode round to T_group rows, a capture bucket
    // the coordinator caps at max_num_seqs; the decode graphs hold no more.
    // Prefill-shaped pads ride on top of up to max_num_seqs real rows, in the
    // max_prefill_pad_rows() extra rows of the batch.
    const int32_t row_limit = n_decode_pads > 0 ? max_num_seqs_ : max_rows_;
    if (total_rows > row_limit) {
        throw std::runtime_error(
            "tnd convoy pad: padded batch " + std::to_string(total_rows) +
            " rows exceeds " +
            (n_decode_pads > 0
                 ? "max_num_seqs " + std::to_string(max_num_seqs_) +
                       " on a decode-only round (T_group must be a capture "
                       "bucket <= max_num_seqs)"
                 : "the batch's " + std::to_string(max_rows_) +
                       " rows (max_num_seqs " + std::to_string(max_num_seqs_) +
                       " + " + std::to_string(max_rows_ - max_num_seqs_) +
                       " pad rows)") +
            " (" + std::to_string(sched.num_scheduled) + " real + " +
            std::to_string(n_decode_pads + n_prefill_pads) +
            " pad); abort loudly (composition rule 6)");
    }

    if (deficit > 0) {
        // One pad row: sentinel ids, zeroed block-table row (attention reads
        // block 0 — always a valid pool slot; garbage in, garbage out,
        // contained to this row), slot_mapping -1 (no K/V write — the
        // TaskType::EMBED precedent), token id 0, all-ones logit bitmask.
        // S.positions/S.sample_indices/max_seq_len are filled by the extended
        // Step-3 loops below; BlockManager is never touched (no block
        // alloc/free — composition rule 5, KV invariants per rank).
        auto fill_pad_row = [&](int32_t row, int32_t tok, int32_t len) {
            S.reordered_req_ids[row] =
                kPadReqIdSentinel - static_cast<uint64_t>(row);
            S.reordered_req_indices[row] = -1;
            S.row_req_slot[row] = -1;
            S.ckpt_restore_plane[row] = -1;
            S.ckpt_save_plane[row] = -1;
            S.row_token_in_flight[row] = 0;
            S.row_shift_from_carry[row] = 0;
            S.spec_k[row] = 0;
            std::memset(S.block_table.data() + row * max_blocks_per_seq_, 0,
                        max_blocks_per_seq_ * sizeof(int32_t));
            // A pad row writes nothing (slot -1) and owns no window plane.
            std::fill_n(S.window_plane_table.data() + row * max_blocks_per_seq_,
                        max_blocks_per_seq_, -1);
            S.seq_lens[row] = len;
            // S.query_start_loc[row] was already written by the previous row
            // (real or pad) as its end; chain the next entry.
            S.query_start_loc[row + 1] = tok + len;
            std::fill_n(S.slot_mapping.data() + tok, len, -1);
            if (ring_on) {
                // Ring block 0 is a valid id; the row reads at most its R
                // zeroed entries and writes nothing.
                std::memset(S.window_block_table.data() + row * ring_blocks, 0,
                            ring_blocks * sizeof(int32_t));
                S.window_seq_lens[row] =
                    std::min(len, ring_blocks * block_size_);
                std::fill_n(S.window_slot_mapping.data() + tok, len, -1);
            }
            std::memset(S.token_ids.data() + tok, 0, len * sizeof(int32_t));
            if (bitmask_size_ > 0 && S.mask_dirty[row]) [[unlikely]] {
                std::memset(reinterpret_cast<uint32_t*>(S.logit_bitmasks.data()) +
                                row * bitmask_size_,
                            0xFF, bitmask_size_ * sizeof(uint32_t));
                S.mask_dirty[row] = 0;
            }
        };
        int32_t row = sched.num_scheduled;
        int32_t tok = real_tokens;
        for (int32_t p = 0; p < n_decode_pads; ++p, ++row, ++tok) {
            fill_pad_row(row, tok, 1);
        }
        int32_t remaining = deficit - n_decode_pads;
        for (int32_t p = 0; p < n_prefill_pads; ++p, ++row) {
            const int32_t chunk =
                std::min(remaining, max_blocks_per_seq_ * block_size_);
            fill_pad_row(row, tok, chunk);
            tok += chunk;
            remaining -= chunk;
        }
        token_offset = real_tokens + deficit;  // == pad_to_tokens
    }

    // Step 3: Compute positions and sample_indices (eliminates GPU .item() syncs)
    int32_t max_seq_len = 0;

    const int32_t num_spec_rows =
        place_decode_rows(S, num_decodes + n_decode_pads, max_seq_len);

    // Prefill positions: sequential [pos_start, pos_start+1, ..., pos_start+num_scheduled-1]
    // Covers real prefills AND prefill-shaped pads (seq_len == row token
    // count for pads, so pos_start == 0).
    for (int32_t row = num_decodes + n_decode_pads; row < total_rows; ++row) {
        int32_t start = S.query_start_loc[row];
        int32_t end = S.query_start_loc[row + 1];
        int32_t num_scheduled = end - start;
        int32_t pos_start = S.seq_lens[row] - num_scheduled;

        std::iota(S.positions.data() + start, S.positions.data() + end, pos_start);

        // Sample index: last token of this prefill sequence
        S.sample_indices[row] = end - 1;
        max_seq_len = std::max(max_seq_len, S.seq_lens[row]);
    }
    // An async verify row behind a verify frame can run up to spec_k positions
    // past its seq_len on the device. max_seq_len picks the step's graph and
    // lane width, so it takes that upper end (plan §4.3 item 3). async_upper
    // is 0 on every other step, so this leaves max_seq_len as it was.
    max_seq_len = std::max(max_seq_len, async_upper);

    // Embed-index population: emit one entry per EMBED request whose prefill
    // COMPLETES this step. Chunked-prefill earlier chunks emit nothing, so the
    // Python pooler runs once per request, on the step where its full set of
    // hidden states is available.
    int32_t num_embed = 0;
    for (int32_t out_idx = 0; out_idx < sched.num_scheduled; ++out_idx) {
        int32_t req_idx = S.reordered_req_indices[out_idx];
        const RequestState& req = scheduler.get_request_by_index(req_idx);
        if (req.task != TaskType::EMBED) continue;

        int32_t start = S.query_start_loc[out_idx];
        int32_t end = S.query_start_loc[out_idx + 1];
        int32_t sched_tokens = end - start;
        // num_computed_tokens is the pre-step value; check whether this
        // step's tokens carry prefill to completion.
        int32_t computed_after = req.num_computed_tokens + sched_tokens;
        if (computed_after < req.num_prompt_tokens) continue;  // chunked, not done

        S.embed_token_starts[num_embed] = start;
        S.embed_token_ends[num_embed]   = end;
        S.embed_req_indices[num_embed]  = out_idx;
        S.embed_req_ids[num_embed]      = S.reordered_req_ids[out_idx];
        ++num_embed;
    }

    const Cascade cascade = cascade_for(S, block_mgr, num_decodes, num_spec_rows,
                                        n_decode_pads + n_prefill_pads > 0);
    // EP convoy: a padded decode-only batch whose rows match rank 0's plan
    // (wire v5, set_convoy_plan) carries that plan. token_offset ==
    // decode_n also keeps out a decode region with verify rows (spec_k > 0).
    const bool convoy_fits = convoy_plan_set_ && !pad_as_prefill &&
                             num_prefills + n_prefill_pads == 0 &&
                             num_decodes + n_decode_pads == convoy_plan_.decode_n &&
                             token_offset == convoy_plan_.decode_n;
    plan_graphs(S, num_decodes - num_spec_rows, num_spec_rows, total_rows, max_seq_len,
                pad_to_tokens, convoy_fits);
    convoy_plan_set_ = false;
    // After every row, pads included, has its block table, positions and
    // seq_len: the key block is read from them.
    if (export_slot_owner_) place_slot_owner(S, total_rows, token_offset);

    AssembledBatch result{};
    result.plan = S.plan.data();
    result.row_plans = S.row_plans.data();
    result.block_table = S.block_table.data();
    result.window_plane_table =
        block_mgr.window_planes_enabled() ? S.window_plane_table.data() : nullptr;
    if (ring_on) {
        result.window_block_table = S.window_block_table.data();
        result.window_seq_lens = S.window_seq_lens.data();
        result.window_slot_mapping = S.window_slot_mapping.data();
        result.window_ring_blocks = ring_blocks;
    }
    result.slot_mapping = S.slot_mapping.data();
    result.seq_lens = S.seq_lens.data();
    result.query_start_loc = S.query_start_loc.data();
    result.token_ids = S.token_ids.data();
    result.positions = S.positions.data();
    result.sample_indices = S.sample_indices.data();
    result.embed_token_starts = S.embed_token_starts.data();
    result.embed_token_ends   = S.embed_token_ends.data();
    result.embed_req_indices  = S.embed_req_indices.data();
    result.embed_req_ids      = S.embed_req_ids.data();
    result.req_ids = S.reordered_req_ids.data();
    result.req_indices = S.reordered_req_indices.data();
    result.req_slot = export_req_slots_ ? S.row_req_slot.data() : nullptr;
    if (export_slot_owner_) {
        result.slot_owner = S.slot_owner.data();
        result.slot_owner_len = max_num_seqs_;
    }
    result.ckpt_restore_plane =
        block_mgr.state_checkpoints_enabled() ? S.ckpt_restore_plane.data() : nullptr;
    result.ckpt_save_plane =
        block_mgr.state_checkpoints_enabled() ? S.ckpt_save_plane.data() : nullptr;
    result.row_token_in_flight = S.row_token_in_flight.data();
    result.row_shift_from_carry = async_spec ? S.row_shift_from_carry.data() : nullptr;
    result.logit_bitmasks = reinterpret_cast<uint32_t*>(S.logit_bitmasks.data());
    result.num_grammar_rows = num_grammar_rows;
    result.num_reqs = total_rows;
    result.num_tokens = token_offset;
    result.num_decodes = num_decodes + n_decode_pads;
    result.num_prefills = num_prefills + n_prefill_pads;
    result.num_decode_tokens = S.query_start_loc[result.num_decodes];
    result.num_spec_rows = num_spec_rows;
    result.spec_k = S.spec_k.data();
    result.spec_slots = place_spec_slots(S, scheduler, total_rows);
    result.num_embed_reqs = num_embed;
    result.max_seq_len = max_seq_len;
    result.common_block_table = S.common_block_table.data();
    result.num_cascade_blocks = cascade.num_blocks;
    result.should_cascade = cascade.should;
    // Host tier: this step's copy lists, copied into the buffer set so they
    // stay valid with the rest of the batch (double buffering included).
    if (block_mgr.host_tier_enabled()) {
        S.host_copies = sched.host_copies;
        result.host_copies = &S.host_copies;
    }
    if (double_buffered_)
        cur_ ^= 1;
    return result;
}

// Row order of the batch, into reorder_indices_: decode rows without drafts,
// then decode rows with drafts (verify rows), then prefill rows. Each group
// keeps the schedule's order. Verify rows go last in the decode region so a
// model that does not handle them can read them as the first prefill rows
// (the runner's legacy view: num_decodes - num_spec_rows decode rows); the
// rows are then where they sat while labelled prefill. With no drafts this is
// decodes then prefills, as before. Under set_pad_decode_rows the rows
// without drafts come first, padded to two tokens. Returns the decode row count.
int32_t BatchAssembler::reorder_rows(const ScheduleResult& sched) {
    int32_t n = 0;
    auto take = [&](auto keep) {
        for (int32_t i = 0; i < sched.num_scheduled; ++i)
            if (keep(i))
                reorder_indices_[n++] = i;
    };
    take([&](int32_t i) { return !sched.is_prefill[i] && sched.spec_k[i] == 0; });
    take([&](int32_t i) { return !sched.is_prefill[i] && sched.spec_k[i] > 0; });
    const int32_t num_decodes = n;
    take([&](int32_t i) { return static_cast<bool>(sched.is_prefill[i]); });
    return num_decodes;
}

// Each row's slot in the model's speculative state: its request's
// RequestState::spec_slot, held from admission until the request stops
// running, so the slot read here is the one schedule() saw. A pad row has no
// request (req_index -1) and no slot; the model maps -1 to its trash row.
int32_t* BatchAssembler::place_spec_slots(BufferSet& S, const SchedulerCore& scheduler,
                                          int32_t n_rows) {
    for (int32_t row = 0; row < n_rows; ++row) {
        const int32_t idx = S.reordered_req_indices[row];
        S.spec_slots[row] = idx < 0 ? -1 : scheduler.get_request_by_index(idx).spec_slot;
    }
    return S.spec_slots.data();
}

// A multi-token row can run past the request's real tokens: a verify row's
// draft slots. Write them as 0 so they never hold a stale, possibly
// out-of-range id from an earlier step; the drafts are written over them
// before the forward. A 1-token row is left alone: its slot is the in-flight
// token (row_token_in_flight in assemble).
void BatchAssembler::zero_draft_slots(int32_t* row_tokens, int32_t num_sched_tokens,
                                      int32_t copy_count) {
    if (num_sched_tokens <= 1 || copy_count >= num_sched_tokens)
        return;
    const int32_t real = std::max(copy_count, 0);
    std::memset(row_tokens + real, 0, (num_sched_tokens - real) * sizeof(int32_t));
}

void BatchAssembler::write_draft_slots(int32_t* row_tokens, int32_t num_sched_tokens,
                                       int32_t copy_count, const ScheduleResult& sched,
                                       int32_t sched_idx) {
    if (num_sched_tokens <= 1 || copy_count >= num_sched_tokens)
        return;
    const int32_t spec_k = sched.spec_k[sched_idx];
    if (!sched.has_cpp_drafts || spec_k <= 0 || sched.spec_draft_stride <= 0) {
        zero_draft_slots(row_tokens, num_sched_tokens, copy_count);
        return;
    }
    // When copy_count <= 0, slot 0 is the in-flight target token slot (clear any
    // stale host id; the device fills slot 0), and drafts still belong at offset 1.
    if (copy_count <= 0)
        row_tokens[0] = 0;
    const int32_t draft_offset = copy_count > 0 ? copy_count : 1;
    const int32_t remaining = num_sched_tokens - draft_offset;
    const int32_t to_copy = std::min({spec_k, remaining, sched.spec_draft_stride});
    if (to_copy > 0) {
        const size_t base = static_cast<size_t>(sched_idx) *
                            static_cast<size_t>(sched.spec_draft_stride);
        std::memcpy(row_tokens + draft_offset, sched.spec_draft_tokens.data() + base,
                    static_cast<size_t>(to_copy) * sizeof(int32_t));
    }
    if (to_copy < remaining) {
        std::memset(row_tokens + draft_offset + to_copy, 0,
                    static_cast<size_t>(remaining - to_copy) * sizeof(int32_t));
    }
}

// The block-table guarantee of an async verify row (plan-2026-11-15 §4.3).
//
// The scheduler reserves blocks up to the row's highest position on the
// device, so every block the row can write is in its block list. The columns
// past the list are not cleared (write_block_table_row copies the list only),
// so they hold block ids of whichever request sat in this buffer row before.
// One column is written: the first past the list gets the trash block. A
// defect that overruns the reservation by one block then writes the trash
// block, not another request's KV. A list of max_blocks_per_seq blocks fills
// the row and gets no write: the column would lie in the next row. The
// scheduler's capacity cap keeps every write of such a row inside its list.
//
// row_shift_from_carry: the scheduler's shift_from_carry for a verify row,
// 0 for every other row.
int32_t BatchAssembler::mark_async_row(BufferSet& S, int32_t out_idx,
                                       const ScheduleResult& sched, int32_t sched_idx,
                                       const BlockManager& block_mgr,
                                       int32_t seq_len) const {
    const int32_t spec_k = sched.spec_k[sched_idx];
    if (spec_k <= 0) {
        S.row_shift_from_carry[out_idx] = 0;
        return seq_len;
    }
    int32_t list_len = 0;
    block_mgr.get_request_blocks(sched.req_indices[sched_idx], &list_len);
    if (trash_block_ >= 0 && list_len < max_blocks_per_seq_)
        S.block_table[out_idx * max_blocks_per_seq_ + list_len] = trash_block_;
    const uint8_t shift = sched.shift_from_carry[sched_idx];
    S.row_shift_from_carry[out_idx] = shift;
    return shift ? seq_len + spec_k : seq_len;
}

// Decode positions. A decode row of q_len tokens sits at positions
// seq_len - q_len .. seq_len - 1, and samples from its last token. Covers
// real decodes AND decode pads. With one token per row this is position
// seq_len - 1 and sample index == row. A padded row (set_pad_decode_rows)
// sits at seq_len - 1, its pad at 0, and samples its first token. Returns the
// decode rows of more than one token.
int32_t BatchAssembler::place_decode_rows(BufferSet& S, int32_t n_rows,
                                          int32_t& max_seq_len) {
    int32_t num_spec_rows = 0;
    for (int32_t i = 0; i < n_rows; ++i) {
        const int32_t start = S.query_start_loc[i];
        const int32_t end = S.query_start_loc[i + 1];
        const int32_t q = end - start;
        const bool pad = q > 1 && S.spec_k[i] == 0;
        std::iota(S.positions.data() + start, S.positions.data() + end,
                  S.seq_lens[i] - (pad ? 1 : q));
        if (pad) S.positions[end - 1] = 0;
        S.sample_indices[i] = pad ? start : end - 1;
        max_seq_len = std::max(max_seq_len, S.seq_lens[i]);
        num_spec_rows += q > 1 ? 1 : 0;
    }
    return num_spec_rows;
}

// Gap 3: cascade-attention metadata. Count the blocks shared by ALL
// co-decoding requests, using the FCFS-first decode row (out_idx 0) as the
// reference. Gated to >= 2 decodes (cascade only amortizes with several
// requests sharing a prefix); 0 => standard paged attention. The actual
// two-pass cascade kernel is separate (csrc/attention/); this only feeds it.
//
// EP convoy pads: the common-prefix computation below uses REAL decodes
// only (pads have no BlockManager entry), and should_cascade is forced 0
// whenever pad rows are present — pad rows cannot ride the cascade kernel
// (they hold no shared-prefix blocks, so the kernel's tail-length math
// would go negative). Standard paged attention treats each row
// independently and handles pad rows cleanly (seq_len 1 / chunk, block 0).
//
// A decode region holding rows of more than one token (verify rows, padded
// rows) gets no cascade. The cascade kernels and the runner's cascade gates
// take every decode row for one query token at position seq_len - 1; a
// verify row has 1 + spec_k, a padded row 2.
BatchAssembler::Cascade BatchAssembler::cascade_for(BufferSet& S,
                                                    const BlockManager& block_mgr,
                                                    int32_t num_decodes,
                                                    int32_t num_spec_rows,
                                                    bool padded) const {
    Cascade c;
    if (num_spec_rows > 0)
        return c;
    if (num_decodes >= 2) {
        const int32_t ref_idx = S.reordered_req_indices[0];
        c.num_blocks = std::min(block_mgr.num_common_prefix_blocks(ref_idx, num_decodes),
                                max_blocks_per_seq_);
        // Reference decode row (out_idx 0) holds the shared prefix block ids.
        std::copy_n(S.block_table.data(), c.num_blocks, S.common_block_table.data());
    }
    c.should = !padded && cascade_engages(num_decodes, c.num_blocks) ? 1 : 0;
    return c;
}

// The tuned cascade thresholds (cascade_mode_: 0 off, 1 auto, 2 on).
bool BatchAssembler::cascade_engages(int32_t num_decodes, int32_t num_blocks) const {
    const int32_t min_blocks = cascade_mode_ == 2 ? 1 : cascade_min_prefix_blocks_;
    return cascade_mode_ != 0 && num_decodes >= cascade_min_seqs_ &&
           num_decodes <= cascade_max_seqs_ && num_blocks >= min_blocks;
}

// The step's CUDA-graph plan: one read of the planner's published table
// (graph_planner.h). Under the EP convoy (pad rows) every rank must replay
// the same row counts in the same order, so a padded step carries the plan
// rank 0 sent on the convoy (wire v5, set_convoy_plan), mapped to this
// rank's recordings by the serve loop; it never reads its own table here.
// A padded batch the convoy plan does not fit (a prefill round, multi-token
// rows, a force-pad probe) carries no plan: the runner's one-bucket rule.
//
// The planner takes rows [0, one_token_decodes) for 1-token decode rows and
// plans each multi-token row as a chunk. The rows with spec_k > 0 sit at the
// end of the decode region, `draft_rows` of them: they have more than one
// token but are decode rows, so the planner is told their count and plans
// no chunk for them. Under set_pad_decode_rows the padded rows sit at the
// start of the region and every decode row has two positions, so
// `draft_rows` is the whole region. Phase R left the planner on the old view until
// 2026-11-22. DeepSeek-V4's
// `_decode_rows` compares `plan.decode_n` with its own count of 1-token rows.
void BatchAssembler::plan_graphs(BufferSet& S, int32_t one_token_decodes,
                                 int32_t draft_rows, int32_t total_rows,
                                 int32_t max_seq_len, int32_t pad_to_tokens,
                                 bool convoy_fits) {
    graphs::GraphPlanner* gp = planner_.load(std::memory_order_acquire);
    if (pad_to_tokens > 0 && convoy_fits) {
        S.plan[0] = convoy_plan_;
    } else if (gp != nullptr && pad_to_tokens <= 0) {
        gp->plan_step(one_token_decodes, total_rows, max_seq_len, S.query_start_loc.data(),
                      S.positions.data(), S.plan[0], S.row_plans.data(), max_rows_,
                      draft_rows);
    } else {
        graphs::clear(S.plan[0]);
    }
}

// The rule of LinearStateStore.bind (python/tnd/models/qwen3_x_moe.py), from
// the same batch arrays the runner hands it: a row's first position is
// positions[query_start_loc[r]], its length seq_lens[r] minus that (at least
// 1), its key the block-table entry of its last token, column clipped to the
// row. Every other slot that names one of the step's keys is cleared, then
// each row's slot takes its key. The clear runs even when the step's own slots
// already hold their keys: start-up batches put many rows on block 0.
void BatchAssembler::place_slot_owner(BufferSet& S, int32_t n_rows, int32_t num_tokens) {
    slot_owner_slots_.clear();
    slot_owner_keys_.clear();
    for (int32_t r = 0; r < n_rows; ++r) {
        const int32_t slot = S.row_req_slot[r];
        if (slot < 0 || slot >= max_num_seqs_) continue;
        const int32_t q = S.query_start_loc[r];
        const int32_t start = q < num_tokens ? S.positions[q] : 0;
        const int32_t len = std::max(S.seq_lens[r] - start, 1);
        const int32_t col =
            std::clamp((start + len - 1) / block_size_, 0, max_blocks_per_seq_ - 1);
        slot_owner_slots_.push_back(slot);
        slot_owner_keys_.push_back(S.block_table[static_cast<size_t>(r) * max_blocks_per_seq_ + col]);
    }
    if (!slot_owner_slots_.empty()) {
        std::vector<int32_t>& sorted = slot_owner_sorted_;
        sorted.assign(slot_owner_keys_.begin(), slot_owner_keys_.end());
        std::sort(sorted.begin(), sorted.end());
        for (int32_t& owner : slot_owner_) {
            if (owner >= 0 && std::binary_search(sorted.begin(), sorted.end(), owner)) owner = -1;
        }
        for (size_t i = 0; i < slot_owner_slots_.size(); ++i)
            slot_owner_[slot_owner_slots_[i]] = slot_owner_keys_[i];
    }
    std::memcpy(S.slot_owner.data(), slot_owner_.data(),
                slot_owner_.size() * sizeof(int32_t));
}

} // namespace tnd
