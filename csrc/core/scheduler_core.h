#pragma once

#include <algorithm>
#include <utility>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "csrc/core/block_manager.h"
#include "csrc/core/indexed_priority_queue.h"
#include "csrc/core/kv_demand.h"
#include "csrc/core/prompt_memory_budget.h"
#include "csrc/core/spec_proposer.h"

namespace tnd {

class GrammarState;

// Task type for a scheduled request.
//   GENERATE: standard auto-regressive generation. Sampler emits tokens.
//   EMBED:    embedding request. Retires after prefill completes; no sampling.
//             Slot mapping is sentinel (-1) so K/V writes are skipped.
enum class TaskType : uint8_t {
    GENERATE = 0,
    EMBED = 1,
};

// Read-only view of a request for policy callbacks.
struct RequestView {
    uint64_t req_id;
    int32_t num_prompt_tokens;
    int32_t num_computed_tokens;
    int32_t num_output_tokens;
    int32_t max_output_tokens;
    int64_t arrival_time_ns;
    double priority;
    int32_t num_cached_blocks;
    int32_t num_output_placeholders;
};

// Policy callbacks — registered from Python, called from C++.
struct SchedulerPolicy {
    // Returns priority score (lower = higher priority). Default: FCFS.
    std::function<double(const RequestView&)> priority_fn;

    // Returns req_id of request to preempt. Default: lowest priority running.
    std::function<uint64_t(const std::vector<RequestView>&)> preempt_fn;

    // Returns max tokens to schedule for a prefill chunk.
    std::function<int32_t(const RequestView&, int32_t budget)> chunk_fn;
};

// One scheduled row of one request that the fold has not seen yet
// (the async loop under speculation). Kept only for a drafting request in overlap mode, and only for rows
// with emits_token == 1: those are the rows the async collect folds. An
// intermediate prompt chunk gets no entry, because its fold never comes.
//   frame:    the row holds one output placeholder (a decode row, or the
//             chunk that completes prompt + output).
//   verify:   the row carries drafts (spec_k > 0).
//   advanced: the row's commit already moved num_computed_tokens. Every
//             plain row is advanced; a verify row is not, because only its
//             fold knows how many tokens it keeps.
struct InFlightRow {
    bool frame = false;
    bool verify = false;
    bool advanced = true;
};

// First-in first-out list of a request's in-flight rows.
//
// The async serve loop schedules step k after it folded step k-2 and before it
// folds step k-1, so the list holds at most one entry when schedule() runs and
// two after the commit. A driver that calls schedule() twice before a fold
// (vLLM's batch queue of 2) could reach three before the resume fix
// (docs/scheduler/STATUS.md, 2026-11-13): on a resume, a replay chunk R that
// passed the prompt short of prompt + output (no placeholder), the chunk F that
// completes it (a frame), and the verify row V behind F, so [R, F, V]. Since
// that fix a replay chunk short of the resume target emits nothing and pushes
// no entry, so R no longer exists. The list size was not re-derived for that
// change: the scheduler still refuses to schedule a request whose list is
// full() (Phase 1 and Phase 2 of schedule()), and kCapacity stays 3.
//
// push() on a full list and pop_oldest() on an empty one refuse and return
// false; they never drop or invent an entry. Five bytes, no heap: the list fits
// in RequestState's tail padding, so RequestState does not grow (the scheduler
// walks it for every request on every step).
class InFlightRows {
public:
    static constexpr int32_t kCapacity = 3;
    bool empty() const { return size_ == 0; }
    bool full() const { return size_ >= kCapacity; }
    int32_t size() const { return size_; }
    InFlightRow newest() const {
        return unpack(rows_[(head_ + size_ - 1) % kCapacity]);
    }
    bool push(InFlightRow row) {
        if (full())
            return false;
        rows_[(head_ + size_) % kCapacity] = pack(row);
        ++size_;
        return true;
    }
    bool pop_oldest(InFlightRow& out) {
        if (empty())
            return false;
        out = unpack(rows_[head_]);
        head_ = static_cast<uint8_t>((head_ + 1) % kCapacity);
        --size_;
        return true;
    }
    void clear() { head_ = 0; size_ = 0; }
    // Entries with frame set. Equals the request's placeholders (law 5).
    int32_t num_frames() const {
        int32_t n = 0;
        for (int32_t i = 0; i < size_; ++i)
            n += rows_[(head_ + i) % kCapacity] & kFrame;
        return n;
    }

private:
    static constexpr uint8_t kFrame = 1, kVerify = 2, kAdvanced = 4;
    static uint8_t pack(InFlightRow r) {
        return static_cast<uint8_t>((r.frame ? kFrame : 0) | (r.verify ? kVerify : 0) |
                                    (r.advanced ? kAdvanced : 0));
    }
    static InFlightRow unpack(uint8_t b) {
        return InFlightRow{(b & kFrame) != 0, (b & kVerify) != 0, (b & kAdvanced) != 0};
    }
    uint8_t rows_[kCapacity] = {};
    uint8_t head_ = 0;
    uint8_t size_ = 0;
};

// Per-request internal state.
struct RequestState {
    uint64_t req_id;
    int32_t num_prompt_tokens;
    int32_t num_computed_tokens;
    int32_t num_output_tokens;
    int32_t max_output_tokens;
    int32_t num_spec_tokens;
    // Overlap / schedule-ahead (#3): the number of frames in flight. A frame
    // is a scheduled row that samples an output token and has not been folded
    // back in by update_from_output(): a decode row (mark_scheduled_ahead) or
    // the chunk that completes prompt + output (commit_scheduled). One
    // placeholder per frame, whatever the row's draft count. 0 on the
    // synchronous path (nothing schedules ahead), so every guard keyed on this
    // is inert there. Mirrors vLLM Request.num_output_placeholders.
    int32_t num_output_placeholders = 0;

    // A3.3 anti-livelock: steps of preemption-immunity remaining after a
    // (re-)admission from waiting_. A resumed request holds zero placeholders
    // for its ENTIRE re-prefill (the placeholder only appears once the full
    // prompt+output length is re-processed — see commit_scheduled part (c)),
    // so under overlap it is eligible to be preempted again at every single
    // step of that re-prefill. Under heavy contention this produces a
    // livelock: requests are preempted before completing even one re-prefill
    // chunk, restart from num_computed=0, and are preempted again --
    // observed corrupting the engine under an 8-request/80-block storm
    // (2026-07-16). Grace decrements by 1 each step the request is
    // successfully scheduled (commit_scheduled), guaranteeing forward
    // progress between preemptions instead of unconditional re-eligibility.
    int32_t preempt_grace = 0;

    // Row of the model's per-request speculative state (V4 MTP: the draft,
    // the reject flag, the compressor shadow), in [0, max_num_seqs). Held only
    // by a RUNNING request that drafts (num_spec_tokens > 0); -1 otherwise.
    // See SchedulerCore::take_spec_slot_. BatchAssembler copies it into each
    // row of the step it assembles right after schedule().
    int32_t spec_slot = -1;

    // The fold (SchedulerCore::fold_seq_) whose pre-output loop advanced this
    // request. The per-output loop of the same fold reads it so that no row
    // advances twice. Never reset: fold_seq_ only grows, so a stamp left by
    // an earlier owner of this index cannot equal the current fold.
    int64_t advanced_in_fold = 0;
    // Scheduler step (BlockManager::clock) at which the request entered the
    // waiting queue (add_request). A preemption keeps it, so a request that
    // is put back keeps its age. The score gate's wait cap counts from here.
    int64_t queued_step = 0;
    // The step from which this request is due whatever the scheduler's own
    // bound says (SchedulerCore::set_request_wait_budget_steps). -1 = none.
    int64_t due_step = -1;

    // Fit cap (SchedulerCore::set_fit_cap): the blocks this request adds to
    // SchedulerCore::running_need_blocks_ while it runs, 0 while it does not.
    // Stored so the subtraction at finish / preemption / abort removes exactly
    // what the admission added.
    int32_t fit_need_blocks = 0;

    // LPM hold (SchedulerCore::set_lpm_hold): true while this WAITING request
    // holds a reference on the cached blocks its last Phase 1.5 probe found.
    // Its BlockManager entry then lists exactly those blocks, and
    // num_computed_tokens stays 0.
    bool lpm_hold = false;
    // State checkpoints (BlockManager::enable_state_checkpoints): the plane
    // admission took a hold on for a prefix hit (restore_checkpoint), until
    // schedule() hands it to the request's first row (ScheduleResult::
    // restore_plane); -1 for none. ckpt_restore_tokens is the hit's token
    // count, kept until fold_rows_ releases the hold (0: nothing held).
    // ckpt_restore_missed: a restore at admission found no plane; the request
    // then recomputes its prompt from token 0 (no fast-forward).
    int32_t ckpt_restore_plane = -1;
    int32_t ckpt_restore_tokens = 0;
    bool ckpt_restore_missed = false;
    // State checkpoints, save side: the token count of a prompt row's aligned
    // end (a positive multiple of block_size) whose state the slot holds once
    // that row's forward ran; 0 for none. Set when schedule() hands out the
    // prompt row. The request's next row starts there, and schedule() attaches
    // a plane to that block (checkpoint_block) and names it in the row
    // (ScheduleResult::save_plane), so the model copies the slot into it before
    // that row's forward. Cleared when it is handed out or no longer matches.
    int32_t ckpt_save_due = 0;
    // turn_tail_tokens() when this request was added: the cut (cut_to_save_edge)
    // and the turn-end class (turn_end_edge_) read this copy, so a later
    // measurement cannot move one without the other.
    int32_t turn_tail = 0;
    int32_t held_blocks = 0;  // blocks of that hold; 0 without one

    // Row of the model's per-request state table, in [0, max_num_seqs). The
    // request index grows with the waiting queue and can pass that bound, so
    // per-request model state is keyed by this instead. Taken at admission
    // from waiting_, returned when the request goes back to waiting_ or its
    // index returns to free_indices_, so a slot has the lifetime of the
    // request's blocks. -1 while the request holds none, and always with
    // request slots off.
    int32_t slot = -1;

    // Token storage (owned, flat buffer)
    std::vector<int32_t> token_ids;

    // Block hashes for prefix caching. Covers every FULL block of token_ids —
    // prompt blocks at add_request time, then extended over generated tokens by
    // SchedulerCore::extend_block_hashes so a later request whose prompt equals
    // this request's prompt+completion hits the cache. Prompt-only hashing was
    // the multi-turn hit-rate ceiling: turn N+1 could reuse turn N's prompt but
    // never turn N's answer.
    std::vector<uint64_t> block_hash_lo;
    std::vector<uint64_t> block_hash_hi;

    // Request-scoped 128-bit cache key (LoRA id / multimodal hash / tenant
    // cache_salt), retained so the chain can be extended after add_request.
    // It enters the chain at block 0 only; later blocks inherit it via the
    // chain seed.
    uint64_t extra_key_lo = 0;
    uint64_t extra_key_hi = 0;

    // How many leading blocks have been registered in the prefix cache. The
    // caching sites advance from here rather than deriving a window from
    // prev_computed, so a step that registers fewer blocks than it crossed
    // (hash chain not yet extended that far) is picked up next step instead of
    // being skipped forever. Reset on preemption — free_request() drops the
    // physical blocks these hashes were registered against.
    int32_t num_cached_blocks = 0;

    // EOS floor: below this
    // many output tokens the serve loop clears an EOS finish (min_tokens of a
    // request that honours EOS; 0 for one with ignore_eos, and for every
    // caller that does not pass it). Read only by the schedule of
    // set_spec_overlap_ok: a drafting request below its floor is not scheduled
    // behind a verify frame. Sits in the padding before grammar_state, so
    // RequestState does not grow.
    int32_t eos_floor = 0;

    // Grammar state for structured generation (optional)
    std::shared_ptr<GrammarState> grammar_state;

    // FINISHING (A3.1 overlap lifecycle): logically finished (already reported)
    // but >=1 in-flight scheduled step still references its KV blocks. Blocks,
    // req_id map entry, and the slot stay live until the last placeholder drains
    // in update_from_output, then the slot retires to FINISHED. Never scheduled.
    // RESTORING / RESTORING_ABORTED / RESTORED_READY (async host-tier restore-ahead):
    //   RESTORING: GPU blocks/planes reserved and host slots async-pinned while
    //     background H2D DMA copies from host RAM; absent from forward batches.
    //   RESTORING_ABORTED: aborted while RESTORING; keeps blocks/planes/pins until
    //     complete_restores confirms DMA completion, then frees with 0 leak/UAF.
    //   RESTORED_READY: DMA completed and hashes committed; promoted ahead of
    //     waiting_ on the next schedule() with num_computed_tokens intact.
    enum Status : uint8_t {
        WAITING,
        RUNNING,
        PREEMPTED,
        FINISHED,
        FINISHING,
        RESTORING,
        RESTORING_ABORTED,
        RESTORED_READY
    };
    Status status;
    // Resume target: prompt + output at the request's last preemption, set by
    // SchedulerCore::preempt_lowest_priority; 0 for a request never preempted.
    // A resumed request replays that many tokens before it samples again, so
    // its emit boundary is max(num_prompt_tokens, resume_target)
    // (emit_boundary in scheduler_core.cpp). It is not cleared: once
    // num_computed_tokens reaches it, the boundary is behind every later row.
    // A second preemption overwrites it. Sits in the 7 bytes of padding after
    // `status`, so sizeof(RequestState) stays 200.
    int32_t resume_target = 0;
    double priority;
    int64_t arrival_time_ns;
    // Monotonic (steady_clock) ns timestamp of the FIRST generated token, set
    // once on the num_output_tokens 0->1 transition. 0 = no token produced yet
    // (and the sentinel for EMBED / aborted-pre-decode requests, which never
    // generate). Same clock source as arrival_time_ns so TTFT = first - arrival.
    int64_t first_token_ns = 0;
    TaskType task = TaskType::GENERATE;
    // KvDemand conversation id (add_request), -1 when the prompt has no full
    // block or caching is off. Last, so the hot fields keep their offsets.
    int32_t demand_conv = -1;
    // Stay set: the step of this request's first admission (its service
    // time feeds the rotation bound), -1 before it. Last, as above.
    int64_t admitted_step = -1;
    // Admission deadline the client stated (the C++ server's
    // X-Request-Deadline-Ms): milliseconds after arrival_time_ns by which the
    // request must be placed in a step; past it the server answers 503
    // (ServeLoop::expire_deadlines). 0 = none stated. Written by
    // SchedulerCore::add_request for every request, so a reused entry never
    // keeps an old value. Phase 1.5 makes the request due (due_step) once the
    // time left is one measured step (SchedulerCore::deadline_due_).
    int64_t deadline_ms = 0;
    // Host-tier spill gate evidence: the previous turn's prompt blocks inside this prompt
    // (KvDemand::last_key_blocks), checked at the first admission, then 0;
    // and the KvDemand outcome epoch of the arrival. Last, as above.
    int32_t demand_key_blocks = 0;
    int32_t demand_epoch = 0;
    // The prompt's leading blocks on the GPU at the latest fast-forward
    // (BlockManager::prefix_hit_blocks' gpu_blocks), read before the block
    // alignment, the window-plane and the window-ring back-offs move the
    // start; -1 before a fast-forward. The return check compares it with
    // demand_key_blocks: num_computed_tokens cannot tell an eviction from a
    // back-off (the ring backs every hit off, evicted or not).
    int32_t demand_gpu_hit = -1;

    // The client's request priority (the OpenAI body field `priority`, carried
    // in tnd_request_ctx.priority). Lower runs first, as vLLM. 0 = the default:
    // with every request at 0 the waiting queue orders exactly as FCFS/LPM did
    // before this field. A non-zero value makes it the first key of the
    // waiting order (IndexedPriorityQueue classes) and of the preemption
    // victim choice, and lets an arriving request preempt a running one of a
    // larger value (SchedulerCore::arrival_preempt_). Written by add_request
    // for every request.
    int32_t client_priority = 0;

    // The rows the fold has not seen yet (see InFlightRow). Used only for a
    // drafting GENERATE request in overlap mode with set_spec_overlap_ok on
    // (tracks_frames in scheduler_core.cpp); empty otherwise.
    // For such a request num_output_placeholders equals the entries with
    // frame set. Kept last, so it does not move the fields every step reads.
    InFlightRows in_flight;
};

// Snapshot of a finished request's timing + token counts, captured BY VALUE at
// the moment the request finishes (before its RequestState slot is recycled to
// free_indices_ and potentially overwritten by a new request). Buffered in
// finished_ and handed to the Python consumer via drain_finished()/
// drain_finished_info() for engine-side TTFT / e2e-latency derivation:
//   ttft_ns = first_token_ns - arrival_ns   (undefined when first_token_ns == 0)
//   e2e_ns  = finished_ns    - arrival_ns
struct FinishedRequestInfo {
    uint64_t req_id;
    int64_t  arrival_ns;
    int64_t  first_token_ns;  // 0 = no first token (EMBED / aborted pre-decode)
    int64_t  finished_ns;
    int32_t  num_prompt;
    int32_t  num_gen;
    // True when the scheduler ended the request because its replay after a
    // preemption needs more blocks than the whole pool has
    // (SchedulerCore::end_out_of_pool_). The server reports "length".
    bool     pool_limit = false;
};

// Model output for update_from_output().
//
// Legacy / synchronous single-token path (accepted_counts == nullptr):
//   new_token_ids[i] is the ONE sampled token for output request i; every
//   scheduled request advances num_computed by its full num_scheduled_tokens
//   and appends exactly one output token. Byte-identical to pre-spec-decode.
//
// Speculative-decode ragged path (#7, accepted_counts != nullptr):
//   accepted_counts[i] = number of NEW real tokens to append for output
//     request i (= accepted draft count + 1; always >= 1 so progress is
//     guaranteed). This is the count that num_computed / num_output advance
//     by, NOT the K+1 the request was scheduled for — the K-accepted rejected
//     draft KV positions are logically dead and overwritten next round.
//   new_token_ids_offset is a CSR offset array of length num_requests+1 into
//     new_token_ids; output request i's token ids are
//     new_token_ids[offset[i] .. offset[i+1]) and that slice length must equal
//     accepted_counts[i]. When accepted_counts == nullptr, new_token_ids_offset
//     is ignored and new_token_ids is indexed by i directly.
struct ModelOutput {
    int32_t num_requests;
    const uint64_t* req_ids;
    const int32_t* req_indices;
    const int32_t* new_token_ids;
    const bool* finished;
    // #7 spec-decode ragged output. nullptr => legacy single-token-per-req path.
    const int32_t* accepted_counts = nullptr;
    const int32_t* new_token_ids_offset = nullptr;
};

// Pre-allocated schedule result — reused every iteration.
struct ScheduleResult {
    int32_t num_scheduled;
    int32_t total_tokens;

    std::vector<uint64_t> req_ids;
    std::vector<int32_t> req_indices;
    std::vector<int32_t> num_scheduled_tokens;
    std::vector<int32_t> num_computed_tokens;
    std::vector<bool> is_new_request;
    // RequestState::slot of the row's request, in [0, max_num_seqs); -1 with
    // request slots off.
    std::vector<int32_t> req_slot;
    // State checkpoints on: the plane whose saved state the row's slot must
    // get before the forward (a prefix hit's first step, held by admission
    // until the step folds), -1 for none. Stale with checkpoints off.
    std::vector<int32_t> restore_plane;
    // State checkpoints on: the plane the row's slot must be copied into
    // before the forward, -1 for none. The row starts at its request's
    // ckpt_save_due, so the slot holds the state after exactly that many
    // tokens. Copies run before restores: a plane named here can be named by
    // a restore only from a later schedule(). Stale with checkpoints off.
    std::vector<int32_t> save_plane;
    // true for a row of more than one token that carries no drafts (a prompt
    // chunk or a resume replay). A verify row (spec_k > 0) is a decode row.
    std::vector<bool> is_prefill;
    // Chunked prefill: false for an INTERMEDIATE prefill chunk (the row's
    // scheduled tokens do not reach num_prompt_tokens + num_output_tokens),
    // true for every completing/decode row. Consumers must not stream or fold
    // a sampled token for a false row — the model still samples one so batch
    // buffer shapes stay static (CUDA-graph friendly); the value is garbage.
    std::vector<uint8_t> emits_token;
    // Draft tokens at the end of each row this step (`spec_k`). A verify row
    // feeds its last confirmed token and then this many drafts, so its first
    // num_scheduled_tokens - spec_k tokens are confirmed. 0 for every row that
    // carries no drafts: every row of a request with num_spec_tokens == 0,
    // every prompt chunk (the final one included), a resume replay row, and a
    // verify row that the token budget cut down to its confirmed token. A
    // verify row keeps all num_spec_tokens drafts or none: never in between.
    std::vector<int32_t> spec_k;
    // 1 for a verify row scheduled behind a verify frame:
    // its
    // num_computed_tokens is the lower bound c + 1, and the row really starts
    // c + 1 + (drafts the frame keeps), known only on the device. The batch
    // assembler hands it on as row_shift_from_carry. Written only by the
    // schedule of set_spec_overlap_ok (Phase 1 rows), and read only for rows
    // with spec_k > 0 of such a schedule; every other entry is stale.
    std::vector<uint8_t> shift_from_carry;

    // CSR-format new block IDs
    std::vector<int32_t> new_block_ids_offset;
    std::vector<int32_t> new_block_ids_flat;

    int32_t num_preempted;
    std::vector<uint64_t> preempted_req_ids;

    // Host tier (BlockManager::enable_host_tier): the GPU <-> host copies this
    // step needs, in the order HostTierCopies states. Empty with the tier off,
    // and on a step that scheduled nothing (its copies ride with the next).
    HostTierCopies host_copies;

    // C++ speculative proposer (NgramSuffixProposer) per-row draft tokens:
    // flat [max_num_seqs * spec_draft_stride]. Row `out` holds `spec_k[out]`
    // real draft ids at `spec_draft_tokens[out * spec_draft_stride .. + spec_k[out])`
    // when `has_cpp_drafts` is true. Untouched (false, stride 0) when no C++
    // proposer is attached.
    bool has_cpp_drafts = false;
    int32_t spec_draft_stride = 0;
    std::vector<int32_t> spec_draft_tokens;

    void resize(int32_t max_num_seqs, int32_t max_blocks) {
        req_ids.resize(max_num_seqs);
        req_indices.resize(max_num_seqs);
        num_scheduled_tokens.resize(max_num_seqs);
        num_computed_tokens.resize(max_num_seqs);
        is_new_request.resize(max_num_seqs);
        req_slot.resize(max_num_seqs);
        restore_plane.resize(max_num_seqs);
        save_plane.resize(max_num_seqs);
        is_prefill.resize(max_num_seqs);
        emits_token.resize(max_num_seqs);
        spec_k.resize(max_num_seqs);
        shift_from_carry.resize(max_num_seqs);
        preempted_req_ids.resize(max_num_seqs);
        clear();
    }

    void clear() {
        num_scheduled = 0;
        total_tokens = 0;
        num_preempted = 0;
        has_cpp_drafts = false;
        host_copies.clear();
    }
};

// PrefillBudgetModel lives in this header (not its own file) so that it
// stays inside the scheduler component's ownership glob
// (`csrc/core/scheduler_core.*`, docs/IMPLEMENTATION.md).
// Step-time cost model behind the per-step prefill budget (L2).
//
// The synchronous serve loop times every forward and reports one sample:
// P prefill tokens, D decode rows, and the forward's wall time in ms. This
// class fits
//
//   step_ms = a + b*P + c*D
//
// by weighted least squares. A sample k steps old carries weight 0.99^k, so
// the fit follows a load that changes; the weights sum to about 100, so the
// fit remembers roughly the last 100 steps.
//
// choose() turns the fit into a budget: the largest captured chunk size
// (bucket) whose predicted step time, next to this step's decode rows, stays
// under a target. It never returns less than the smallest bucket, so prefill
// always makes progress.
//
// The depth term. A prompt chunk costs more the deeper in its context it
// starts: DeepSeek-V4-Flash on B300, 16,384 prompt rows took 436 ms at 65K
// tokens of context, 810 ms at 131K and 1,360 ms at 262K (autobench run
//, ROUTE_COST lines). The straight line through those three
// points misses each by at most 6.4 %, so the cost is taken as linear in
// depth. A second fit, fed by observe_at_depth(), adds one column:
//
//   step_ms = a + b*P + c*D + d*W,   W = sum over prompt rows of q_i * s_i
//
// where a prompt row of q_i tokens starts at context s_i
// (prefill_depth_work). W is the attention work of the step's prompt rows
// against the context already stored. One global d learns from every prompt
// step at every depth, so the first chunk at a depth never seen before (the
// one that makes the long gap) is predicted from the slope seen at shallower
// depths. A table of slopes per depth bucket would know nothing at that depth.
// prompt_rows_room() inverts the fit: the most prompt rows a chunk at depth s
// may carry with the step's predicted time under a target.
//
// Not thread-safe. SchedulerCore owns one and touches it only under the
// engine lock.
class PrefillBudgetModel {
public:
    // Weight kept by every older sample when a new one arrives.
    static constexpr double kForget = 0.99;
    // Samples needed before choose() trusts the fit.
    static constexpr int64_t kMinSamples = 16;
    // Samples with W > 0 (a prompt row that started past context 0) needed
    // before the depth fit is used. The depth fit has 4 coefficients; 16 is 4
    // samples per coefficient, so one outlier step (a graph capture, a host
    // stall) carries at most about 1/16 of the weight. One 262K prompt run in
    // 16,384-row chunks gives 16 such samples at 16 different depths, so the
    // fit can engage within the first long prompt. The pivot test in the
    // solver is the second guard: samples that all start at one depth make
    // the W column a multiple of the P column, and the fit stays unused.
    static constexpr int64_t kMinDepthSamples = 16;

    // Add one step. Ignored: step_ms that is not a positive finite number,
    // and negative token or row counts.
    void observe(int32_t prefill_tokens, int32_t decode_rows, double step_ms) {
        if (!(step_ms > 0.0) || !std::isfinite(step_ms) || prefill_tokens < 0 ||
            decode_rows < 0) {
            return;
        }
        const double x[3] = {1.0, static_cast<double>(prefill_tokens) / kPScale,
                             static_cast<double>(decode_rows) / kDScale};
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j)
                s_[i][j] = kForget * s_[i][j] + x[i] * x[j];
            r_[i] = kForget * r_[i] + x[i] * step_ms;
        }
        ++samples_;
        solved_ = solve_normal_<3>(s_, r_, theta_);
    }

    // Add one step together with its depth work W (prefill_depth_work of the
    // step's ScheduleResult). Feeds the depth-free fit exactly as observe()
    // does, and the depth fit too. Ignored as a whole when observe() would
    // ignore it or when depth_work is negative or not finite.
    void observe_at_depth(int32_t prefill_tokens, int32_t decode_rows,
                          double depth_work, double step_ms) {
        if (!(depth_work >= 0.0) || !std::isfinite(depth_work))
            return;
        const int64_t before = samples_;
        observe(prefill_tokens, decode_rows, step_ms);
        if (samples_ == before)
            return;
        const double x[4] = {1.0, static_cast<double>(prefill_tokens) / kPScale,
                             static_cast<double>(decode_rows) / kDScale,
                             depth_work / kWScale};
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j)
                s4_[i][j] = kForget * s4_[i][j] + x[i] * x[j];
            r4_[i] = kForget * r4_[i] + x[i] * step_ms;
        }
        if (depth_work > 0.0)
            ++depth_samples_;
        solved4_ = solve_normal_<4>(s4_, r4_, theta4_);
    }

    // Samples accepted by observe() since construction.
    int64_t samples() const { return samples_; }
    // Samples accepted by observe_at_depth() with W > 0.
    int64_t depth_samples() const { return depth_samples_; }

    // True once the depth fit can drive prompt_rows_room(): at least
    // kMinDepthSamples samples with W > 0, a unique solution, b > 0 and
    // d >= 0. d < 0 would make a deep chunk look cheaper than a shallow one,
    // which no samples of a real forward show; the fit is then not used.
    bool depth_ready() const {
        return depth_samples_ >= kMinDepthSamples && solved4_ &&
               theta4_[1] > 0.0 && theta4_[3] >= 0.0;
    }
    // Depth-fit coefficients in natural units: a in ms, b in ms per prompt
    // row, c in ms per decode row, d in ms per (prompt row x token of
    // context). Zero until the 4x4 system first solves.
    double depth_a() const { return theta4_[0]; }
    double depth_b() const { return theta4_[1] / kPScale; }
    double depth_c() const { return theta4_[2] / kDScale; }
    double depth_d() const { return theta4_[3] / kWScale; }
    // a + b*P + c*D + d*W with the depth fit. Meaningful only when
    // depth_ready().
    double predict_at_depth(int32_t prefill_tokens, int32_t decode_rows,
                            double depth_work) const {
        return theta4_[0] +
               theta4_[1] * (static_cast<double>(prefill_tokens) / kPScale) +
               theta4_[2] * (static_cast<double>(decode_rows) / kDScale) +
               theta4_[3] * (depth_work / kWScale);
    }

    // ---- The ITL target auto-config derives (no operator target) ----
    //
    // The target is a multiple k of the engine's own decode step:
    //   target(D) = k * decode_step_ms(D),  decode_step_ms(D) = a + c*D,
    // the depth fit at P = 0, W = 0 for the step's D decode rows. A capped
    // step then has (k - 1) decode steps of room for prompt work, so the
    // decode rows riding in it cost the prompt at most 1/k of that step.
    //
    // Cost model for k. Cutting a chunk does not add prompt work: the causal
    // attention of P rows at depth s, d*(P*s + P^2/2), sums to the same over
    // the pieces. What a cut adds is one more step's fixed part, a + c*D,
    // per extra piece. Those steps still give every decode row its token, so
    // under steady decode load they replace pure decode steps and the wall
    // time is unchanged. The cost that remains is the cut prompt's own
    // time to first token: its prefill runs at (k - 1)/k of the step, so its
    // prefill time grows by at most 1/(k - 1). kAutoItlTtftShare is that
    // bound; k = 1 + 1/kAutoItlTtftShare.
    //
    // UNMEASURED: kAutoItlTtftShare = 5 % is a stated bound, not a measured
    // optimum. The one measured point is a different mechanism: L2 with a
    // fixed 120 ms target (about 6 decode steps, a 1/5 bound) on 4x B200
    // TP=4, which cut every chunk next to decode rows into 128-8,192-row
    // buckets and cost +27 % wall at c8 (results/
    // v4_tp_s3_2026-10-26_b200x4_manual/). k = 21 is 3.5x further from that
    // point, and the depth cap cuts only a chunk predicted over 21 decode
    // steps. The B300 A/B (derived target against TND_PREFILL_ITL_TARGET_MS=0)
    // decides it.
    static constexpr double kAutoItlTtftShare = 0.05;
    static constexpr double kAutoItlStepMultiple = 1.0 + 1.0 / kAutoItlTtftShare;

    // The all-decode step time at `decode_rows` rows from the depth fit,
    // a + c*D. 0 when the depth fit is not ready or the value is not a
    // positive finite number (the target is then not derived).
    double decode_step_ms(int32_t decode_rows) const {
        if (!depth_ready())
            return 0.0;
        const double v = depth_a() + depth_c() * static_cast<double>(std::max(decode_rows, 0));
        return (v > 0.0 && std::isfinite(v)) ? v : 0.0;
    }
    // kAutoItlStepMultiple * decode_step_ms(decode_rows); 0 = not derivable.
    double auto_itl_target_ms(int32_t decode_rows) const {
        return kAutoItlStepMultiple * decode_step_ms(decode_rows);
    }

    // The most prompt rows one more chunk, starting at context `depth`, may
    // add to a step that already holds `rows_so_far` prompt rows of depth
    // work `work_so_far` and `decode_rows` decode rows, so that the predicted
    // step time stays <= target_ms. With the depth fit (depth_ready()):
    //   floor((T - a - b*P0 - c*D - d*W0) / (b + d*depth));
    // before it, the depth-free fit (ready()), which ignores depth:
    //   floor((T - a - b*P0 - c*D) / b);
    // with neither, INT32_MAX (nothing is known, so nothing is capped).
    // 0 when even one row is over the target. Non-decreasing in target_ms,
    // non-increasing in depth, never negative.
    int32_t prompt_rows_room(int32_t depth, int32_t decode_rows, int32_t rows_so_far,
                             double work_so_far, double target_ms) const {
        constexpr int32_t kNoCap = std::numeric_limits<int32_t>::max();
        const double p0 = static_cast<double>(rows_so_far);
        const double dr = static_cast<double>(decode_rows);
        double num = 0.0, den = 0.0;
        if (depth_ready()) {
            num = target_ms - (depth_a() + depth_b() * p0 + depth_c() * dr +
                               depth_d() * work_so_far);
            den = depth_b() + depth_d() * static_cast<double>(std::max(depth, 0));
        } else if (ready()) {
            num = target_ms - (a() + b() * p0 + c() * dr);
            den = b();
        } else {
            return kNoCap;
        }
        if (!(num > 0.0) || !(den > 0.0))
            return 0;
        const double rows = std::floor(num / den);
        if (!std::isfinite(rows) || rows >= static_cast<double>(kNoCap))
            return kNoCap;
        return static_cast<int32_t>(rows);
    }

    // prompt_rows_room() for the first prompt row of a step, floored at one
    // block so prompt work always makes progress. Non-decreasing in
    // target_ms, non-increasing in depth, never below block_size.
    int32_t max_prompt_rows(int32_t depth, int32_t decode_rows, double target_ms,
                            int32_t block_size) const {
        return std::max(prompt_rows_room(depth, decode_rows, 0, 0.0, target_ms),
                        std::max(block_size, 1));
    }

    // True once the fit can drive choose(): at least kMinSamples samples, the
    // 3x3 system has a unique solution, and b > 0 (a bigger chunk costs more
    // time). b <= 0 means the samples do not show what a chunk costs.
    bool ready() const {
        return samples_ >= kMinSamples && solved_ && theta_[1] > 0.0;
    }

    // Fitted coefficients in natural units: a in ms, b in ms per prefill
    // token, c in ms per decode row. Zero until the system first solves.
    double a() const { return theta_[0]; }
    double b() const { return theta_[1] / kPScale; }
    double c() const { return theta_[2] / kDScale; }

    // a + b*P + c*D, computed in double (no int32 product). Meaningful only
    // when ready().
    double predict(int32_t prefill_tokens, int32_t decode_rows) const {
        return theta_[0] +
               theta_[1] * (static_cast<double>(prefill_tokens) / kPScale) +
               theta_[2] * (static_cast<double>(decode_rows) / kDScale);
    }

    // The prefill budget for one step.
    //   buckets_ascending: captured chunk sizes, sorted ascending, all > 0.
    //   fallback: the budget to use while the fit is not ready (the L1
    //     budget).
    // Rules, in order:
    //   no buckets       -> fallback, unchanged;
    //   no decode rows   -> the largest bucket (no decode latency to protect);
    //   fit not ready    -> fallback, clamped into [smallest, largest bucket];
    //   otherwise        -> the largest bucket with predict(bucket, D) <=
    //                       target_ms, or the smallest bucket when none fits.
    int32_t choose(int32_t decode_rows, const std::vector<int32_t>& buckets_ascending,
                   int32_t fallback, double target_ms) const {
        if (buckets_ascending.empty())
            return fallback;
        const int32_t smallest = buckets_ascending.front();
        const int32_t largest = buckets_ascending.back();
        if (decode_rows <= 0)
            return largest;
        if (!ready())
            return std::clamp(fallback, smallest, largest);
        int32_t best = smallest;
        for (const int32_t bucket : buckets_ascending) {
            if (predict(bucket, decode_rows) <= target_ms)
                best = bucket;
        }
        return best;
    }

private:
    // The fit runs on P / 1024 and D / 64 so all three columns of the normal
    // equations are of order 1 at serving sizes (P up to 8,192, D up to a few
    // hundred). The pivot tolerance below is relative, so it then means the
    // same thing for every column.
    static constexpr double kPScale = 1024.0;
    static constexpr double kDScale = 64.0;
    // W / 2^26: one 1,024-row chunk at 65,536 tokens of context is 1.0, and a
    // 16,384-row chunk at 262,144 tokens is 64, so the W column stays within
    // two orders of magnitude of the others.
    static constexpr double kWScale = 67108864.0;
    // A pivot smaller than this fraction of the largest diagonal entry means
    // the columns are (nearly) dependent, e.g. every sample had the same P.
    static constexpr double kPivotTol = 1e-9;

    // Solve s * theta = r (N x N) by Gaussian elimination with partial
    // pivoting. Returns false on a singular system and leaves theta as it
    // was, so the coefficient getters stay finite.
    template <int N>
    static bool solve_normal_(const double (&s)[N][N], const double (&r)[N],
                              double (&theta)[N]) {
        double m[N][N + 1];
        double scale = 0.0;
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j)
                m[i][j] = s[i][j];
            m[i][N] = r[i];
            scale = std::max(scale, std::fabs(s[i][i]));
        }
        if (!(scale > 0.0))
            return false;
        for (int col = 0; col < N; ++col) {
            int pivot = col;
            for (int row = col + 1; row < N; ++row) {
                if (std::fabs(m[row][col]) > std::fabs(m[pivot][col]))
                    pivot = row;
            }
            if (!(std::fabs(m[pivot][col]) > kPivotTol * scale))
                return false;
            if (pivot != col) {
                for (int k = 0; k < N + 1; ++k)
                    std::swap(m[col][k], m[pivot][k]);
            }
            for (int row = col + 1; row < N; ++row) {
                const double f = m[row][col] / m[col][col];
                for (int k = col; k < N + 1; ++k)
                    m[row][k] -= f * m[col][k];
            }
        }
        double t[N];
        for (int row = N - 1; row >= 0; --row) {
            double v = m[row][N];
            for (int k = row + 1; k < N; ++k)
                v -= m[row][k] * t[k];
            t[row] = v / m[row][row];
            if (!std::isfinite(t[row]))
                return false;
        }
        for (int i = 0; i < N; ++i)
            theta[i] = t[i];
        return true;
    }

    double s_[3][3] = {};    // forgetting-weighted sum of x * x^T
    double r_[3] = {};       // forgetting-weighted sum of x * step_ms
    double theta_[3] = {};   // a, b * kPScale, c * kDScale
    bool solved_ = false;
    int64_t samples_ = 0;
    // The depth fit: the same sums over x = (1, P, D, W), scaled.
    double s4_[4][4] = {};
    double r4_[4] = {};
    double theta4_[4] = {};  // a, b * kPScale, c * kDScale, d * kWScale
    bool solved4_ = false;
    int64_t depth_samples_ = 0;
};

// Cold-burst decode hold. While a long prompt is still mid-way through its chunks, a step
// that carries one of its intermediate chunks leaves the decode rows out, for
// as long as every decoding stream's token gap stays under a bound. Each prompt
// step then runs without the decode rows' extra work, and the streams still
// get a token at least once per bound.
//
// Times are ns on one monotonic clock (SchedulerCore::set_clock). Pure host
// arithmetic, no scheduler state, so a test drives it directly.
struct DecodeHold {
    int64_t bound_ns = 0;         // the token-gap bound; 0 = off
    int64_t last_emit_ns = 0;     // the last step that emitted a token; 0 = none yet
    int64_t step_ns = 0;          // prompt-step time, average of the last few steps
    int64_t prev_call_ns = 0;     // the previous schedule() call; 0 = none
    bool prev_prompt = false;     // that call's step carried a prompt row
    int64_t held_steps = 0;       // steps whose decode rows waited (observability)

    // Weight of the newest interval in step_ns (an exponential average).
    static constexpr double kNewWeight = 0.25;
    // The bound the plan measured (TND_DECODE_GAP_MS=1000; the server keeps
    // the hold off by default). It must be longer than one prompt step, or
    // nothing is ever held: a 16,384-row chunk at 196k tokens of context took
    // 0.52 s on 1x B200 (V4-Flash, 2026-11-22 census). At 1 s a stream waits
    // every other such step, and its worst gap during a cold burst stays near
    // 1 s; SGLang 0.5.23 stalled a stream 17.7-18.2 s in the same j4 cell.
    static constexpr double kMeasuredBoundMs = 1000.0;

    // A schedule() call at `now`: the interval since the previous call is one
    // step's wall when the serve loop schedules step k+1 as step k completes,
    // which both the synchronous and the async loop do. Only intervals that
    // follow a prompt step feed step_ns (a decode step is ~50x shorter).
    void begin(int64_t now) {
        if (prev_call_ns > 0 && prev_prompt && now > prev_call_ns) {
            // An idle gap after a prompt step is not a step: no interval
            // counts for more than the bound (a step that long holds nothing).
            const int64_t dt = bound_ns > 0 ? std::min(now - prev_call_ns, bound_ns)
                                            : now - prev_call_ns;
            step_ns = step_ns > 0
                ? static_cast<int64_t>(kNewWeight * static_cast<double>(dt) +
                                       (1.0 - kNewWeight) * static_cast<double>(step_ns))
                : dt;
        }
        prev_call_ns = now;
    }

    // Do this step's decode rows wait? Only when the hold is on, the step has
    // decode rows and an intermediate prompt chunk (`mid_prompt`: the prompt
    // goes on after this step), and a token was emitted before. They wait while
    // the gap since that token plus one more prompt step stays under the bound;
    // the step that would pass it carries them.
    bool hold(int64_t now, bool has_decode, bool mid_prompt) const {
        if (bound_ns <= 0 || !has_decode || !mid_prompt || last_emit_ns <= 0)
            return false;
        return (now - last_emit_ns) + step_ns < bound_ns;
    }

    // The step scheduled at `now` is final: `emitted` = one of its rows emits
    // a token (a decode row, or a prompt's last chunk); `prompt` = it carries a
    // prompt row.
    void end(int64_t now, bool emitted, bool prompt) {
        if (emitted)
            last_emit_ns = now;
        prev_prompt = prompt;
    }
};

// The depth work W of one scheduled step, the depth column of
// PrefillBudgetModel: the sum over its prefill rows (is_prefill: a prompt
// chunk or a resume replay) of tokens x start context. A speculative verify
// row has more than one token and is a decode row, so it adds nothing: the
// scheduler's own prediction (time_step_work) leaves it out as well. In
// double: 16,384 rows at 262,144 tokens is 4.3e9.
inline double prefill_depth_work(const ScheduleResult& s) {
    double w = 0.0;
    for (int32_t k = 0; k < s.num_scheduled; ++k) {
        if (s.is_prefill[k])
            w += static_cast<double>(s.num_scheduled_tokens[k]) *
                 static_cast<double>(s.num_computed_tokens[k]);
    }
    return w;
}

// C++ scheduler core — runs the entire scheduling loop without GIL.
class SchedulerCore {
public:
    // The KV units the last schedule() handed to a request, when that step runs a forward;
    // empty after a schedule() that scheduled nothing, like host_copies (KV tracking
    // for the KV_LIFECYCLE hook): every popped block, every window plane and every window ring,
    // each with its old and new 64-bit namespace, the same namespace or not. Nothing is
    // filtered: the provider decides which entries need work and must read `flags`
    // (kRestorePending: a host-tier restore writes the unit before the forward reads it).
    // Empty with tracking off. The KV_LIFECYCLE wiring reads it once per step; nothing
    // else does.
    const BlockManager::KvReassign& kv_reassign() const { return kv_reassign_; }
    // max_blocks_per_seq: upper bound on blocks per request — used to size
    //   the CSR `new_block_ids_flat` (max_num_seqs × max_blocks_per_seq) and
    //   the per-request `block_scratch_` / `cache_probe_scratch_` buffers
    //   (max_blocks_per_seq each).
    //   Defaults to 64 for backward compatibility with callers that haven't
    //   threaded the engine-level setting through. Pass the engine's actual
    //   max_blocks_per_seq to avoid heap-buffer-overflow at long context.
    SchedulerCore(BlockManager& block_mgr, int32_t max_batched_tokens,
                  int32_t max_num_seqs, int32_t block_size, bool enable_caching,
                  int32_t max_blocks_per_seq = 64);

    // Main scheduling function — called every iteration.
    const ScheduleResult& schedule();

    // Process model outputs — update tokens, hashes, mark finished.
    void update_from_output(const ModelOutput& output);

    // Overlap / schedule-ahead (#3 P2): mark every GENERATE decode request in
    // the batch that schedule() just produced as having one step in flight
    // (num_output_placeholders += 1, also for a verify row of 1 + K tokens: the
    // count is one per frame, not one per token). The async
    // dual-stream driver calls this immediately after dispatching the batch to
    // the GPU but BEFORE its sampled ids return, so the next schedule() accounts
    // for the not-yet-returned tokens (via the at-max-tokens guard in phase 1)
    // instead of re-issuing the same position. The synchronous driver never
    // calls this — placeholders stay 0 and behavior is bit-identical. Mirrors
    // vLLM AsyncScheduler._update_after_schedule. Returns the number of requests
    // marked (0 when the last batch was empty / prefill-only).
    int32_t mark_scheduled_ahead();

    // Overlap / schedule-ahead (#3 P2): when overlap mode is ON, num_computed_tokens
    // advances at SCHEDULE time (via commit_scheduled) instead of at output-return
    // time (in update_from_output), so the next schedule-ahead targets the correct
    // next position instead of re-issuing the in-flight one. Default OFF → the
    // synchronous path is byte-identical (commit_scheduled is a no-op and
    // update_from_output advances as before).
    // Asserts that no drafting request exists when the value changes.
    void set_overlap_mode(bool on);
    bool overlap_mode() const { return overlap_mode_; }
    // Overlap mode with drafting requests (the async loop under speculation).
    // Off by default: schedule() then asserts that overlap
    // mode runs no drafting request, as before. On: a drafting request in
    // overlap mode keeps an in-flight list (RequestState::in_flight), and its
    // verify rows are scheduled ahead with a reservation for the fully
    // accepted case and advance num_computed_tokens only at their fold. Test
    // setter today; the serve loop does not call it. Asserts that no drafting
    // request exists when the value changes. Mutually exclusive with the
    // host-side C++ speculative proposer (enable_ngram_proposer): throws
    // std::logic_error if set true while spec_proposer_ is active.
    void set_spec_overlap_ok(bool ok);
    // BatchAssembler::set_pad_decode_rows: a 1-token row costs two tokens of the
    // step's token budget (the per-token buffers hold the pad); nothing else counts it.
    // Refused below a 2-token budget: a padded row could then never run.
    void set_pad_decode_rows(bool on) {
        if (on && max_batched_tokens_ < 2)
            throw std::invalid_argument(
                "pad decode rows need max_num_batched_tokens >= 2 (a padded decode row "
                "costs two tokens); it is " + std::to_string(max_batched_tokens_));
        pad_decode_rows_ = on;
    }
    // Every GENERATE request takes a speculative-state slot, also one that
    // does not draft (see spec_admit_cap_). Set before the first request.
    void set_spec_slot_every_request(bool on) { spec_slot_every_request_ = on; }
    bool spec_slot_every_request() const { return spec_slot_every_request_; }
    bool spec_overlap_ok() const { return spec_overlap_ok_; }
    // TEST-ONLY (plan-2026-11-15 §7 A3, T4). On: a row behind a frame
    // reserves max(1, span - block_size) positions (1 at K = 1), so its
    // request's block list ends one block short whenever the row's upper end
    // crosses into a block the list does not hold yet. The batch assembler's
    // trash column is then the only thing between a write to that block and
    // another request's KV. Off by default;
    // nothing in the serve path turns it on. Applies only to the schedule of
    // set_spec_overlap_ok.
    void set_short_reservation_for_test(bool on) { short_reservation_for_test_ = on; }
    // Rows skipped by the depth guard (two frames in flight).
    int32_t num_in_flight_skipped() const { return num_in_flight_skipped_; }
    // Rows behind a frame that would owe more than one confirmed token
    // (owed_after > 1, the resume replay case), so they wait for the frame's
    // fold instead of being scheduled ahead. A row that would owe nothing
    // (owed_after == 0: a third schedule before any fold, while the prompt
    // row's token is still in flight) also waits, but is not counted here.
    int64_t num_owed_after_waits() const { return num_owed_after_waits_; }
    // Rows that waited behind a verify frame because their request was below
    // its EOS floor (RequestState::eos_floor, plan-2026-11-15 §6).
    int64_t num_eos_floor_waits() const { return num_eos_floor_waits_; }

    // A3.1/A3.2 observability (storm-test assertions + invariant checks):
    // requests currently in deferred retirement, and output frames dropped
    // because their request was already dead (FINISHING drain or unknown id).
    int32_t num_finishing() const { return num_finishing_; }
    int64_t stale_frames_dropped() const { return stale_frames_dropped_; }

    // L1-A phase-decoupled scheduling (#3 lead lever). When enabled, a step is
    // EITHER decode-only OR prefill-only — never MIXED. The point is to keep
    // every co-batched decode on the CUDA decode graph: model_runner.py:286
    // gates use_graph on num_prefills == 0, so ANY prefill row (Phase-2
    // new-arrival OR Phase-1-originating chunked-running / preempt-resume) on a
    // step carrying decodes de-graphs the whole batch (~28ms tax measured).
    //
    // The gate must act DURING Phase 1, not only before Phase 2: Phase 1 itself
    // emits prefill rows (is_prefill[out] = num_new > 1) for chunked-running and
    // preempt-resume requests. schedule() computes a per-step `admit_prefill`
    // decision BEFORE Phase 1; on a decode step (!admit_prefill) every running
    // request with post-chunk num_new > 1 is deferred to the next prefill-admit
    // step, and Phase 1.5 + Phase 2 are skipped. Pure decodes (num_new == 1) are
    // NEVER deferred, so the full running decode cohort stays batched and graphed
    // (HARD CONSTRAINT: continuous batching is preserved).
    //
    //   stride: admit prefill at most 1-in-`stride` decode steps. A decode step
    //     increments steps_since_prefill_; a prefill-admit/prefill-bearing step
    //     resets it to 0. INT32_MAX means "never admit prefill while any pure
    //     decode is running" — which can starve prefill, so it must not be the
    //     default. v1 gates phase_decouple_ OFF when overlap_mode_ is on (the
    //     overlap path is sequenced as L1-C / Phase 4).
    // Chunked prefill knob (see prefill_step_budget_). Thread-safety: same
    // caller discipline as set_policy — set at init or between steps.
    void set_prefill_step_budget(int32_t budget) {
        prefill_step_budget_ = budget > 0 ? budget : 0;
    }
    int32_t prefill_step_budget() const { return prefill_step_budget_; }

    // Memory cap on the prefill rows of one step: the most rows whose transient the
    // free device memory can carry, set by the model runner's KV growth policy.
    // Applied after the L2 choice, so neither prefill_step_budget_ nor
    // PrefillBudgetModel::choose can schedule past it. 0 = off. Same caller
    // discipline as set_prefill_step_budget.
    void set_prefill_memory_cap(int32_t rows) {
        prefill_memory_cap_ = rows > 0 ? rows : 0;
    }
    int32_t prefill_memory_cap() const { return prefill_memory_cap_; }

    // ---- The prompt budget per step from the memory the KV pool leaves ----
    //
    // With a ladder set, schedule() bounds every step's prompt rows by
    // PromptMemoryBudget::decide(need, pool): the largest rung whose measured
    // transient fits the device memory left after the KV pool takes what the
    // engine needs now. need = max(blocks held by live requests, KvDemand's
    // returning conversations in blocks); pool = the blocks the engine has.
    // The decision's want_blocks is the growth the model runner maps at the
    // next forward (prompt_memory_decision()). Applied after L2 and before the
    // memory and OOM caps, which still bound it. An empty ladder: off, and
    // schedule() is unchanged. Same caller discipline as set_prefill_step_budget.
    void set_prompt_memory_ladder(std::vector<std::pair<int32_t, int64_t>> rungs,
                                  int32_t floor_rows) {
        prompt_mem_.set_ladder(std::move(rungs), floor_rows);
    }
    // `reserve`: bytes a growth leaves above the floor rung (PromptMemoryBudget::set_room).
    void set_prompt_memory_room(int64_t headroom, int64_t block_bytes, int64_t grow_room,
                                int64_t grow_chunk, int64_t reserve = 0) {
        prompt_mem_.set_room(headroom, block_bytes, grow_room, grow_chunk, reserve);
    }
    // The last schedule()'s choice: {rows, want_blocks}; {0, 0} when off.
    PromptMemoryBudget::Decision prompt_memory_decision() const { return prompt_mem_last_; }
    const PromptMemoryBudget& prompt_memory_budget() const { return prompt_mem_; }
    // The blocks the engine needs now (the `need` of decide()).
    int64_t kv_need_blocks() const;

    // ---- A forward that ran out of GPU memory ----
    //
    // undo_failed_rows: the last scheduled step's forward raised before any of
    // its outputs were folded, and no other step is in flight. For each row
    // (req id, tokens that step scheduled for it): take back the step's
    // num_computed advance (overlap mode advanced it at schedule time; a
    // verify row of a request that tracks frames was not advanced, so it is
    // not taken back -- the undo reads that from the failed step's own
    // result_, which the caller must not have replaced by another schedule()), drop
    // the hash of every block the step may have written
    // (BlockManager::forget_request_hashes), drop its output placeholders,
    // then either retry it (requeue[i] != 0) or abort it (its blocks go back
    // to the pool). A retried request still in its prompt goes back to the
    // waiting queue and re-prefills from its cached prefix, as after a
    // preemption; one that has generated tokens stays running with its blocks
    // and recomputes the same positions on the next step. A row that a fold already finished
    // (FINISHING) is retired. Afterwards the step is forgotten
    // (result_.num_scheduled = 0), so a synchronous fold cannot advance it.
    // requeue[i] values: 0 abort, 1 retry (an out-of-memory requeue: a good
    // restore plane is kept), kUndoRestoreMiss (2) retry after a restore miss.
    // A kUndoRestoreMiss row that carried a state-checkpoint restore plane (a prefix hit
    // whose plane the model could not copy in) is rewound to token 0: the plane
    // is dropped, its hold ends, and the request takes no prefix hit again
    // (ckpt_restore_missed), so its prompt is recomputed. A call whose every
    // row is kUndoRestoreMiss undoes part of the step: it removes only those
    // rows from result_ and the fold still advances the others. Any other call
    // forgets the whole step (above).
    // Invariant: no block the failed step wrote is findable through the prefix
    // hash, and an aborted request's blocks and fit-cap need are released.
    static constexpr uint8_t kUndoRestoreMiss = 2;
    void undo_failed_rows(const uint64_t* req_ids, const int32_t* num_tokens,
                          const uint8_t* requeue, int32_t n);
    // A cap on prompt rows per step set after an out-of-memory, below the
    // memory cap, so the retried step is smaller. 0 = off.
    void set_oom_prefill_cap(int32_t rows) { oom_prefill_cap_ = rows > 0 ? rows : 0; }
    int32_t oom_prefill_cap() const { return oom_prefill_cap_; }

    // ---- The prompt rows the EP group's memory carries ----
    //
    // Under the EP convoy every rank pads its step to the group's widest rank
    // (T_group), so the step's MoE exchange and its pad rows are sized by the
    // rank with the most rows, not by this rank. A rank whose memory carries
    // fewer prompt rows than a peer's must bound the peer too.
    //
    // prompt_rows_bound(): this rank's own memory bound as the last schedule()
    // applied it -- the smallest of the per-step prompt-memory budget
    // (PromptMemoryBudget, when on), the memory cap and the out-of-memory cap;
    // 0 = none of them is set. It never includes the group cap below, so the
    // group's minimum can rise again when a rank's room comes back. The serve
    // loop reports it in its convoy report (wire v6).
    //
    // set_group_prompt_cap(rows): the smallest bound over the ranks of the
    // group (the convoy's answer), applied by every later schedule() like the
    // memory cap. 0 = none (one GPU, or no rank has a bound). It lags by one
    // step: step k's answer bounds step k+1.
    int32_t prompt_rows_bound() const { return prompt_rows_bound_; }
    void set_group_prompt_cap(int32_t rows) { group_prompt_cap_ = rows > 0 ? rows : 0; }
    int32_t group_prompt_cap() const { return group_prompt_cap_; }

    // ---- Under the EP convoy ----
    //
    // set_ep_convoy(true): this scheduler serves one rank of an EP convoy of
    // two or more ranks (EngineCore::reserve_convoy_pad_rows). It turns fair
    // admission off (fair_active_), whose admission stays unchanged there. It
    // does not change how many rows a step holds: a step still schedules up
    // to max_num_seqs requests. The convoy's pad rows go in rows of the batch
    // past max_num_seqs (BatchAssembler::max_rows). From 2026-11-23 to
    // 2026-11-24 the scheduler kept the pad rows free out of max_num_seqs
    // instead, so a full rank served max_num_seqs - 1 requests.
    void set_ep_convoy(bool on) { ep_convoy_ = on; }
    // Fair admission under the convoy (F3.5). Under EP the step-time input is not
    // this rank's local gap: it is the group's round period, fed by the convoy
    // driver through note_group_step_ns. Off by default; the layout table's
    // TND_KV_FAIR_ADMISSION_EP row keeps it at "0" until F8.3 measures it.
    void set_kv_fair_admission_ep(bool on) { fair_ep_on_ = on; }
    bool kv_fair_admission_ep() const { return fair_ep_on_; }
    // One convoy round's period (rendezvous to rendezvous, wall clock). The EMA
    // weight matches the local measurement's (1/16).
    void note_group_step_ns(int64_t ns) {
        if (ns <= 0)
            return;
        step_ns_ema_ = step_ns_ema_ <= 0 ? ns : step_ns_ema_ + (ns - step_ns_ema_) / 16;
    }
    bool ep_convoy() const { return ep_convoy_; }

    // ---- Prompt rows per step, capped by context depth ----
    //
    // A table of {ctx_from, rows}: a prefill chunk that starts at ctx_from
    // tokens or deeper carries at most `rows` prompt rows in one step, and a
    // step that carries such a chunk carries at most `rows` prompt rows in
    // total. The serve loop learns an entry after a forward runs out of GPU
    // memory (ServeLoop::recover_forward_oom_); tnd.serve seeds entries at
    // load from the memory probe's context walk.
    //
    // Invariants: ctx_from strictly ascending; rows strictly falling with
    // depth (an entry no tighter than a shallower one is dropped, since the
    // shallower one already covers it); at most kMaxPrefillDepthCaps entries.
    // Empty = off: schedule() is unchanged.
    struct PrefillDepthCap {
        int32_t ctx_from;
        int32_t rows;
    };
    static constexpr size_t kMaxPrefillDepthCaps = 48;
    // Adds an entry or tightens one. Every entry at ctx_from or deeper takes
    // min(its rows, rows). rows <= 0 is ignored; ctx_from < 0 counts as 0.
    // Over kMaxPrefillDepthCaps entries, two neighbours merge into the
    // shallower ctx_from with the deeper (smaller) rows: tighter, never looser.
    // Same caller discipline as set_prefill_step_budget.
    void learn_prefill_depth_cap(int32_t ctx_from, int32_t rows);
    // The cap for a chunk that starts at start_ctx tokens: the rows of the
    // deepest entry with ctx_from <= start_ctx. 0 = no entry covers it.
    int32_t prefill_rows_cap_at(int32_t start_ctx) const;
    const std::vector<PrefillDepthCap>& prefill_depth_caps() const {
        return prefill_depth_caps_;
    }
    // Replaces the table with `caps` (each entry goes through
    // learn_prefill_depth_cap, so the invariants hold whatever is passed).
    // The serve loop uses it to drop the entries a request taught on its way
    // to failing at every size (ServeLoop::recover_forward_oom_).
    void set_prefill_depth_caps(const std::vector<PrefillDepthCap>& caps);

    // Prefill-admission cap (the first long-prompt lever). At most `n` requests may be in the PROMPT
    // phase (num_computed_tokens < num_prompt_tokens, chunked continuations
    // included) at once; Phase 2 stops admitting from waiting_ when the
    // running set already holds that many. A request keeps its slot until its
    // prompt is fully computed; decode rows are never limited; a preempted
    // request re-prefills and counts again. 0 = off (today's behaviour: the
    // KV pool is the only limit, so a large pool admits every prompt and the
    // per-step prefill budget is split among all of them). Same caller
    // discipline as set_prefill_step_budget.
    void set_max_prefill_seqs(int32_t n) { max_prefill_seqs_ = n > 0 ? n : 0; }
    int32_t max_prefill_seqs() const { return max_prefill_seqs_; }

    // Prefill chunk buckets (L1 `cut`). A bucket is a chunk size the model runner
    // captured a CUDA graph for. When the list is non-empty, schedule() cuts
    // every prefill chunk that does not finish its row down to the largest
    // bucket that fits, so the chunk can replay a graph; when no bucket fits,
    // the row waits for a later step. A chunk that finishes its row keeps its
    // size (the ragged tail runs eagerly). Decode and spec-verify rows are
    // never cut.
    //
    // The list is stored sorted ascending, without values <= 0 and without
    // duplicates. Empty = off: today's chunk sizes, byte for byte. The cut is
    // in force on a step only when the step's prefill budget and
    // max_batched_tokens_ both hold the smallest bucket; otherwise no
    // non-final chunk could ever fit, and every prompt longer than the budget
    // would wait forever. Same caller discipline as set_prefill_step_budget.
    void set_prefill_chunk_buckets(std::vector<int32_t> buckets) {
        buckets.erase(std::remove_if(buckets.begin(), buckets.end(),
                                     [](int32_t b) { return b <= 0; }),
                      buckets.end());
        std::sort(buckets.begin(), buckets.end());
        buckets.erase(std::unique(buckets.begin(), buckets.end()), buckets.end());
        prefill_chunk_buckets_ = std::move(buckets);
    }
    const std::vector<int32_t>& prefill_chunk_buckets() const {
        return prefill_chunk_buckets_;
    }

    // Per-step adaptive prefill budget (plan §3, `choose`; L2). With a target
    // > 0 and a non-empty bucket list, schedule() replaces the step's prefill
    // budget with PrefillBudgetModel::choose(): the largest bucket whose
    // predicted step time, next to this step's decode rows, is <= target_ms.
    // A step with no decode rows takes the largest bucket. Until the model is
    // ready (16 samples, a solvable fit, b > 0) the budget is
    // prefill_step_budget_ clamped into the bucket range, or the largest
    // bucket when that budget is off. target_ms <= 0 = off. Same caller
    // discipline as set_prefill_step_budget.
    void set_prefill_itl_target_ms(double target_ms) {
        prefill_itl_target_ms_ = target_ms > 0.0 ? target_ms : 0.0;
    }
    double prefill_itl_target_ms() const { return prefill_itl_target_ms_; }

    // Auto-config's ITL target (PrefillBudgetModel::auto_itl_target_ms).
    // With `on` and no operator target (prefill_itl_target_ms() == 0), each
    // step whose depth fit is ready and that carries decode rows takes
    // k * decode_step_ms(D) as the target of the depth-aware per-chunk cap.
    // L2's bucket choice stays tied to the operator target alone. Until the
    // depth fit is ready, schedule() is byte-identical to `on` = false. The
    // serve loop turns it on when the operator set no target and no EP convoy
    // runs (the convoy feeds no depth, so the depth fit never forms). Default
    // off. Same caller discipline as set_prefill_step_budget.
    void set_prefill_itl_auto(bool on) { prefill_itl_auto_ = on; }
    bool prefill_itl_auto() const { return prefill_itl_auto_; }
    // The derived target is in force: asked for, no operator target, and no
    // window planes. With window planes (DeepSeek-V4) the per-step prompt budget
    // is the measured 16,384 rows, and cutting it next to decode rows lost
    // throughput on 1x B200, V4-Flash (merged tree b6f1b0cc7, same node, one
    // start each, derived target on vs TND_PREFILL_ITL_TARGET_MS=0: q_nc c32
    // 1,039.3 vs 1,061.1 out tok/s (-2.1 %, ITL p50 25.6 vs 22.9 ms), j4 285.8 vs
    // 289.6, q_mt 462.0 vs 467.1, c128 1,446.5 vs 1,428.5, j8 308.7 vs 307.5; it
    // cut 118 chunks). An operator target still applies to V4.
    bool prefill_itl_auto_active() const {
        // window_planes_enabled(), not planes_enabled(): the 16,384-row budget
        // above is a V4 window-plane measurement. A state-checkpoint model
        // (Qwen3.6) holds no plane per running request and has no such
        // budget; its cut is UNMEASURED, so it keeps the derived target.
        return prefill_itl_auto_ && !(prefill_itl_target_ms_ > 0.0) &&
               !block_mgr_.window_planes_enabled();
    }

    // One sample for the step-time model: the forward of a step that carried
    // prefill_tokens prompt-phase tokens and decode_rows decode rows took
    // step_ms. The synchronous serve loop calls this after every forward
    // (csrc/server/serve_loop.cpp step_once). Same caller discipline as
    // set_prefill_step_budget: between steps, never inside schedule().
    void observe_prefill_step(int32_t prefill_tokens, int32_t decode_rows,
                              double step_ms) {
        prefill_budget_model_.observe(prefill_tokens, decode_rows, step_ms);
    }
    // The same sample with the step's depth work (prefill_depth_work of its
    // ScheduleResult), which also feeds the depth fit
    // (PrefillBudgetModel::observe_at_depth).
    //
    // Once the depth fit is ready and the ITL target is set, schedule() caps
    // each prompt chunk of a step that carries decode rows: the chunk carries
    // at most prompt_rows_room() rows at its start context, next to the
    // step's decode rows and the prompt rows already in it. The step's first
    // prompt row keeps at least one block (none under atomic prefill: that row
    // is never shortened); a later row with less than one block of room waits.
    // L2's bucket choice then no longer looks at decode rows (it takes the
    // largest bucket), since the per-chunk cap knows the depth and L2 does
    // not. A step with no decode row is not capped. Until the depth fit is
    // ready, schedule() is unchanged: L2 alone, on the depth-free fit.
    void observe_prefill_step_at_depth(int32_t prefill_tokens, int32_t decode_rows,
                                       double depth_work, double step_ms) {
        prefill_budget_model_.observe_at_depth(prefill_tokens, decode_rows,
                                               depth_work, step_ms);
    }
    const PrefillBudgetModel& prefill_budget_model() const {
        return prefill_budget_model_;
    }
    // What the step-time model has learned and whether it bound a step.
    struct PrefillTimeStats {
        double target_ms = 0.0;      // prefill_itl_target_ms(); 0 = off
        int64_t samples = 0;         // samples in the depth-free fit
        int64_t depth_samples = 0;   // samples with W > 0 in the depth fit
        bool ready = false;          // depth-free fit usable
        bool depth_ready = false;    // depth fit usable (the per-chunk cap is armed)
        double a = 0.0, b = 0.0, c = 0.0;          // depth-free fit
        double da = 0.0, db = 0.0, dc = 0.0, dd = 0.0;  // depth fit; dd in ms per row-token
        int64_t capped_steps = 0;    // steps in which the per-chunk cap cut or held a row
        bool auto_on = false;        // prefill_itl_auto() and no operator target
        double auto_k = 0.0;         // PrefillBudgetModel::kAutoItlStepMultiple
        int64_t auto_steps = 0;      // steps the derived target was in force
        double auto_target_ms = 0.0; // the derived target on the last such step
        int32_t auto_rows = 0;       // its decode rows
    };
    PrefillTimeStats prefill_time_stats() const {
        const PrefillBudgetModel& m = prefill_budget_model_;
        PrefillTimeStats s;
        s.target_ms = prefill_itl_target_ms_;
        s.samples = m.samples();
        s.depth_samples = m.depth_samples();
        s.ready = m.ready();
        s.depth_ready = m.depth_ready();
        s.a = m.a();
        s.b = m.b();
        s.c = m.c();
        s.da = m.depth_a();
        s.db = m.depth_b();
        s.dc = m.depth_c();
        s.dd = m.depth_d();
        s.capped_steps = prefill_time_capped_steps_;
        s.auto_on = prefill_itl_auto_active();
        s.auto_k = PrefillBudgetModel::kAutoItlStepMultiple;
        s.auto_steps = prefill_itl_auto_steps_;
        s.auto_target_ms = prefill_itl_auto_last_ms_;
        s.auto_rows = prefill_itl_auto_last_rows_;
        return s;
    }

    // Atomic prefill: a prefill row is scheduled WHOLE or not at all.
    //
    // A partially scheduled prompt leaves the rest of its tokens in the KV
    // cache for a later step, so the next chunk arrives with kv_len > q_len.
    // Only the FlashInfer paged-prefill backend attends that cached context;
    // every fallback arm (varlen/sdpa, fp8-KV, MLA latent) is prefix-blind, so
    // model_runner raises rather than compute wrong attention — and that raise
    // crosses the forward bridge and takes the server down (seen in a CI
    // run, DeepSeek-V2-Lite on B200: MLA has no paged-prefill runner, the per-step
    // token budget chunked a long prompt, the engine died on the first one).
    //
    // Turning the chunk budget off is NOT enough to prevent this: the plain
    // per-step token budget (max_batched_tokens_) clamps a prefill row too,
    // both when one prompt exceeds it and when earlier rows have already spent
    // part of it. This flag closes that path — the row waits for a step whose
    // remaining budget can take all of it. Callers that set it must keep
    // max_batched_tokens_ >= (longest admissible row + max_num_seqs) so a
    // full-size row always fits a step in which every decode row also runs;
    // python/tnd/serve.py establishes exactly that before enabling it.
    void set_atomic_prefill(bool enable) { atomic_prefill_ = enable; }
    bool atomic_prefill() const { return atomic_prefill_; }

    void set_phase_decouple(bool enable, int32_t stride) {
        phase_decouple_ = enable;
        prefill_stride_ = stride;
        steps_since_prefill_ = 0;
    }
    bool phase_decouple() const { return phase_decouple_; }

    // Cold-burst decode hold (DecodeHold above). A step that carries an
    // intermediate chunk of a long prompt leaves its decode rows out while
    // each stream's token gap stays under `ms`. A held row stays RUNNING with
    // its state untouched (the blocks a held row was given stay its own; the
    // next step's allocation finds them). <= 0 = off: every step carries its
    // decode rows, byte-identical to before. Same caller discipline as
    // set_prefill_step_budget.
    void set_decode_gap_bound_ms(double ms) {
        decode_hold_.bound_ns = (ms > 0.0 && std::isfinite(ms))
            ? static_cast<int64_t>(ms * 1.0e6) : 0;
    }
    double decode_gap_bound_ms() const {
        return static_cast<double>(decode_hold_.bound_ns) / 1.0e6;
    }
    // Steps whose decode rows waited, since construction.
    int64_t decode_held_steps() const { return decode_hold_.held_steps; }
    // The clock schedule() reads for the hold, in ns. Default: steady_clock.
    // Tests pass a fake one. An empty function restores the default.
    void set_clock(std::function<int64_t()> clock) { clock_ = std::move(clock); }

    // EP aligned admission:
    // while held, schedule() skips Phase 1.5 and Phase 2, so waiting requests
    // stay waiting. Running rows, chunk continuations and preempt resumes in
    // the running set are scheduled as usual. The EP serve loop sets it from
    // the convoy's admit_release; nothing else does, so it is false by default.
    void set_hold_admission(bool hold) { hold_admission_ = hold; }
    bool hold_admission() const { return hold_admission_; }

    // EP aligned admission: may the next schedule()'s Phase 2 admit the head
    // of the waiting queue, the hold aside? The EP serve loop reports it as
    // `wants_admit`, so a request the scheduler would refuse does not count
    // as a rank waiting to read. False when nothing waits, when every request
    // slot is held (the same test as schedule()'s can_admit), when the
    // running set already has max_num_seqs rows, or when the fit cap refuses
    // for certain (the same predicate as Phase 2, fit_cap_over_, with the
    // running set's need as a lower bound for the blocks already promised:
    // linger and stay-set pins can only add to it). The request tested is the
    // queue's only one; with several waiting, the LPM reorder, the score gate
    // or a partial request can change which one Phase 2 takes, so the test
    // uses 1 block, the least any request needs, and refuses only when the
    // running set alone fills the pool. Read against the running set as it
    // stands after this schedule: a row the next schedule preempts or skips
    // (overlap in-flight) can free a seat this does not see, and the next
    // report sees it. O(1), no allocation.
    bool waiting_head_admissible() const;
    // Pins a head with no pin of its own must count, decided the way Phase 2
    // decides them: Phase 2 charges every pin and then ROTATES for an idle or
    // due head, so this returns 0 exactly where that rotation will succeed.
    int64_t head_pins_counted_(const struct RequestState &head, int64_t others,
                               int64_t need) const;

    // Request slots, for a model that keeps state per request in a table of
    // max_num_seqs rows. Off (the default): no request takes a slot and
    // admission, allocation, abort and preemption are unchanged. On: every
    // admitted request holds one slot (ScheduleResult::req_slot) for as long
    // as it holds its blocks, admission stops while every slot is held, and a
    // request attaches cached blocks only before the tokens it recomputes, so
    // a block it writes is its own. Call before any request is added.
    void set_request_slots(bool enable) { request_slots_ = enable; }
    bool request_slots() const { return request_slots_; }

    // Overlap commit — called by the dual-stream driver right after schedule()
    // (+assemble) and BEFORE the batch is dispatched to the GPU. In overlap mode,
    // for every scheduled row except a tracked verify row (below): (a) advance
    // num_computed_tokens by its scheduled token count, (b) perform the
    // crossed-block-boundary cache_full_blocks that the synchronous path does in
    // update_from_output, and (c) add one placeholder for the prefill chunk that
    // completes prompt + output (it samples the request's next token; a decode
    // row got its placeholder in mark_scheduled_ahead). No-op outside overlap
    // mode. update_from_output() then skips the advance+cache so each token's
    // num_computed advance happens exactly once.
    //
    // A drafting request with set_spec_overlap_ok on also records each row the
    // fold will see in RequestState::in_flight. Its verify row (spec_k > 0) skips
    // (a) and (b): how many of its tokens it keeps is known only at its fold,
    // which advances num_computed and registers blocks by that count.
    void commit_scheduled();

    // Request lifecycle.
    //   num_spec_tokens (#7): per-request speculative draft count K. 0 (default)
    //     = plain decode (1 token scheduled per decode step). >0 makes schedule()
    //     yield num_scheduled_tokens = K+1 for this request's verify step (the
    //     +num_spec_tokens term in num_new), and the matching update_from_output
    //     must carry accepted_counts. Spec-decode runs in overlap mode only
    //     after set_spec_overlap_ok(true) (asserted in schedule()).
    //   eos_floor: RequestState::eos_floor (a negative value is stored as 0).
    //   priority: the client's request priority, lower runs first
    //     (tnd_request_ctx.priority, vLLM's `priority`). 0 (default) keeps the
    //     waiting order and the preemption choice exactly as before. See
    //     RequestState::client_priority.
    void add_request(uint64_t req_id, const int32_t* tokens, int32_t n,
                     int32_t max_output,
                     TaskType task = TaskType::GENERATE,
                     std::shared_ptr<GrammarState> grammar = nullptr,
                     int32_t num_spec_tokens = 0,
                     uint64_t extra_key_lo = 0, uint64_t extra_key_hi = 0,
                     int32_t eos_floor = 0, int64_t deadline_ms = 0,
                     int32_t priority = 0);
    void abort_request(uint64_t req_id);

    // Policy registration
    void set_policy(SchedulerPolicy policy) { policy_ = std::move(policy); }
    const SchedulerPolicy& policy() const { return policy_; }
    SchedulerPolicy policy() { return policy_; }

    // Cache-aware (LPM) scheduling
    void enable_lpm_scheduling(bool enable) { lpm_scheduling_ = enable; }

    // Grow req.block_hash_{lo,hi} to cover every full block of req.token_ids,
    // resuming the xxHash-128 chain at the last known boundary. No-op when
    // caching is off or no new full block has completed.
    void extend_block_hashes(RequestState& req);
    bool lpm_scheduling_enabled() const { return lpm_scheduling_; }

    // Score gate (opt-in, off by default). Phase 2 admits a waiting request
    // only when the blocks it needs this step can come from uncached free
    // blocks or from cached free blocks whose LRFU key is below
    // now/H - protect_half_lives, i.e. blocks with no hit in about the last
    // protect_half_lives half-lives (the depth term adds up to one more for
    // shallow blocks). Otherwise the gate holds the request for this step: it
    // keeps its place in the queue and later requests that pass the gate may
    // go. A request that has waited more than max_wait_steps steps passes
    // without the check, so nothing starves. The queue order is not changed.
    // Needs the LRFU eviction policy (BlockManager::set_eviction_policy);
    // under LRU the gate never holds a request. Measured in the 2026-11-12
    // DeepSeek-V4 prefix-cache check.
    void set_score_gate(bool on, int32_t max_wait_steps, double protect_half_lives = 1.0) {
        score_gate_ = on;
        score_gate_max_wait_ = max_wait_steps;
        score_gate_protect_ = protect_half_lives;
    }
    bool score_gate() const { return score_gate_; }
    // (request, step) pairs the gate held since construction.
    int64_t score_gate_holds() const { return score_gate_holds_; }

    // ---- Admission ----
    //
    // Fit cap (A1, opt-in, off by default). The need of a request is
    // blocks(prompt + max_output_tokens): the blocks it holds on its last
    // token. running_need_blocks() is the sum of the need over the running
    // requests, kept on every admission, finish, preemption and abort (O(1)
    // each). With the cap on, Phase 2 admits the request it picked only while
    // running need + reservations (linger, below) + its need <= the pool's
    // blocks; otherwise admission stops for this step and the request keeps
    // its place. A request whose need alone exceeds the pool is admitted when
    // nothing runs and nothing is reserved.
    //
    // With the LPM hold on, a candidate the cap admits takes room from the
    // holds of requests ranked behind it: their holds are released, the
    // last-ranked first, until running need + reservations (linger, below) +
    // held blocks + its need fits. Held blocks never refuse the head of the
    // queue; they only give way to it.
    //
    // The count is conservative for shared prefixes: a block that two running
    // requests share counts once per request. Counting it once would need an
    // owner per shared block, re-assigned when that owner finishes; not built.
    // A request with max_output_tokens <= 0 (no cap) or an EMBED request
    // counts its prompt only. With the cap off the sum is still kept, and
    // nothing else changes.
    //
    // Output reservation (observed output, on by default). The output term of
    // the need is not max_output_tokens but
    //   reserve = min(max_output_tokens, max(kFitOutFloorTokens,
    //                                        kFitOutMultiple * estimate))
    // (max_output_tokens <= 0 = no client cap: the min drops that term), where
    // `estimate` is fit_output_estimate(): an exponential moving average of
    // the output length of finished GENERATE requests, weight 1/8 per finish
    // (about the last 8 to 16 finishes dominate; O(1) per finish, one double).
    // A request that finishes by abort does not feed it (its length says
    // nothing about the reply). Before the first finish the estimate is
    // kFitOutInitTokens. The multiple (2) and the floor are a bound chosen so
    // most replies fit their reservation; they are not a measured optimum.
    // A resumed (preempted) request reserves at least the output it already
    // has. A running request whose blocks outgrow its reservation raises it
    // where its blocks are extended (Phase 1), so running_need_blocks() never
    // counts less than the blocks the running set holds.
    // set_fit_observed_output(false) restores the old rule:
    // blocks(prompt + max_output_tokens).
    static constexpr int32_t kFitOutInitTokens = 512;
    static constexpr int32_t kFitOutFloorTokens = 64;
    static constexpr double kFitOutMultiple = 2.0;
    static constexpr double kFitOutEmaWeight = 1.0 / 8.0;
    void set_fit_cap(bool on) { fit_cap_ = on; }
    bool fit_cap() const { return fit_cap_; }
    void set_fit_observed_output(bool on) { fit_observed_output_ = on; }
    bool fit_observed_output() const { return fit_observed_output_; }
    // Output tokens per finished GENERATE request (EMA, see above);
    // kFitOutInitTokens before the first finish.
    double fit_output_estimate() const {
        return fit_out_finishes_ > 0 ? fit_out_ema_ : double(kFitOutInitTokens);
    }
    int64_t fit_output_finishes() const { return fit_out_finishes_; }
    // Output tokens the fit cap reserves for a request with this client cap
    // (max_output_tokens <= 0 = none) under the current estimate.
    int32_t fit_output_reserve(int32_t max_output_tokens) const;
    int64_t running_need_blocks() const { return running_need_blocks_; }
    // Steps in which the fit cap stopped Phase 2, since construction.
    int64_t fit_cap_refusals() const { return fit_cap_refusals_; }
    // Extra reservation in tokens for running rows emitted by the last step.
    // This is a per-step estimate, not the KV held by earlier frames.
    int64_t draft_reserve_estimate_tokens() const { return draft_reserve_estimate_tokens_; }


    // KV demand (csrc/core/kv_demand.h): the returning conversations' tokens against the pool, refreshed
    // every KvDemand::kStatsEvery arrivals while prefix caching is on.
    KvDemand::Stats kv_demand_stats() const { return demand_last_; }
    int64_t kv_pool_tokens() const {
        return static_cast<int64_t>(block_mgr_.num_total_blocks()) * block_size_;
    }
    // True once per scheduler, the first time the demand exceeds the pool;
    // *out gets the numbers. The server logs them (ServeLoop).
    bool take_kv_demand_warning(KvDemand::Stats* out) {
        if (!demand_warn_pending_) return false;
        demand_warn_pending_ = false;
        if (out) *out = demand_warn_stats_;
        return true;
    }

    // Host tier armed by demand: the
    // tier stays off (no spill, no host slot named, so the runner pins no host
    // memory) until the first KvDemand check that finds the returning
    // conversations' tokens above the pool. That check calls
    // BlockManager::enable_host_tier with these arguments; spills start with
    // the next eviction. Arms nothing when the tier is already on; num_host_slots
    // <= 0 disarms. The check runs only with prefix caching on.
    void arm_host_tier_on_demand(int32_t num_host_slots, int32_t max_spill_per_step,
                                 int32_t num_host_planes = -1,
                                 int32_t max_plane_spill_per_step = -1) {
        host_arm_ = HostArm{num_host_slots, max_spill_per_step, num_host_planes,
                            max_plane_spill_per_step};
    }
    bool host_tier_arm_pending() const { return host_arm_.slots > 0; }

    // Host-tier spill gate. With the gate on, the scheduler decides per KvDemand check
    // and per counted outcome whether an evicted block is spilled
    // (BlockManager::set_host_spill_open):
    //
    //   open  iff  p > p* = C / (R - C)
    //
    //   p  (r + 1) / (n + 2) over the last N = ceil(2 / p*) outcomes of
    //      evicted conversations (KvDemand::evidence; Laplace's rule, 1/2
    //      before any outcome);
    //   R  recompute µs per block: the step-time fit's ms per prompt token x
    //      block size (the last ready value), else
    //      BlockManager::host_recompute_floor;
    //   C  one block over the host link: host_restore_cost (timed restores),
    //      else host_copy_cost (the probe at start);
    //   The runner's host time per spilled block (host_spill_cost) is
    //      reported in SpillGateStats::spill_host_us and not priced: it counts
    //      the host's waits for a full launch queue and for unrelated stalls.
    // R or C unmeasured: open (the start arm). R <= 2C: closed (p* >= 1, and
    // p < 1). Off: the gate stays open, every eviction spills.
    void set_host_spill_gate(bool on) {
        spill_gate_on_ = on;
        if (!on) block_mgr_.set_host_spill_open(true);
        spill_gate_update_();
    }
    bool host_spill_gate() const { return spill_gate_on_; }
    struct SpillGateStats {
        bool on = false;            // set_host_spill_gate
        bool open = true;           // the decision in force
        bool measured = false;      // R and C known (else open by rule)
        double p = 0.5;             // (r + 1) / (n + 2)
        double p_star = 0.0;        // C / (R - C); >= 1: never pays
        int64_t window = 0;         // N
        int64_t returned = 0;       // r in the window
        int64_t outcomes = 0;       // n in the window
        int64_t evicted_returned = 0;  // all-time, KvDemand
        int64_t evicted_expired = 0;
        double recompute_us = 0.0;  // R
        double copy_us = 0.0;       // C
        double spill_host_us = 0.0; // runner's host time per spilled block (reported only)
        int32_t recompute_from = 0; // 0 none, 1 step-time fit, 2 start-time floor
        int32_t copy_from = 0;      // 0 none, 1 timed restores, 2 probe at start
        int64_t flips = 0;          // open <-> closed changes
    };
    SpillGateStats host_spill_gate_stats() const { return spill_gate_; }
    // True once after each change of the decision; *out gets the numbers. The
    // server logs them (ServeLoop::note_kv_pressure).
    bool take_host_spill_gate_change(SpillGateStats* out) {
        if (!spill_gate_changed_) return false;
        spill_gate_changed_ = false;
        if (out) *out = spill_gate_;
        return true;
    }
    // reset_prefix_cache dropped every cached block without an eviction:
    // the conversations live now get no return outcome from it.
    void on_prefix_cache_reset() { demand_.close_outcomes(); }
    // True once, after the check that turned the tier on; *out gets the
    // demand it saw. The server logs it (ServeLoop::note_kv_pressure).
    bool take_host_tier_armed(KvDemand::Stats* out) {
        if (!host_armed_pending_) return false;
        host_armed_pending_ = false;
        if (out) *out = host_armed_stats_;
        return true;
    }

    // Fit cap linger (opt-in, 0 = off). A finished GENERATE request leaves
    // its cached blocks counted in the cap for `steps` scheduler steps, as a
    // reservation for a follow-up that will hit them (the next turn of a
    // conversation arrives after the reply, so there is always a gap). The
    // reservation ends when the steps run out, or when a request whose hit
    // contains the finished request's last cached block takes a hold on it
    // or is admitted. A candidate's own reservation does not count against
    // it. Without it, the cap refills the room of a finished turn in the
    // same schedule() call, before the follow-up exists, and the follow-up's
    // prefix is evicted (measured on the 2026-11-16 KV admission
    // replay). Needs the fit cap and caching.
    void set_fit_cap_linger_steps(int32_t steps) {
        fit_cap_linger_steps_ = steps > 0 ? steps : 0;
        if (fit_cap_linger_steps_ == 0) {
            linger_by_block_.clear();
            linger_fifo_.clear();
            linger_blocks_total_ = 0;
        }
    }
    int32_t fit_cap_linger_steps() const { return fit_cap_linger_steps_; }
    // Blocks the live reservations count now.
    int64_t linger_blocks_total() const { return linger_blocks_total_; }

    // LPM age (A2, opt-in). With LPM on, a waiting request that has waited
    // `steps` scheduler steps or more since it entered the queue
    // (RequestState::queued_step) is ordered ahead of every request with a
    // cache hit; aged requests go in FCFS order among themselves. steps <= 0
    // = off: Phase 1.5 orders by cached blocks only.
    //
    // A3 (always, under LPM): a waiting request whose probe finds no cached
    // block goes back to its FCFS priority. Before A3 it kept the cache
    // priority of an earlier probe.
    void set_lpm_age_steps(int32_t steps) { lpm_age_steps_ = steps > 0 ? steps : 0; }
    int32_t lpm_age_steps() const { return lpm_age_steps_; }

    // LPM hold (A2, opt-in). With LPM on, a waiting request whose Phase 1.5
    // probe finds cached blocks takes a reference on them, so blocks the
    // running requests allocate cannot evict them while it waits. The hold
    // ends when:
    //   - the request is admitted (the admission takes the same blocks);
    //   - the request is aborted;
    //   - an allocation finds no free block: a running request's (Phase 1),
    //     or the admission of a request ranked ahead of the holder, such as an
    //     aged one (Phase 2). Holds are released one at a time, the holder
    //     ranked last in the queue first, until the allocation succeeds. A
    //     hold never causes a preemption: every hold is released before
    //     Phase 1 preempts.
    // Off by default. Turning it off releases every hold. The window plane of
    // a held hit's last block is not held, so window_plane_advance can still
    // shorten the hit at admission.
    void set_lpm_hold(bool on);
    bool lpm_hold() const { return lpm_hold_; }
    // Waiting requests that hold their hit now.
    int32_t num_lpm_holds() const { return static_cast<int32_t>(lpm_holders_.size()); }
    // Blocks those holds reference now.
    int64_t held_blocks_total() const { return held_blocks_total_; }
    // Holds taken, and holds released because an allocation ran short, since
    // construction.
    int64_t lpm_holds_taken() const { return lpm_holds_taken_; }
    int64_t lpm_holds_yielded() const { return lpm_holds_yielded_; }
    // Ordering keys the LPM phase changed, since construction (F6).
    int64_t lpm_reorders() const { return lpm_reorders_; }

    // ---- Stay set ----
    //
    // Opt-in here; tnd.serve turns it on with the fit cap (TND_KV_STAY_SET=0
    // turns it off). Needs prefix caching, the fit cap and LPM.
    //
    // A conversation is a KvDemand conversation id (RequestState::demand_conv).
    // The stay set is the conversations whose cached blocks the scheduler keeps
    // for their next turn. When a GENERATE request of conversation c finishes,
    // c joins (or stays in) the set and its cached blocks get a pin
    // (BlockManager::pin_blocks): a reference that no allocation can evict.
    // A turn-1 conversation is pinned only while KvDemand::return_share() >=
    // 1/2, so unique single-turn traffic pins nothing.
    //
    // Admission (Phase 2, fit cap on): a request whose conversation holds a pin
    // is checked as before (running need + linger + its need <= pool). Any
    // other request also counts every pin:
    //   running need + linger + pinned blocks + its need <= pool.
    // So a miss is admitted only into blocks that are free or cached by
    // conversations outside the set, and never takes part of a pinned chain.
    //
    // A conversation leaves the set (its pin is dropped, the blocks return to
    // the free pool, last block first) when:
    //   - its next turn is admitted (the request holds the blocks then; the
    //     conversation stays a member and is pinned again at that finish);
    //   - its pin is idle for E steps with no turn of it waiting,
    //     E = max(kStayMinIdleSteps, 4 x think), think = EMA (weight 1/16) of
    //     the reply-to-next-turn gaps (KvDemand::last_think) that are at most
    //     2 E. A gap longer than that (a client that waits for others, a user
    //     away) does not count, so E cannot grow into a stall;
    //   - rotation: the head of the queue is DUE and does not fit (below);
    //   - pressure: an allocation of a running request finds no free block
    //     (before an LPM hold is released or anyone is preempted), or an
    //     admission the fit cap passed finds too few free blocks;
    //   - release_stay_set() (EngineCore::reset_prefix_cache) or turning the
    //     set off.
    //
    // Rotation. A waiting request is DUE when it has waited stay_bound_steps()
    // steps, or when nothing runs at the start of Phase 2. Due requests go
    // ahead of every hit in Phase 1.5 (FCFS among them), as --lpm-age-steps
    // does. A due head that does not fit drops pins, whole conversations
    // only, until it fits: first pins of conversations with no turn waiting,
    // then (overfull pool) the conversation whose turn was queued last, or
    // (pool not overfull) the one that joined the set first
    // (stay_drop_victim_). If dropping every pin
    // is not enough (running requests hold the room), the members that finish
    // next are not pinned until the need they release covers what the head
    // lacks. The bound: T = service + think steps of one turn (EMAs); D =
    // KvDemand's demand plus the waiting first-turn prompts; N = its
    // conversations; m = floor(P / (D / N)) conversations fit the pool P; a
    // round = T x N / m (every conversation one turn);
    //   B = max(k x round - T, P / prefill tokens per step)
    // and B = infinite (no rotation) while D <= P. A due head waits at most
    // one more turn, so a wait is at most k rounds while N - m <= m (k = 2:
    // 2 rounds).
    // lpm_age_steps > 0 replaces B. Cost: O(1) per finish / admission plus the pinned blocks; a rotation
    // scans the members once.
    static constexpr int64_t kStayMinIdleSteps = 8;
    // Seating order for waiting turns when the host tier is enabled (plan §17).
    enum class SeatOrder : uint8_t {
        kStaySet = 0,
        kArrival = 1,
    };
    // Under the host tier, seat waiting turns in arrival order while the host
    // tier is spilling and has room for the conversations in play (default
    // true; false restores the stay set and LPM queue order).
    void set_kv_host_arrival_order(bool on);
    bool kv_host_arrival_order() const { return host_arrival_on_; }
    SeatOrder seat_order() const;
    void set_kv_stay_set(bool on);
    bool kv_stay_set() const { return stay_on_; }
    // Arrival order under the host tier (2026-12-17, s0 replay of the Qwen3.6 H100 shape). The
    // scheduler seats waiting turns in arrival order, as if LPM scheduling and the stay set were
    // off, while seat_order() is kArrival:
    //   the host tier is on and its spill is open,
    //   and the conversations in play fit the GPU pool plus the host block slots (KvDemand's
    //   tokens plus the waiting first turns, scaled to the conversations in play),
    //   and, with window planes, the conversations in play fit the planes plus host plane slots,
    //   with the fit cap and prefix caching on, no EP convoy, and LPM or the stay set on.
    // Why: with the tier on, every stay-set drop already spills its blocks to the host. The
    // tail of a cache-hit turn is then seat order: a few conversations hold the rows and 98 %
    // of the pool and the rest wait for the stay bound. Arrival order seats everyone in turn and
    // the host tier restores what a seat needs. Replay, real SchedulerCore + BlockManager, pool
    // 969,760 tokens, 295,219 host slots (table in docs/scheduler/ARCHITECTURE.md, 2026-12-17):
    // 64 sessions p99 wait 71.2 s -> 13.0 s at 141.0 -> 142.2 req/min; 128 sessions 166.2 s ->
    // 43.2 s at 135.7 -> 136.6 req/min. At 256 sessions the demand passes pool + host slots (1.0
    // at 570 s of 1,050 s, 1.28 at the end). Arrival order for the whole run lost there (97.3 ->
    // 91.0 req/min); with this rule the run is in force for 570 s, then off: 97.3 -> 97.4 req/min,
    // p99 214.1 s -> 218.3 s.
    // Out of force, every path is today's. The rule reads nothing it did not already hold. It
    // adds no threshold: the one comparison is the capacity of the two tiers.
    // set_kv_host_arrival_order(false) is the A/B off switch (default on). seat_order() is the
    // rule (merged 2026-12-18 from two branches: the demand estimate and the window-plane check
    // of the Gemini branch, the fit-cap, LPM-or-stay and EP-convoy conditions of this one).
    // The wait bound in rounds, k: B = max(k x round - T, refill). k <= 0
    // (the default): no rotation by the bound, only pins and the admission
    // rule; a due head then exists only when nothing runs. k = 2 is the bound
    // above; the plan's section 4 measures why it is not the default
    // (TND_KV_STAY_ROUNDS).
    // Exception: with k <= 0, while the host tier is on (BlockManager::
    // host_tier_enabled, armed when the demand passes the pool) and the pool
    // is overfull, k = kStayHostTierRounds. Without a bound a closed-loop
    // client (zero think time) keeps every member's turn queued, so a
    // non-member is admitted only when nothing runs.
    // kStayHostTierRounds = 2 is the k the plan's formula is built on (a
    // wait <= k rounds while N - m <= m). UNMEASURED with the host tier on a
    // node: the only measurement is the plan section 4 replay closed60
    // (60 x 200k on 8M tokens, no host tier): max wait 1.3 rounds at k = 2.
    static constexpr double kStayHostTierRounds = 2.0;
    void set_kv_stay_rounds(double k) { stay_rounds_ = k; }
    // Rotation by service received (plan section 13.5, DLPM-style, arXiv
    // 2501.14312): a due head may drop only the pin of a conversation that
    // has had at least q turns (KvDemand::turns_of), the one with the most
    // turns first; a member below q keeps its pin, and a finish below q is
    // pinned even while a due head waits for room. q <= 0 (the default): any
    // member, in stay_drop_victim_'s order. Kept for the replay and an A/B;
    // no serve path sets it.
    void set_kv_stay_min_turns(double q) { stay_min_turns_ = q; }
    double kv_stay_min_turns() const { return stay_min_turns_; }
    double kv_stay_rounds() const { return stay_rounds_; }
    // The wait bound by measured waits, c: with no k in force (above), B =
    // max(c x W, round, refill) while the pool is overfull, W = EMA (weight
    // 1/16) of the steps a miss waited from queue to its first admission,
    // sampled only while the pool is overfull. So a waiting head is due
    // once it has waited c times as long as misses wait now; with no sample
    // yet there is no bound. c <= 0: off, the default. The replay of the
    // plan's section 11 (2026-11-22) rejects it as a default: c <= 2 costs
    // more than 1 hit point (lockstep64 -5.4 at c = 2), and every c that
    // costs at most 1 point (c >= 8) leaves the max wait within 10 % of no
    // bound, because the waits there are the members' whole sessions, not a
    // tail. Kept for the replay and an A/B; no serve path sets it.
    void set_kv_stay_wait_factor(double c) { stay_wait_factor_ = c; }
    double kv_stay_wait_factor() const { return stay_wait_factor_; }

    // ---- Fair admission ----
    //
    // On by default; set_kv_fair_admission(false) restores the order before
    // 2026-11-23. Off under the expert-parallel convoy (set_ep_convoy), whose
    // admission is unchanged. Needs LPM and prefix caching.
    //
    // The defect it removes (Qwen3-30B-A3B, 1x H200, 256
    // sessions): LPM put the longest cache hit first with no limit on age.
    // Every first request shared the 64-token system prompt, and a slot's
    // later sessions shared 16 more tokens of the session header with the
    // slot's earlier one. So a new session of a served slot (hit 80) went
    // ahead of every first request of a slot not yet served (hit 64): 193
    // first requests sent in the first second got no answer in 1,800 s while
    // 407 first requests of later sessions (all hit 80) were answered with a
    // TTFT of 16-110 s (session_records_tnd.c256.jsonl).
    //
    // Two rules:
    //  1. A first turn that is mostly new work is served in arrival order. A
    //     waiting request whose conversation has not come back (KvDemand::
    //     turns_of < 2) and whose hit covers less than half its prompt keeps
    //     its FCFS priority: the hit is a prefix it shares with other
    //     conversations (a system prompt), and it cannot repay passing an
    //     older request. A returning turn keeps its hit lead, and so does a
    //     first turn that is mostly cached (many prompts over one document).
    //     The 1/2 is a majority split, UNMEASURED: no run compared it with
    //     another share. The measured case is 80 of 13,474 tokens (0.6 %).
    //  2. A default wait bound, the fair share (2026-11-23, replacing the
    //     bound of L rounds, below). With the stay set on and the pool
    //     overfull, B = slack x S, S = the steps for every conversation in
    //     play to get one turn at the rate the engine finishes turns now:
    //     S = N x g, N = conversations (the larger of KvDemand's count plus
    //     the waiting first turns, and the requests in running_ and waiting_,
    //     which in a closed loop is every conversation) and g = steps between
    //     two finishes (EMA, weight 1/16). A conversation served at its equal
    //     share waits about S; one that waited slack x S has been passed over
    //     by the others, and is due. B is never below the refill time of the
    //     pool. N, g and S move with the load, so the bound needs no session
    //     length and no time: it tightens when the engine is fast and loosens
    //     when it is not. No bound before the first finish. A client that
    //     needs a tighter one states it (set_request_wait_budget_steps).
    //     The slack is derived, not set (2026-11-23, plan section 14.8):
    //     slack = K / sqrt(rho), rho = N / m the times the demand overfills
    //     the pool, m = floor(pool / mean conversation tokens) the
    //     conversations it holds, rho >= 1. So B = K x S / sqrt(rho). The
    //     plan's frontier (section 14.4) shows the best fixed slack falling
    //     as the pool gets more overfull: 3 to 4 at rho 1.7 (Qwen3, 64
    //     slots), 2 at 3.5 (gpt-oss, 32 slots), 1 at 6.7 (Qwen3, 256 slots).
    //     Three forms were tried on the replay: K x m x g, the same with
    //     B >= S, and K x S / sqrt(rho). They tie on the objective (Qwen3
    //     c64 and c32 requests lost, with no timeout and no idle slot at
    //     gpt-oss c32 and Qwen3 c128). K x S / sqrt(rho) is the one that
    //     stays nearest the fixed slack 2 where the pool is most overfull:
    //     K x m x g (K = 6) falls below a slack of 1 there and does 42-46 %
    //     fewer requests than slack 2 on three cold-burst shapes.
    //     K = 3.5 (kFairShareTurns) is UNMEASURED on a GPU. On the replay it
    //     is a margin below the largest K with no idle slot at gpt-oss c32
    //     in 32 runs (3.75; at 4, three runs had one idle slot). At K =
    //     3.5, 16 runs per cell: Qwen3 c64, a cell served in full today,
    //     does 18.3 % fewer requests than the bound of L rounds (slack 2:
    //     25.3 %); gpt-oss c32 has no timeout and no idle slot, and 4.2
    //     slots with one request in 300 s (slack 2: 2.6). On five of six
    //     cold-burst shapes it does 7 to 29 % fewer requests than slack 2.
    //     The slack is below 1 once rho passes K^2 = 12.25; the cells reach
    //     a median rho of 2 to 11 and only sessions_gptoss256 goes past it,
    //     where a floor B >= S (set_kv_fair_share_floor) moves the hit by
    //     +0.1 to +1.0 points: not adopted (plan section 14.8.9). Value to
    //     measure: K.
    //     Dense models only: with window planes (DeepSeek-V4) the bound of L
    //     rounds stays the default, because the fair share costs 10-23 hit
    //     points on the V4 replay shapes (plan section 14.4).
    //     Before 2026-11-23 the bound was B = L x round - T with L = turns
    //     per ended conversation. A closed loop of long sessions made L the
    //     session length, 56-60 turns for gpt-oss (a 120k cap), so no request
    //     became due inside a 300 s window (plan section 14.1).
    //     set_kv_fair_share_slack(0) restores it.
    // An explicit k (set_kv_stay_rounds), c or --lpm-age-steps replaces rule
    // 2, and the host-tier k (above) comes before it.
    void set_kv_fair_admission(bool on) { fair_on_ = on; }
    // K of the derived slack, slack = K / sqrt(rho) (rule 2 above). UNMEASURED
    // on a GPU: fitted on the CPU replay (plan section 14.8).
    static constexpr double kFairShareTurns = 3.5;
    // The slack of the fair share bound. s > 0: B = s x S, fixed (an A/B
    // override: TND_KV_FAIR_SLACK). s == 0: the bound of L rounds. s < 0, the
    // default: derived, B = K x S / sqrt(rho).
    void set_kv_fair_share_slack(double s) { fair_share_slack_ = s; }
    double kv_fair_share_slack() const { return fair_share_slack_; }
    // K of the derived bound, for the replay's sweep only; no serve path.
    void set_kv_fair_share_turns(double k) { fair_share_turns_ = k; }
    double kv_fair_share_turns() const { return fair_share_turns_; }
    // The floor B >= S on the derived bound. Off: it changed nothing measurable
    // (plan section 14.8.9). Kept for the replay and an A/B; no serve path sets it.
    void set_kv_fair_share_floor(bool on) { fair_share_floor_ = on; }
    // A2 no head-of-line stop (plan section 13.4): with fair admission on, a
    // fit-cap refusal of a head that is not due lets later requests that fit
    // go first (fit_lookahead_, fit_head_waited_; counted in fit_cap_skips).
    // Off by default: on the six cold-burst replay cells it cost 0.3-1.5
    // hit points and 0.9-5.4 % of the requests done, and lengthened the
    // longest first-request wait by 1-22 % (gpt-oss 128: 773 -> 944 s; plan
    // section 13.4).
    // Kept for the replay and an A/B; no serve path sets it.
    void set_fit_cap_pass_refused(bool on) { fit_pass_refused_ = on; }
    bool fit_cap_pass_refused() const { return fit_pass_refused_; }

    // ---- Service order and pin pass ----
    //
    // Both act only when the fit cap refuses a request, with the stay set and
    // fair admission on (so never under the EP convoy).
    //
    // Service order (on by default; needs the host tier on and its spill gate
    // open). "Served" is the finished turns of a conversation
    // (KvDemand::served_of). A waiting request LAGS when a pinned member or a
    // running conversation has served more turns than its own conversation. The pool cannot hold every
    // conversation in play (the fit cap refused it), so one of them waits;
    // the one that has been served less gets the room:
    //   - Phase 1.5 puts a lagging request ahead of every hit (after the due
    //     ones), fewest turns served first, then FCFS;
    //   - a lagging head that does not fit drops the pins of conversations
    //     served more than it, idle members first, then the most served
    //     (stay_drop_ahead_); if running requests hold the room, the next
    //     conversation served more than it that finishes is not pinned again
    //     (stay_pin_, stay_rotate_min_served_).
    // A conversation never gives its room to one served as much as it, so
    // equal progress does not rotate. The due bound (stay_bound_steps) still
    // applies on top. Why: in a closed loop the cell ends with the last
    // conversation; a wait that lands on a conversation already behind makes
    // it finish last, and the steps after the others ended run with few rows.
    // The j8_2 cell (8 sessions of ~205k tokens, a pool for 7, 1x B200) ran
    // 6,550-6,950 decode steps in 10 of 23 starts where the turn-1 latecomer
    // took the first turn-1 finisher's room, and 7,650-8,900 in all 13 where
    // the finisher kept it (r = -0.984 between steps and out tok/s). The
    // later rotations decide the other starts the same way. Host tier on and
    // spilling only: a conversation that gives its room then comes back by a
    // restore from the host, not by a recompute of its whole prompt.
    // Measured cost (CPU replay, plan section 4.2): sessions of different
    // lengths (zipf) take 10.4 % more steps, with half the waits.
    void set_kv_stay_service_order(bool on) { stay_service_on_ = on; }
    bool kv_stay_service_order() const { return stay_service_on_; }
    // Pin pass (on by default). A head the fit cap refuses stops the queue
    // behind it, except for requests whose conversation holds a pin: their
    // room is their own (the pin already counts against the head), so
    // admitting them takes nothing the head could get. Before, such a head (a
    // conversation whose pin was dropped, its blocks on the host) ranked first
    // by its hit and left the pinned members' next turns waiting with the
    // pool idle. Only while a wait bound is in force (stay_bound_steps > 0):
    // the passed head then becomes due within it; with no bound it gets in
    // only when nothing runs, which the members passing it would prevent.
    void set_kv_stay_pin_pass(bool on) { stay_pin_pass_on_ = on; }
    bool kv_stay_pin_pass() const { return stay_pin_pass_on_; }
    bool kv_fair_admission() const { return fair_on_; }
    // The request is due once it has waited `steps` scheduler steps from now,
    // whatever the bound above says: it goes ahead of every hit, and a due
    // head that does not fit drops pins (stay set on). steps <= 0 clears it.
    // The caller converts a client deadline to steps with its measured step
    // time. False when the request is unknown or not waiting.
    bool set_request_wait_budget_steps(uint64_t req_id, int64_t steps);
    // Drops every pin; the set is empty after.
    void release_stay_set();
    struct StaySetStats {
        int32_t members = 0;        // conversations in the set
        int32_t pinned = 0;         // of them with a pin now
        int64_t pinned_blocks = 0;  // blocks those pins reference
        int64_t rotations = 0;      // pins dropped for a due request
        int64_t rotation_skips = 0; // finishes not pinned for a due request
        int64_t expired = 0;        // pins dropped after E idle steps
        int64_t pressure = 0;       // pins dropped because blocks ran short
        int64_t bound_steps = 0;    // B now (-1 = no rotation: D <= P)
        double turn_steps = 0.0;    // T now
        double rounds = 0.0;        // k in force now (0 = no bound by rounds)
        // True when `rounds` is kStayHostTierRounds taken because the host
        // tier is on (UNMEASURED; see set_kv_stay_rounds). A log line that
        // prints `rounds` says UNMEASURED when this is set.
        bool rounds_unmeasured = false;
        double wait_factor = 0.0;      // c in force now (0 = none; see set_kv_stay_wait_factor)
        double miss_wait_steps = -1.0; // W now (-1 = no sample yet)
        // Fair admission (set_kv_fair_admission).
        bool fair = false;             // the two rules are in force now
        double session_turns = -1.0;   // L now (-1 = no session ended yet)
        double finish_gap_steps = -1.0; // steps between two finishes now (-1 = no sample)
        int64_t share_steps = -1;      // steps for every conversation to get one turn at that rate (-1 = none)
        bool share_in_force = false;   // the fair share bound is in force (set_kv_fair_share_slack)
        bool share_derived = false;    // B = K x S / sqrt(rho); false for a fixed slack (TND_KV_FAIR_SLACK)
        int32_t share_convs = 0;       // N: the conversations in play (0 = not in force)
        double share_resident = 0.0;   // m: the conversations the pool holds (0 = not in force)
        double share_turns = 0.0;      // K in force (0 = a fixed slack)
        int64_t first_turn_fcfs = 0;   // probes that kept a first turn at its FCFS priority despite a hit
        int64_t due_admissions = 0;    // requests admitted while due (aged past B or their own budget)
        int64_t fit_cap_skips = 0;     // refused requests a later one was tried behind (A2 no head-of-line stop)
        int64_t spilled_blocks = 0;    // blocks of let-go conversations listed for a host copy
        int64_t deadline_dues = 0;     // requests made due by their client's deadline
        double step_ms = 0.0;          // measured step time the deadline rule uses (0 = no sample)
        // Service order and pin pass (set_kv_stay_service_order, set_kv_stay_pin_pass).
        int64_t lag_admissions = 0;    // requests admitted while lagging
        int64_t lag_rotations = 0;     // pins dropped for a lagging head
        int64_t lag_skips = 0;         // finishes not pinned for a lagging head
        int64_t pin_passes = 0;        // own-pin requests admitted behind a refused head
        // Arrival order under the host tier (seat_order(), set_kv_host_arrival_order).
        bool arrival_order = false;        // in force now
        int64_t arrival_order_steps = 0;   // steps it was in force
        int64_t arrival_order_flips = 0;   // changes of the decision
    };
    StaySetStats stay_set_stats() const;
    int64_t stay_bound_steps() const;
    // True once per scheduler, at the first rotation; *out gets the numbers.
    // The server logs them (ServeLoop).
    bool take_stay_rotation_notice(StaySetStats* out) {
        if (!stay_notice_pending_) return false;
        stay_notice_pending_ = false;
        if (out) *out = stay_set_stats();
        return true;
    }

    // Accessors
    const RequestState& get_request(uint64_t req_id) const;
    const RequestState& get_request_by_index(int32_t idx) const { return requests_[idx]; }
    int32_t num_running() const { return static_cast<int32_t>(running_.size()); }
    int32_t num_waiting() const {
        return waiting_.size() + static_cast<int32_t>(restored_ready_.size());
    }

    // Async detached host-tier restore-ahead.
    // Opt-in on SchedulerCore (ServeLoop turns it on by default when host tier
    // and host-restore callbacks are active; TND_KV_HOST_RESTORE_AHEAD=0 keeps
    // legacy synchronous in-step restores bit-for-bit).
    void set_host_restore_ahead(bool on) { host_restore_ahead_ = on; }
    bool host_restore_ahead() const { return host_restore_ahead_; }
    void set_host_restore_caps(int32_t max_restoring_reqs, int32_t max_restoring_blocks) {
        max_restoring_reqs_ = max_restoring_reqs;
        max_restoring_blocks_ = max_restoring_blocks;
    }
    int32_t max_restoring_reqs() const {
        return max_restoring_reqs_ > 0 ? max_restoring_reqs_
                                       : std::max(1, std::min(max_num_seqs_, 8));
    }
    int32_t max_restoring_blocks() const {
        return max_restoring_blocks_ > 0
                   ? max_restoring_blocks_
                   : std::max(1, block_mgr_.num_total_blocks() / 4);
    }
    // Notify the scheduler that background H2D restores for `req_ids` finished.
    // Live RESTORING requests commit hashes and move to RESTORED_READY;
    // RESTORING_ABORTED requests unpin host slots and free all reserved blocks.
    void complete_restores(const std::vector<int64_t>& req_ids);
    // Drain newly emitted async restore jobs for the background worker.
    std::vector<PendingRestoreJob> take_pending_restores() {
        std::vector<PendingRestoreJob> out;
        out.swap(pending_restores_);
        return out;
    }
    bool has_pending_restores() const { return !pending_restores_.empty(); }
    int32_t num_restoring() const {
        return static_cast<int32_t>(restoring_jobs_.size()) - num_restoring_aborted_;
    }
    int32_t num_restoring_inflight() const {
        return static_cast<int32_t>(restoring_jobs_.size());
    }
    int32_t num_restored_ready() const {
        return static_cast<int32_t>(restored_ready_.size());
    }
    int32_t restoring_blocks() const { return restoring_blocks_; }
    // Request priority: preemptions an arriving request of a
    // smaller priority value caused (arrival_preempt_); 0 while every request
    // carries the default priority.
    int64_t arrival_preemptions() const { return arrival_preemptions_; }
    int32_t num_finished() const { return static_cast<int32_t>(finished_.size()); }

    // Drain finished requests. Returns the per-request timing/count snapshots
    // captured at finish time (by value). The bare-id form for back-compat is
    // derived by the EngineCore wrapper.
    std::vector<FinishedRequestInfo> drain_finished();

    // The spec slot request `req_id` holds while it is RUNNING, else -1
    // (unknown, waiting, preempted, FINISHING or finished). The serve loop
    // marks an EOS cut's rollback only for a request still running on the slot
    // its cut row used (ServeLoop::mark_surviving_cuts_).
    int32_t live_spec_slot(uint64_t req_id) const;

    // Model-agnostic C++ n-gram speculative proposer + online adaptive-K
    // governor (Track C PR 1). Off by default (nullptr): every existing path
    // stays bit-identical. Call at startup or between steps. Mutually exclusive
    // with set_spec_overlap_ok(true) (host drafting requires confirmed tokens;
    // throws std::logic_error if spec_overlap_ok_ is true).
    void enable_ngram_proposer(const NgramProposerConfig& cfg);
    void disable_ngram_proposer();
    bool ngram_proposer_enabled() const { return spec_proposer_ != nullptr; }
    NgramSuffixProposer* spec_proposer() { return spec_proposer_.get(); }
    const NgramSuffixProposer* spec_proposer() const { return spec_proposer_.get(); }
    SpecBudgetGovernor* spec_governor() { return spec_governor_.get(); }
    const SpecBudgetGovernor* spec_governor() const { return spec_governor_.get(); }
    void observe_spec_accepts(const int32_t* pos_drafted,
                              const int32_t* pos_accepted, int32_t k_len) {
        if (spec_governor_)
            spec_governor_->observe_accepts(pos_drafted, pos_accepted, k_len);
    }
    void observe_spec_step_time(int32_t num_decodes, int32_t num_decode_tokens,
                                double step_ms) {
        if (spec_governor_)
            spec_governor_->observe_step_time(num_decodes, num_decode_tokens, step_ms);
    }

private:
    int32_t preempt_lowest_priority(int32_t current_i);
    // Request priority: preempts running_[run_pos] back to the
    // waiting queue (recompute), the one path both preemptions share.
    void preempt_running_at_(int32_t run_pos);
    // Arrival preemption: while the head of a classed waiting queue cannot be
    // admitted for lack of rows, for the fit cap's refusal (fit_cap_over_ on
    // the running set's projected need), or for free KV blocks (the blocks
    // its first chunk takes from the pool: host-tier hits and unheld cached
    // hits count, GPU hits a request holds do not), preempt the running request
    // with the largest client_priority (latest arrival on ties) whose value is
    // larger than the head's. Never one of equal or smaller value. Runs before
    // Phase 1, so no victim is in this step's batch. Returns the count.
    int32_t arrival_preempt_();
    // Blocks the waiting head's first chunk takes from the free pool (see
    // arrival_preempt_). Leaves the head's leading GPU hit blocks in
    // cache_probe_scratch_[0, *gpu_run).
    int64_t head_chunk_need_(const RequestState& head, int32_t* gpu_run);
    // True when preempting running requests of a larger class than
    // `head_class`, in the order arrival_preempt_ takes them (after every
    // stay pin and LPM hold the head may drop), can make the head admissible
    // on rows, request slots, the fit cap and free blocks. arrival_preempt_
    // preempts nothing when this is false: a victim would lose its KV and
    // the head would still wait (#1090 review of #1084). It is called before
    // the first pin or hold is dropped, so it drops none of those either.
    bool arrival_preempt_can_admit_(int32_t head_idx, int32_t head_class);
    RequestView make_view(const RequestState& req) const;

    // Speculative state slots (see RequestState::spec_slot). The model sizes
    // that state by max_num_seqs, while a request's index in requests_ grows
    // with the waiting queue, so the index cannot address it. A drafting
    // request takes a slot when it starts RUNNING and gives it back when it
    // stops (finish, abort, preemption). A resumed request re-prefills, which
    // reseeds its state, so it may come back in a different slot.
    //
    // Phase 2 admits at most as many requests as there are free slots while
    // any live request drafts; with none drafting (K == 0) it is no limit, and
    // the schedule is unchanged. With mixed K the cap also holds back a
    // non-drafting arrival while every slot is taken, and never admits a
    // drafting one without a slot.
    //
    // set_spec_slot_every_request(true): every GENERATE request takes a slot,
    // also one with K == 0, so the cap holds at all times. A server whose
    // model drafts (MTP) sets it: the model keys its draft state by the row's
    // slot for every decode row, and a row with no slot (-1) would read and
    // write the state of another request (`V4ForCausalLM._need_spec_slots`).
    // A K == 0 request there holds its own slot; the model writes drafts to it
    // and no verify row ever reads them.
    int32_t spec_admit_cap_() const {
        return (num_spec_requests_ > 0 || spec_slot_every_request_)
                   ? static_cast<int32_t>(free_spec_slots_.size())
                   : std::numeric_limits<int32_t>::max();
    }
    void take_spec_slot_(RequestState& req);
    void release_spec_slot_(RequestState& req);

    // commit_scheduled for one row of a drafting request with
    // set_spec_overlap_ok on. The other helpers of that accounting
    // (tracks_frames, row_ahead, pop_in_flight, marks_frame) are free functions
    // with internal linkage in scheduler_core.cpp: the compiler may inline
    // them, and a call that stays is a direct one. A member defined there
    // would be exported from libtnd_paged_core.so and called through the PLT
    // once per request per step.
    void commit_tracked_row_(int32_t j, int32_t req_idx, RequestState& req);
    // schedule()'s body; see scheduler_core.cpp.
    template <bool kTrackFrames>
    const ScheduleResult& schedule_impl_();
    // update_from_output's per-row loop; see scheduler_core.cpp.
    template <bool kTrackFrames>
    bool fold_rows_(const ModelOutput& output, int64_t now_ns);
    // Whether a drafting request can have its rows tracked this call: overlap
    // mode with set_spec_overlap_ok on. Read once per loop by the callers.
    bool frames_on_() const { return overlap_mode_ && spec_overlap_ok_; }

    // A waiting request may be admitted at all: the queue is not empty and,
    // with request slots on, a slot is free (schedule()'s can_admit, and
    // waiting_head_admissible).
    bool can_admit_waiting_() const {
        return (!waiting_.empty() || !restored_ready_.empty()) &&
               !(request_slots_ && free_slots_.empty());
    }
    // The fit cap's refusal: blocks already promised (`others`) plus this
    // request's need overflow the pool. Nothing promised admits anything: a
    // request too big for the pool alone runs when nothing else does. Phase 2
    // and waiting_head_admissible share it.
    static bool fit_cap_over_(int64_t others, int64_t need, int64_t pool) {
        return others > 0 && others + need > pool;
    }
    // Fit cap bookkeeping (see set_fit_cap).
    int32_t need_blocks_(const RequestState& req) const;
    void fit_admit_(RequestState& req) {
        req.fit_need_blocks = need_blocks_(req);
        running_need_blocks_ += req.fit_need_blocks;
    }
    // Raise req's reservation to the blocks it holds now (no-op if already
    // at least that). Called after its blocks are extended.
    void fit_grow_(int32_t req_idx, RequestState& req) {
        int32_t held = 0;
        block_mgr_.get_request_blocks(req_idx, &held);
        if (held > req.fit_need_blocks) {
            running_need_blocks_ += held - req.fit_need_blocks;
            req.fit_need_blocks = held;
        }
    }
    void fit_observe_finish_(const RequestState& req) {
        const double n = double(req.num_output_tokens);
        fit_out_ema_ = fit_out_finishes_ == 0
            ? n : fit_out_ema_ + kFitOutEmaWeight * (n - fit_out_ema_);
        ++fit_out_finishes_;
    }
    void fit_release_(RequestState& req) {
        running_need_blocks_ -= req.fit_need_blocks;
        req.fit_need_blocks = 0;
    }
    // LPM hold bookkeeping (see set_lpm_hold). release_hold_ drops one
    // request's hold. release_worst_hold_ drops the hold of the holder ranked
    // last in waiting_, other than `except`; false when there is none.
    void release_hold_(int32_t req_idx);
    bool release_worst_hold_(int32_t except);
    // Fit cap linger bookkeeping (see set_fit_cap_linger_steps).
    void linger_add_(int32_t req_idx, const RequestState& req);
    void linger_expire_();
    // Ends every reservation keyed by one of ids[0..n); returns their blocks.
    // dry_run counts without ending them.
    int64_t linger_match_(const int32_t* ids, int32_t n, bool dry_run);

    // Stay set bookkeeping (see set_kv_stay_set).
    struct StayMember {
        std::vector<int32_t> blocks;  // the pin; empty while a turn runs
        int64_t joined = 0;           // step it joined the set
        int32_t queued = 0;           // its requests waiting now
        int64_t queued_at = -1;       // step its oldest waiting turn was queued; -1 = none
        uint32_t gen = 0;             // bumped at every pin, for the idle FIFO
    };
    bool stay_active_() const {
        return stay_on_ && enable_caching_ && fit_cap_ &&
               seat_order() == SeatOrder::kStaySet;
    }
    // Once per step, before admission: counts the steps seat_order() is kArrival and its flips
    // (StaySetStats), then sync_seat_order_() lets go of the stay pins and LPM holds.
    void seat_order_step_();
    bool arrival_in_force_ = false;      // the decision the last step took
    int64_t arrival_order_steps_ = 0;
    int64_t arrival_order_flips_ = 0;
    // Overfull: KvDemand's demand plus the waiting first-turn prompts exceed
    // the pool, so not every returning conversation can stay cached.
    bool stay_overfull_() const {
        const int64_t pool = kv_pool_tokens();
        return pool > 0 && demand_last_.tokens + stay_waiting_tokens_ > pool;
    }
    // The k of stay_bound_steps(): set_kv_stay_rounds when > 0; else
    // kStayHostTierRounds while the host tier is on and the pool is overfull;
    // else 0 (no bound).
    double stay_rounds_in_force_() const;
    // A member whose turn waits gets one marker: the step it was queued.
    static void stay_mark_queued_(StayMember& m, int64_t now) {
        if (m.queued++ == 0)
            m.queued_at = now;
    }
    static void stay_unmark_queued_(StayMember& m) {
        if (m.queued > 0 && --m.queued == 0)
            m.queued_at = -1;
    }
    // Pins req's cached blocks for its conversation; true when it did.
    bool stay_pin_(int32_t req_idx, const RequestState& req, int32_t released_need);
    void stay_unpin_(StayMember& m);
    // Drops the pin of conversation `conv`, which leaves the set. Its blocks
    // are first listed for a copy to the host tier (BlockManager::
    // host_spill_conversation; nothing with the tier off), while they are
    // still pinned and so cannot have been evicted.
    void stay_drop_(int32_t conv);
    // The host-tier copy of a conversation the set lets go at a turn
    // boundary (rotation, pressure, idle expiry, a finish not re-pinned).
    void stay_spill_(const int32_t* ids, int32_t n) {
        if (n > 0 && block_mgr_.host_tier_enabled())
            stay_spilled_blocks_ += block_mgr_.host_spill_conversation(ids, n);
    }
    int64_t stay_spilled_blocks_ = 0;
    BlockManager::KvReassign kv_reassign_;  // see kv_reassign()
    // Drops one pin other than `except`'s. False when there is none.
    // A member with no turn waiting goes first (the earliest joined).
    // Among members whose turn waits, the order depends on the pool:
    //   - overfull (stay_overfull_): the member whose turn was queued last
    //     (largest queued_at, then the latest joined). Under a closed loop
    //     with zero think time every member has a turn waiting; the earliest
    //     joined one is nearest to admission and the worst victim.
    //   - otherwise: the earliest joined, as before.
    // min_turns > 0 (rotation with set_kv_stay_min_turns): only members whose
    // conversation has had at least that many turns can go, the one with the
    // most turns first (idle members still first).
    bool stay_drop_victim_(int32_t except, double min_turns = 0.0);
    double stay_min_turns_ = 0.0;  // see set_kv_stay_min_turns
    // Service order (set_kv_stay_service_order). In force: the stay set and
    // fair admission on, the host tier on and spilling (the spill gate open,
    // BlockManager::host_spill_open): a conversation that gives its room then
    // comes back by a restore, not by a recompute of its whole prompt.
    bool stay_service_active_() const {
        return stay_service_on_ && stay_active_() && fair_active_() &&
               block_mgr_.host_tier_enabled() && block_mgr_.host_spill_open();
    }
    // The most turns served by a conversation that holds room now: a pinned
    // member or a running request. -1 when none. O(members + running).
    int32_t stay_max_served_() const;
    // A request of conversation `conv` lags by this rule when max_served >
    // served_of(conv); returns served_of(conv) + 1 then (the least turns a
    // conversation must have served to give it room), else 0.
    int32_t stay_service_lead_(int32_t conv, int32_t max_served) const {
        if (conv < 0 || max_served < 0)
            return 0;
        const int32_t s = demand_.served_of(conv);
        return max_served > s ? s + 1 : 0;
    }
    // Drops the pin of one conversation other than `except` that has served
    // at least `min_served` turns: an idle member first, then the most
    // served, then the earliest joined. False when there is none.
    bool stay_drop_ahead_(int32_t except, int32_t min_served);
    bool stay_service_on_ = true;
    bool stay_pin_pass_on_ = true;
    // With stay_rotate_deficit_ > 0 set by a lagging head: only a finish of a
    // conversation that has served at least this many turns gives its room.
    // 0 = any (a due head).
    int32_t stay_rotate_min_served_ = 0;
    int64_t stay_lag_admissions_ = 0;
    int64_t stay_lag_rotations_ = 0;
    int64_t stay_lag_skips_ = 0;
    int64_t stay_pin_passes_ = 0;
    // Pin pass scratch: (queue key, request index) of the waiting requests
    // whose conversation holds a pin, in queue order, and the next to try.
    std::vector<std::pair<double, int32_t>> pin_pass_list_;
    size_t pin_pass_at_ = 0;
    void stay_expire_();
    // Releases stay pins (spilling to host first) and LPM holds, and restores
    // waiting_ priorities to arrival order when seat_order() is kArrival.
    void sync_seat_order_();
    const StayMember* stay_find_(int32_t conv) const {
        auto it = stay_.find(conv);
        return it == stay_.end() ? nullptr : &it->second;
    }

    BlockManager& block_mgr_;
    SchedulerPolicy policy_;

    // Request storage
    std::vector<RequestState> requests_;
    absl::flat_hash_map<uint64_t, int32_t> req_id_to_idx_;

    // Free indices in requests_ vector for reuse
    std::vector<int32_t> free_indices_;
    // Free speculative state slots, the lowest on top (see take_spec_slot_).
    std::vector<int32_t> free_spec_slots_;

    // See set_request_slots. Off = no slot is taken.
    bool request_slots_ = false;
    // Free request slots (RequestState::slot), a stack that hands out the
    // lowest slot first on a fresh scheduler. Holds 0..max_num_seqs-1 minus
    // the slots of admitted requests.
    std::vector<int32_t> free_slots_;
    // Return req's slot to free_slots_, if it holds one.
    void release_slot_(RequestState& req);
    // State checkpoints: copy each scheduled row's pending restore plane into
    // result_.restore_plane, once, and attach the save planes
    // (result_.save_plane). schedule_impl_ calls it after the last row is final
    // (apply_decode_hold_) and before the host tier's copy lists are handed over,
    // so a spill that a save's take_plane causes rides in the same step's
    // lists, ahead of the save (HostTierCopies rule 7).
    void hand_restore_planes_();
    // Scratch of hand_restore_planes_: the rows given a save plane this call.
    std::vector<int32_t> save_rows_;
  public:
    // State checkpoints: the size of a prompt row that starts at `start` and
    // would finish its prompt with `num_new` tokens, cut so it ends on the
    // last block edge before the prompt's end. The tail (fewer than
    // block_size tokens) runs in the next step, whose row starts on that edge,
    // so hand_restore_planes_ saves the state there. Without the cut a prompt
    // whose end is not on an edge leaves its last checkpoint at its last
    // chunk edge: with 8,192-token chunks the next turn's hit lost up to
    // 8,191 tokens. Returns `num_new` unchanged when checkpoints are off, the
    // row already ends on an edge, or either the cut row or the tail would
    // hold fewer than 2 tokens. Cost: a prompt whose end is not on an edge
    // takes one more step to its first token (UNMEASURED, PLAN.md G6). Static
    // and pure, so a test can call it without a scheduler.
    //
    // `tail`: the last `tail` tokens of the prompt are ones the conversation's
    // next turn does not repeat (turn_tail_tokens()), so the cut goes to the
    // last block edge at or before num_prompt - tail. A row already on an edge
    // is cut too when its last block holds tail tokens. tail = 0 is the cut
    // above.
    static int32_t cut_to_save_edge(int32_t start, int32_t num_new,
                                    int32_t block_size, bool checkpoints_on,
                                    int32_t tail = 0);
    // State checkpoints: the turn tail, the number of tokens at the end of a
    // prompt that the next turn of the same conversation renders differently.
    // A chat template appends a generation prompt (Qwen3.6:
    // "<|im_start|>assistant\n<think>\n"); the next turn re-renders that
    // assistant turn without it, so a checkpoint inside those tokens is never
    // hit. and
    // (Qwen3.6-35B-A3B, c32): 48 of 48 second turns whose
    // first prompt had p mod 16 >= 4 hit at p rounded down to 16, and 15 of 15
    // with p mod 16 <= 3 hit nothing (slots 4, 6, 11, 22, 28: p = 11473,
    // 12323, 11587, 13984, 13442).
    // Measured, not set: the tokens a conversation's next prompt drops from
    // the end of its previous one (measure_turn_tail_), under one block, so a
    // wrong value costs at most one block of recompute per turn. 0 until a
    // second turn was seen, and with checkpoints off.
    int32_t turn_tail_tokens() const { return turn_tail_; }
  private:
    // turn_tail_tokens(): the measured value, and the ends of recent prompts
    // (each prompt's length and its last 2 * block_size_ tokens) that a next
    // turn is compared with. One entry per request row (max_num_seqs_), so a
    // conversation's next turn finds its previous prompt under concurrency.
    struct TurnRef { int32_t len = 0; std::vector<int32_t> end; };
    int32_t turn_tail_ = 0;
    std::vector<TurnRef> turn_refs_;
    size_t turn_ref_next_ = 0;
    void measure_turn_tail_(const int32_t* tokens, int32_t n);
    // The turn-end save edge of a prompt of n tokens: the last block edge at
    // or before n - tail (the request's own RequestState::turn_tail).
    int32_t turn_end_edge_(int32_t n, int32_t tail) const {
        const int32_t e = std::max(0, n - tail);
        return e / block_size_ * block_size_;
    }

    // Queues (store indices into requests_)
    std::vector<int32_t> running_;
    IndexedPriorityQueue waiting_;
    std::vector<FinishedRequestInfo> finished_;

    // Pre-allocated result
    ScheduleResult result_;

    // Scratch buffers
    std::vector<int32_t> block_scratch_;
    std::vector<int32_t> cache_probe_scratch_;
    // arrival_preempt_can_admit_: per-block references the simulated release
    // drops, and the blocks it touched (reset after each call).
    std::vector<int32_t> preempt_drop_scratch_;
    std::vector<int32_t> preempt_touched_scratch_;
    std::vector<int32_t> preempt_order_scratch_;
    std::vector<int32_t> still_running_scratch_;
    std::vector<int32_t> waiting_indices_scratch_;
    std::vector<RequestView> preemption_views_scratch_;

    // Config
    int32_t max_batched_tokens_;
    // Chunked prefill: per-STEP budget for prefill-class tokens (0 = off).
    // Bounds the SUM of prompt/replay tokens across all rows in one step so a
    // mixed step stays decode-sized; a per-row cap alone lets Phase 2 admit
    // many chunked rows and rebuild the monolithic step (measured CP512:
    // 18 rows x <=512 = 6.5k prefill tokens, 194 ms MIXED — unchanged).
    int32_t prefill_step_budget_ = 0;
    // Memory cap on prefill rows per step (see set_prefill_memory_cap). 0 = off.
    int32_t prefill_memory_cap_ = 0;
    // The prompt budget per step from the memory the KV pool leaves (above).
    PromptMemoryBudget prompt_mem_;
    PromptMemoryBudget::Decision prompt_mem_last_;
    // Prompt-row cap after a forward out-of-memory (set_oom_prefill_cap). 0 = off.
    int32_t oom_prefill_cap_ = 0;
    // This rank's own memory bound on prompt rows, as the last schedule()
    // applied it (prompt_rows_bound); 0 = none.
    int32_t prompt_rows_bound_ = 0;
    // The EP group's smallest bound (set_group_prompt_cap); 0 = none.
    int32_t group_prompt_cap_ = 0;
    // One rank of an EP convoy (set_ep_convoy): fair admission off.
    bool ep_convoy_ = false;
    // Prompt-row caps by context depth (see learn_prefill_depth_cap). Empty = off.
    std::vector<PrefillDepthCap> prefill_depth_caps_;
    // Whole-row prefill (see set_atomic_prefill). Off = today's behaviour.
    bool atomic_prefill_ = false;
    // Prefill-admission cap (see set_max_prefill_seqs). 0 = off.
    int32_t max_prefill_seqs_ = 0;
    // Chunk buckets, ascending (see set_prefill_chunk_buckets). Empty = off.
    std::vector<int32_t> prefill_chunk_buckets_;
    // L2 step-time target in ms (see set_prefill_itl_target_ms). 0 = off.
    double prefill_itl_target_ms_ = 0.0;
    // Steps in which the depth-aware cap shortened or held a prompt row.
    int64_t prefill_time_capped_steps_ = 0;
    // Auto-config's derived ITL target (see set_prefill_itl_auto): on/off,
    // steps it was in force, and its value and decode rows on the last one.
    bool prefill_itl_auto_ = false;
    int64_t prefill_itl_auto_steps_ = 0;
    double prefill_itl_auto_last_ms_ = 0.0;
    int32_t prefill_itl_auto_last_rows_ = 0;
    // L2 step-time model, fed by observe_prefill_step.
    PrefillBudgetModel prefill_budget_model_;
    int32_t max_num_seqs_;
    int32_t block_size_;
    bool enable_caching_;
    bool lpm_scheduling_ = false;
    // Score gate (see set_score_gate). Off = today's behaviour.
    bool score_gate_ = false;
    int32_t score_gate_max_wait_ = 0;
    double score_gate_protect_ = 1.0;
    int64_t score_gate_holds_ = 0;
    std::vector<uint8_t> gate_held_scratch_;  // per request index: held this step
    // Admission (see set_fit_cap, set_lpm_age_steps, set_lpm_hold).
    KvDemand demand_;
    KvDemand::Stats demand_last_;
    KvDemand::Stats demand_warn_stats_;
    bool demand_warned_ = false;
    bool demand_warn_pending_ = false;
    struct HostArm {
        int32_t slots = 0, max_spill = 0, planes = -1, max_plane_spill = -1;
    };
    HostArm host_arm_;
    bool host_armed_pending_ = false;
    KvDemand::Stats host_armed_stats_;
    void demand_check_();
    // KvDemand::on_end for a request leaving the scheduler: `finished` (it
    // computed its prompt) or aborted (its key block may never have reached
    // the GPU). No-op for a request with no conversation.
    void demand_end_(const RequestState& req, bool finished);
    // Spill gate (see set_host_spill_gate).
    bool spill_gate_on_ = false;
    bool spill_gate_changed_ = false;
    double spill_gate_rec_us_ = 0.0;  // the last R from a ready step-time fit
    SpillGateStats spill_gate_;
    void spill_gate_update_();
    bool fit_cap_ = false;
    int64_t running_need_blocks_ = 0;
    int64_t fit_cap_refusals_ = 0;
    int64_t draft_reserve_estimate_tokens_ = 0;
    bool fit_observed_output_ = true;
    double fit_out_ema_ = 0.0;
    int64_t fit_out_finishes_ = 0;
    int32_t lpm_age_steps_ = 0;
    bool lpm_hold_ = false;
    std::vector<int32_t> lpm_holders_;  // request indices with lpm_hold set
    int64_t held_blocks_total_ = 0;     // sum of held_blocks over lpm_holders_
    bool lpm_dirty_ = false;            // Phase 1.5 reordered waiting_ since last arrival sync
    int32_t fit_cap_linger_steps_ = 0;
    struct Linger {
        int64_t expire;  // the clock value at which it ends
        int32_t blocks;
    };
    // Key: the finished request's last cached block.
    absl::flat_hash_map<int32_t, Linger> linger_by_block_;
    std::deque<std::pair<int64_t, int32_t>> linger_fifo_;  // (expire, key), oldest first
    int64_t linger_blocks_total_ = 0;
    int64_t lpm_holds_taken_ = 0;
    int64_t lpm_holds_yielded_ = 0;
    int64_t lpm_reorders_ = 0;
    // Stay set (see set_kv_stay_set).
    bool stay_on_ = false;
    bool host_arrival_on_ = true;
    absl::flat_hash_map<int32_t, StayMember> stay_;  // key: KvDemand conversation id
    int64_t stay_pinned_blocks_ = 0;
    int32_t stay_pinned_ = 0;
    std::deque<std::tuple<int64_t, int32_t, uint32_t>> stay_idle_fifo_;  // (expire, conv, gen)
    // Blocks a due head still lacks after every pin was dropped (Phase 2);
    // finishing members are not pinned until their released need covers it.
    int64_t stay_rotate_deficit_ = 0;
    // First-turn prompt tokens waiting (not yet in KvDemand's demand), and
    // their requests; summed by the Phase 1.5 loop, used by the next step's
    // stay_bound_steps().
    int64_t stay_waiting_tokens_ = 0;
    int32_t stay_waiting_convs_ = 0;
    bool stay_notice_pending_ = false;
    bool stay_noticed_ = false;
    int64_t stay_rotations_ = 0;
    int64_t stay_rotation_skips_ = 0;
    int64_t stay_expired_ = 0;
    int64_t stay_pressure_ = 0;
    double stay_think_ema_ = -1.0;   // reply -> next turn, steps (see set_kv_stay_set)
    double stay_rounds_ = 0.0;       // see set_kv_stay_rounds
    double stay_wait_factor_ = 0.0;  // see set_kv_stay_wait_factor (off by default)
    double stay_miss_wait_ema_ = -1.0;  // W of set_kv_stay_wait_factor; -1 = no sample
    // c in force: 0 while a k is in force or --lpm-age-steps replaces B.
    double stay_wait_factor_in_force_() const {
        return lpm_age_steps_ > 0 || stay_rounds_in_force_() > 0.0 ? 0.0
                                                                   : std::max(0.0, stay_wait_factor_);
    }
    int64_t stay_idle_steps_() const {
        return std::max<int64_t>(kStayMinIdleSteps,
                                 stay_think_ema_ > 0.0
                                     ? static_cast<int64_t>(std::ceil(4.0 * stay_think_ema_))
                                     : 0);
    }
    double stay_service_ema_ = 0.0;  // first admission -> finish, steps
    int64_t stay_services_ = 0;
    // Fair admission (see set_kv_fair_admission).
    bool fair_on_ = true;
    bool fair_ep_on_ = false;  // see set_kv_fair_admission_ep
    bool fit_pass_refused_ = false;  // see set_fit_cap_pass_refused
    bool fair_active_() const {
        return fair_on_ && lpm_scheduling_ && enable_caching_ &&
               (!ep_convoy_ || fair_ep_on_) &&
               seat_order() == SeatOrder::kStaySet;
    }
    double fair_session_turns_ema_ = -1.0;  // L; -1 = no session ended yet
    // Fair share bound (set_kv_fair_share_slack): the slack, and the steps
    // between two finishes (EMA, weight 1/16; -1 = no sample) with the step
    // of the last finish (-1 = the engine idled since).
    double fair_share_slack_ = -1.0;   // < 0: derived (K x S / sqrt(rho))
    double fair_share_turns_ = kFairShareTurns;
    bool fair_share_floor_ = false;
    double fair_finish_gap_ema_ = -1.0;
    int64_t fair_last_finish_step_ = -1;
    // Steps for every conversation in play to get one turn at the measured
    // finish rate: conversations x gap.
    int64_t fair_share_steps_() const;
    int32_t fair_share_convs_() const;
    // m: the conversations the pool holds. B of the fair share, in steps
    // (before the refill floor), for that m.
    double fair_share_resident_(int64_t pool, int64_t demand) const;
    double fair_share_bound_(double m) const;
    bool fair_share_in_force_() const;
    bool fair_share_off_() const { return fair_share_slack_ == 0.0; }
    int64_t fair_first_turn_fcfs_ = 0;
    int64_t fair_due_admissions_ = 0;
    // Request priority: running requests preempted by a waiting
    // request of a smaller priority value (arrival_preempt_).
    int64_t arrival_preemptions_ = 0;
    int64_t fair_fit_cap_skips_ = 0;
    int64_t fair_deadline_dues_ = 0;
    // A2 no head-of-line stop: a refused head stops the queue again once it
    // has waited one service time (stay_service_ema_, first admission to
    // finish): by then the running set it was refused by has turned over.
    // The 1 x is UNMEASURED; the replay's burst shapes are where to vary it.
    // No sample yet (nothing finished): passing is allowed.
    bool fit_head_waited_(int64_t waited) const {
        return stay_services_ > 0 && double(waited) >= std::max(1.0, stay_service_ema_);
    }
    // How many refused requests Phase 2 may pass over in one step: the free
    // room under the fit cap (blocks) divided by the smallest need among the
    // other waiting requests, i.e. the most requests that could still fit.
    // O(waiting), once per step, only after a refusal.
    int64_t fit_lookahead_(int64_t room, int32_t head_idx) const;
    // Measured wall time of one scheduler step (EMA, weight 1/16, of the
    // gap between two schedule() calls that each scheduled work), for the
    // deadline rule (deadline_due_). 0 = no sample.
    int64_t step_ns_ema_ = 0;
    int64_t last_sched_ns_ = 0;
    bool last_sched_ran_ = false;
    // A waiting request whose client stated a deadline (RequestState::
    // deadline_ms) is due once the time left before it is no more than
    // the steps a due head still waits: 1 + the mean steps between two
    // finishes of the running set (service EMA / running rows), at the
    // measured step time.
    bool deadline_due_(const RequestState& req, int64_t now_ns) const;
    bool overlap_mode_ = false;  // #3 P2: num_computed advances at schedule (commit) time
    bool spec_overlap_ok_ = false;  // see set_spec_overlap_ok
    bool pad_decode_rows_ = false;  // see set_pad_decode_rows
    bool spec_slot_every_request_ = false;  // see set_spec_slot_every_request
    bool short_reservation_for_test_ = false;  // see set_short_reservation_for_test
    // max_blocks_per_seq * block_size: the longest a request may grow. A row
    // scheduled ahead never reserves past it.
    int32_t seq_capacity_ = 0;
    bool hold_admission_ = false;  // EP aligned admission: skip Phase 1.5/2 while held
    // A3.1 deferred retirement: live FINISHING count + dead-frame drop counter.
    int32_t num_finishing_ = 0;
    int64_t stale_frames_dropped_ = 0;
    // Counts update_from_output calls, from 1. See RequestState::advanced_in_fold.
    int64_t fold_seq_ = 0;
    // Frees blocks + recycles the slot of a FINISHING request whose last
    // in-flight placeholder just drained. finished_ was already recorded at the
    // FINISHING transition — retirement is silent.
    void retire_finishing_(int32_t req_idx);
    // True when a request preempted at `resume_target` tokens can never run
    // again: the replay plus one new token needs more blocks than the pool has.
    bool outgrew_pool_(int32_t resume_target) const;
    // Ends a just-preempted (WAITING) request that outgrew the pool: records
    // its finish with pool_limit set, then drops it as abort_request does.
    void end_out_of_pool_(int32_t req_idx);
    // Two pieces of update_from_output's synchronous path. Both read result_
    // as the schedule being folded, so neither may run in overlap mode, where
    // result_ already holds the next schedule: a row still owned by the
    // request it was scheduled for; the pre-output advance loop.
    bool scheduled_row_is_live_(int32_t j) const;
    void advance_scheduled_rows_(bool spec_ragged);
    // Retires the EMBED requests whose prefill this fold completed. Reads
    // result_ too. Returns whether any request finished.
    bool retire_finished_embeds_(int64_t now_ns);
    // The prefix-cache registration of the blocks num_computed now covers.
    // Shared by update_from_output and commit_scheduled.
    void register_computed_blocks_(int32_t req_idx, RequestState& req);
    // L1-A phase-decoupled scheduling. phase_decouple_ off => bit-identical to
    // the co-batching baseline. prefill_stride_ defaults to INT32_MAX so that an
    // enable() that forgets to pass a stride degrades to strict separation rather
    // than silently co-batching; serve_loop wiring picks a finite default.
    bool    phase_decouple_      = false;
    int32_t prefill_stride_      = std::numeric_limits<int32_t>::max();
    int32_t steps_since_prefill_ = 0;
    // Cold-burst decode hold (set_decode_gap_bound_ms); bound_ns 0 = off.
    DecodeHold decode_hold_;
    std::function<int64_t()> clock_;
    // The clock RequestState::arrival_time_ns is stamped with (add_request),
    // which set_clock does not replace: the deadline rule compares the two.
    static int64_t steady_ns_() {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    }
    int64_t now_ns_() const {
        if (clock_)
            return clock_();
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    }
    // End of schedule(): drop the decode rows from result_ when DecodeHold says
    // they wait. Inert with the hold off.
    void apply_decode_hold_();
    // #7 spec-decode: count of live requests with num_spec_tokens > 0. Used to
    // assert overlap_mode_ == false when spec-decode is active, unless
    // set_spec_overlap_ok(true). 0 keeps the assert inert.
    int32_t num_spec_requests_ = 0;
    // Default FCFS priority (add_request): the arrival ordinal, 1, 2, ...
    int64_t arrival_seq_ = 0;
    // Live requests that hold a grammar (RequestState::grammar_state). While it
    // is above 0 and overlap mode is on, schedule() keeps a grammar request
    // with a token in flight out of the step, so its token mask is never one
    // token stale. 0 (no structured-output request) leaves schedule() as it was.
    int32_t num_grammar_requests_ = 0;
    // Drop a request's grammar and its count. Called where the request can no
    // longer be assembled (finish, abort) and before its slot is reused.
    void drop_grammar_(RequestState& req) {
        if (!req.grammar_state) return;
        req.grammar_state.reset();
        if (num_grammar_requests_ > 0) --num_grammar_requests_;
    }
    // Depth-one overlap: count of requests skipped because they already had an
    // in-flight decode step (num_output_placeholders > 0). 0 on sync path.
    int32_t num_in_flight_skipped_ = 0;
    // See num_owed_after_waits().
    int64_t num_owed_after_waits_ = 0;
    // See num_eos_floor_waits().
    int64_t num_eos_floor_waits_ = 0;

    // Async detached host-tier restore-ahead state.
    struct RestoringEntry {
        int32_t req_idx = -1;
        int32_t reserved_blocks = 0;
        PendingRestoreJob job;
    };
    struct RestoredReadyEntry {
        int32_t req_idx = -1;
        int32_t reserved_blocks = 0;
    };
    bool host_restore_ahead_ = false;
    int32_t max_restoring_reqs_ = 0;
    int32_t max_restoring_blocks_ = 0;
    int32_t restoring_blocks_ = 0;
    int32_t num_restoring_aborted_ = 0;
    std::unordered_map<uint64_t, RestoringEntry> restoring_jobs_;
    std::deque<RestoredReadyEntry> restored_ready_;
    std::vector<PendingRestoreJob> pending_restores_;

    // Optional C++ n-gram speculative proposer & online adaptive-K governor
    // (off / nullptr by default).
    std::unique_ptr<NgramSuffixProposer> spec_proposer_;
    std::unique_ptr<SpecBudgetGovernor> spec_governor_;
};

} // namespace tnd
