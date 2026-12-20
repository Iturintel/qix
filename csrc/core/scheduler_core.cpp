#include <cmath>
#include "csrc/core/scheduler_core.h"
#include "csrc/sampling/grammar_state.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>

#include "csrc/core/prefix_hash_map.h"

namespace tnd {

namespace {
// A3.3 anti-livelock grace: chunk-sized re-prefill steps a (re-)admitted
// request is guaranteed before it becomes an eligible preemption victim
// again. 2 steps clears at least one full block boundary of real progress
// even at the smallest chunk sizes, without meaningfully softening the
// preemption policy under ordinary (non-pathological) contention.
constexpr int32_t kPreemptGraceSteps = 2;

// `cut`: the largest bucket <= n
// or 0 when every bucket is larger. buckets is sorted ascending.
int32_t largest_bucket_at_most(const std::vector<int32_t> &buckets,
                               int32_t n) {
  const auto it = std::upper_bound(buckets.begin(), buckets.end(), n);
  return it == buckets.begin() ? 0 : *(it - 1);
}

// Draft slots a running row carries this step: num_spec_tokens (K) or 0.
// A verify row feeds the last real token, the one sampled last step, and
// then K drafts. Only a row that starts at that token can carry drafts, so
// the row must owe exactly one token AND start at or past the emit boundary
// (num_computed >= emit_boundary: the prompt end, or a resumed request's
// target). Every other row gets no draft slots:
//   - a prompt chunk, the final one included. Its last real token is a
//     prompt token; K extra slots would run past the prompt, hold stale
//     data, and move the sample index onto them.
//   - a preempt/resume replay row that owes more than one token. Its last
//     slot must be the last real token, which the forward samples from; no
//     consumer reads drafts after a multi-token replay.
//   - a replay row that starts one token short of the resume target. It owes
//     one token, and runs as a plain 1-token row. As a verify row it would
//     reach the fold gate still below the target (a verify row advances
//     only after the gate) and lose every token it kept.
// With K == 0 this returns 0 for every row.
//
// `owed` is normally owed_tokens(req). Behind a frame in flight it is the
// count the request will owe once that frame folds (owed_after, see
// row_ahead below).
int32_t owed_tokens(const RequestState &req) {
  return req.num_prompt_tokens + req.num_output_tokens -
         req.num_computed_tokens;
}

// The position a row must reach for the token it samples to be real: the end
// of the prompt, or, for a resumed request, the end of prompt + output at its
// last preemption (RequestState::resume_target). A request never preempted
// has resume_target 0, so its boundary is the bare prompt, as before the
// resume fix (docs/scheduler/STATUS.md, 2026-11-13). Every row of a resumed
// request that ends short of the target only rebuilds KV: it emits nothing,
// carries no drafts, and its fold appends nothing.
int32_t emit_boundary(const RequestState &req) {
  return std::max(req.num_prompt_tokens, req.resume_target);
}

// Whether a row of `num_new` tokens from num_computed samples a real token.
uint8_t row_emits(const RequestState &req, int32_t num_new) {
  return req.num_computed_tokens + num_new >= emit_boundary(req) ? 1 : 0;
}

int32_t draft_slots(const RequestState &req, int32_t owed) {
  // A resumed request at target - 1 owes one token but has no draft yet: it
  // runs a plain 1-token row, and its first verify row starts at the target.
  const bool generating = req.num_computed_tokens >= emit_boundary(req);
  return (generating && owed == 1) ? req.num_spec_tokens : 0;
}

int32_t draft_slots(const RequestState &req) {
  return draft_slots(req, owed_tokens(req));
}

// A verify row is scheduled whole or cut to its confirmed tokens, never in
// between. The verify path in Python and the accept rule take a row with
// drafts to carry all K of them; a budget cut that left 0 < spec_k < K
// (possible for K > 1 only) would give them a row of the wrong shape. So a
// row that cannot fit all its drafts runs as a plain row of `owed` tokens
// (1 for a verify row) and drafts again next step. Rows without draft
// slots, and K == 0, pass unchanged.
int32_t whole_verify_row(int32_t num_new, int32_t owed, int32_t drafts) {
  const bool partial = drafts > 0 && num_new > owed && num_new < owed + drafts;
  return partial ? owed : num_new;
}

// The tokens of a speculative row the fold appends: the row's accepted count,
// cut so the request's output never passes max_output_tokens (a verify row
// yields up to K + 1 tokens, a plain decode row exactly one). At least one:
// the row was scheduled, so the request had room, and a step always yields
// the token the main model chose first. The finish follows from the count
// (num_output_tokens >= max_output_tokens). No limit (<= 0): unchanged.
// plan-2026-11-09 M1a: the length cut moved here and into the serve loop
// (`spec_tokens_within_limit`, serve_loop.cpp) from the Python accept loop.
int32_t tokens_within_output_limit(const RequestState &req, int32_t cnt) {
  if (req.max_output_tokens <= 0)
    return cnt;
  const int32_t room = req.max_output_tokens - req.num_output_tokens;
  return room < cnt ? std::max(room, 1) : cnt;
}

// A running row's drafts and label, written into the result at `out`.
//
// Drafts (spec_k): the row's first `owed` tokens are confirmed; what follows
// are drafts, at most `drafts` = draft_slots(req, owed). That is K only for a
// row past its prompt that owes one token, and 0 for every other row (a prompt
// chunk, a replay row, any request with K == 0). whole_verify_row makes it all
// K or 0. Because `drafts` is non-zero only when owed == 1, the drafts are the
// row's tokens after its first.
//
// Label (is_prefill): a row with drafts is a decode row, one confirmed token
// plus its drafts, placed in the decode region after the 1-token rows. Any
// other row of more than one token is a prefill row (a prompt chunk or a
// resume replay). A request with K == 0 always has spec_k == 0, so its label
// is `num_new > 1` exactly as before, in sync and overlap mode.
void label_row(ScheduleResult &r, int32_t out, int32_t num_new,
               int32_t drafts) {
  r.spec_k[out] = std::clamp(num_new - 1, 0, drafts);
  r.is_prefill[out] = num_new > 1 && r.spec_k[out] == 0;
}

// The chunk that completes prompt + output in a GENERATE request: it samples
// the request's next token, so it holds one placeholder (commit_scheduled).
bool completes_output(const RequestState &req, bool is_prefill) {
  return req.task == TaskType::GENERATE && is_prefill &&
         req.num_computed_tokens >=
             req.num_prompt_tokens + req.num_output_tokens;
}

// ---- Frame accounting of a drafting request in overlap mode ----------------
// Free functions with
// internal linkage: the compiler may inline them, and a call that stays is a
// direct one. A private member defined in this file would be exported from
// libtnd_paged_core.so and called through the PLT once per request per step.
// schedule_impl_ and fold_rows_ are compiled twice (kTrackFrames), so with
// set_spec_overlap_ok off none of this code is on the path.

// Whether the scheduler records this request's rows in RequestState::in_flight:
// a drafting GENERATE request, with overlap mode and set_spec_overlap_ok both on
// (`frames_on`, read once by the caller).
bool tracks_frames(bool frames_on, const RequestState &req) {
  return frames_on && req.num_spec_tokens > 0 && req.task == TaskType::GENERATE;
}

// Whether commit_scheduled moved num_computed for `req`'s row in schedule `r`.
// Every row moved it, except a verify row (spec_k > 0) of a request that
// tracks frames: commit_tracked_row_ leaves that row to its fold. A request
// with no row in `r` counts as moved, so undo_failed_rows keeps its old rule.
bool commit_advanced(bool frames_on, const ScheduleResult &r,
                     const RequestState &req) {
  if (!tracks_frames(frames_on, req))
    return true;
  for (int32_t j = 0; j < r.num_scheduled; ++j)
    if (r.req_ids[j] == req.req_id)
      return r.spec_k[j] == 0;
  return true;
}

// Whether undo_failed_rows takes the failed step's tokens back from `req`:
// only overlap mode advanced num_computed at schedule time, a WAITING request
// has nothing advanced, and a row commit_advanced says did not move keeps it.
bool undo_takes_back(bool overlap, bool frames_on, const ScheduleResult &r,
                     const RequestState &req) {
  if (!overlap || req.status == RequestState::WAITING)
    return false;
  return commit_advanced(frames_on, r, req);
}

// A tracked request whose in-flight list is full: it is not scheduled until a
// fold pops an entry (see InFlightRows).
bool waits_for_room(bool frames_on, const RequestState &req) {
  return tracks_frames(frames_on, req) && req.in_flight.full();
}

// The scheduler state row_ahead reads.
struct AheadRules {
  bool overlap;         // SchedulerCore::overlap_mode_
  bool frames_on;       // overlap_mode_ && spec_overlap_ok_
  int32_t seq_capacity; // SchedulerCore::seq_capacity_
};

// How Phase 1 sizes one running request's row.
struct RowAhead {
  int32_t owed;        // confirmed tokens the row feeds
  int32_t in_flight;   // today's overlap term added to the row length
  int32_t start_shift; // 1 behind a verify frame, else 0
  int32_t span;        // positions to reserve from num_computed; 0 = row length
  int32_t min_row;     // a row cut below this waits; kRowWaits = always
  // The row waits only because its request is below its EOS floor behind a
  // verify frame (no other reason to wait). Phase 1 counts such a row in
  // num_eos_floor_waits_ where it defers it, so each held row counts once.
  bool floor_only = false;
};
constexpr int32_t kRowWaits = std::numeric_limits<int32_t>::max();

// row_ahead for a request that tracks_frames.
//
// A full in-flight list waits (InFlightRows). Otherwise, when the newest entry
// is a frame F:
//   - owed_after = owed + (F advanced ? 1 : 0). A verify frame did not move
//     num_computed, and its fold moves num_computed and the output count
//     together, so owed stays 1. A plain frame already moved num_computed and
//     its fold adds one output token, so owed rises by 1.
//   - owed_after == 1: a verify row of 1 + K tokens. It starts at c behind a
//     plain frame (exact) and at c + 1 behind a verify frame (the lower bound:
//     F keeps at least one token). It reserves 1 + K positions from c behind a
//     plain frame and 2 + 2K behind a verify frame, where F may keep 1 + K
//     tokens and the row then runs at c + 1 + K .. c + 1 + 2K. Cut below
//     1 + K tokens (token budget, chunk_fn) it waits: a shorter row would be a
//     plain row that the commit advances, and F's fold would advance the same
//     positions again.
//   - owed_after > 1 (counted in owed_after_waits): the row would feed a token
//     that is still in flight at a position the assembler fills with token 0.
//     It waits for F's fold. owed_after == 0 waits too: the request has no
//     confirmed token to feed until the older frame folds.
//   - a reservation past the sequence capacity waits for F's fold too.
//   - behind a verify frame, a request below its EOS floor waits (plan §6;
//     counted where Phase 1 defers it, only when nothing else holds it). F may emit [EOS, d] and keep both on the
//     device; the host then cuts the pair to [EOS], the serve loop's
//     min_tokens floor keeps the request running, and the collect marks the
//     rollback. A row launched behind F before that collect would run one
//     position too far and feed d. The worst case leaves the request at
//     o + 1 outputs, so the rule is o + 1 < eos_floor, the serve loop's own
//     test (gen_tokens < min_tokens) after that cut. Behind a plain frame
//     nothing is cut below the device's count, so no wait.
// A row that waits gets min_row = kRowWaits, so Phase 1's length check defers
// it; it is scheduled on today's rule after F folds.
// Whether a request below its EOS floor must not run behind this frame: a
// verify frame only.
bool held_by_eos_floor(const RequestState &req, int32_t behind_verify) {
  return behind_verify != 0 && req.num_output_tokens + 1 < req.eos_floor;
}

// Whether a row behind a frame waits for the frame's fold for a reason other
// than the EOS floor: it would owe other than one token, or reserve past the
// sequence capacity.
bool waits_for_fold(const RequestState &req, const RowAhead &a,
                    int32_t seq_capacity) {
  return a.owed != 1 || req.num_computed_tokens + a.span > seq_capacity;
}

// Sets min_row = kRowWaits when the row behind a frame must wait for the
// frame's fold, and floor_only when the EOS floor is the only reason.
void decide_wait(const RequestState &req, int32_t seq_capacity,
                 int32_t behind_verify, RowAhead &a) {
  const bool other = waits_for_fold(req, a, seq_capacity);
  a.floor_only = !other && held_by_eos_floor(req, behind_verify);
  if (other || a.floor_only)
    a.min_row = kRowWaits;
}

void plan_tracked_row(const RequestState &req, int32_t seq_capacity,
                      int64_t &owed_after_waits, RowAhead &a) {
  if (req.in_flight.full()) {
    a.min_row = kRowWaits;
    return;
  }
  if (req.in_flight.empty() || !req.in_flight.newest().frame)
    return;
  const int32_t behind_verify = req.in_flight.newest().advanced ? 0 : 1;
  const int32_t k = req.num_spec_tokens;
  a.owed += 1 - behind_verify;
  a.in_flight = 0;
  a.start_shift = behind_verify;
  a.span = (1 + k) * (1 + behind_verify);
  a.min_row = 1 + k;
  if (a.owed > 1)
    ++owed_after_waits;
  decide_wait(req, seq_capacity, behind_verify, a);
}

// How Phase 1 sizes a running request's row this step. Every request except a
// tracked one behind a frame or with a full list gets today's values: the row
// owes prompt + output - computed, adds the overlap placeholder term, starts at
// num_computed and reserves exactly its own tokens.
RowAhead row_ahead(const RequestState &req, const AheadRules &rules,
                   int64_t &owed_after_waits) {
  RowAhead a{owed_tokens(req), rules.overlap ? req.num_output_placeholders : 0,
             0, 0, 1};
  if (tracks_frames(rules.frames_on, req))
    plan_tracked_row(req, rules.seq_capacity, owed_after_waits, a);
  return a;
}

// A broken in-flight list: a push on a full list, or a fold with no entry to
// pop. Continuing would advance the request by the wrong row's rule and write
// its KV at wrong positions, so the process stops with a message. Kept out of
// line so the callers' inlined fast path stays small.
[[noreturn]] __attribute__((noinline, cold)) void
in_flight_broken(const char *what, uint64_t req_id) {
  std::fprintf(stderr, "tnd::SchedulerCore: %s (request %llu)\n", what,
               static_cast<unsigned long long>(req_id));
  std::abort();
}

// The fold of a tracked request is of its oldest in-flight row: pop that entry,
// and give back its placeholder when it is a frame. A fold with no entry means
// the driver folded a row the scheduler never recorded (a row with
// emits_token == 0, or one scheduled before set_spec_overlap_ok): nothing tells
// which rule that row followed, so the process stops.
InFlightRow pop_in_flight(RequestState &req) {
  assert(!req.in_flight.empty() && "fold of a row that has no in-flight entry");
  InFlightRow row;
  if (!req.in_flight.pop_oldest(row))
    in_flight_broken("fold of a row that has no in-flight entry", req.req_id);
  if (row.frame && req.num_output_placeholders > 0)
    --req.num_output_placeholders;
  assert(req.num_output_placeholders == req.in_flight.num_frames() &&
         "one placeholder per frame in flight");
  return row;
}

// Give back `n` placeholders of a folded row, clamped at 0 (a row folded on the
// synchronous path holds none).
void release_placeholders(RequestState &req, int32_t n) {
  if (req.num_output_placeholders > 0)
    req.num_output_placeholders = std::max(0, req.num_output_placeholders - n);
}

// The A3.1 drain of one folded row of a FINISHING request: give back what the
// row held. A tracked request pops its oldest entry (one placeholder if it is
// a frame); any other request gives back the row's count, as before. Returns
// true when nothing is left in flight, so the request can retire.
bool drain_row(RequestState &req, bool tracked, const ModelOutput &output,
               int32_t i) {
  if (tracked) {
    pop_in_flight(req);
  } else {
    release_placeholders(req, output.accepted_counts != nullptr
                                  ? output.accepted_counts[i]
                                  : 1);
  }
  return req.num_output_placeholders == 0;
}

// Whether the ragged fold advances num_computed for a row of an untracked
// request (K = 0, or not GENERATE). On the synchronous path: when the
// pre-output loop of this fold did not (its row carried drafts). In overlap
// mode: never. Its commit advanced it, and the pre-output loop does not run in
// overlap mode, so advanced_in_fold says nothing there (review-2026-11-20-a3
// m1: the row advanced twice and the request stalled).
bool untracked_advances_in_fold(bool overlap, const RequestState &req,
                                int64_t fold_seq) {
  return !overlap && req.advanced_in_fold != fold_seq;
}

// Whether mark_scheduled_ahead gives row j a placeholder: a GENERATE row that
// is not a prefill row and has emits_token == 1, unless the request already
// has two frames in flight and has folded a token (the depth-2 guard). A
// one-token row with emits_token == 0 is never folded by the async collect,
// so its placeholder would never come back. Two such rows exist: a one-token
// intermediate prompt chunk (the token budget left one token), and a
// one-token replay chunk of a resumed request short of its resume target.
// Until the resume fix (docs/scheduler/STATUS.md, 2026-11-13) only a tracked
// request read emits_token here; an untracked one marked both rows.
bool marks_frame(const RequestState &req, const ScheduleResult &r, int32_t j) {
  if (req.task != TaskType::GENERATE || r.is_prefill[j])
    return false;
  if (req.num_output_placeholders >= 2 && req.num_output_tokens > 0)
    return false;
  return r.emits_token[j] != 0;
}
} // namespace

SchedulerCore::SchedulerCore(BlockManager &block_mgr,
                             int32_t max_batched_tokens, int32_t max_num_seqs,
                             int32_t block_size, bool enable_caching,
                             int32_t max_blocks_per_seq)
    : block_mgr_(block_mgr), max_batched_tokens_(max_batched_tokens),
      max_num_seqs_(max_num_seqs), block_size_(block_size),
      enable_caching_(enable_caching),
      seq_capacity_(max_blocks_per_seq * block_size) {
  // Buffers sized to actual upper bounds:
  //   new_block_ids_flat: max_num_seqs × max_blocks_per_seq — every running
  //     request can write its full block list into the CSR row in one step.
  //   block_scratch_ / cache_probe_scratch_: max_blocks_per_seq —  these
  //     receive blocks for one request at a time inside allocate_slots /
  //     find_longest_cache_hit.
  // The previous hard-coded `* 64` factor was a guess at "average blocks per
  // request" and overflowed the CSR vector whenever max_blocks_per_seq > 64
  // (e.g. at in=1000 with c=8) — caught by ASan in S1.1.
  result_.resize(max_num_seqs, max_num_seqs * max_blocks_per_seq);
  block_scratch_.resize(max_blocks_per_seq);
  cache_probe_scratch_.resize(max_blocks_per_seq);
  // Slot 0 on top: the first drafting request takes the lowest slot.
  for (int32_t s = max_num_seqs - 1; s >= 0; --s)
    free_spec_slots_.push_back(s);
  // Request slots (set_request_slots): highest slot at the bottom, so the
  // first admissions take 0, 1, 2, ...
  free_slots_.reserve(max_num_seqs);
  for (int32_t s = max_num_seqs - 1; s >= 0; --s)
    free_slots_.push_back(s);
}

// A drafting request takes a slot as it starts RUNNING. Phase 2 admits no
// more requests than there are free slots (spec_admit_cap_), so the list is
// not empty here. Running requests can outnumber max_num_seqs (a row deferred
// this step does not use up seq_budget, so Phase 2 can admit past it), which
// is why a slot is a separate, bounded resource. An EMBED request retires
// after its prefill and never drafts, so it takes none. A GENERATE request
// with K == 0 takes one only under set_spec_slot_every_request.
void SchedulerCore::take_spec_slot_(RequestState &req) {
  if (req.task != TaskType::GENERATE ||
      (req.num_spec_tokens <= 0 && !spec_slot_every_request_))
    return;
  assert(!free_spec_slots_.empty() && "admitted a drafting request with no slot");
  req.spec_slot = free_spec_slots_.back();
  free_spec_slots_.pop_back();
  if (spec_proposer_)
    spec_proposer_->reset_slot(req.spec_slot);
}

int32_t SchedulerCore::live_spec_slot(uint64_t req_id) const {
  auto it = req_id_to_idx_.find(req_id);
  if (it == req_id_to_idx_.end())
    return -1;
  const RequestState &req = requests_[it->second];
  return req.status == RequestState::RUNNING ? req.spec_slot : -1;
}

// Give the slot back when the request stops running. Idempotent.
void SchedulerCore::release_spec_slot_(RequestState &req) {
  if (req.spec_slot < 0)
    return;
  if (spec_proposer_)
    spec_proposer_->reset_slot(req.spec_slot);
  free_spec_slots_.push_back(req.spec_slot);
  req.spec_slot = -1;
}

void SchedulerCore::release_slot_(RequestState &req) {
  // The request leaves its blocks (back to waiting_, or finished):
  // free_request releases any checkpoint hold with them.
  req.ckpt_restore_plane = -1;
  req.ckpt_restore_tokens = 0;
  req.ckpt_save_due = 0;
  if (req.slot < 0)
    return;
  free_slots_.push_back(req.slot);
  req.slot = -1;
}

RequestView SchedulerCore::make_view(const RequestState &req) const {
  return RequestView{
      req.req_id,
      req.num_prompt_tokens,
      req.num_computed_tokens,
      req.num_output_tokens,
      req.max_output_tokens,
      req.arrival_time_ns,
      req.priority,
      0, // num_cached_blocks — populated by LPM probe
      req.num_output_placeholders,
  };
}

void SchedulerCore::add_request(uint64_t req_id, const int32_t *tokens,
                                int32_t n, int32_t max_output, TaskType task,
                                std::shared_ptr<GrammarState> grammar,
                                int32_t num_spec_tokens, uint64_t extra_key_lo,
                                uint64_t extra_key_hi, int32_t eos_floor,
                                int64_t deadline_ms, int32_t priority) {
  int32_t idx;
  if (!free_indices_.empty()) {
    idx = free_indices_.back();
    free_indices_.pop_back();
  } else {
    idx = static_cast<int32_t>(requests_.size());
    requests_.emplace_back();
  }

  RequestState &req = requests_[idx];
  req.req_id = req_id;
  req.num_prompt_tokens = n;
  req.num_computed_tokens = 0;
  req.num_output_tokens = 0;
  req.resume_target = 0; // the index may be reused from a preempted request
  req.max_output_tokens = max_output;
  req.num_spec_tokens = num_spec_tokens;
  req.spec_slot = -1; // taken at admission (take_spec_slot_)
  if (num_spec_tokens > 0)
    ++num_spec_requests_; // #7: gate the overlap assert
  req.num_output_placeholders = 0;
  req.in_flight.clear();
  req.eos_floor = std::max(0, eos_floor);
  req.fit_need_blocks = 0;
  req.lpm_hold = false;
  req.held_blocks = 0;
  req.ckpt_restore_plane = -1;
  req.ckpt_restore_tokens = 0;
  req.ckpt_restore_missed = false;
  req.ckpt_save_due = 0;
  req.task = task;
  req.token_ids.reserve(n + max_output);
  req.token_ids.assign(tokens, tokens + n);
  req.block_hash_lo.clear();
  req.block_hash_hi.clear();
  // A slot that retired on a path that did not drop its grammar still holds
  // one here; drop it first so the live count stays exact.
  drop_grammar_(req);
  req.grammar_state = std::move(grammar);
  if (req.grammar_state)
    ++num_grammar_requests_; // turns the look-ahead hold on (schedule())

  // Compute block hashes from prompt tokens for prefix cache lookup
  req.extra_key_lo = extra_key_lo;
  req.extra_key_hi = extra_key_hi;
  req.num_cached_blocks = 0;
  if (enable_caching_ && n >= block_size_) {
    int32_t num_full_blocks = n / block_size_;
    req.block_hash_lo.resize(num_full_blocks);
    req.block_hash_hi.resize(num_full_blocks);
    BlockHasher hasher(block_size_, extra_key_lo, extra_key_hi);
    hasher.append_tokens(tokens, n, req.block_hash_lo.data(),
                         req.block_hash_hi.data());
  }
  if (task == TaskType::GENERATE && block_mgr_.state_checkpoints_enabled())
    measure_turn_tail_(tokens, n);
  req.turn_tail = turn_tail_;
  // KV demand: which conversation this prompt continues (kv_demand.h).
  req.demand_conv = -1;
  req.admitted_step = -1;
  req.demand_key_blocks = 0;
  req.demand_epoch = 0;
  req.demand_gpu_hit = -1;
  if (!req.block_hash_lo.empty() && task == TaskType::GENERATE) {
    req.demand_conv = demand_.on_arrival(
        req.block_hash_lo.data(), static_cast<int32_t>(req.block_hash_lo.size()),
        n, block_mgr_.clock(), req.block_hash_hi.data());
    // Spill gate evidence: the previous turn's blocks, checked at admission.
    req.demand_key_blocks = demand_.last_key_blocks();
    req.demand_epoch = demand_.outcome_epoch();
    if (demand_.stats_due())
      demand_check_();
    // Stay set: the reply-to-next-turn gap sets how long an idle pin stays.
    const int64_t think = demand_.last_think();
    if (stay_on_ && think >= 0 && think <= 2 * stay_idle_steps_())
      stay_think_ema_ = stay_think_ema_ < 0.0
                            ? double(think)
                            : stay_think_ema_ + (double(think) - stay_think_ema_) / 16.0;
    // Stay set: a turn of a member waits; its pin does not expire meanwhile.
    if (!stay_.empty() && req.demand_conv >= 0) {
      auto it = stay_.find(req.demand_conv);
      if (it != stay_.end())
        stay_mark_queued_(it->second, block_mgr_.clock());
    }
  }

  req.status = RequestState::WAITING;
  req.arrival_time_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now().time_since_epoch())
                            .count();
  // Reset first-token stamp on slot reuse — free_indices_ recycles RequestState
  // objects, so a stale first_token_ns from a prior request must be cleared.
  req.first_token_ns = 0;

  // Compute priority
  if (policy_.priority_fn) {
    RequestView view = make_view(req);
    req.priority = policy_.priority_fn(view);
  } else {
    // Default FCFS: earlier arrival = higher priority. The arrival ordinal,
    // not the steady_clock ms: the waiting keys add the priority to large
    // bases (kAgedBase, kLagBase, -hits x 1e6), where a ms-since-boot value
    // (~1e9 after 27 days up) lost its low digits. Requests that arrived
    // close together then tied, the heap position broke the tie, and arrival
    // order was lost by an amount that grew with host uptime. The ordinal is
    // an integer below 2^53, exact in a double at every base used here.
    req.priority = static_cast<double>(++arrival_seq_);
  }

  req_id_to_idx_[req_id] = idx;
  req.queued_step = block_mgr_.clock();
  req.due_step = -1;
  req.deadline_ms = deadline_ms > 0 ? deadline_ms : 0;
  // Request priority: the class of the waiting order; 0 leaves the
  // queue unclassed, so the order is today's.
  req.client_priority = priority;
  waiting_.push(req.priority, idx, priority);
}

// turn_tail_tokens(): how many tokens at the end of a prompt the
// conversation's next prompt does not repeat. A chat template ends every
// prompt with a generation prompt; the next turn renders that assistant turn
// without it, so the next prompt repeats the previous one up to len - tail and
// differs there. Measured on a true continuation: a recent prompt of length L
// whose block [L - 2B, L - B) this prompt repeats at the same positions
// (B = block_size_). Then the tail is B minus the tokens of [L - B, L) this
// prompt repeats. A prompt that continues no recent prompt changes nothing; a
// retry (it repeats the whole end) measures 0. A drop of a block or more is not
// measured (the earlier edge is then already the turn's last full block).
// O(max_num_seqs_ * block_size_) per request.
void SchedulerCore::measure_turn_tail_(const int32_t *tokens, int32_t n) {
  const int32_t B = block_size_;
  if (tokens == nullptr || n <= 0 || B <= 0)
    return;
  for (size_t k = 0; k < turn_refs_.size(); ++k) {
    const TurnRef &ref = turn_refs_[(turn_ref_next_ + turn_refs_.size() - 1 - k) %
                                    turn_refs_.size()];
    const int32_t L = ref.len;
    if (L < 2 * B || n < L - B + 1)
      continue;
    if (!std::equal(ref.end.begin(), ref.end.begin() + B, tokens + (L - 2 * B)))
      continue;
    int32_t m = 0;
    while (m < B && L - B + m < n && tokens[L - B + m] == ref.end[B + m])
      ++m;
    if (m < B && L - B + m >= n)
      continue;  // this prompt stops inside the previous one: not a next turn
    turn_tail_ = B - m;
    break;
  }
  if (n < 2 * B)
    return;
  const size_t slots = static_cast<size_t>(std::max(1, max_num_seqs_));
  if (turn_refs_.size() < slots) {
    turn_refs_.emplace_back();
    turn_ref_next_ = turn_refs_.size() - 1;
  }
  TurnRef &slot = turn_refs_[turn_ref_next_];
  slot.len = n;
  slot.end.assign(tokens + (n - 2 * B), tokens + n);
  turn_ref_next_ = (turn_ref_next_ + 1) % slots;
}

void SchedulerCore::extend_block_hashes(RequestState &req) {
  if (!enable_caching_)
    return;
  const int32_t total_full =
      static_cast<int32_t>(req.token_ids.size()) / block_size_;
  const int32_t have = static_cast<int32_t>(req.block_hash_lo.size());
  if (total_full <= have)
    return;

  BlockHasher hasher(block_size_, req.extra_key_lo, req.extra_key_hi);
  if (have > 0) {
    hasher.resume(req.block_hash_lo[have - 1], req.block_hash_hi[have - 1]);
  }

  req.block_hash_lo.resize(total_full);
  req.block_hash_hi.resize(total_full);
  hasher.append_tokens(
      req.token_ids.data() + static_cast<size_t>(have) * block_size_,
      (total_full - have) * block_size_, req.block_hash_lo.data() + have,
      req.block_hash_hi.data() + have);
}

int64_t SchedulerCore::kv_need_blocks() const {
  const int64_t held = static_cast<int64_t>(block_mgr_.num_total_blocks()) -
                       block_mgr_.num_free_blocks();
  const int64_t demand = (demand_last_.tokens + block_size_ - 1) / block_size_;
  return std::max(held, demand);
}

void SchedulerCore::demand_check_() {
  // The return evidence's expiries need to know whether a conversation's key
  // block is still on the GPU.
  demand_last_ = demand_.stats(block_mgr_.clock(), [this](uint64_t lo, uint64_t hi) {
    return block_mgr_.gpu_cached(lo, hi);
  });
  spill_gate_update_();
  if (!demand_warned_ && demand_last_.tokens > kv_pool_tokens()) {
    demand_warned_ = true;
    demand_warn_pending_ = true;
    demand_warn_stats_ = demand_last_;
  }
  // Host tier armed by demand: turn it on now. The tier was off, so no copy
  // is pending and enable_host_tier's precondition holds.
  if (host_arm_.slots > 0 && demand_last_.tokens > kv_pool_tokens()) {
    if (!block_mgr_.host_tier_enabled()) {
      block_mgr_.enable_host_tier(host_arm_.slots, host_arm_.max_spill, host_arm_.planes,
                                  host_arm_.max_plane_spill);
      host_armed_pending_ = true;
      host_armed_stats_ = demand_last_;
    }
    host_arm_ = HostArm{};
  }
}

void SchedulerCore::demand_end_(const RequestState &req, bool finished) {
  if (req.demand_conv < 0)
    return;
  // The key on_arrival saw: the last full block of the prompt. The hashes
  // only grow after add_request (extend_block_hashes), so it is still there.
  const int64_t total = int64_t{req.num_prompt_tokens} + req.num_output_tokens;
  const size_t k = static_cast<size_t>(req.num_prompt_tokens / block_size_);
  if (k == 0 || k > req.block_hash_lo.size() || k > req.block_hash_hi.size()) {
    demand_.on_finish(req.demand_conv, total, block_mgr_.clock());  // cannot happen
    return;
  }
  const uint64_t lo = req.block_hash_lo[k - 1];
  const uint64_t hi = req.block_hash_hi[k - 1];
  // A finished request computed its prompt, so cache_full_blocks registered
  // its key block. An aborted one did only if a step computed that block (or
  // another request holds the same block): look it up.
  const bool cached = finished || block_mgr_.gpu_cached(lo, hi);
  demand_.on_end(req.demand_conv, total, block_mgr_.clock(), lo, hi, cached);
}

void SchedulerCore::spill_gate_update_() {
  if (!spill_gate_on_)
    return;
  SpillGateStats g = spill_gate_;
  g.on = true;
  // R: the step-time fit's ms per prompt token at the depths the recent
  // prompt chunks ran at. The last ready value stands while the fit is not
  // (a run of decode-only steps leaves its prompt column empty).
  const PrefillBudgetModel &m = prefill_budget_model_;
  if (m.ready() && m.b() > 0.0 && std::isfinite(m.b()))
    spill_gate_rec_us_ = 1000.0 * m.b() * static_cast<double>(block_size_);
  if (spill_gate_rec_us_ > 0.0) {
    g.recompute_us = spill_gate_rec_us_;
    g.recompute_from = 1;
  } else if (block_mgr_.host_recompute_floor() > 0.0) {
    g.recompute_us = block_mgr_.host_recompute_floor();
    g.recompute_from = 2;
  } else {
    g.recompute_us = 0.0;
    g.recompute_from = 0;
  }
  // C: a timed restore moves the same bytes the other way; before one, the
  // link probe at start.
  if (block_mgr_.host_restore_cost() > 0.0) {
    g.copy_us = block_mgr_.host_restore_cost();
    g.copy_from = 1;
  } else if (block_mgr_.host_copy_cost() > 0.0) {
    g.copy_us = block_mgr_.host_copy_cost();
    g.copy_from = 2;
  } else {
    g.copy_us = 0.0;
    g.copy_from = 0;
  }
  // H, the runner's host time per spilled block, is reported, not priced: it
  // counts the host's waits for a full launch queue and for unrelated host
  // stalls, which the GPU time of the step already pays. On 1x B200 it read
  // 345-523 us/block in the cells that spill steadily and 24,515 us/block after
  // one stalled step in j8_2, which put p* at 1.5-4.9, closed the gate and
  // dropped 1,418 evicted blocks (hits 89.0 % against 99.9 %;
  // §6.5). The spill's own cost is its copy
  // the same bytes the timed restores move the other way.
  g.spill_host_us = block_mgr_.host_spill_cost();
  g.evicted_returned = demand_.evicted_returned();
  g.evicted_expired = demand_.evicted_expired();
  g.measured = g.recompute_us > 0.0 && g.copy_us > 0.0;
  bool open = true;
  if (g.measured) {
    const double spill = g.copy_us;
    const double gain = g.recompute_us - g.copy_us;
    if (gain <= spill) {
      // p* >= 1 and p < 1: a spill never pays.
      g.p_star = gain > 0.0 ? spill / gain : std::numeric_limits<double>::infinity();
      g.window = KvDemand::kEvidenceCap - 1;
    } else {
      g.p_star = spill / gain;
      // An estimate over N outcomes cannot fall below 1 / (N + 2): N = 2 / p*
      // lets an all-expired window close the gate (§3.2).
      g.window = std::min<int64_t>(KvDemand::kEvidenceCap - 1,
                                   static_cast<int64_t>(std::ceil(2.0 * gain / spill)));
    }
    demand_.evidence(g.window, &g.returned, &g.outcomes);
    g.p = (static_cast<double>(g.returned) + 1.0) / (static_cast<double>(g.outcomes) + 2.0);
    open = gain > spill && g.p > g.p_star;
  } else {
    g.p_star = 0.0;
    g.window = 0;
    g.returned = g.outcomes = 0;
    g.p = 0.5;
  }
  const bool was = block_mgr_.host_spill_open();
  g.open = open;
  if (open != was) {
    ++g.flips;
    spill_gate_changed_ = true;
  }
  if (g.measured != spill_gate_.measured)
    spill_gate_changed_ = true;  // the first decision on measured costs is reported too
  spill_gate_ = g;
  block_mgr_.set_host_spill_open(open);
}

void SchedulerCore::abort_request(uint64_t req_id) {
  auto it = req_id_to_idx_.find(req_id);
  if (it == req_id_to_idx_.end())
    return;

  int32_t idx = it->second;
  RequestState &req = requests_[idx];
  if (req.status == RequestState::FINISHING ||
      req.status == RequestState::RESTORING_ABORTED)
    return; // already deferred; idempotent

  if (req.status == RequestState::RESTORING) {
    // Hold GPU blocks, held planes, fit reservation, and async host-slot pins
    // until complete_restores() confirms the background H2D DMA has landed
    // (zero UAF, zero block leak).
    if (!stay_.empty() && req.demand_conv >= 0) {
      auto sit = stay_.find(req.demand_conv);
      if (sit != stay_.end() && sit->second.blocks.empty() && sit->second.queued == 0)
        stay_.erase(sit);
    }
    release_spec_slot_(req);
    if (req.num_spec_tokens > 0 && num_spec_requests_ > 0)
      --num_spec_requests_;
    drop_grammar_(req);
    demand_end_(req, /*finished=*/false);
    req.demand_conv = -1;
    req.status = RequestState::RESTORING_ABORTED;
    ++num_restoring_aborted_;
    return;
  }

  if (req.status == RequestState::RESTORED_READY) {
    for (auto rit = restored_ready_.begin(); rit != restored_ready_.end(); ++rit) {
      if (rit->req_idx == idx) {
        restoring_blocks_ -= rit->reserved_blocks;
        restored_ready_.erase(rit);
        break;
      }
    }
    fit_release_(req);
    if (!stay_.empty() && req.demand_conv >= 0) {
      auto sit = stay_.find(req.demand_conv);
      if (sit != stay_.end() && sit->second.blocks.empty() && sit->second.queued == 0)
        stay_.erase(sit);
    }
  } else if (req.status == RequestState::RUNNING) {
    running_.erase(std::remove(running_.begin(), running_.end(), idx),
                   running_.end());
    fit_release_(req);
    // Stay set: a member whose running turn is aborted holds no pin and
    // leaves the set.
    if (!stay_.empty() && req.demand_conv >= 0) {
      auto it = stay_.find(req.demand_conv);
      if (it != stay_.end() && it->second.blocks.empty() && it->second.queued == 0)
        stay_.erase(it);
    }
  } else if (req.status == RequestState::WAITING) {
    waiting_.remove(idx);
    if (req.lpm_hold)
      release_hold_(idx); // free_request below would drop the blocks too
    // Stay set: the member's pin may expire again once no turn of it waits.
    if (!stay_.empty() && req.demand_conv >= 0) {
      auto it = stay_.find(req.demand_conv);
      if (it != stay_.end() && it->second.queued > 0) {
        stay_unmark_queued_(it->second);
        if (it->second.queued == 0 && !it->second.blocks.empty())
          stay_idle_fifo_.emplace_back(block_mgr_.clock() + stay_idle_steps_(),
                                       req.demand_conv, it->second.gen);
      }
    }
  }
  release_spec_slot_(req);
  if (req.num_spec_tokens > 0 && num_spec_requests_ > 0)
    --num_spec_requests_;
  drop_grammar_(req); // an aborted request is never assembled again
  // An abort before the prompt's key block was computed ends a turn that
  // never reached the GPU: no return outcome may come of it, and a retry must
  // match the previous turn's key (KvDemand::on_end).
  demand_end_(req, /*finished=*/false);
  req.demand_conv = -1;

  // The spec slot went back above, also with a row in flight; the two
  // dependencies that make that safe are written at the finish site in
  // fold_rows_ (plan-2026-11-15 §4.9, review-2026-11-21-a6 M1).
  //
  // A3.1 deferred retirement: with overlap ON and a step in flight, the GPU is
  // still writing this request's KV into its blocks. Freeing them here lets the
  // next schedule() hand the same blocks to a newly admitted request => silent
  // KV corruption. Park the slot as FINISHING (out of running_/waiting_, id map
  // kept so step_end can drain the in-flight frame) and retire on the last
  // fold.
  if (overlap_mode_ && req.num_output_placeholders > 0) {
    req.status = RequestState::FINISHING;
    ++num_finishing_;
    return;
  }

  block_mgr_.free_request(idx);
  req.status = RequestState::FINISHED;
  req.num_output_placeholders = 0;
  req.in_flight.clear();
  req_id_to_idx_.erase(it);
  free_indices_.push_back(idx);
  release_slot_(req);
}

void SchedulerCore::retire_finishing_(int32_t req_idx) {
  RequestState &req = requests_[req_idx];
  // finished_ was recorded at the FINISHING transition; retirement is silent.
  block_mgr_.free_request(req_idx);
  req.status = RequestState::FINISHED;
  req.num_output_placeholders = 0;
  req.in_flight.clear();
  req_id_to_idx_.erase(req.req_id);
  free_indices_.push_back(req_idx);
  release_slot_(req);
  if (num_finishing_ > 0)
    --num_finishing_;
}

void SchedulerCore::complete_restores(const std::vector<int64_t> &req_ids) {
  for (int64_t raw_id : req_ids) {
    const uint64_t req_id = static_cast<uint64_t>(raw_id);
    auto it = restoring_jobs_.find(req_id);
    if (it == restoring_jobs_.end())
      continue;
    RestoringEntry ent = std::move(it->second);
    restoring_jobs_.erase(it);
    RequestState &req = requests_[ent.req_idx];
    if (req.status == RequestState::RESTORING_ABORTED) {
      restoring_blocks_ -= ent.reserved_blocks;
      fit_release_(req);
      block_mgr_.abort_async_restore(ent.req_idx, ent.job);
      req.status = RequestState::FINISHED;
      req.num_output_placeholders = 0;
      req.in_flight.clear();
      req_id_to_idx_.erase(req.req_id);
      free_indices_.push_back(ent.req_idx);
      if (num_restoring_aborted_ > 0)
        --num_restoring_aborted_;
    } else if (req.status == RequestState::RESTORING) {
      block_mgr_.commit_async_restore(
          ent.req_idx, req.block_hash_lo.data(), req.block_hash_hi.data(),
          static_cast<int32_t>(req.block_hash_lo.size()), ent.job);
      req.num_cached_blocks =
          std::max(req.num_cached_blocks, req.num_computed_tokens / block_size_);
      req.status = RequestState::RESTORED_READY;
      restored_ready_.push_back(
          RestoredReadyEntry{ent.req_idx, ent.reserved_blocks});
    }
  }
}

// Both switches choose the rule a drafting request's rows follow (which copy of
// schedule and fold runs, and whether num_computed moves at commit or at the
// fold). A change while a drafting request exists would fold a row by a rule it
// was not scheduled under, so each asserts that none exists. Setting a switch
// to the value it already has is allowed.
void SchedulerCore::set_overlap_mode(bool on) {
  assert((on == overlap_mode_ || num_spec_requests_ == 0) &&
         "set_overlap_mode changed while a drafting request exists");
  overlap_mode_ = on;
}

void SchedulerCore::set_spec_overlap_ok(bool ok) {
  assert((ok == spec_overlap_ok_ || num_spec_requests_ == 0) &&
         "set_spec_overlap_ok changed while a drafting request exists");
  if (ok && spec_proposer_ != nullptr) {
    throw std::logic_error(
        "set_spec_overlap_ok(true) is incompatible with C++ host-side "
        "speculative proposer (overlap spec frames are for device-side MTP)");
  }
  spec_overlap_ok_ = ok;
}

void SchedulerCore::enable_ngram_proposer(const NgramProposerConfig &cfg) {
  if (spec_overlap_ok_) {
    throw std::logic_error(
        "enable_ngram_proposer is incompatible with spec_overlap_ok "
        "(host-side drafting requires confirmed tokens before proposing)");
  }
  NgramProposerConfig eff = cfg;
  if (eff.max_num_seqs < max_num_seqs_)
    eff.max_num_seqs = max_num_seqs_;
  spec_proposer_ = std::make_unique<NgramSuffixProposer>(eff);
  if (eff.governor_enabled) {
    spec_governor_ =
        std::make_unique<SpecBudgetGovernor>(spec_proposer_->max_spec_tokens());
  } else {
    spec_governor_.reset();
  }
  const int32_t stride = spec_proposer_->max_spec_tokens();
  result_.spec_draft_stride = stride;
  result_.spec_draft_tokens.assign(
      static_cast<size_t>(max_num_seqs_) * static_cast<size_t>(stride), 0);
}

void SchedulerCore::disable_ngram_proposer() {
  spec_proposer_.reset();
  spec_governor_.reset();
  result_.has_cpp_drafts = false;
  result_.spec_draft_stride = 0;
  result_.spec_draft_tokens.clear();
}

int32_t SchedulerCore::fit_output_reserve(int32_t max_output_tokens) const {
  const double est = std::max(double(kFitOutFloorTokens),
                              kFitOutMultiple * fit_output_estimate());
  const int64_t r = static_cast<int64_t>(std::ceil(est));
  if (max_output_tokens > 0)
    return static_cast<int32_t>(std::min<int64_t>(max_output_tokens, r));
  return static_cast<int32_t>(std::min<int64_t>(r, 1LL << 30));
}

int32_t SchedulerCore::need_blocks_(const RequestState &req) const {
  int64_t tokens = req.num_prompt_tokens;
  if (req.task == TaskType::GENERATE) {
    if (!fit_observed_output_) {
      if (req.max_output_tokens > 0)
        tokens += req.max_output_tokens;
    } else {
      tokens += std::max<int64_t>(fit_output_reserve(req.max_output_tokens),
                                  req.num_output_tokens);
    }
  }
  return static_cast<int32_t>((tokens + block_size_ - 1) / block_size_);
}

// Pins a wake-up probe must charge for this head. PROBE ONLY: Phase 2 charges every
// pin and then rotates, so it must not call this.
//
// The answer predicts what Phase 2 does with this head (scheduler_core.cpp:~2200):
//  - running is empty (Phase 2's `stay_idle`): rotation always succeeds, so 0. The
//    probe never reaches here with an empty running set; its caller answers first.
//  - running + need already exceeds the pool: dropping pins cannot make room, so
//    every pin counts.
//  - the head's own conversation holds pins: Phase 2 charges none for it, so 0.
//  - the head is due: Phase 2 rotates pins out for it, UNLESS a turn floor keeps
//    the pins of members below it; with a floor and no room for the drop, every
//    pin counts.
// `others` is the RUNNING SET ONLY. Linger is excluded on purpose: it expires
// inside schedule(), which ticks the clock first, so charging it would refuse the
// very head that would expire it and stop a sleeping group's clock for good.
int64_t SchedulerCore::head_pins_counted_(const RequestState &head, int64_t others,
                                          int64_t need) const {
  if (!stay_active_() || stay_pinned_blocks_ <= 0)
    return 0;
  if (running_.empty())
    return 0; // Phase 2's stay_idle: it rotates the pins at once, so they cannot strand it
  const int64_t pool = block_mgr_.num_total_blocks();
  if (others + need > pool)
    return stay_pinned_blocks_; // rotation cannot free enough: Phase 2 refuses whatever it drops
  const StayMember *own =
      head.demand_conv >= 0 ? stay_find_(head.demand_conv) : nullptr;
  if (own != nullptr && !own->blocks.empty())
    return 0; // the head's own pins are the room it is asking for (Phase 2 counts none)
  const int64_t waited = block_mgr_.clock() - head.queued_step;
  const bool due = (stay_bound_steps() > 0 && waited >= stay_bound_steps()) ||
                   (head.due_step >= 0 && block_mgr_.clock() >= head.due_step);
  if (!due)
    return stay_pinned_blocks_;
  // A due head rotates pins out, but a turn floor keeps the pins of members below
  // it: Phase 2's `fits` then needs every pin dropped, which is exactly this check.
  if (stay_min_turns_ <= 0.0)
    return 0;
  return others + stay_pinned_blocks_ + need <= pool ? 0 : stay_pinned_blocks_;
}

bool SchedulerCore::waiting_head_admissible() const {
  if (!can_admit_waiting_())
    return false;
  if (static_cast<int32_t>(running_.size()) >= max_num_seqs_)
    return false;
  if (!restored_ready_.empty())
    return true;
  if (!fit_cap_)
    return true;
  // Nothing runs: one step expires linger and the idle pins, and Phase 2 rotates
  // whatever still holds the pool, so the group MUST be woken. Linger is excluded
  // here on purpose -- it only expires inside schedule(), which ticks the clock
  // first, so counting it would refuse the head and stop the clock for good.
  if (running_.empty())
    return true;
  // Count the pins this head cannot use (F3.3). Leaving them out says
  // "admissible" where Phase 2 refuses, which keeps a convoy awake for a head it
  // will not admit.
  const int64_t need =
      waiting_.size() == 1 ? need_blocks_(requests_[waiting_.peek().second]) : 1;
  const int64_t pins =
      waiting_.empty() ? 0
                       : head_pins_counted_(requests_[waiting_.peek().second],
                                            running_need_blocks_, need);
  return !fit_cap_over_(running_need_blocks_, need + pins,
                        block_mgr_.num_total_blocks());
}

void SchedulerCore::release_hold_(int32_t req_idx) {
  RequestState &req = requests_[req_idx];
  if (!req.lpm_hold)
    return;
  req.lpm_hold = false;
  held_blocks_total_ -= req.held_blocks;
  req.held_blocks = 0;
  block_mgr_.free_request(req_idx);
  auto it = std::find(lpm_holders_.begin(), lpm_holders_.end(), req_idx);
  if (it != lpm_holders_.end()) {
    *it = lpm_holders_.back();
    lpm_holders_.pop_back();
  }
}

bool SchedulerCore::release_worst_hold_(int32_t except) {
  int32_t worst = -1;
  double worst_p = 0.0;
  int32_t worst_c = 0;
  for (const int32_t idx : lpm_holders_) {
    if (idx == except)
      continue;
    const double p = waiting_.priority_of(idx);
    // Request priority: the hold of the largest class gives way first.
    const int32_t c = requests_[idx].client_priority;
    if (worst < 0 || c > worst_c ||
        (c == worst_c && (p > worst_p || (p == worst_p && idx > worst)))) {
      worst = idx;
      worst_p = p;
      worst_c = c;
    }
  }
  if (worst < 0)
    return false;
  release_hold_(worst);
  ++lpm_holds_yielded_;
  return true;
}

void SchedulerCore::linger_add_(int32_t req_idx, const RequestState &req) {
  if (!fit_cap_ || fit_cap_linger_steps_ <= 0 || !enable_caching_ ||
      req.num_cached_blocks <= 0)
    return;
  int32_t n = 0;
  const int32_t *ids = block_mgr_.get_request_blocks(req_idx, &n);
  const int32_t last = std::min(req.num_cached_blocks, n) - 1;
  if (last < 0)
    return;
  const int32_t key = ids[last];
  // Counted by the next `steps` schedule() calls; each ticks the clock first.
  const int64_t expire = block_mgr_.clock() + fit_cap_linger_steps_ + 1;
  auto [it, inserted] = linger_by_block_.try_emplace(key, Linger{expire, last + 1});
  if (!inserted) {
    linger_blocks_total_ -= it->second.blocks;
    it->second = Linger{expire, last + 1};
  }
  linger_blocks_total_ += last + 1;
  linger_fifo_.emplace_back(expire, key);
}

void SchedulerCore::linger_expire_() {
  const int64_t now = block_mgr_.clock();
  while (!linger_fifo_.empty() && linger_fifo_.front().first <= now) {
    const auto [expire, key] = linger_fifo_.front();
    linger_fifo_.pop_front();
    auto it = linger_by_block_.find(key);
    // A later finish with the same key re-armed it; that one has its own
    // FIFO entry.
    if (it != linger_by_block_.end() && it->second.expire == expire) {
      linger_blocks_total_ -= it->second.blocks;
      linger_by_block_.erase(it);
    }
  }
}

int64_t SchedulerCore::linger_match_(const int32_t *ids, int32_t n,
                                     bool dry_run) {
  if (linger_by_block_.empty())
    return 0;
  int64_t blocks = 0;
  for (int32_t k = 0; k < n; ++k) {
    auto it = linger_by_block_.find(ids[k]);
    if (it == linger_by_block_.end())
      continue;
    blocks += it->second.blocks;
    if (!dry_run) {
      linger_blocks_total_ -= it->second.blocks;
      linger_by_block_.erase(it);
    }
  }
  return blocks;
}

void SchedulerCore::set_lpm_hold(bool on) {
  lpm_hold_ = on;
  if (!on) {
    while (!lpm_holders_.empty())
      release_hold_(lpm_holders_.back());
  }
}

void SchedulerCore::set_kv_host_arrival_order(bool on) {
  host_arrival_on_ = on;
  if (on)
    sync_seat_order_();
}

// The preconditions name what the order replaces (LPM scheduling or the stay set), what it needs
// (the fit cap and prefix caching, as the stay set does) and what it was measured with (no EP
// convoy: the replay ran one engine). The comparison is the KV the conversations in play need
// against what the GPU pool and the host slots hold together.
SchedulerCore::SeatOrder SchedulerCore::seat_order() const {
  if (!host_arrival_on_ || !enable_caching_ || !fit_cap_ || ep_convoy_ ||
      (!lpm_scheduling_ && !stay_on_) ||
      !block_mgr_.host_tier_enabled() || !block_mgr_.host_spill_open())
    return SeatOrder::kStaySet;
  const int64_t host_tokens =
      int64_t{block_mgr_.host_slots().size()} * block_size_;
  if (host_tokens <= 0)
    return SeatOrder::kStaySet;
  const int64_t pool_tokens = kv_pool_tokens();
  const int64_t seen_tokens = demand_last_.tokens + stay_waiting_tokens_;
  const int32_t seen_convs = demand_last_.conversations + stay_waiting_convs_;
  const int32_t in_play = fair_share_convs_();
  int64_t est_tokens = seen_tokens;
  if (seen_tokens == 0) {
    int64_t wait_blocks = 0;
    for (const auto &e : waiting_.entries())
      wait_blocks += need_blocks_(requests_[e.second]);
    est_tokens = (running_need_blocks_ + wait_blocks) * block_size_;
  } else if (seen_convs > 0 && in_play > seen_convs) {
    est_tokens = static_cast<int64_t>(
        std::ceil(double(seen_tokens) * double(in_play) / double(seen_convs)));
  }
  // UNMEASURED threshold: live conversation demand against pool + host token
  // capacity, avoiding HostSlotPool::used() which never shrinks when load drops.
  if (est_tokens > pool_tokens + host_tokens)
    return SeatOrder::kStaySet;
  if (block_mgr_.planes_enabled()) {
    const int32_t plane_slots = block_mgr_.host_tier_stats().num_plane_slots;
    if (plane_slots > 0 &&
        in_play > block_mgr_.num_window_planes() + plane_slots)
      return SeatOrder::kStaySet;
  }
  return SeatOrder::kArrival;
}

void SchedulerCore::sync_seat_order_() {
  if (seat_order() != SeatOrder::kArrival)
    return;
  while (!lpm_holders_.empty())
    release_hold_(lpm_holders_.back());
  if (!stay_.empty()) {
    for (auto &kv : stay_) {
      if (!kv.second.blocks.empty()) {
        stay_spill_(kv.second.blocks.data(),
                    static_cast<int32_t>(kv.second.blocks.size()));
        stay_unpin_(kv.second);
      }
    }
    stay_.clear();
    stay_idle_fifo_.clear();
    stay_rotate_deficit_ = 0;
    stay_rotate_min_served_ = 0;
  }
  if (lpm_dirty_ && !waiting_.empty()) {
    waiting_indices_scratch_.clear();
    for (const auto &e : waiting_.entries())
      waiting_indices_scratch_.push_back(e.second);
    for (int32_t req_idx : waiting_indices_scratch_)
      waiting_.update_priority_if_changed(req_idx, requests_[req_idx].priority);
  }
  lpm_dirty_ = false;
}

void SchedulerCore::set_kv_stay_set(bool on) {
  stay_on_ = on;
  if (!on)
    release_stay_set();
}

// Once per step (schedule_impl_, after the spill gate's update). The stats count the steps the
// order is in force and its flips; sync_seat_order_() spills and unpins the stay set, lets go of
// the LPM holds and puts every waiting key back to its arrival priority while it is.
void SchedulerCore::seat_order_step_() {
  const bool now = seat_order() == SeatOrder::kArrival;
  if (now)
    ++arrival_order_steps_;
  if (now != arrival_in_force_) {
    arrival_in_force_ = now;
    ++arrival_order_flips_;
    if (now)
      lpm_dirty_ = true;  // Phase 1.5 keys from the steps before must go back to arrival order
  }
  sync_seat_order_();
}

void SchedulerCore::release_stay_set() {
  for (auto &kv : stay_)
    stay_unpin_(kv.second);
  stay_.clear();
  stay_idle_fifo_.clear();
  stay_rotate_deficit_ = 0;
  stay_rotate_min_served_ = 0;
}

void SchedulerCore::stay_unpin_(StayMember &m) {
  if (m.blocks.empty())
    return;
  block_mgr_.unpin_blocks(m.blocks.data(), static_cast<int32_t>(m.blocks.size()));
  stay_pinned_blocks_ -= static_cast<int64_t>(m.blocks.size());
  --stay_pinned_;
  m.blocks.clear();
}

void SchedulerCore::stay_drop_(int32_t conv) {
  auto it = stay_.find(conv);
  if (it == stay_.end())
    return;
  stay_spill_(it->second.blocks.data(), static_cast<int32_t>(it->second.blocks.size()));
  stay_unpin_(it->second);
  stay_.erase(it);
}

bool SchedulerCore::stay_drop_victim_(int32_t except, double min_turns) {
  if (stay_pinned_ <= 0)
    return false;
  if (min_turns > 0.0) {
    // Rotation by service received: idle members first, then the most turns.
    int32_t best = -1;
    bool best_idle = false;
    int32_t best_turns = -1;
    for (const auto &kv : stay_) {
      const StayMember &m = kv.second;
      if (kv.first == except || m.blocks.empty())
        continue;
      const int32_t turns = demand_.turns_of(kv.first);
      if (double(turns) < min_turns)
        continue;
      const bool idle = m.queued == 0;
      if (best < 0 || (idle && !best_idle) ||
          (idle == best_idle && (turns > best_turns || (turns == best_turns && kv.first < best)))) {
        best = kv.first;
        best_idle = idle;
        best_turns = turns;
      }
    }
    if (best < 0)
      return false;
    stay_drop_(best);
    return true;
  }
  // Overfull: among members whose turn waits, the one queued last goes
  // first; it is furthest from admission (see stay_drop_victim_ in the
  // header). Otherwise today's order: the earliest joined.
  const bool latest_queued = stay_overfull_();
  int32_t best = -1;
  bool best_idle = false;
  int64_t best_joined = 0;
  int64_t best_queued_at = -1;
  for (const auto &kv : stay_) {
    const StayMember &m = kv.second;
    if (kv.first == except || m.blocks.empty())
      continue;
    const bool idle = m.queued == 0;
    bool better;
    if (best < 0 || idle != best_idle) {
      better = best < 0 || idle;
    } else if (!idle && latest_queued) {
      better = m.queued_at > best_queued_at ||
               (m.queued_at == best_queued_at &&
                (m.joined > best_joined || (m.joined == best_joined && kv.first < best)));
    } else {
      better = m.joined < best_joined || (m.joined == best_joined && kv.first < best);
    }
    if (better) {
      best = kv.first;
      best_idle = idle;
      best_joined = m.joined;
      best_queued_at = m.queued_at;
    }
  }
  if (best < 0)
    return false;
  stay_drop_(best);
  return true;
}

int32_t SchedulerCore::stay_max_served_() const {
  int32_t best = -1;
  for (const auto &kv : stay_) {
    if (!kv.second.blocks.empty())
      best = std::max(best, demand_.served_of(kv.first));
  }
  for (const int32_t idx : running_) {
    const RequestState &r = requests_[idx];
    if (r.demand_conv >= 0 && r.task == TaskType::GENERATE)
      best = std::max(best, demand_.served_of(r.demand_conv));
  }
  return best;
}

bool SchedulerCore::stay_drop_ahead_(int32_t except, int32_t min_served) {
  if (stay_pinned_ <= 0)
    return false;
  int32_t best = -1;
  bool best_idle = false;
  int32_t best_served = -1;
  int64_t best_joined = 0;
  for (const auto &kv : stay_) {
    const StayMember &m = kv.second;
    if (kv.first == except || m.blocks.empty())
      continue;
    const int32_t served = demand_.served_of(kv.first);
    if (served < min_served)
      continue;
    const bool idle = m.queued == 0;
    bool better;
    if (best < 0)
      better = true;
    else if (idle != best_idle)
      better = idle;
    else if (served != best_served)
      better = served > best_served;
    else
      better = m.joined < best_joined || (m.joined == best_joined && kv.first < best);
    if (better) {
      best = kv.first;
      best_idle = idle;
      best_served = served;
      best_joined = m.joined;
    }
  }
  if (best < 0)
    return false;
  stay_drop_(best);
  return true;
}

void SchedulerCore::stay_expire_() {
  const int64_t now = block_mgr_.clock();
  while (!stay_idle_fifo_.empty() && std::get<0>(stay_idle_fifo_.front()) <= now) {
    const auto [expire, conv, gen] = stay_idle_fifo_.front();
    stay_idle_fifo_.pop_front();
    auto it = stay_.find(conv);
    // A later pin re-armed it (another gen), or a turn of it waits: the pin
    // stays (it ends at that turn's admission).
    if (it == stay_.end() || it->second.gen != gen || it->second.queued > 0 ||
        it->second.blocks.empty())
      continue;
    // The conversation ended (no turn of it came back in E steps): its turn
    // count is one sample of L, the session length of the default wait bound
    // (set_kv_fair_admission, rule 2). EMA, weight 1/16; O(1).
    const double turns = double(demand_.turns_of(conv));
    if (turns >= 1.0)
      fair_session_turns_ema_ = fair_session_turns_ema_ < 0.0
                                    ? turns
                                    : fair_session_turns_ema_ + (turns - fair_session_turns_ema_) / 16.0;
    stay_spill_(it->second.blocks.data(), static_cast<int32_t>(it->second.blocks.size()));
    stay_unpin_(it->second);
    stay_.erase(it);
    ++stay_expired_;
  }
}

bool SchedulerCore::stay_pin_(int32_t req_idx, const RequestState &req,
                              int32_t released_need) {
  const int32_t conv = req.demand_conv;
  auto it = stay_.find(conv);
  const bool member = it != stay_.end();
  // A conversation that never came back joins only while most arrivals are
  // follow-ups: unique single-turn prompts pin nothing.
  if (!member && demand_.turns_of(conv) < 2 && demand_.return_share() < 0.5)
    return false;
  if (stay_rotate_deficit_ > 0 &&
      (stay_min_turns_ <= 0.0 || double(demand_.turns_of(conv)) >= stay_min_turns_) &&
      (stay_rotate_min_served_ <= 0 || demand_.served_of(conv) >= stay_rotate_min_served_)) {
    // A due request waits for room the running requests hold: this
    // conversation gives it its room instead of keeping it. For a lagging
    // request (service order), only a conversation served more than it does.
    stay_rotate_deficit_ -= std::max(1, released_need);
    ++stay_rotation_skips_;
    if (stay_rotate_min_served_ > 0)
      ++stay_lag_skips_;
    if (!stay_noticed_) {
      stay_noticed_ = true;
      stay_notice_pending_ = true;
    }
    if (member) {
      // Its turn ended and it is not pinned again: copy what it holds now
      // to the host before the finish frees the blocks.
      int32_t held = 0;
      const int32_t *ids = block_mgr_.get_request_blocks(req_idx, &held);
      stay_spill_(ids, std::min(req.num_cached_blocks, held));
      stay_drop_(conv);
    }
    return false;
  }
  int32_t held = 0;
  const int32_t *ids = block_mgr_.get_request_blocks(req_idx, &held);
  const int32_t n = std::min(req.num_cached_blocks, held);
  if (n <= 0)
    return false;
  StayMember &m = member ? it->second : stay_[conv];
  if (!member)
    m.joined = block_mgr_.clock();
  stay_unpin_(m); // a second request of one conversation: the newer pin wins
  m.blocks.assign(ids, ids + n);
  block_mgr_.pin_blocks(m.blocks.data(), n);
  stay_pinned_blocks_ += n;
  ++stay_pinned_;
  ++m.gen;
  stay_idle_fifo_.emplace_back(block_mgr_.clock() + stay_idle_steps_(), conv, m.gen);
  return true;
}

double SchedulerCore::stay_rounds_in_force_() const {
  if (seat_order() == SeatOrder::kArrival)
    return 0.0;
  if (stay_rounds_ > 0.0)
    return stay_rounds_;
  // UNMEASURED (see kStayHostTierRounds): with the host tier on, a dropped
  // pin's blocks spill to host memory instead of being recomputed, and a
  // closed loop with no bound admits a non-member only when nothing runs.
  if (block_mgr_.host_tier_enabled() && stay_overfull_())
    return kStayHostTierRounds;
  // The bound of 2026-11-23 (set_kv_fair_share_slack(0)): L rounds, L = turns
  // per ended conversation. A closed loop of long sessions makes L the
  // session length (about 60 turns for gpt-oss at 120k tokens, 8-14 for
  // Qwen3 at 32k), so no waiting request became due inside a benchmark
  // window (plan section 14.1). The fair share bound below replaces it.
  // With window planes (V4) it stays the default: fair_share_in_force_().
  // window_planes_enabled(), not planes_enabled(): the V4 session shapes
  // measured above are window planes. A state-checkpoint pool (Qwen3.6)
  // takes the fair share path; whether it should not is UNMEASURED.
  if (fair_active_() && stay_wait_factor_ <= 0.0 &&
      (fair_share_off_() || block_mgr_.window_planes_enabled()) && fair_session_turns_ema_ > 0.0)
    return fair_session_turns_ema_;
  return 0.0;
}

int32_t SchedulerCore::fair_share_convs_() const {
  // Conversations in play: KvDemand's, and a closed loop's own count, every
  // conversation holding one request in running_, waiting_, restored_ready_,
  // or restoring_. The larger one stands (KvDemand lacks the conversations that
  // have not come back).
  return std::max<int32_t>(
      std::max(1, demand_last_.conversations + stay_waiting_convs_),
      static_cast<int32_t>(running_.size() + waiting_.size() +
                           restored_ready_.size()) +
          num_restoring());
}

int64_t SchedulerCore::fair_share_steps_() const {
  return static_cast<int64_t>(std::ceil(double(fair_share_convs_()) * fair_finish_gap_ema_));
}

double SchedulerCore::fair_share_resident_(int64_t pool, int64_t demand) const {
  // m: the conversations the pool holds, floor(pool / mean conversation tokens).
  const int32_t convs = std::max(1, demand_last_.conversations + stay_waiting_convs_);
  const double mean = double(demand) / double(convs);
  return std::max(1.0, std::floor(double(pool) / mean));
}

double SchedulerCore::fair_share_bound_(double m) const {
  const double n = double(fair_share_convs_());
  const double share = n * std::max(0.0, fair_finish_gap_ema_); // S
  if (fair_share_slack_ > 0.0)
    return fair_share_slack_ * share; // TND_KV_FAIR_SLACK: a fixed slack
  // Derived: B = K x S / sqrt(rho), rho = N / m, the times the demand overfills
  // the pool (at least 1). plan section 14.8 gives K and the replay behind it.
  const double derived = fair_share_turns_ * share / std::sqrt(std::max(1.0, n / m));
  return fair_share_floor_ ? std::max(share, derived) : derived;
}

bool SchedulerCore::fair_share_in_force_() const {
  // Not with window planes (DeepSeek-V4): there a session is 8 turns of 200k
  // tokens, a whole-session hand-over is what the plan's section 5 measured
  // best, and the replay of section 14.4 costs 10-23 hit points on the V4
  // shapes (lockstep128 96.2 -> 80.3, coding_j8 99.8 -> 76.7). The bound of L
  // rounds stays there, unchanged. window_planes_enabled(), not
  // planes_enabled(): those numbers are V4 window planes; a state-checkpoint
  // pool (Qwen3.6) is not excluded, and that choice is UNMEASURED.
  return fair_active_() && !fair_share_off_() && fair_finish_gap_ema_ >= 0.0 &&
         stay_wait_factor_ <= 0.0 && stay_rounds_in_force_() <= 0.0 &&
         !block_mgr_.window_planes_enabled();
}

int64_t SchedulerCore::fit_lookahead_(int64_t room, int32_t head_idx) const {
  if (room <= 0)
    return 0;
  int64_t min_need = 0;
  for (const auto &e : waiting_.entries()) {
    if (e.second == head_idx)
      continue;
    const int64_t n = need_blocks_(requests_[e.second]);
    if (min_need == 0 || n < min_need)
      min_need = n;
  }
  return min_need > 0 ? room / min_need : 0;
}

bool SchedulerCore::deadline_due_(const RequestState &req, int64_t now_ns) const {
  if (req.deadline_ms <= 0 || step_ns_ema_ <= 0)
    return false;
  const double rows = double(std::max<size_t>(1, running_.size()));
  const double gap = stay_services_ > 0 ? stay_service_ema_ / rows : 0.0;
  const double margin_ns = (1.0 + gap) * double(step_ns_ema_);
  const double left_ns = double(req.deadline_ms) * 1e6 - double(now_ns - req.arrival_time_ns);
  return left_ns <= margin_ns;
}

bool SchedulerCore::set_request_wait_budget_steps(uint64_t req_id, int64_t steps) {
  auto it = req_id_to_idx_.find(req_id);
  if (it == req_id_to_idx_.end())
    return false;
  RequestState &req = requests_[it->second];
  if (req.status != RequestState::WAITING)
    return false;
  req.due_step = steps > 0 ? block_mgr_.clock() + steps : -1;
  return true;
}

int64_t SchedulerCore::stay_bound_steps() const {
  if (lpm_age_steps_ > 0)
    return lpm_age_steps_;
  if (seat_order() == SeatOrder::kArrival)
    return -1;
  const double rounds = stay_rounds_in_force_();
  const double factor = stay_wait_factor_in_force_();
  const bool share = fair_share_in_force_();
  if (rounds <= 0.0 && (factor <= 0.0 || stay_miss_wait_ema_ < 0.0) && !share)
    return -1;
  const int64_t pool = kv_pool_tokens();
  const int64_t demand = demand_last_.tokens + stay_waiting_tokens_;
  if (pool <= 0 || demand <= pool)
    return -1;
  const double think = std::max(0.0, stay_think_ema_);
  const double turn =
      stay_services_ > 0 ? stay_service_ema_ + think : demand_.turn_period();
  // A round: every returning conversation gets one turn while the pool
  // holds m of them, m = floor(pool / mean conversation tokens).
  const int32_t convs = std::max(1, demand_last_.conversations + stay_waiting_convs_);
  const double m = fair_share_resident_(pool, demand);
  const double round = turn * double(convs) / m;
  const int64_t per_step = std::max<int64_t>(
      1, prefill_step_budget_ > 0 ? prefill_step_budget_ : max_batched_tokens_);
  const int64_t refill = pool / per_step;
  if (share) {
    // Fair share: a request that waited longer than this has been passed over
    // by the others. fair_share_bound_ derives it from S, N and m.
    return std::max<int64_t>(
        {int64_t{1}, static_cast<int64_t>(std::ceil(fair_share_bound_(m))), refill});
  }
  if (rounds <= 0.0) {
    // By measured waits: due at c times the wait of misses now, never before
    // one round (the least wait a fair rotation gives) or the refill.
    return std::max<int64_t>({int64_t{1}, static_cast<int64_t>(std::ceil(factor * stay_miss_wait_ema_)),
                              static_cast<int64_t>(std::ceil(round)), refill});
  }
  // Due after 2 rounds less one turn: a due head waits at most one more turn
  // (the next member to finish gives it its room), so no request waits more
  // than 2 rounds while (conversations - m) <= m.
  return std::max<int64_t>(
      {int64_t{1}, static_cast<int64_t>(std::ceil(rounds * round - turn)), refill});
}

SchedulerCore::StaySetStats SchedulerCore::stay_set_stats() const {
  StaySetStats s;
  s.members = static_cast<int32_t>(stay_.size());
  s.pinned = stay_pinned_;
  s.pinned_blocks = stay_pinned_blocks_;
  s.rotations = stay_rotations_;
  s.rotation_skips = stay_rotation_skips_;
  s.expired = stay_expired_;
  s.pressure = stay_pressure_;
  s.bound_steps = stay_bound_steps();
  s.rounds = lpm_age_steps_ > 0 ? 0.0 : stay_rounds_in_force_();
  s.rounds_unmeasured = s.rounds > 0.0 && stay_rounds_ <= 0.0 &&
                        block_mgr_.host_tier_enabled() && stay_overfull_();
  // The fair share bound B = slack x S reads as the server's notice does for a
  // k of rounds: turn_steps = S (a round: every conversation one turn) and
  // rounds = slack.
  const bool share_on = lpm_age_steps_ <= 0 && fair_share_in_force_() && fair_finish_gap_ema_ >= 0.0;
  if (share_on) {
    // rounds = B / S: the multiple of S the bound is now (the fixed slack, or
    // K / sqrt(rho) with the refill floor applied).
    const int64_t share = fair_share_steps_();
    s.rounds = (s.bound_steps > 0 && share > 0) ? double(s.bound_steps) / double(share)
                                                 : std::max(0.0, fair_share_slack_);
    s.share_derived = fair_share_slack_ < 0.0;
    s.share_turns = s.share_derived ? fair_share_turns_ : 0.0;
    s.share_convs = fair_share_convs_();
    const int64_t pool = kv_pool_tokens();
    const int64_t demand = demand_last_.tokens + stay_waiting_tokens_;
    s.share_resident = (pool > 0 && demand > 0) ? fair_share_resident_(pool, demand) : 0.0;
  }
  s.fair = fair_active_();
  s.session_turns = fair_session_turns_ema_;
  s.finish_gap_steps = fair_finish_gap_ema_;
  s.share_steps = fair_finish_gap_ema_ >= 0.0 ? fair_share_steps_() : -1;
  s.share_in_force = fair_share_in_force_();
  s.first_turn_fcfs = fair_first_turn_fcfs_;
  s.due_admissions = fair_due_admissions_;
  s.fit_cap_skips = fair_fit_cap_skips_;
  s.deadline_dues = fair_deadline_dues_;
  s.spilled_blocks = stay_spilled_blocks_;
  s.step_ms = double(step_ns_ema_) / 1e6;
  s.lag_admissions = stay_lag_admissions_;
  s.lag_rotations = stay_lag_rotations_;
  s.lag_skips = stay_lag_skips_;
  s.pin_passes = stay_pin_passes_;
  s.arrival_order = seat_order() == SeatOrder::kArrival;
  s.arrival_order_steps = arrival_order_steps_;
  s.arrival_order_flips = arrival_order_flips_;
  s.wait_factor = stay_wait_factor_in_force_();
  s.miss_wait_steps = stay_miss_wait_ema_;
  s.turn_steps = share_on ? double(fair_share_steps_())
                          : (stay_services_ > 0 ? stay_service_ema_ + std::max(0.0, stay_think_ema_)
                                                : demand_.turn_period());
  return s;
}

const ScheduleResult &SchedulerCore::schedule() {
  draft_reserve_estimate_tokens_ = 0;
  // #7: overlap commits num_computed at schedule time, but a verify step's
  // accepted count is only known AFTER the forward. Overlap mode with
  // drafting requests therefore needs the frame accounting that
  // set_spec_overlap_ok turns on. Inert when no request has
  // num_spec_tokens > 0.
  assert((!overlap_mode_ || num_spec_requests_ == 0 || spec_overlap_ok_) &&
         "overlap mode is incompatible with speculative decoding (#7) "
         "unless set_spec_overlap_ok");
  assert((!frames_on_() || spec_proposer_ == nullptr) &&
         "host-side C++ spec proposer is incompatible with overlap spec frames");
  // Two compiled copies, as fold_rows_: without set_spec_overlap_ok the
  // schedule carries none of the tracked-row code.
  return frames_on_() ? schedule_impl_<true>() : schedule_impl_<false>();
}

int32_t SchedulerCore::cut_to_save_edge(int32_t start, int32_t num_new,
                                        int32_t block_size, bool checkpoints_on,
                                        int32_t tail) {
  if (!checkpoints_on || block_size <= 0 || num_new <= 1)
    return num_new;
  const int32_t end = start + num_new;
  // The edge the next turn can reach: the last edge at or before end - tail
  // (turn_tail_tokens). tail = 0 and an aligned end: no cut.
  const int32_t edge = (std::max(0, end - std::max(0, tail)) / block_size) * block_size;
  if (edge == end)
    return num_new;
  // Both halves keep at least 2 tokens. A 1-token row is labelled a decode
  // row (label_row), and hand_restore_planes_ sets ckpt_save_due only after
  // a prefill row: a 1-token cut row would cost a step and save nothing. A
  // 1-token tail would turn the prompt's last row decode-shaped, a row shape
  // that otherwise only a token-budget cut makes.
  if (edge - start < 2 || end - edge < 2)
    return num_new;
  return edge - start;
}

// After every row of the step is final (apply_decode_hold_ may drop rows), so
// a plane reaches exactly one returned row: the first row of its request that
// leaves schedule(). A row dropped before that keeps the plane pending on the
// request for the next schedule.
//
// Order against the host tier: schedule_impl_ calls this before it takes the
// host copy lists (take_host_copies). checkpoint_block takes a plane from an
// older block when none is free, and with the host tier on that take lists a
// spill of the older block's state. The runner copies a step's spills before
// its saves, so the spill must ride with this step: listed after the
// hand-over, it would run in the next step, after this step's save had
// overwritten the plane, and store the new state under the old block's hash.
// A plane attached here is save-pending until take_host_copies, so no later
// take_plane in this call spills it before its own bytes exist
// (BlockManager::plane_save_pending_).
//
// Save side (H6c). A prompt row that ends on a block edge sets
// ckpt_save_due to that edge. The request's next returned row starts there:
// its slot holds the state after exactly ckpt_save_due tokens until that
// row's forward runs, and the block that ends there is hashed by then (the
// fold of the synchronous loop, or commit_scheduled in overlap mode, both
// before this schedule). So checkpoint_block attaches a plane here and the
// row names it; the model copies the slot into it before the forward. A row
// that starts anywhere else (a preemption, a resume) drops the due save.
//
// Turn end. The save at the prompt's last block edge before its turn tail
// (turn_end_edge_: num_prompt_tokens - turn_tail_tokens(), rounded down to a
// block) is the one the conversation's next turn hits, so it
// goes in the end class (checkpoint_block turn_end): take_plane takes interior
// planes first, and checkpoint_block refuses a chunk-edge save rather than
// take an end plane, so only a later turn end can evict it.
// Every earlier edge of a chunked prompt, and every row of a request that was
// ever preempted (resume_target > 0), keeps the interior class. Run
// (1x H200, Qwen3.6-35B-A3B, c64): without this mark the node
// ended with cached_end=0 and 9,028 planes evicted; the returning-turn hit
// rate fell from 99% (c32) to 35%.
void SchedulerCore::hand_restore_planes_() {
  if (!block_mgr_.state_checkpoints_enabled())
    return;
  save_rows_.clear();
  for (int32_t i = 0; i < result_.num_scheduled; ++i) {
    const int32_t req_idx = result_.req_indices[i];
    RequestState &r = requests_[req_idx];
    result_.restore_plane[i] = r.ckpt_restore_plane;
    r.ckpt_restore_plane = -1;
    const int32_t start = result_.num_computed_tokens[i];
    int32_t plane = -1;
    if (r.ckpt_save_due > 0 && start == r.ckpt_save_due) {
      const bool turn_end =
          r.resume_target == 0 && start == turn_end_edge_(r.num_prompt_tokens, r.turn_tail);
      plane = block_mgr_.checkpoint_block(req_idx, start, turn_end);
    }
    r.ckpt_save_due = 0;
    result_.save_plane[i] = plane;
    if (plane >= 0)
      save_rows_.push_back(i);
    if (result_.is_prefill[i]) {
      const int32_t end = start + result_.num_scheduled_tokens[i];
      if (end > 0 && end % block_size_ == 0)
        r.ckpt_save_due = end;
    }
  }
  // checkpoint_block may take the LRU's oldest plane, which can be one an
  // earlier row of this loop attached: the plane then belongs to the later
  // block. A plane named twice keeps only its last row (two rows on the same
  // block save the same state, so dropping the first loses nothing).
  for (size_t a = 0; a < save_rows_.size(); ++a)
    for (size_t b = a + 1; b < save_rows_.size(); ++b)
      if (result_.save_plane[save_rows_[a]] == result_.save_plane[save_rows_[b]]) {
        result_.save_plane[save_rows_[a]] = -1;
        break;
      }
}

// schedule(); kTrackFrames is frames_on_() (row_ahead, waits_for_room).
template <bool kTrackFrames>
const ScheduleResult &SchedulerCore::schedule_impl_() {
  // Spill gate: the costs move every step (the step-time fit, timed copies);
  // the decision is O(1).
  if (spill_gate_on_)
    spill_gate_update_();
  seat_order_step_();
  // Fair admission: the measured step time of the deadline rule. A gap that
  // follows a step with no work (an idle engine) is not a step time.
  if (fair_active_()) {
    // Under the convoy the step time is the GROUP's round period, not this rank's
    // local gap: the ranks rendezvous, so a local gap would price only this rank's
    // compute. The driver feeds it (note_group_step_ns), so nothing is measured here.
    const int64_t t = steady_ns_();
    if (!ep_convoy_ && last_sched_ran_ && last_sched_ns_ > 0 && t > last_sched_ns_) {
      const int64_t d = t - last_sched_ns_;
      step_ns_ema_ = step_ns_ema_ <= 0 ? d : step_ns_ema_ + (d - step_ns_ema_) / 16;
    }
    last_sched_ns_ = t;
    last_sched_ran_ = !running_.empty() || !waiting_.empty() ||
                      !restored_ready_.empty() || num_restoring() > 0;
    if (!last_sched_ran_)
      fair_last_finish_step_ = -1; // idle: the next finish starts a new gap
  }
  const size_t restore_jobs_before = pending_restores_.size();
  result_.clear();
  // One scheduler step: the time unit of LRFU eviction (BlockManager::tick).
  block_mgr_.tick();
  if (!linger_fifo_.empty())
    linger_expire_();
  if (!stay_idle_fifo_.empty())
    stay_expire_();
  int32_t token_budget = max_batched_tokens_;
  // Rows this step may schedule. Under the EP convoy too: the convoy's pad
  // rows go in rows of the batch past max_num_seqs (BatchAssembler::max_rows,
  //).
  int32_t seq_budget = max_num_seqs_;
  // Per-step prefill-class budget (chunked prefill). INT32_MAX when off.
  int32_t prefill_budget = prefill_step_budget_ > 0
                               ? prefill_step_budget_
                               : std::numeric_limits<int32_t>::max();

  // L2: size this
  // step's prefill budget to the decode load it shares the step with. The
  // decode rows are the running requests whose prompt is complete, counted
  // before Phase 1 schedules anything. The depth-aware cap below uses the
  // same count.
  // Auto-config's derived target (set_prefill_itl_auto) stands in for an
  // operator target in the depth-aware cap only; L2 below stays tied to the
  // operator target.
  const bool itl_auto = prefill_itl_auto_active();
  int32_t running_decode_rows = 0;
  if (prefill_itl_target_ms_ > 0.0 || itl_auto) {
    for (const int32_t idx : running_) {
      const RequestState &r = requests_[idx];
      if (r.num_computed_tokens >= r.num_prompt_tokens)
        ++running_decode_rows;
    }
  }
  // Once the depth fit is ready, the per-chunk cap below bounds the step
  // time with the chunk's depth; L2 then takes the largest bucket, as for a
  // step with no decode rows.
  const bool time_depth_ready =
      (prefill_itl_target_ms_ > 0.0 || itl_auto) &&
      prefill_budget_model_.depth_ready();
  if (prefill_itl_target_ms_ > 0.0 && !prefill_chunk_buckets_.empty()) {
    const int32_t fallback = prefill_step_budget_ > 0
                                 ? prefill_step_budget_
                                 : prefill_chunk_buckets_.back();
    prefill_budget = prefill_budget_model_.choose(
        time_depth_ready ? 0 : running_decode_rows, prefill_chunk_buckets_,
        fallback, prefill_itl_target_ms_);
  }
  // The prompt budget the memory left by the KV pool carries (phase 2 of
  //): the largest measured rung
  // that fits once the pool has grown to what the engine needs now.
  if (prompt_mem_.on()) {
    prompt_mem_last_ = prompt_mem_.decide(kv_need_blocks(), block_mgr_.num_total_blocks());
    prefill_budget = std::min(prefill_budget, prompt_mem_last_.rows);
  }
  // The memory cap bounds whatever the budget and L2 chose: a step past it
  // would need a transient the free device memory cannot carry.
  if (prefill_memory_cap_ > 0)
    prefill_budget = std::min(prefill_budget, prefill_memory_cap_);
  if (oom_prefill_cap_ > 0)
    prefill_budget = std::min(prefill_budget, oom_prefill_cap_);
  // This rank's own memory bound, for its EP convoy report (prompt_rows_bound),
  // then the group's: the smallest bound over the ranks, which every rank pads
  // to (row 6). Inert off the convoy (0).
  {
    int32_t own = 0;
    auto tighter = [&own](int32_t v) {
      if (v > 0)
        own = own > 0 ? std::min(own, v) : v;
    };
    if (prompt_mem_.on())
      tighter(prompt_mem_last_.rows);
    tighter(prefill_memory_cap_);
    tighter(oom_prefill_cap_);
    prompt_rows_bound_ = own;
  }
  if (group_prompt_cap_ > 0)
    prefill_budget = std::min(prefill_budget, group_prompt_cap_);
  // L1 `cut` is in force only when this step can hold the smallest bucket.
  // A budget or a token limit below it would cut every non-final chunk to 0
  // on every step, and a prompt longer than the budget would never run.
  const bool cut_chunks = !prefill_chunk_buckets_.empty() &&
                          prefill_budget >= prefill_chunk_buckets_.front() &&
                          max_batched_tokens_ >= prefill_chunk_buckets_.front();
  // Depth caps (learn_prefill_depth_cap). A step carries at most the smallest
  // cap among its prefill rows: depth_step_cap is that smallest cap so far
  // (INT32_MAX before any capped row), depth_step_rows the prompt rows already
  // scheduled. Inert while the table is empty.
  const bool depth_caps_on = !prefill_depth_caps_.empty();
  int32_t depth_step_cap = std::numeric_limits<int32_t>::max();
  int32_t depth_step_rows = 0;
  // The prompt rows a chunk that starts at `start` may still carry this step;
  // *row_cap gets the chunk's own cap (0 = none covers it).
  auto depth_room = [&](int32_t start, int32_t *row_cap) -> int32_t {
    const int32_t cap = prefill_rows_cap_at(start);
    *row_cap = cap;
    const int32_t step_cap = cap > 0 ? std::min(depth_step_cap, cap) : depth_step_cap;
    if (step_cap == std::numeric_limits<int32_t>::max())
      return step_cap;
    return step_cap - depth_step_rows;
  };
  // Shorten a prefill chunk of `num_new` rows that starts at `start` to the
  // depth room. Returns the new size; *cut says whether the cap shortened it.
  // Atomic prefill: the step's first prefill row is not shortened (a part of
  // a row would never run, and a cap that only ever learns smaller would hold
  // a long prompt forever); its cap still bounds the rows after it.
  auto depth_clamp = [&](int32_t start, int32_t num_new, int32_t *row_cap,
                         bool *cut) -> int32_t {
    *row_cap = 0;
    *cut = false;
    if (!depth_caps_on)
      return num_new;
    const int32_t room = depth_room(start, row_cap);
    if (num_new <= room || (atomic_prefill_ && depth_step_rows == 0))
      return num_new;
    *cut = true;
    // A sliver below one block, left after other prefill rows, waits for the
    // next step: a one-token chunk would be routed as a decode row.
    if (room < block_size_ && depth_step_rows > 0)
      return 0;
    return std::max(0, room);
  };

  // --- L1-A step decision: decode step OR prefill-admit step ---
  // Computed once at the top, BEFORE Phase 1 runs, so the Phase-1 defer guard
  // and the Phase-1.5/Phase-2 short-circuit below both key off it. A "decode
  // step" (!admit_prefill) admits decode rows only and DEFERS every prefill
  // row — Phase-1-originating (chunked-running, preempt-resume) AND Phase-2
  // new-arrival — so num_prefills == 0 and the decode graph replays. A
  // "prefill-admit step" runs the deferred prefill + new arrivals by themselves
  // (zero decode rows => PREFILL_ONLY).
  //
  // v1: phase-decouple is disabled while overlap_mode_ is on; the overlap
  // dual-stream path has its own no-mixed gate sequenced as L1-C (Phase 4).
  bool admit_prefill = true; // default / flag-off: behave as today (co-batch)
  const bool phase_decouple_active = phase_decouple_ && !overlap_mode_;
  if (phase_decouple_active) {
    // Classify the running set into (a) >= 1 pure-decode (post-chunk
    // num_new == 1) and (b) >= 1 pending prefill row (post-chunk num_new > 1:
    // chunked-running or preempt-resume re-prefill). num_new_est MUST mirror
    // the REAL Phase-1 num_new computation (lines ~187-197): the base
    // prompt+output+spec(-computed) term, PLUS the overlap placeholder term
    // when overlap_mode_, PLUS the chunk_fn cap, PLUS the token-budget cap.
    // Mis-estimating here would either de-graph a decode step (false MIXED)
    // or starve a decode (wrongly deferred), so it is computed identically.
    bool any_decode_running = false;
    bool any_running_prefill = false;
    for (int32_t i = 0; i < static_cast<int32_t>(running_.size()); ++i) {
      const RequestState &r = requests_[running_[i]];
      const int32_t owed_est = r.num_prompt_tokens + r.num_output_tokens -
                               r.num_computed_tokens;
      int32_t num_new_est = r.num_prompt_tokens + r.num_output_tokens +
                            draft_slots(r) +
                            (overlap_mode_ ? r.num_output_placeholders : 0) -
                            r.num_computed_tokens;
      if (policy_.chunk_fn) {
        RequestView view = make_view(r);
        // CAP semantics (D-004 fix): the callback bounds num_new, it
        // never replaces it — a constant-returning chunk_fn can no
        // longer inflate a 1-token decode row.
        num_new_est =
            std::min(num_new_est, policy_.chunk_fn(view, token_budget));
      }
      num_new_est = std::min(num_new_est, token_budget);
      // A speculative verify row owes one token plus its K drafts: it is
      // decode-shaped although num_new > 1. (For a non-speculative row,
      // owed == 1 already means num_new == 1, so this clause adds nothing.)
      if (num_new_est == 1 || (owed_est == 1 && num_new_est > 1))
        any_decode_running = true;
      else if (num_new_est > 1)
        any_running_prefill = true;
      if (any_decode_running && any_running_prefill)
        break;
    }

    // Is there ANY prefill to admit this step? A prefill-admit step is only
    // worth pausing the decode cohort for when there is real prefill to do:
    // a Phase-1-originating row (chunked-running / preempt-resume re-prefill)
    // OR a Phase-2 new arrival (waiting_ non-empty). If there is none, never
    // burn a PREFILL_ONLY step — stay a pure DECODE step so the cohort keeps
    // running on the decode graph. With request slots on, a waiting request
    // cannot be admitted while every slot is held, so it is no reason to
    // pause the decode cohort either.
    const bool can_admit = can_admit_waiting_();
    const bool has_pending_prefill = any_running_prefill || can_admit;

    // admit_prefill is TRUE only when there is prefill to do AND it is time:
    // either no decode cohort is running (nothing to pause for), or the
    // stride has elapsed. Otherwise this is a pure DECODE step.
    admit_prefill =
        has_pending_prefill &&
        (!any_decode_running || steps_since_prefill_ >= prefill_stride_);

    if (admit_prefill) {
      steps_since_prefill_ = 0; // PREFILL_ONLY step: reset the stride
    } else if (any_decode_running) {
      ++steps_since_prefill_; // DECODE step with a live cohort
    }
    // (no decode running and no prefill pending => idle step; leave counter)
  }

  // Depth-aware step-time cap (observe_prefill_step_at_depth). Armed only
  // with the ITL target set, the depth fit ready, and decode rows riding in
  // this step: a phase-decoupled prefill step defers its decodes, so it
  // carries none. time_step_work is the depth work of the prompt rows already
  // scheduled (sum of rows x start context); their count is depth_step_rows.
  const int32_t riding_decode_rows =
      (phase_decouple_active && admit_prefill) ? 0 : running_decode_rows;
  // The cap's target: the operator's, else k x the fitted decode step at the
  // riding decode rows (PrefillBudgetModel::auto_itl_target_ms).
  double time_target_ms = prefill_itl_target_ms_;
  if (itl_auto && time_depth_ready && riding_decode_rows > 0)
    time_target_ms = prefill_budget_model_.auto_itl_target_ms(riding_decode_rows);
  const bool time_cap_on =
      time_depth_ready && riding_decode_rows > 0 && time_target_ms > 0.0;
  if (itl_auto && time_cap_on) {
    ++prefill_itl_auto_steps_;
    prefill_itl_auto_last_ms_ = time_target_ms;
    prefill_itl_auto_last_rows_ = riding_decode_rows;
  }
  double time_step_work = 0.0;
  bool time_capped = false;
  // Shorten a prompt chunk of `num_new` rows that starts at `start` so the
  // predicted step time stays under the target. *cut says whether it did.
  auto time_clamp = [&](int32_t start, int32_t num_new, bool *cut) -> int32_t {
    *cut = false;
    if (!time_cap_on)
      return num_new;
    // Atomic prefill: the step's first prompt row is not shortened (a part
    // of a row would never run); it still counts against the rows after it.
    if (atomic_prefill_ && depth_step_rows == 0)
      return num_new;
    const int32_t room = prefill_budget_model_.prompt_rows_room(
        start, riding_decode_rows, depth_step_rows, time_step_work,
        time_target_ms);
    if (num_new <= room)
      return num_new;
    if (depth_step_rows == 0) {
      // The step's first prompt row: at least one block, so prompts progress.
      const int32_t floor_rows = std::max(room, block_size_);
      if (num_new <= floor_rows)
        return num_new;
      *cut = true;
      time_capped = true;
      return floor_rows;
    }
    *cut = true;
    time_capped = true;
    // Less than one block of room after other prompt rows: wait a step.
    return room < block_size_ ? 0 : room;
  };

  // Request priority: a classed head that cannot be admitted for
  // lack of rows or blocks preempts running requests of a larger class. Off
  // while the queue is unclassed (every request at the default priority 0).
  // Before Phase 1, so a victim is never a row of this step's batch.
  const int32_t arrival_preempted =
      waiting_.classed() && admit_prefill && !hold_admission_ ? arrival_preempt_() : 0;

  // --- Phase 1: Schedule running requests ---
  // S2: rows that have
  // already computed part of their prompt go before rows with
  // num_computed_tokens == 0, FIFO within each group.
  std::stable_partition(running_.begin(), running_.end(),
                        [this](int32_t idx) {
                          return requests_[idx].num_computed_tokens > 0;
                        });
  still_running_scratch_.clear();

  // GRAMMAR ROWS STAY OUT OF LOOK-AHEAD. The assembler fills a
  // grammar row's token mask from the grammar's state when the step is
  // assembled; update_from_output advances that state when the step's token
  // is folded. A row scheduled again before the fold would carry the mask of
  // the token before. So, in overlap mode, a request that holds a grammar and
  // has a token in flight waits one step. False whenever no live request
  // holds a grammar: then the loop below does what it did before.
  const bool hold_grammar = overlap_mode_ && num_grammar_requests_ > 0;

  // C++ speculative proposer (Track C PR 1): when attached, pick one step-wide
  // adaptive draft budget `gov_k` across eligible generating decode rows, then
  // propose real per-row suffix continuations into `result_.spec_draft_tokens`.
  // On miss (or governor k == 0), a row emits 0 drafts (plain 1-token decode).
  int32_t gov_k = 0;
  if (spec_proposer_ != nullptr) {
    result_.has_cpp_drafts = true;
    result_.spec_draft_stride = spec_proposer_->max_spec_tokens();
    const size_t need_draft_buf =
        static_cast<size_t>(max_num_seqs_) *
        static_cast<size_t>(result_.spec_draft_stride);
    if (result_.spec_draft_tokens.size() < need_draft_buf)
      result_.spec_draft_tokens.resize(need_draft_buf, 0);
    if (!(phase_decouple_active && admit_prefill)) {
      int32_t eligible_spec_decodes = 0;
      for (int32_t idx : running_) {
        const RequestState &r = requests_[idx];
        if (r.num_spec_tokens > 0 &&
            r.num_computed_tokens >= emit_boundary(r) &&
            owed_tokens(r) == 1) {
          ++eligible_spec_decodes;
        }
      }
      if (eligible_spec_decodes > 0) {
        gov_k = spec_governor_ ? spec_governor_->choose_k(eligible_spec_decodes)
                               : spec_proposer_->max_spec_tokens();
      }
    }
  }
  int32_t row_draft_buf[NgramSuffixProposer::kMaxSupportedSpec];

  for (int32_t i = 0;
       i < static_cast<int32_t>(running_.size()) && seq_budget > 0; ++i) {
    int32_t req_idx = running_[i];
    RequestState &req = requests_[req_idx];

    if (hold_grammar && req.grammar_state && req.num_output_placeholders > 0) {
      still_running_scratch_.push_back(req_idx);
      continue;
    }

    // OVERLAP DEPTH-ONE IN-FLIGHT SKIP: when a request already has an
    // in-flight decode step (num_output_placeholders > 0), its previous
    // step_begin scheduled a decode that the GPU is still processing.
    // Do NOT schedule it again — vLLM's step_with_batch_queue can call
    // schedule() multiple times before update_from_output() folds output,
    // so without this guard num_computed races ahead of num_output_tokens
    // and the request freezes or emits only 1 token.
    //
    // Depth-one overlap means one outstanding step per request at most.
    // The request becomes eligible again when step_end folds its output
    // (num_output_placeholders decrements to 0).
    //
    // Sync path: placeholders stay 0, this is inert. Byte-identical
    // for vllm, vllm_tnd, tnd, trt, trt_accel engines.
    //
    // DEPTH-2 guard (v4.3.23): skip only when this request already has
    // BOTH in-flight frame slots filled (placeholders >= 2, the
    // batch_queue_size=2 cap) AND at least one output token has folded
    // (num_output_tokens > 0). This preserves async overlap at depth-2
    // by construction: under batch_queue_size=2, vLLM issues at most 2
    // schedule() calls before a fold, so placeholders oscillate 1<->2
    // and the request stays PRESENT in req_ids on every step.
    //
    // Depth-one (v4.3.22) used `placeholders > 0` which skipped every
    // decode-decode re-schedule — the request was ABSENT from req_ids
    // on skipped steps, the adapter's _handle_soft_drops misclassified
    // it as dropped, set _announced[rid]=0, and on its NEXT reappearance
    // triggered the resumed path (full all_token_ids resend + worker
    // state rebuild EVERY decode cycle). That soft-drop->resume churn
    // was the +47% ITL p99 mechanism in
    // (soft_drops and resumed totals climbed 1:1, nout=2/3 decode cycles).
    //
    // Depth-2 keeps the request PRESENT on every schedule() call, so
    // _handle_soft_drops sees `dropped = _prev_batch_ids - current_ids
    // = {}` and never fires the resumed path. Churn dies by construction.
    // Empty-schedule waste also drops (num_in_flight_skipped_ stays ~0).
    //
    // The `num_output_tokens > 0` term MUST stay: after prefill,
    // placeholders == 1 from commit_scheduled (c) but num_output_tokens
    // == 0 (no fold yet) — this is the FIRST decode step and MUST be
    // scheduled. Stripping the nout>0 term re-introduces the livelock.
    //
    // Original livelock stays bounded: placeholders oscillate 1<->2,
    // capped at 2; the only path to >2 is a 3rd schedule-before-fold
    // which batch_queue_size=2 structurally forbids.
    if (overlap_mode_ && req.num_output_placeholders >= 2 &&
        req.num_output_tokens > 0) {
      still_running_scratch_.push_back(req_idx);
      ++num_in_flight_skipped_;
      continue;
    }

    // Overlap / schedule-ahead at-max-tokens guard (same intent as vLLM
    // scheduler.py:374-388). When the previously-scheduled (in-flight) step
    // is already certain to reach max_output_tokens, do NOT schedule an extra
    // step for this request — its slot would be wasted and the sampled token
    // discarded. Expressed in TND's confirmed-token accounting: after the
    // in-flight step resolves, the request will have generated at least
    // num_output_tokens + 1 tokens (the +1 is the one guaranteed real token;
    // any speculative draft tokens, #7, may be rejected), so skip once that
    // reaches the cap.
    //
    // Equivalence to vLLM's `num_computed + 2 - num_output_placeholders >=
    // num_prompt + max_tokens`: vLLM advances num_computed at SCHEDULE time
    // (its num_computed = TND's num_computed + num_output_placeholders),
    // whereas TND advances num_computed at output-RETURN time in
    // update_from_output(). Substituting vLLM_computed = TND_computed +
    // placeholders collapses their formula to `TND_computed + 2 >=
    // num_prompt + max`, which is exactly `num_output_tokens + 1 >= max`
    // here (num_computed == num_prompt - 1 + num_output_tokens during decode).
    // Using TND's literal vLLM formula would double-subtract placeholders and
    // mis-fire. Verified equivalent across prompt/max/step combinations.
    //
    // The num_output_placeholders > 0 short-circuit makes this inert on the
    // synchronous path (placeholders stay 0), so existing behavior is
    // bit-identical until the P2 dual-stream driver schedules ahead.
    if (req.num_output_placeholders > 0 && req.max_output_tokens > 0 &&
        req.num_output_tokens + 1 >= req.max_output_tokens) {
      still_running_scratch_.push_back(req_idx);
      continue;
    }

    // Overlap mode: num_computed advances at schedule (commit) time and
    // already reflects the in-flight tokens, while num_output (confirmed) does
    // not — so add num_output_placeholders back to recover the gap to the next
    // un-scheduled position. Collapses to the synchronous formula when
    // overlap is off / placeholders == 0 (mirrors vLLM scheduler.py:390-394).
    // A drafting request behind a frame in flight takes row_ahead's values.
    const RowAhead ahead =
        row_ahead(req, AheadRules{overlap_mode_, kTrackFrames, seq_capacity_},
                  num_owed_after_waits_);
    // owed: tokens still to compute, without the speculative drafts. A verify
    // row owes 1 (computed == prompt + output - 1) plus K drafts; it is
    // decode-shaped, not a prefill chunk.
    const int32_t owed = ahead.owed;
    const int32_t max_drafts = draft_slots(req, owed);
    int32_t row_drafts = max_drafts;
    bool proposed_row = false;
    NgramSuffixProposer::ProposalOutcome proposal_outcome{};
    if (spec_proposer_ != nullptr && max_drafts > 0) {
      if (phase_decouple_active && admit_prefill) {
        // Decode-shaped rows are deferred on prefill-admit steps; skip
        // proposing so proposer stats and index cursors stay exact.
        row_drafts = 0;
      } else {
        const int32_t k_budget = std::min(
            {max_drafts, gov_k, spec_proposer_->max_spec_tokens(),
             std::max(0, token_budget - 1)});
        if (k_budget > 0) {
          // Defer stat recording until after allocate_slots + admission so
          // preemption/stay-drop retries (--i; continue) and deferred rows
          // never double-count proposer calls/hits/misses.
          row_drafts = spec_proposer_->propose(
              req.spec_slot, req.req_id, req.token_ids.data(),
              static_cast<int32_t>(req.token_ids.size()), k_budget,
              row_draft_buf, req.extra_key_lo, req.extra_key_hi,
              /*record_stats=*/false, &proposal_outcome);
          proposed_row = true;
        } else {
          row_drafts = 0;
        }
      }
    }
    int32_t num_new = owed + row_drafts + ahead.in_flight;

    // Apply chunking. CAP semantics (D-004 fix): min(), not replace —
    // the callback can only shrink the row, so decode rows (num_new == 1)
    // are inflatable by no callback bug.
    if (policy_.chunk_fn) {
      RequestView view = make_view(req);
      num_new = std::min(num_new, policy_.chunk_fn(view, token_budget));
    }
    num_new = std::min(num_new, token_budget);
    // Per-step prefill budget: applies to prefill-CLASS rows only —
    // multi-token rows still inside prompt(+output replay). Spec verify
    // rows (computed == prompt + output) and decode rows pass untouched.
    num_new = whole_verify_row(num_new, owed, row_drafts);
    const bool decode_shaped = num_new == 1 || (owed == 1 && num_new > 1);
    const bool prefill_class = num_new > 1 && !decode_shaped &&
                               req.num_computed_tokens <
                                   req.num_prompt_tokens + req.num_output_tokens;
    if (prefill_class)
      num_new = std::min(num_new, prefill_budget);
    // Depth cap: a chunk that starts deep carries at most the rows learned
    // to fit at that depth, next to the prefill rows already in the step.
    int32_t depth_cap_row = 0;
    bool depth_cut = false;
    if (prefill_class)
      num_new = depth_clamp(req.num_computed_tokens, num_new, &depth_cap_row,
                            &depth_cut);
    // Step-time cap: a chunk that starts deep costs more per row.
    bool time_cut = false;
    if (prefill_class)
      num_new = time_clamp(req.num_computed_tokens, num_new, &time_cut);
    // Chunk buckets: a prefill chunk that does not finish the row is cut to
    // the largest bucket that fits, so the forward can replay that bucket's
    // graph. No bucket fits => 0, and the row waits below like a row with no
    // budget left. A finishing chunk (num_new >= owed) keeps its size. When
    // the depth cap or the step-time cap is what left no bucket, the chunk
    // runs eagerly at the capped size: at that depth the cap does not grow,
    // so waiting would never end.
    if (cut_chunks && prefill_class && num_new < owed) {
      const int32_t b = largest_bucket_at_most(prefill_chunk_buckets_, num_new);
      if (b > 0 || !(depth_cut || time_cut))
        num_new = b;
    }
    // State checkpoints: a chunk that finishes the prompt ends on its last
    // block edge, so the next row saves the state there (cut_to_save_edge).
    // Not under chunk buckets (the tail would match no bucket) or atomic
    // prefill (it refuses a partial row).
    if (prefill_class && num_new == owed && !cut_chunks && !atomic_prefill_)
      num_new = cut_to_save_edge(req.num_computed_tokens, num_new, block_size_,
                                 block_mgr_.state_checkpoints_enabled(),
                                 req.turn_tail);
    // A row cut to nothing waits. So does a row behind a frame that the token
    // budget or chunk_fn cut below its 1 + K tokens, and one row_ahead told
    // to wait (min_row = kRowWaits): it runs after the fold. Under
    // set_pad_decode_rows a 1-token (decode) row also costs its pad position.
    // total_tokens below counts the row's one real token. On an EP convoy the
    // rank's report adds the pad position to its T_r (ep_row_shape.h), as the
    // assembler pads a convoy batch too. Pad mode is not reachable on a convoy
    // yet: serve.py and llm.py turn it on only where the model attached no EP
    // dispatcher (mtp_skips_load_decode_graphs) until E3b of
    // turns that switch on.
    const int32_t pad = (pad_decode_rows_ && num_new == 1) ? 1 : 0;
    if (num_new < ahead.min_row || num_new + pad > token_budget) {
      if constexpr (kTrackFrames)
        num_eos_floor_waits_ += static_cast<int64_t>(ahead.floor_only);
      still_running_scratch_.push_back(req_idx);
      continue;
    }

    // Atomic prefill: never emit a row that covers only part of what it
    // still owes. The clamps above may have shortened a running prefill
    // (chunked-running row, preempt-resume re-prefill) to fit the budget
    // left this step; the next chunk would then carry cached context that
    // the active attention backend cannot attend. Defer the row instead —
    // it stays RUNNING and takes a later step whole. See
    // SchedulerCore::set_atomic_prefill for why deferring always makes
    // progress.
    if (atomic_prefill_ && prefill_class) {
      const int32_t owed = req.num_prompt_tokens + req.num_output_tokens +
                           draft_slots(req) +
                           (overlap_mode_ ? req.num_output_placeholders : 0) -
                           req.num_computed_tokens;
      if (num_new < owed) {
        still_running_scratch_.push_back(req_idx);
        continue;
      }
    }

    // L1-A Phase-1 defer guard. On a decode step (!admit_prefill), a running
    // request whose post-chunk num_new > 1 would emit a Phase-1 prefill row
    // (is_prefill[out] = num_new > 1 at the result-record below) and de-graph
    // the whole batch. Defer it instead: re-queue it into running_ unchanged
    // and skip it this step. This handles BOTH Phase-1-originating prefill
    // sources — chunked-running (a request popped off waiting_ and set RUNNING
    // by Phase 2 last step, re-prefilling its next chunk here) and
    // preempt-resume re-prefill (num_computed reset to 0, num_output preserved
    // => num_new > 1). Pure decodes (num_new == 1) are NEVER deferred, so the
    // running decode cohort stays fully batched and graphed. Deferring does
    // NOT touch num_computed, so chunk accumulation across steps is identical
    // to the co-batched path — only the step each chunk lands on changes.
    if (phase_decouple_active && !admit_prefill && !decode_shaped) {
      still_running_scratch_.push_back(req_idx);
      continue;
    }

    // L1-A SYMMETRIC Phase-1 guard. On a prefill-admit step, the converse
    // hazard: a running PURE DECODE (num_new == 1) co-batched with the
    // admitted prefill (deferred chunks + Phase-2 arrivals) would make the
    // step MIXED and de-graph it. Defer the decode instead — re-queue it
    // unchanged (num_computed / num_output untouched) so it simply runs on
    // the next DECODE step. Chunked-running prefills (num_new > 1) are NOT
    // deferred here (Phase 1 schedules them) and Phase 2 admits new arrivals,
    // so the admit step carries prefill rows only (num_prefills > 0,
    // num_decodes == 0 => PREFILL_ONLY). The decode cohort is paused for
    // exactly this one periodic admit step and runs fully batched the next
    // step (continuous batching preserved — temporal pause, not a batch cut).
    if (phase_decouple_active && admit_prefill && decode_shaped) {
      still_running_scratch_.push_back(req_idx);
      continue;
    }

    // The reservation: num_new positions from num_computed, or row_ahead's
    // span behind a frame.
    int32_t reserve = std::max(num_new, ahead.span);
    int32_t needed_scratch =
        (req.num_prompt_tokens + req.max_output_tokens + (reserve - num_new) +
         block_size_ - 1) /
        block_size_;
    if (needed_scratch > static_cast<int32_t>(block_scratch_.size())) {
      block_scratch_.resize(needed_scratch * 2);
    }
    // TEST-ONLY (set_short_reservation_for_test): one block fewer behind a
    // frame. The block-table guarantee of the batch assembler is what T4
    // checks with it.
    if constexpr (kTrackFrames) {
      if (short_reservation_for_test_ && ahead.span > 0)
        reserve = std::max(1, reserve - block_size_);
    }

    // Allocate blocks
    auto alloc = block_mgr_.allocate_slots(
        req_idx, req.num_computed_tokens, reserve, req.block_hash_lo.data(),
        req.block_hash_hi.data(),
        static_cast<int32_t>(req.block_hash_lo.size()), block_scratch_.data());

    if (!alloc.success) {
      // Stay set: a pin gives way before any running request is preempted
      // (and before an LPM hold): one whole conversation, then retry.
      if (stay_pinned_ > 0 && stay_drop_victim_(-1)) {
        ++stay_pressure_;
        --i;
        continue;
      }
      // LPM hold: a waiting request's hold gives way before any running
      // request is preempted. Release one and retry this row.
      if (!lpm_holders_.empty() && release_worst_hold_(-1)) {
        --i;
        continue;
      }
      // Preempt and retry
      if (i < static_cast<int32_t>(running_.size())) {
        int32_t preempted_j = preempt_lowest_priority(i);
        if (preempted_j >= 0) {
          --i; // Retry current request or move to next if current was preempted
          continue;
        }
      }
      // Can't preempt anyone — skip
      still_running_scratch_.push_back(req_idx);
      continue;
    }

    // Fit cap: a row that outgrew its reservation raises it (O(1)).
    fit_grow_(req_idx, req);

    // Window planes (no-op when off): hold the blocks this step reads and
    // writes. The pool is sized so this never fails; if it does, the row waits
    // a step, as when no block is free.
    if (!block_mgr_.sync_window_planes(req_idx, req.num_computed_tokens, reserve,
                                       req.num_prompt_tokens)) {
      still_running_scratch_.push_back(req_idx);
      continue;
    }
    draft_reserve_estimate_tokens_ +=
        std::max<int64_t>(0, static_cast<int64_t>(reserve) - num_new);


    // Record in result
    int32_t out = result_.num_scheduled++;
    result_.req_ids[out] = req.req_id;
    result_.req_indices[out] = req_idx;
    result_.num_scheduled_tokens[out] = num_new;
    result_.num_computed_tokens[out] =
        req.num_computed_tokens + ahead.start_shift;
    // Behind a verify frame the start above is a lower bound; the device
    // adds the frame's extra accepted drafts (A4). Only this copy writes it.
    if constexpr (kTrackFrames)
      result_.shift_from_carry[out] = static_cast<uint8_t>(ahead.start_shift);
    result_.is_new_request[out] = false;
    result_.req_slot[out] = req.slot;
    // Multi-token steps MUST go through the prefill (varlen) attention
    // path — the decode path assumes exactly 1 token per request. After a
    // preempt/resume, num_computed is reset to 0 while num_output_tokens
    // is preserved; once the prompt is re-prefilled, num_new becomes
    // num_output_tokens (the K/V we need to recompute), which can be >1
    // even though num_computed == num_prompt_tokens. Classify by chunk
    // size, not by prompt-vs-output position; a speculative verify row is
    // the exception. label_row writes is_prefill and spec_k.
    label_row(result_, out, num_new, row_drafts);
    if (proposed_row) {
      if (result_.spec_k[out] == 0) {
        proposal_outcome.source = NgramSuffixProposer::HitSource::kNone;
        proposal_outcome.draft_tokens = 0;
      } else {
        proposal_outcome.draft_tokens = result_.spec_k[out];
      }
      spec_proposer_->record_proposal(proposal_outcome);
    }
    if (spec_proposer_ != nullptr && result_.spec_k[out] > 0) {
      std::memcpy(result_.spec_draft_tokens.data() +
                      static_cast<size_t>(out) *
                          static_cast<size_t>(result_.spec_draft_stride),
                  row_draft_buf,
                  static_cast<size_t>(result_.spec_k[out]) * sizeof(int32_t));
    }
    // A row emits a token only when it reaches emit_boundary: the prompt
    // end, or a resumed request's target (prompt + output at preemption).
    // A prompt chunk short of the prompt end, and a resumed request's
    // prompt row and replay chunks short of the target, emit nothing: the
    // token they sample is not the next token of the answer. The fold gate
    // in fold_rows_ uses the same boundary.
    result_.emits_token[out] = row_emits(req, num_new);

    token_budget -= num_new + pad;
    if (prefill_class) {
      prefill_budget -= num_new;
      time_step_work += static_cast<double>(num_new) *
                        static_cast<double>(req.num_computed_tokens);
      depth_step_rows += num_new;
      if (depth_cap_row > 0)
        depth_step_cap = std::min(depth_step_cap, depth_cap_row);
    }
    seq_budget--;
    still_running_scratch_.push_back(req_idx);
    result_.total_tokens += num_new;
  }

  // Any remaining in running_ just get appended
  // (Arrival preemptions ran before Phase 1 and are not Phase 1's.)
  for (int32_t i = still_running_scratch_.size() + result_.num_preempted -
                   arrival_preempted;
       i < static_cast<int32_t>(running_.size()); ++i) {
    still_running_scratch_.push_back(running_[i]);
  }
  running_ = still_running_scratch_;

  // L1-A: on a decode step, no prefill is admitted — skip Phase 1.5 (LPM
  // reorder) and Phase 2 (new-arrival admission) entirely so the step carries
  // ZERO prefill rows. On a prefill-admit step both run as today and, with the
  // Phase-1 guard above having deferred every decode-step prefill row, the
  // admitted prefill (deferred chunks + new arrivals) lands on its own
  // PREFILL_ONLY step. When phase_decouple is off, admit_prefill is always true
  // and this is a no-op wrapper (bit-identical baseline).
  //
  // an EP rank holding admission (hold_admission_) skips both
  // phases too, so its new turns wait for the step the group reads together.
  if (admit_prefill && !hold_admission_) {

    // Stay set & seat order: keep waiting first-turn counts fresh whenever
    // stay_set is configured or the host tier is enabled, so seat_order() and
    // stay_bound_steps() see live demand before Phase 1.5 and Phase 2 run.
    if ((stay_on_ && enable_caching_ && fit_cap_) ||
        block_mgr_.host_tier_enabled()) {
      stay_waiting_tokens_ = 0;
      stay_waiting_convs_ = 0;
      for (const auto &e : waiting_.entries()) {
        const RequestState &w = requests_[e.second];
        if (w.demand_conv >= 0 && demand_.turns_of(w.demand_conv) < 2) {
          stay_waiting_tokens_ += w.num_prompt_tokens;
          ++stay_waiting_convs_;
        }
      }
    }
    sync_seat_order_();

    // --- Phase 1.5: Cache-aware reorder (LPM) ---
    // Arrival order under the host tier skips the reorder: every key is the arrival priority.
    if (seat_order() == SeatOrder::kStaySet && lpm_scheduling_ &&
        enable_caching_ && !waiting_.empty()) {
      lpm_dirty_ = true;
      // Snapshot entry indices (update_priority mutates the heap)
      const auto &entries = waiting_.entries();
      waiting_indices_scratch_.clear();
      for (const auto &e : entries) {
        waiting_indices_scratch_.push_back(e.second);
      }

      // A2 age: a request that has waited lpm_age_steps_ steps or more
      // goes ahead of every hit (key below any cache key), FCFS among the
      // aged. Cache keys are -num_cached * 1e6 (+ a small FCFS tiebreak), so
      // they stay above -1e15 for any pool this engine can address.
      constexpr double kAgedBase = -1e15;
      const int64_t now = block_mgr_.clock();
      // Stay set: a request that waited the rotation bound is due and goes
      // ahead of the hits, as an aged one (set_kv_stay_set).
      const int64_t age_steps =
          lpm_age_steps_ > 0 ? lpm_age_steps_
                             : (stay_active_() ? std::max<int64_t>(0, stay_bound_steps()) : 0);
      const bool stay_sum = stay_active_();
      // Fair admission, rule 1 (set_kv_fair_admission): a first turn whose
      // hit is under half its prompt keeps its FCFS priority.
      const bool first_turn_fcfs = fair_active_();
      const int64_t deadline_now = first_turn_fcfs && step_ns_ema_ > 0 ? steady_ns_() : 0;
      // Service order (set_kv_stay_service_order): a request whose
      // conversation has served fewer turns than one holding room now goes
      // ahead of the hits, fewest served first. Keys between the aged ones
      // and the hits (a hit key is >= -1e6 x blocks of a sequence).
      constexpr double kLagBase = -1e14;
      constexpr double kLagStep = 1e10;
      const int32_t lag_max_served = stay_service_active_() ? stay_max_served_() : -1;
      for (int32_t req_idx : waiting_indices_scratch_) {
        RequestState &req = requests_[req_idx];
        // A stated deadline the queue is about to miss makes the request due.
        if (deadline_now > 0 && req.due_step < 0 && deadline_due_(req, deadline_now)) {
          req.due_step = now;
          ++fair_deadline_dues_;
        }
        const bool aged = (age_steps > 0 && now - req.queued_step >= age_steps) ||
                          (req.due_step >= 0 && now >= req.due_step);
        if (req.block_hash_lo.empty()) {
          if (aged)
            waiting_.update_priority(req_idx, kAgedBase + req.priority);
          continue;
        }

        int32_t num_hashes = static_cast<int32_t>(req.block_hash_lo.size());
        // GPU blocks, then host-tier blocks when that tier is on.
        int32_t num_cached = block_mgr_.prefix_hit_blocks(
            req.block_hash_lo.data(), req.block_hash_hi.data(), num_hashes);

        // A2 hold: take a reference on the hit now, so the running requests'
        // allocations cannot evict it while this request waits. Only a
        // request that holds nothing yet (a partial request already holds
        // its hit from a failed admission).
        if (lpm_hold_ && num_cached > 0 && !req.lpm_hold &&
            req.num_computed_tokens == 0) {
          int32_t held = 0;
          block_mgr_.get_request_blocks(req_idx, &held);
          const int32_t got =
              held == 0 ? block_mgr_.hold_prefix(req_idx, req.block_hash_lo.data(),
                                                 req.block_hash_hi.data(), num_hashes)
                        : 0;
          if (got > 0) {
            req.lpm_hold = true;
            req.held_blocks = got;
            held_blocks_total_ += got;
            // The hold now counts these blocks; a reservation on them ends.
            if (!linger_by_block_.empty()) {
              int32_t c = 0;
              const int32_t *ids = block_mgr_.get_request_blocks(req_idx, &c);
              linger_match_(ids, c, /*dry_run=*/false);
            }
            lpm_holders_.push_back(req_idx);
            ++lpm_holds_taken_;
          }
        }

        double key;
        const int32_t lead = aged ? 0 : stay_service_lead_(req.demand_conv, lag_max_served);
        if (aged) {
          key = kAgedBase + req.priority;
        } else if (lead > 0) {
          // The ordinal stays far below kLagStep, so it orders within a lead
          // step and is exact at this base (spacing 1/64 near 1e14).
          key = kLagBase + double(std::min(lead - 1, 999)) * kLagStep + req.priority;
        } else if (num_cached == 0) {
          // A3: no cached block (any more) → back to the FCFS priority, not
          // the cache priority an earlier probe gave it.
          key = req.priority;
        } else if (first_turn_fcfs && req.demand_conv >= 0 &&
                   demand_.turns_of(req.demand_conv) < 2 &&
                   2 * int64_t{num_cached} * block_size_ < req.num_prompt_tokens) {
          // Its hit is a prefix it shares with other conversations (a system
          // prompt), not its own earlier turn, and most of its prompt is new
          // work: no lead over an older request.
          key = req.priority;
          ++fair_first_turn_fcfs_;
        } else {
          // More cached blocks → lower (better) priority.
          // Subtract a large offset so cached requests always beat
          // non-cached. Tiebreak: original FCFS priority for stable ordering
          // among equal hits: the ordinal x 1e-3 stays under one block's
          // 1e6 for 1e9 arrivals and above the double spacing (about 2e-6 at
          // 1e4 blocks), so adjacent arrivals never tie.
          key = -static_cast<double>(num_cached) * 1e6 + req.priority * 1e-3;
        }
        // A changed key is one reorder; a steady queue adds nothing per step (F6).
        // One lookup reads and updates the key (step-2 gate, 2026-11-29).
        if (waiting_.update_priority_if_changed(req_idx, key)) ++lpm_reorders_;
      }
    }

    // --- Phase 2: Schedule waiting requests ---
    // Prefill-admission cap: how many running requests are still in their
    // prompt phase (chunked continuations and preempt-resume re-prefills
    // included). With the cap on, Phase 2 admits only up to the cap; the
    // rest of waiting_ keeps its order. Counted on the running set as it
    // stands after Phase 1: in overlap mode num_computed advanced at
    // schedule time, so a row that finished its prompt this step frees a
    // slot now; in sync mode it frees one at the next step.
    int32_t prefill_seqs = 0;
    if (max_prefill_seqs_ > 0) {
      for (int32_t i = 0; i < static_cast<int32_t>(running_.size()); ++i) {
        const RequestState &r = requests_[running_[i]];
        if (r.num_computed_tokens < r.num_prompt_tokens)
          ++prefill_seqs;
      }
    }
    // S2's partial-first pick (below) walks every waiting entry, so doing it per
    // admission is O(waiting^2) a step: 256 waiting rows cost ~65k reads of a
    // request each step, on the hot path this engine exists to keep short. The
    // answer is the same for the whole loop, so ask it once. A WAITING request
    // carries computed tokens only where the prefix fast-forward below advanced
    // it and the admission then stopped without it: `num_new <= 0`, the atomic-
    // prefill refusal, or `!alloc.success`. `add_request` pushes 0 and `_preempt`
    // resets to 0, and every one of those three leaves this loop, so the set
    // cannot grow while the loop runs.
    bool waiting_has_partial = false;
    for (const auto &entry : waiting_.entries()) {
      if (requests_[entry.second].num_computed_tokens > 0) {
        waiting_has_partial = true;
        break;
      }
    }
    seq_budget = std::min(seq_budget, spec_admit_cap_());

    // Priority Phase 2a: promote requests whose detached host-tier restore
    // completed (RESTORED_READY -> RUNNING). Their prefix blocks and resume
    // window planes are already GPU-resident and hashed, so allocate_slots
    // allocates only the suffix blocks with 0 restore ops and 0 re-prefill.
    while (!restored_ready_.empty() && seq_budget > 0 && token_budget > 0) {
      if (max_prefill_seqs_ > 0 && prefill_seqs >= max_prefill_seqs_)
        break;
      if (request_slots_ && free_slots_.empty())
        break;
      const RestoredReadyEntry ready_ent = restored_ready_.front();
      const int32_t req_idx = ready_ent.req_idx;
      RequestState &req = requests_[req_idx];
      if (waits_for_room(kTrackFrames, req))
        break;

      int32_t num_new = req.num_prompt_tokens - req.num_computed_tokens;
      if (policy_.chunk_fn) {
        RequestView view = make_view(req);
        num_new = std::min(num_new, policy_.chunk_fn(view, token_budget));
      }
      num_new = std::min(num_new, token_budget);
      num_new = std::min(num_new, prefill_budget);
      int32_t depth_cap_row = 0;
      bool depth_cut = false;
      num_new = depth_clamp(req.num_computed_tokens, num_new, &depth_cap_row,
                            &depth_cut);
      bool time_cut = false;
      num_new = time_clamp(req.num_computed_tokens, num_new, &time_cut);
      if (cut_chunks &&
          num_new < req.num_prompt_tokens - req.num_computed_tokens) {
        const int32_t b = largest_bucket_at_most(prefill_chunk_buckets_, num_new);
        if (b > 0 || !(depth_cut || time_cut))
          num_new = b;
      }
      // State checkpoints (see Phase 1): a promoted row that finishes the
      // prompt ends on its last block edge, so the next row saves the state
      // there. Without the cut a restored turn left no checkpoint at its end,
      // and the conversation's next turn hit the prompt's earlier edge.
      if (!cut_chunks && !atomic_prefill_ &&
          num_new == req.num_prompt_tokens - req.num_computed_tokens)
        num_new = cut_to_save_edge(req.num_computed_tokens, num_new, block_size_,
                                   block_mgr_.state_checkpoints_enabled(),
                                   req.turn_tail);
      if (num_new <= 0)
        break;
      if (atomic_prefill_ &&
          num_new < req.num_prompt_tokens - req.num_computed_tokens)
        break;

      int32_t needed_scratch =
          (req.num_prompt_tokens + req.max_output_tokens + block_size_ - 1) /
          block_size_;
      if (needed_scratch > static_cast<int32_t>(block_scratch_.size()))
        block_scratch_.resize(needed_scratch * 2);

      const int32_t max_cached =
          request_slots_ && !block_mgr_.window_ring_enabled()
              ? req.num_computed_tokens / block_size_
              : -1;
      auto alloc = block_mgr_.allocate_slots(
          req_idx, req.num_computed_tokens, num_new, req.block_hash_lo.data(),
          req.block_hash_hi.data(),
          static_cast<int32_t>(req.block_hash_lo.size()),
          block_scratch_.data(), max_cached);
      while (!alloc.success && !lpm_holders_.empty() &&
             release_worst_hold_(req_idx)) {
        alloc = block_mgr_.allocate_slots(
            req_idx, req.num_computed_tokens, num_new,
            req.block_hash_lo.data(), req.block_hash_hi.data(),
            static_cast<int32_t>(req.block_hash_lo.size()),
            block_scratch_.data(), max_cached);
      }
      while (!alloc.success && stay_pinned_ > 0 &&
             stay_drop_victim_(req.demand_conv)) {
        ++stay_pressure_;
        alloc = block_mgr_.allocate_slots(
            req_idx, req.num_computed_tokens, num_new,
            req.block_hash_lo.data(), req.block_hash_hi.data(),
            static_cast<int32_t>(req.block_hash_lo.size()),
            block_scratch_.data(), max_cached);
      }
      if (!alloc.success)
        break;
      if (!block_mgr_.sync_window_planes(req_idx, req.num_computed_tokens, num_new,
                                         req.num_prompt_tokens)) {
        // Undo the promotion cleanly so newly allocated suffix blocks / window
        // ring never leak on req_idx; restored prefix blocks are already hashed
        // in GPU cache, so re-queuing in WAITING hits them directly next step.
        restored_ready_.pop_front();
        restoring_blocks_ -= ready_ent.reserved_blocks;
        fit_release_(req);
        block_mgr_.free_request(req_idx);
        req.num_computed_tokens = 0;
        req.status = RequestState::WAITING;
        waiting_.push(req.priority, req_idx, req.client_priority);
        break;
      }
      // State checkpoints: the request resumes past token 0, so it needs the
      // linear state after those tokens, as at a synchronous admission below.
      // The restore job reserved the plane (or held the one on the GPU) and
      // commit_async_restore attached it to the hit's last block; this names it
      // to the row (ScheduleResult::restore_plane). A miss means the plane left
      // between the job and now: undo the promotion as above and recompute the
      // prompt from token 0, never start on a slot that holds no state.
      req.ckpt_restore_plane = -1;
      req.ckpt_restore_tokens = 0;
      if (req.num_computed_tokens > 0 && block_mgr_.state_checkpoints_enabled()) {
        const int32_t plane =
            block_mgr_.restore_checkpoint(req_idx, req.num_computed_tokens);
        if (plane < 0) {
          restored_ready_.pop_front();
          restoring_blocks_ -= ready_ent.reserved_blocks;
          fit_release_(req);
          block_mgr_.free_request(req_idx);
          req.num_computed_tokens = 0;
          req.ckpt_restore_missed = true;
          req.status = RequestState::WAITING;
          waiting_.push(req.priority, req_idx, req.client_priority);
          break;
        }
        req.ckpt_restore_plane = plane;
        req.ckpt_restore_tokens = req.num_computed_tokens;
      }
      block_mgr_.retire_end_groups(req_idx);

      restored_ready_.pop_front();
      restoring_blocks_ -= ready_ent.reserved_blocks;
      req.status = RequestState::RUNNING;
      take_spec_slot_(req);
      if (req.admitted_step < 0)
        req.admitted_step = block_mgr_.clock();
      req.due_step = -1;
      if (request_slots_) {
        req.slot = free_slots_.back();
        free_slots_.pop_back();
      }
      running_.push_back(req_idx);
      fit_grow_(req_idx, req);
      if (overlap_mode_)
        req.preempt_grace = kPreemptGraceSteps;

      int32_t out = result_.num_scheduled++;
      result_.req_ids[out] = req.req_id;
      result_.req_indices[out] = req_idx;
      result_.num_scheduled_tokens[out] = num_new;
      result_.num_computed_tokens[out] = req.num_computed_tokens;
      result_.is_new_request[out] = true;
      result_.req_slot[out] = req.slot;
      result_.is_prefill[out] = true;
      result_.spec_k[out] = 0;
      result_.emits_token[out] = row_emits(req, num_new);

      token_budget -= num_new;
      prefill_budget -= num_new;
      time_step_work += static_cast<double>(num_new) *
                        static_cast<double>(req.num_computed_tokens);
      depth_step_rows += num_new;
      if (depth_cap_row > 0)
        depth_step_cap = std::min(depth_step_cap, depth_cap_row);
      seq_budget--;
      ++prefill_seqs;
      result_.total_tokens += num_new;
    }

    if (score_gate_)
      gate_held_scratch_.assign(requests_.size(), 0);
    // Stay set: the rotation bound for this step, and whether nothing runs
    // (then the head may rotate pins at once: holding them would idle the
    // engine).
    const bool stay = stay_active_();
    const int64_t stay_bound = stay ? stay_bound_steps() : -1;
    const bool stay_idle = running_.empty() && restored_ready_.empty() &&
                           num_restoring() == 0;
    stay_rotate_deficit_ = 0;
    stay_rotate_min_served_ = 0;
    // Service order (set_kv_stay_service_order): read once per refusal below,
    // since admissions in this loop change who runs.
    const bool service = stay && stay_service_active_();
    // A2 no head-of-line stop (fair admission): once the fit cap refuses a
    // head that is not due, later requests that fit are tried, at most
    // fit_lookahead of them (fit_lookahead_). gate_held_scratch_ then marks
    // the requests passed over in this step, as the score gate does.
    bool fit_skipping = false;
    int64_t fit_lookahead = 0;
    // Pin pass (set_kv_stay_pin_pass): once a head is refused, only requests
    // whose conversation holds a pin are tried behind it; the others keep
    // their place (marked in gate_held_scratch_).
    bool pin_pass = false;
    while (!waiting_.empty() && seq_budget > 0 && token_budget > 0) {
      if (max_prefill_seqs_ > 0 && prefill_seqs >= max_prefill_seqs_)
        break; // the cap is full; the head of waiting_ keeps its place
      // Request slots on and every slot held (running, or FINISHING with a
      // token in flight): stop admitting before the fast-forward or allocation
      // touch the head of waiting_, which keeps its place.
      if (request_slots_ && free_slots_.empty())
        break;
      auto [priority, req_idx] = waiting_.peek();
      // Request priority: the class goes before the key in both
      // picks below. Unclassed, every class reads as 0 and the picks are
      // today's.
      const bool classed = waiting_.classed();
      auto cls = [&](int32_t idx) {
        return classed ? requests_[idx].client_priority : 0;
      };
      if (pin_pass) {
        // Pin pass: the next request of a conversation that holds a pin, in
        // queue order (pin_pass_list_, built once at the refusal).
        if (pin_pass_at_ >= pin_pass_list_.size())
          break;
        req_idx = pin_pass_list_[pin_pass_at_++].second;
        priority = 0.0;
        if (requests_[req_idx].status != RequestState::WAITING)
          continue;
      } else if (score_gate_ || fit_skipping) {
        // The same order as below (partial first, then class, then priority,
        // then index), without the requests the gate already held this step.
        int32_t best = -1;
        double best_p = 0.0;
        int32_t best_c = 0;
        bool best_partial = false;
        for (const auto &entry : waiting_.entries()) {
          if (gate_held_scratch_[entry.second])
            continue;
          const bool partial = requests_[entry.second].num_computed_tokens > 0;
          const int32_t c = cls(entry.second);
          if (best < 0 || (partial && !best_partial) ||
              (partial == best_partial &&
               (c < best_c ||
                (c == best_c &&
                 (entry.first < best_p ||
                  (entry.first == best_p && entry.second < best)))))) {
            best = entry.second;
            best_p = entry.first;
            best_c = c;
            best_partial = partial;
          }
        }
        if (best < 0)
          break; // every waiting request was held this step
        priority = best_p;
        req_idx = best;
      } else if (waiting_has_partial) {
        for (const auto &entry : waiting_.entries()) {
          if (requests_[entry.second].num_computed_tokens > 0) {
            const int32_t c = cls(entry.second);
            const int32_t cur_c = cls(req_idx);
            if (requests_[req_idx].num_computed_tokens == 0 || c < cur_c ||
                (c == cur_c &&
                 (entry.first < priority ||
                  (entry.first == priority && entry.second < req_idx)))) {
              priority = entry.first;
              req_idx = entry.second;
            }
          }
        }
      }
      RequestState &req = requests_[req_idx];
      // A preempted drafting request whose rows are still in flight, with a
      // full list: re-admitting it could push a fourth entry. Stop admitting
      // until a fold makes room; the head of waiting_ keeps its place.
      if (waits_for_room(kTrackFrames, req))
        break;
      bool was_due = false;

      // A1 fit cap (see set_fit_cap): admit only while the running set's
      // projected need plus this request's fits the pool. A request too big
      // for the pool alone goes when nothing runs. Otherwise stop: the
      // request keeps its place and later requests do not pass it.
      if (fit_cap_) {
        const int64_t pool = block_mgr_.num_total_blocks();
        const int64_t need = need_blocks_(req);
        // Reservations of finished requests count, except the ones this
        // candidate's own hit would take.
        int64_t linger = linger_blocks_total_;
        if (linger > 0 && !req.block_hash_lo.empty()) {
          const int32_t nh = static_cast<int32_t>(req.block_hash_lo.size());
          if (static_cast<int32_t>(cache_probe_scratch_.size()) < nh)
            cache_probe_scratch_.resize(nh);
          const int32_t hit = block_mgr_.find_longest_cache_hit(
              req.block_hash_lo.data(), req.block_hash_hi.data(), nh,
              cache_probe_scratch_.data());
          linger -= linger_match_(cache_probe_scratch_.data(), hit, /*dry_run=*/true);
        }
        const int64_t others = running_need_blocks_ + linger;
        // Stay set: a request whose conversation holds no pin also counts
        // every pin, so it never takes part of a pinned conversation. The
        // rotation below is what makes room; the probe in
        // `waiting_head_admissible` only PREDICTS it, and must not change it.
        const StayMember *own =
            stay && req.demand_conv >= 0 ? stay_find_(req.demand_conv) : nullptr;
        const bool own_pin = own != nullptr && !own->blocks.empty();
        const int64_t pins = stay && !own_pin ? stay_pinned_blocks_ : 0;
        // Due: waited the bound, or past the budget its client stated.
        const int64_t waited = block_mgr_.clock() - req.queued_step;
        was_due = (stay_bound > 0 && waited >= stay_bound) ||
                  (req.due_step >= 0 && block_mgr_.clock() >= req.due_step);
        // Pin pass: behind a refused head only a request with its own pin is
        // tried (its pin already counts against the head).
        if (pin_pass && !own_pin)
          continue;
        if (fit_cap_over_(others + pins, need, pool)) {
          bool fits = false;
          // Service order: the most turns served by a conversation that holds
          // room now, against this one's. Read only for a head that is
          // refused, not due, and not the first behind a refused head.
          const int32_t lead =
              service && !pin_pass && !stay_idle && !was_due
                  ? stay_service_lead_(req.demand_conv, stay_max_served_())
                  : 0;
          // Rotation: a due head drops whole pinned conversations until it
          // fits; if that is not enough, the next member to finish is not
          // pinned (stay_pin_).
          if (stay && (stay_idle || was_due)) {
            // Pins are dropped only when that makes the head fit; while the
            // running requests alone leave too little room, the pins stay and
            // the members that finish next are not pinned (stay_pin_).
            if (others == 0 || others + need <= pool) {
              while (others + stay_pinned_blocks_ + need > pool &&
                     stay_drop_victim_(req.demand_conv, stay_min_turns_)) {
                ++stay_rotations_;
                if (!stay_noticed_) {
                  stay_noticed_ = true;
                  stay_notice_pending_ = true;
                }
              }
              // With a turn floor, members below it keep their pins: the
              // head fits only if the eligible ones made the room.
              fits = stay_min_turns_ <= 0.0 || others == 0 ||
                     others + stay_pinned_blocks_ + need <= pool;
            } else {
              stay_rotate_deficit_ = others + need - pool;
            }
          } else if (lead > 0) {
            // Service order: this conversation has served fewer turns than one
            // that holds room. Pins of conversations served more than it go,
            // idle members first, then the most served, until it fits; if the
            // running requests hold the rest, the next conversation served
            // more than it that finishes is not pinned again (stay_pin_).
            // Pins this request counts (none when it holds its own).
            auto against = [&]() { return own_pin ? int64_t{0} : stay_pinned_blocks_; };
            if (others == 0 || others + need <= pool) {
              while (others + against() + need > pool &&
                     stay_drop_ahead_(req.demand_conv, lead)) {
                ++stay_rotations_;
                ++stay_lag_rotations_;
              }
              fits = others == 0 || others + against() + need <= pool;
              if (fits)
                ++stay_lag_admissions_;
            } else if (stay_rotate_deficit_ == 0) {
              stay_rotate_deficit_ = others + need - pool;
              stay_rotate_min_served_ = lead;
            }
          }
          if (!fits) {
            ++fit_cap_refusals_;
            // A2 no head-of-line stop: a refused head that is not due lets
            // later requests that fit go first. A due head keeps its place,
            // so the queue behind it stops as before; so does a head that
            // waited one service time (fit_head_waited_), so a large request
            // is passed over for at most one turnover of the running set.
            if (fit_pass_refused_ && fair_active_() && !was_due &&
                !(lpm_age_steps_ > 0 && waited >= lpm_age_steps_) &&
                !fit_head_waited_(waited)) {
              if (!fit_skipping) {
                fit_lookahead = fit_lookahead_(pool - others - pins, req_idx);
                if (fit_lookahead > 0 && !score_gate_)
                  gate_held_scratch_.assign(requests_.size(), 0);
                fit_skipping = fit_lookahead > 0;
              }
              if (fit_skipping && fit_lookahead-- > 0) {
                gate_held_scratch_[req_idx] = 1;
                ++fair_fit_cap_skips_;
                continue;
              }
            }
            // Pin pass: the refused request keeps its place; the requests of
            // conversations that hold a pin are tried behind it, in queue
            // order. A refused one of them is passed over too.
            if (pin_pass)
              continue;
            // Only while a wait bound is in force (stay_bound > 0): the head
            // then becomes due and takes room within it. With no bound the
            // head gets in only when nothing runs (stay_idle), and members
            // passing it would keep the engine busy for as long as they
            // return (the CPU replay coding_closed16 without the host tier:
            // max wait 6,473 -> 8,796 steps with an unbounded pass).
            if (stay && stay_pin_pass_on_ && !fit_skipping &&
                stay_bound > 0 && stay_pinned_ > 0) {
              pin_pass_list_.clear();
              pin_pass_at_ = 0;
              for (const auto &e : waiting_.entries()) {
                if (e.second == req_idx)
                  continue;
                const RequestState &w = requests_[e.second];
                const StayMember *m = w.demand_conv >= 0 ? stay_find_(w.demand_conv) : nullptr;
                if (m != nullptr && !m->blocks.empty())
                  pin_pass_list_.emplace_back(e.first, e.second);
              }
              if (!pin_pass_list_.empty()) {
                // Queue order: class first, then key, then index
                // unclassed every class is 0 and this is the plain key order.
                std::sort(pin_pass_list_.begin(), pin_pass_list_.end(),
                          [&](const std::pair<double, int32_t> &a,
                              const std::pair<double, int32_t> &b) {
                            const int32_t ca = cls(a.second), cb = cls(b.second);
                            if (ca != cb) return ca < cb;
                            return a < b;
                          });
                pin_pass = true;
                continue;
              }
            }
            break;
          }
        }
        // Admitted. Holds of requests ranked behind it give way, last-ranked
        // first, until running need + reservations + held blocks + its need
        // fit (its own hold is part of its need). others == 0 is the request
        // too big for the pool alone: every other hold goes.
        while (!lpm_holders_.empty() &&
               others + held_blocks_total_ - (req.lpm_hold ? req.held_blocks : 0) +
                       need > pool &&
               release_worst_hold_(req_idx)) {
        }
      }

      // A request fast-forwarded at an earlier step that then stopped before
      // allocate_slots (no budget left) holds no block, and its hit may have
      // shrunk since (a GPU block evicted, a host slot reused). Look the
      // prefix up again, so allocate_slots never finds fewer hit blocks than
      // num_computed_tokens claims. Before 2026-11-23 this ran only with the
      // host tier on; without it the request started past blocks that were
      // no longer cached and read unwritten KV as context.
      if (req.num_computed_tokens > 0) {
        int32_t held = 0;
        block_mgr_.get_request_blocks(req_idx, &held);
        if (held == 0)
          req.num_computed_tokens = 0;
      }

      // Fast-forward computed tokens if prefix is cached. Suppressed under
      // atomic prefill: a fast-forward is the other way a prefill row ends up
      // with cached context it cannot attend, so the flag's contract ("no row
      // carries kv_len > q_len") has to cover it too. python/tnd/serve.py
      // already turns prefix caching off in the same breath; this keeps the
      // two flags from disagreeing if only one of them is set.
      if (enable_caching_ && !atomic_prefill_ && req.num_computed_tokens == 0 &&
          !req.block_hash_lo.empty() && !req.ckpt_restore_missed) {
        // Host tier on: the hit runs on into host blocks, which
        // allocate_slots restores (BlockManager::prefix_hit_blocks).
        int32_t gpu_hit = 0;
        int32_t cached_blocks = block_mgr_.prefix_hit_blocks(
            req.block_hash_lo.data(), req.block_hash_hi.data(),
            static_cast<int32_t>(req.block_hash_lo.size()), &gpu_hit);
        // Spill gate evidence: the GPU part of the hit, before the
        // alignment and the back-offs below move the start.
        req.demand_gpu_hit = gpu_hit;
        if (cached_blocks > 0) {
          int32_t cached_tokens = cached_blocks * block_size_;
          int32_t max_advance = req.num_prompt_tokens - 1;
          int32_t advance = std::min(cached_tokens, max_advance);
          // Keep the fast-forward block-aligned when it lands interior
          // to a CACHED block (full hit on a block-multiple prompt is
          // the one case the cap misaligns). An interior start makes
          // the suffix row 1 token long, which model runners route as
          // decode — on DeepSeek-V4 that writes a compressor ring slot
          // inside the SHARED cached block's pool entry, corrupting
          // every sharer. Rewind to the enclosing block boundary: the
          // row becomes a multi-token prefill and re-computes the tail
          // block's tokens, writing hash-identical KV into the shared
          // block (same tokens => same hashes => same content). With
          // request slots on it writes them into a block of its own
          // instead (the allocation below attaches only the hit blocks
          // before the cut).
          //
          // NOTE this is a GLOBAL behavior change on the shared
          // fast-forward path, not a V4-only one: every model's FULL
          // cache hit on a block-multiple prompt now schedules one
          // block of prefill work instead of a single decode-class
          // token (bounded O(block_size) per full hit; partial/aligned
          // hits are untouched). An already-aligned advance keeps its
          // historical value. A misaligned advance below one block
          // rewinds to 0 — the whole block is recomputed.
          if (advance > 0 && advance % block_size_ != 0) {
            advance -= advance % block_size_;
          }
          // Window planes: start where the window before the start is still
          // stored (the hit's last block has its plane), so a hit stays exact;
          // otherwise recompute from an earlier block boundary.
          // (resume_advance also takes a plane on the host tier.)
          // State checkpoints (a hybrid model's linear-attention state, the
          // other plane kind): the same cut, to the last block that has its
          // checkpoint, so Python never decides where a hit lands.
          advance = block_mgr_.resume_advance(
              req.block_hash_lo.data(), req.block_hash_hi.data(),
              static_cast<int32_t>(req.block_hash_lo.size()), advance);
          // Window ring: start the refill blocks earlier, so the re-run
          // writes the window layers' ring; the request still attaches the
          // whole hit and the full layers read it (BlockManager hit back-off).
          advance = block_mgr_.window_ring_resume(advance);
          req.num_computed_tokens = advance;
        }
      } else if (req.num_computed_tokens > 0 &&
                 block_mgr_.planes_enabled()) {
        // Window planes or state checkpoints (either plane kind): this
        // request was fast-forwarded at an earlier step
        // that then did not admit it (no budget, or allocate_slots ran short).
        // It holds its hit blocks but not their planes, so another request may
        // have taken the plane its hit ends at since. Start where a plane
        // still is; otherwise the first chunk reads a window that is gone
        // (sync_window_planes counts a coverage miss and attends stale rows).
        // Found by the LRFU replays (tests/test_kv_eviction_lrfu.cpp).
        req.num_computed_tokens = block_mgr_.window_plane_advance(
            req.block_hash_lo.data(), req.block_hash_hi.data(),
            static_cast<int32_t>(req.block_hash_lo.size()),
            req.num_computed_tokens);
      }

      int32_t num_new = req.num_prompt_tokens - req.num_computed_tokens;

      // Async detached host-tier restore-ahead: if resuming at
      // req.num_computed_tokens needs any host-tier block or window plane,
      // reserve GPU blocks/planes, async-pin host slots, emit a
      // PendingRestoreJob, and park the request in RESTORING (absent from
      // this step's forward batch, 0 tokens/rows consumed here).
      if (host_restore_ahead_ && block_mgr_.host_tier_enabled() &&
          req.num_computed_tokens > 0 && !req.block_hash_lo.empty()) {
        int32_t need_host_blocks = 0, need_host_planes = 0;
        if (block_mgr_.host_needs_restore(
                req_idx, req.num_computed_tokens, req.block_hash_lo.data(),
                req.block_hash_hi.data(),
                static_cast<int32_t>(req.block_hash_lo.size()),
                &need_host_blocks, &need_host_planes)) {
          const int32_t want_blocks = req.num_computed_tokens / block_size_;
          const int32_t eff_max_reqs = max_restoring_reqs();
          const int32_t eff_max_blocks = max_restoring_blocks();
          const bool over_req_cap = num_restoring() >= eff_max_reqs;
          const bool over_blk_cap =
              restoring_blocks_ > 0 &&
              restoring_blocks_ + want_blocks > eff_max_blocks;
          if (over_req_cap || over_blk_cap) {
            block_mgr_.note_restore_ahead_cap_wait();
            req.num_computed_tokens = 0;
            break;
          }
          if (req.lpm_hold)
            release_hold_(req_idx);
          PendingRestoreJob job;
          bool ok = block_mgr_.prepare_async_restore(
              req_idx, req.req_id, req.num_computed_tokens,
              req.block_hash_lo.data(), req.block_hash_hi.data(),
              static_cast<int32_t>(req.block_hash_lo.size()), job);
          while (!ok && !lpm_holders_.empty() &&
                 release_worst_hold_(req_idx)) {
            ok = block_mgr_.prepare_async_restore(
                req_idx, req.req_id, req.num_computed_tokens,
                req.block_hash_lo.data(), req.block_hash_hi.data(),
                static_cast<int32_t>(req.block_hash_lo.size()), job);
          }
          while (!ok && stay_pinned_ > 0 &&
                 stay_drop_victim_(req.demand_conv)) {
            ++stay_pressure_;
            ok = block_mgr_.prepare_async_restore(
                req_idx, req.req_id, req.num_computed_tokens,
                req.block_hash_lo.data(), req.block_hash_hi.data(),
                static_cast<int32_t>(req.block_hash_lo.size()), job);
          }
          if (!ok) {
            req.num_computed_tokens = 0;
            break;
          }
          waiting_.remove(req_idx);
          req.status = RequestState::RESTORING;
          const int32_t reserved = block_mgr_.num_request_blocks(req_idx);
          restoring_blocks_ += reserved;
          pending_restores_.push_back(job);
          restoring_jobs_.emplace(
              req.req_id, RestoringEntry{req_idx, reserved, std::move(job)});
          if (pin_pass)
            ++stay_pin_passes_;
          if (req.admitted_step < 0 && stay && stay_overfull_()) {
            const StayMember *own =
                req.demand_conv >= 0 ? stay_find_(req.demand_conv) : nullptr;
            if (own == nullptr || own->blocks.empty()) {
              const double w = double(block_mgr_.clock() - req.queued_step);
              stay_miss_wait_ema_ =
                  stay_miss_wait_ema_ < 0.0
                      ? w
                      : stay_miss_wait_ema_ + (w - stay_miss_wait_ema_) / 16.0;
            }
          }
          if (req.demand_key_blocks > 0 && req.demand_conv >= 0 &&
              enable_caching_ && !atomic_prefill_ && req.demand_gpu_hit >= 0) {
            const bool evicted = req.demand_gpu_hit < req.demand_key_blocks;
            demand_.note_return(req.demand_conv, evicted, req.demand_epoch);
            if (evicted)
              spill_gate_update_();
          }
          req.demand_key_blocks = 0;
          if (was_due)
            ++fair_due_admissions_;
          req.due_step = -1;
          if (!stay_.empty() && req.demand_conv >= 0) {
            auto sit = stay_.find(req.demand_conv);
            if (sit != stay_.end()) {
              stay_unmark_queued_(sit->second);
              stay_unpin_(sit->second);
            }
          }
          fit_admit_(req);
          fit_grow_(req_idx, req);
          if (!linger_by_block_.empty()) {
            int32_t c = 0;
            const int32_t *ids = block_mgr_.get_request_blocks(req_idx, &c);
            linger_match_(ids, c, /*dry_run=*/false);
          }
          continue;
        }
      }

      // Apply chunking (CAP semantics — see Phase 1).
      if (policy_.chunk_fn) {
        RequestView view = make_view(req);
        num_new = std::min(num_new, policy_.chunk_fn(view, token_budget));
      }
      num_new = std::min(num_new, token_budget);
      // Per-step prefill budget: Phase-2 rows are always prompt-phase.
      // Budget exhausted ⇒ stop admitting (decodes already recorded).
      num_new = std::min(num_new, prefill_budget);
      // Depth cap (see Phase 1).
      int32_t depth_cap_row = 0;
      bool depth_cut = false;
      num_new = depth_clamp(req.num_computed_tokens, num_new, &depth_cap_row,
                            &depth_cut);
      // Step-time cap (see Phase 1).
      bool time_cut = false;
      num_new = time_clamp(req.num_computed_tokens, num_new, &time_cut);
      // Chunk buckets (see Phase 1): an admission chunk that does not finish
      // the prompt is cut to a bucket. No bucket fits => stop admitting, as
      // when the budget is spent; the head of waiting_ keeps its place. A
      // chunk the depth cap or the step-time cap left below every bucket runs
      // eagerly (Phase 1).
      if (cut_chunks &&
          num_new < req.num_prompt_tokens - req.num_computed_tokens) {
        const int32_t b = largest_bucket_at_most(prefill_chunk_buckets_, num_new);
        if (b > 0 || !(depth_cut || time_cut))
          num_new = b;
      }
      // State checkpoints (see Phase 1): a whole-prompt admission chunk ends
      // on the prompt's last block edge, so the next row saves the state there.
      if (!cut_chunks && !atomic_prefill_ &&
          num_new == req.num_prompt_tokens - req.num_computed_tokens)
        num_new = cut_to_save_edge(req.num_computed_tokens, num_new, block_size_,
                                   block_mgr_.state_checkpoints_enabled(),
                                   req.turn_tail);
      if (num_new <= 0) {
        if (req.lpm_hold)
          req.num_computed_tokens = 0; // keeps its hold; fast-forward redone
        break;
      }

      // Atomic prefill (see Phase 1 and set_atomic_prefill): admit this
      // arrival only if the whole remaining prompt fits what is left of the
      // step. Otherwise stop admitting — the head of the waiting queue keeps
      // its place and takes a step whose budget can hold it in one piece.
      if (atomic_prefill_ &&
          num_new < req.num_prompt_tokens - req.num_computed_tokens) {
        if (req.lpm_hold)
          req.num_computed_tokens = 0;
        break;
      }

      // Score gate (see set_score_gate): hold this request for the step when
      // its new blocks would have to evict a cached block hit within about the
      // last protect half-lives, unless it has waited past the cap.
      if (score_gate_ && block_mgr_.lrfu_active() &&
          block_mgr_.clock() - req.queued_step <= score_gate_max_wait_) {
        const double threshold =
            block_mgr_.now_half_lives() - score_gate_protect_;
        int32_t held = 0;
        block_mgr_.get_request_blocks(req_idx, &held);
        int32_t have = held;
        int32_t own_below = 0; // its own free hit blocks: touched, not evicted
        if (held == 0 && !req.block_hash_lo.empty()) {
          const int32_t nh = static_cast<int32_t>(req.block_hash_lo.size());
          if (static_cast<int32_t>(cache_probe_scratch_.size()) < nh)
            cache_probe_scratch_.resize(nh);
          have = block_mgr_.find_longest_cache_hit(
              req.block_hash_lo.data(), req.block_hash_hi.data(), nh,
              cache_probe_scratch_.data());
          for (int32_t k = 0; k < have; ++k) {
            const int32_t b = cache_probe_scratch_[k];
            if (block_mgr_.is_free_block(b) &&
                block_mgr_.block_eviction_key(b) < threshold)
              ++own_below;
          }
        }
        const int32_t need =
            (req.num_computed_tokens + num_new + block_size_ - 1) / block_size_ -
            have;
        if (need > 0 &&
            need > block_mgr_.num_free_below_key(threshold) - own_below) {
          ++score_gate_holds_;
          gate_held_scratch_[req_idx] = 1;
          if (held == 0 || req.lpm_hold)
            req.num_computed_tokens = 0; // undo the fast-forward: it holds nothing
                                         // (or only its LPM hold, which stays)
          continue;
        }
      }

      int32_t needed_scratch =
          (req.num_prompt_tokens + req.max_output_tokens + block_size_ - 1) /
          block_size_;
      if (needed_scratch > static_cast<int32_t>(block_scratch_.size())) {
        block_scratch_.resize(needed_scratch * 2);
      }

      // LPM hold: give the held blocks back just before the allocation; it
      // finds and takes the same hit again, since nothing ran in between.
      if (req.lpm_hold)
        release_hold_(req_idx);

      // Allocate blocks
      // Request slots on: attach only the hit blocks before the cut. A block
      // this request recomputes (a rewound cut, or a fast-forward that did
      // not run) is allocated fresh, so two requests never write one physical
      // block. Off: every hit block is attached, as before. Window ring on:
      // every hit block is attached too; the refill writes no full-layer KV
      // into them (slot -1 before window_ring_refill_end).
      const int32_t max_cached =
          request_slots_ && !block_mgr_.window_ring_enabled()
              ? req.num_computed_tokens / block_size_
              : -1;
      auto alloc = block_mgr_.allocate_slots(
          req_idx, req.num_computed_tokens, num_new, req.block_hash_lo.data(),
          req.block_hash_hi.data(),
          static_cast<int32_t>(req.block_hash_lo.size()),
          block_scratch_.data(), max_cached);
      // Too few free blocks: holds of requests ranked behind this one give
      // way, one at a time (see set_lpm_hold).
      while (!alloc.success && !lpm_holders_.empty() &&
             release_worst_hold_(req_idx)) {
        alloc = block_mgr_.allocate_slots(
            req_idx, req.num_computed_tokens, num_new,
            req.block_hash_lo.data(), req.block_hash_hi.data(),
            static_cast<int32_t>(req.block_hash_lo.size()),
            block_scratch_.data(), max_cached);
      }
      // Stay set: too few free blocks for a request the fit cap passed: pins
      // of other conversations give way, one conversation at a time.
      while (!alloc.success && stay_pinned_ > 0 &&
             stay_drop_victim_(req.demand_conv)) {
        ++stay_pressure_;
        alloc = block_mgr_.allocate_slots(
            req_idx, req.num_computed_tokens, num_new,
            req.block_hash_lo.data(), req.block_hash_hi.data(),
            static_cast<int32_t>(req.block_hash_lo.size()),
            block_scratch_.data(), max_cached);
      }

      if (!alloc.success) {
        // Host tier: the fast-forward counted host blocks that allocate_slots
        // did not restore (no room). Keep only what the request holds. With
        // the tier off the request holds its whole fast-forward already.
        if (block_mgr_.host_tier_enabled()) {
          int32_t held = 0;
          block_mgr_.get_request_blocks(req_idx, &held);
          req.num_computed_tokens =
              std::min(req.num_computed_tokens, held * block_size_);
        }
        break; // No space — stop scheduling waiting requests
      }
      if (!block_mgr_.sync_window_planes(req_idx, req.num_computed_tokens, num_new,
                                         req.num_prompt_tokens)) {
        // No window plane (cannot happen with the sized pool): undo the
        // admission so the next attempt redoes the fast-forward from scratch.
        block_mgr_.free_request(req_idx);
        req.num_computed_tokens = 0;
        break;
      }
      // State checkpoints: a request that skips tokens (a prefix hit) needs
      // the linear state after them. Hold the plane now, before any other
      // allocation can take it; the model copies it into the request's slot
      // before the first step (ScheduleResult::restore_plane), and fold_rows_
      // releases the hold. resume_advance cut the hit to a block with a
      // plane, so a miss is not expected; if one happens, undo the admission
      // as above and recompute the prompt from token 0 next time, instead of
      // running the hit on a zero state.
      req.ckpt_restore_plane = -1;
      req.ckpt_restore_tokens = 0;
      if (req.num_computed_tokens > 0 && block_mgr_.state_checkpoints_enabled()) {
        const int32_t plane =
            block_mgr_.restore_checkpoint(req_idx, req.num_computed_tokens);
        if (plane < 0) {
          block_mgr_.free_request(req_idx);
          req.num_computed_tokens = 0;
          req.ckpt_restore_missed = true;
          break;
        }
        req.ckpt_restore_plane = plane;
        req.ckpt_restore_tokens = req.num_computed_tokens;
      }
      // The end groups of this conversation's earlier turns that this
      // admission passes are superseded (BlockManager::retire_end_groups).
      block_mgr_.retire_end_groups(req_idx);

      waiting_.remove(req_idx);
      req.status = RequestState::RUNNING;
      take_spec_slot_(req);
      if (pin_pass)
        ++stay_pin_passes_;
      // Stay set: a miss's first admission while the pool is overfull is one
      // sample of W, the wait set_kv_stay_wait_factor scales.
      if (req.admitted_step < 0 && stay && stay_overfull_()) {
        const StayMember *own = req.demand_conv >= 0 ? stay_find_(req.demand_conv) : nullptr;
        if (own == nullptr || own->blocks.empty()) {
          const double w = double(block_mgr_.clock() - req.queued_step);
          stay_miss_wait_ema_ = stay_miss_wait_ema_ < 0.0
                                    ? w
                                    : stay_miss_wait_ema_ + (w - stay_miss_wait_ema_) / 16.0;
        }
      }
      if (req.admitted_step < 0) {
        req.admitted_step = block_mgr_.clock();
        // Spill gate evidence: a
        // returning turn's first admission. Its previous prompt was evicted
        // if part of it was not on the GPU at the fast-forward, wherever that
        // part came from (the host, or a recompute). num_computed_tokens is
        // not the test: the window ring backs every hit off by its refill
        // blocks (143 on gpt-oss-120b), and the alignment and the window
        // planes move it too, with nothing evicted.
        if (req.demand_key_blocks > 0 && req.demand_conv >= 0 && enable_caching_ &&
            !atomic_prefill_ && req.demand_gpu_hit >= 0) {
          const bool evicted = req.demand_gpu_hit < req.demand_key_blocks;
          demand_.note_return(req.demand_conv, evicted, req.demand_epoch);
          if (evicted)
            spill_gate_update_();
        }
        req.demand_key_blocks = 0;
      }
      if (was_due)
        ++fair_due_admissions_;
      req.due_step = -1;
      // Stay set: the request now holds its conversation's blocks; the pin
      // ends (the conversation stays a member and is pinned at the finish).
      if (!stay_.empty() && req.demand_conv >= 0) {
        auto it = stay_.find(req.demand_conv);
        if (it != stay_.end()) {
          stay_unmark_queued_(it->second);
          stay_unpin_(it->second);
        }
      }
      if (request_slots_) {
        // Checked non-empty at the top of this iteration; nothing since
        // takes one.
        req.slot = free_slots_.back();
        free_slots_.pop_back();
      }
      running_.push_back(req_idx);
      fit_admit_(req);
      fit_grow_(req_idx, req);
      if (!linger_by_block_.empty()) {
        // Its need now counts the blocks a reservation was keeping.
        int32_t c = 0;
        const int32_t *ids = block_mgr_.get_request_blocks(req_idx, &c);
        linger_match_(ids, c, /*dry_run=*/false);
      }
      // A3.3 anti-livelock: guarantee forward progress before this
      // (re-)admitted request is eligible to be preempted again.
      if (overlap_mode_)
        req.preempt_grace = kPreemptGraceSteps;

      // Record in result
      int32_t out = result_.num_scheduled++;
      result_.req_ids[out] = req.req_id;
      result_.req_indices[out] = req_idx;
      result_.num_scheduled_tokens[out] = num_new;
      result_.num_computed_tokens[out] = req.num_computed_tokens;
      result_.is_new_request[out] = true;
      result_.req_slot[out] = req.slot;
      result_.is_prefill[out] = true;
      result_.spec_k[out] = 0; // an admitted prompt chunk carries no drafts
      // Same predicate as Phase 1: a fresh admission that does not cover the
      // whole prompt in one chunk emits nothing this step, and neither does
      // the re-admission of a request preempted after it produced output
      // (an admission never passes the prompt end, so it never reaches the
      // resume target).
      result_.emits_token[out] = row_emits(req, num_new);

      token_budget -= num_new;
      prefill_budget -= num_new;
      time_step_work += static_cast<double>(num_new) *
                        static_cast<double>(req.num_computed_tokens);
      depth_step_rows += num_new;
      if (depth_cap_row > 0)
        depth_step_cap = std::min(depth_step_cap, depth_cap_row);
      seq_budget--;
      ++prefill_seqs; // this admission occupies a prompt-phase slot
      result_.total_tokens += num_new;
    }

  } // end if (admit_prefill && !hold_admission_)

  if (time_capped)
    ++prefill_time_capped_steps_;

  // Cold-burst decode hold: a step with an intermediate prompt chunk may leave
  // its decode rows for a later step (DecodeHold). Inert with the hold off.
  if (decode_hold_.bound_ns > 0)
    apply_decode_hold_();

  // State checkpoints: the rows are final. Hand each its restore plane and
  // attach the save planes before the copy lists below are taken (see
  // hand_restore_planes_).
  hand_restore_planes_();

  // Host tier: hand this step's copy lists to the batch. Only a step that
  // runs a forward carries them; otherwise they wait for the next one. The
  // KV-tracking list rides the same test: step_lists is one byte
  // with a bit per list, so a step with both off pays the one test it paid before.
  if (block_mgr_.step_lists() != 0) {
    const bool forward = result_.num_scheduled > 0;
    // The KV list goes first. It holds every unit handed over this step and drops none:
    // take_kv_reassign() reads the pending-restore marks to set kRestorePending on an
    // entry, and take_host_copies() clears those marks. A step with no forward reads an
    // empty list, as result_.host_copies does (result_.clear() empties that one): the
    // previous step's entries name blocks that now hold live KV, so they must not be
    // read twice. The units popped on such a step stay in the block manager's pending
    // list for the next forward step.
    if (block_mgr_.kv_sec_enabled()) {
      kv_reassign_.clear();
      if (forward) block_mgr_.take_kv_reassign(kv_reassign_);
    }
    if (block_mgr_.host_tier_enabled()) {
      if (forward) {
        block_mgr_.take_host_copies(result_.host_copies);
      } else if (pending_restores_.size() > restore_jobs_before &&
                 !block_mgr_.pending_host_copies().empty()) {
        // Step scheduled 0 forward rows but emitted async restore jobs whose
        // block/plane pops triggered spills. Attach those prerequisite spills
        // to this step's first restore job so the worker flushes them before
        // overwriting the reused GPU blocks/planes.
        HostTierCopies prereq;
        block_mgr_.take_host_copies(prereq);
        auto &first = pending_restores_[restore_jobs_before];
        first.prereq_spill_blocks = std::move(prereq.spill_blocks);
        first.prereq_spill_slots = std::move(prereq.spill_slots);
        first.prereq_spill_planes = std::move(prereq.spill_planes);
        first.prereq_spill_plane_slots = std::move(prereq.spill_plane_slots);
        first.prereq_rotate_blocks = std::move(prereq.rotate_blocks);
        first.prereq_rotate_slots = std::move(prereq.rotate_slots);
        first.prereq_rotate_lens = std::move(prereq.rotate_lens);
        first.prereq_rotate_flush = std::move(prereq.rotate_flush);
      }
    }
  }

  return result_;
}

// A scheduled row whose request is still the one the row was scheduled for. A
// request aborted between schedule() and the fold (a stop string or a client
// cancel in the serve loop) has left RUNNING, and its index may already belong
// to a request added since (add_request reuses free indices). Advancing such a
// row would move the newcomer past prompt tokens it never computed.
//
// Synchronous path only: result_ must be the schedule being folded. In
// overlap mode it already holds the next one. On this path the status test
// decides alone today: a reused index is WAITING until the next schedule(),
// which also replaces result_. The id test costs one compare and does not
// depend on that.
bool SchedulerCore::scheduled_row_is_live_(int32_t j) const {
  assert(!overlap_mode_);
  const RequestState &req = requests_[result_.req_indices[j]];
  return req.status == RequestState::RUNNING &&
         req.req_id == result_.req_ids[j];
}

void SchedulerCore::apply_decode_hold_() {
  const int64_t now = now_ns_();
  decode_hold_.begin(now);
  // Classify the step's rows as Phase 1 did: a row is decode-shaped when it
  // schedules one token, or owes one token plus speculative drafts. A prefill
  // row that does not emit a token is an intermediate chunk: its prompt goes
  // on after this step.
  int32_t n_decode = 0;
  bool mid_prompt = false;
  bool prompt = false;
  for (int32_t i = 0; i < result_.num_scheduled; ++i) {
    const RequestState &r = requests_[result_.req_indices[i]];
    const int32_t n = result_.num_scheduled_tokens[i];
    const int32_t owed =
        r.num_prompt_tokens + r.num_output_tokens - r.num_computed_tokens;
    if (n == 1 || (owed == 1 && n > 1) || result_.spec_k[i] > 0) {
      ++n_decode;
    } else {
      prompt = true;
      if (!result_.emits_token[i])
        mid_prompt = true;
    }
  }
  if (decode_hold_.hold(now, n_decode > 0, mid_prompt)) {
    // Drop the decode rows; keep every other row in order. A dropped row was
    // not marked or committed (that happens after schedule() returns), so it
    // stays RUNNING exactly as it was. The blocks Phase 1 gave it stay its
    // own: allocate_slots counts held blocks and adds none next time.
    int32_t w = 0;
    for (int32_t i = 0; i < result_.num_scheduled; ++i) {
      const RequestState &r = requests_[result_.req_indices[i]];
      const int32_t n = result_.num_scheduled_tokens[i];
      const int32_t owed =
          r.num_prompt_tokens + r.num_output_tokens - r.num_computed_tokens;
      if (n == 1 || (owed == 1 && n > 1) || result_.spec_k[i] > 0) {
        result_.total_tokens -= n;
        continue;
      }
      if (w != i) {
        result_.req_ids[w] = result_.req_ids[i];
        result_.req_indices[w] = result_.req_indices[i];
        result_.num_scheduled_tokens[w] = result_.num_scheduled_tokens[i];
        result_.num_computed_tokens[w] = result_.num_computed_tokens[i];
        result_.is_new_request[w] = result_.is_new_request[i];
        result_.req_slot[w] = result_.req_slot[i];
        result_.restore_plane[w] = result_.restore_plane[i];
        result_.save_plane[w] = result_.save_plane[i];
        result_.is_prefill[w] = result_.is_prefill[i];
        result_.emits_token[w] = result_.emits_token[i];
        result_.spec_k[w] = result_.spec_k[i];
        result_.shift_from_carry[w] = result_.shift_from_carry[i];
        if (result_.has_cpp_drafts && result_.spec_draft_stride > 0) {
          const size_t stride = static_cast<size_t>(result_.spec_draft_stride);
          std::memcpy(result_.spec_draft_tokens.data() +
                          static_cast<size_t>(w) * stride,
                      result_.spec_draft_tokens.data() +
                          static_cast<size_t>(i) * stride,
                      stride * sizeof(int32_t));
        }
      }
      ++w;
    }
    result_.num_scheduled = w;
    ++decode_hold_.held_steps;
  }
  bool emitted = false;
  for (int32_t i = 0; i < result_.num_scheduled && !emitted; ++i)
    emitted = result_.emits_token[i] != 0;
  decode_hold_.end(now, emitted, prompt);
}


// Pre-output fold loop (sync mode): advance num_computed by the row's
// scheduled length and cache the blocks it completed. On the speculative path
// (`spec_ragged`) only rows without drafts advance here, and each is stamped
// with this fold (RequestState::advanced_in_fold) so the per-output loop does
// not advance it again. That is
// every row with spec_k == 0: a prompt chunk, a resume replay row (all its
// tokens are real, so it keeps them all, wherever it starts), a newly
// admitted row, a verify row cut to its confirmed token. A row with drafts
// (spec_k > 0) keeps only its accepted tokens and advances by that count in
// the per-output loop. spec_k is written for every row at schedule time
// (label_row in Phase 1, 0 in Phase 2) and nothing changes it before the fold.
void SchedulerCore::advance_scheduled_rows_(bool spec_ragged) {
  for (int32_t j = 0; j < result_.num_scheduled; ++j) {
    if (!scheduled_row_is_live_(j))
      continue;
    if (spec_ragged && result_.spec_k[j] > 0)
      continue;
    const int32_t req_idx = result_.req_indices[j];
    RequestState &req = requests_[req_idx];
    req.advanced_in_fold = fold_seq_;
    req.num_computed_tokens += result_.num_scheduled_tokens[j];
    register_computed_blocks_(req_idx, req);
  }
}

// Extend the request's hash chain over generated tokens that completed a
// block, then register in the prefix cache every block that num_computed now
// covers and that is not registered yet. No-op with caching off.
void SchedulerCore::register_computed_blocks_(int32_t req_idx,
                                              RequestState &req) {
  if (!enable_caching_)
    return;
  extend_block_hashes(req);
  const int32_t max_blocks = static_cast<int32_t>(req.block_hash_lo.size());
  const int32_t upto =
      std::min(req.num_computed_tokens / block_size_, max_blocks);
  if (upto <= req.num_cached_blocks)
    return;
  block_mgr_.cache_full_blocks(
      req_idx, req.block_hash_lo.data() + req.num_cached_blocks,
      req.block_hash_hi.data() + req.num_cached_blocks, req.num_cached_blocks,
      upto - req.num_cached_blocks);
  req.num_cached_blocks = upto;
}

// Retire embedding requests whose prefill just completed.
// GENERATE requests with max_output_tokens == 0 are NOT retired here —
// they are a user configuration choice, not a signal to retire. Use
// task=EMBED to make the intent explicit (R8 in design 2026-05-13).
// Reads result_, so the caller skips it in overlap mode, where result_
// already holds the NEXT (N+1) batch by the time step_end(N) runs (overlap
// is decode-only; EMBED requests always go through the synchronous path).
bool SchedulerCore::retire_finished_embeds_(int64_t now_ns) {
  bool any_finished = false;
  for (int32_t j = 0; j < result_.num_scheduled; ++j) {
    if (!scheduled_row_is_live_(j))
      continue; // aborted since schedule(); its index may have a new owner
    int32_t req_idx = result_.req_indices[j];
    RequestState &req = requests_[req_idx];
    // scheduled_row_is_live_ above already requires RUNNING, so a request
    // finished earlier in this loop is not seen twice.
    if (req.task != TaskType::EMBED ||
        req.num_computed_tokens != req.num_prompt_tokens)
      continue;
    req.status = RequestState::FINISHED;
    fit_release_(req);
    block_mgr_.free_request(req_idx);
    // EMBED never generates → first_token_ns stays 0 (sentinel), num_gen=0.
    // Capture BY VALUE before free_indices_ recycles the slot.
    finished_.push_back(FinishedRequestInfo{
        req.req_id, req.arrival_time_ns, req.first_token_ns, now_ns,
        req.num_prompt_tokens, req.num_output_tokens});
    req_id_to_idx_.erase(req.req_id);
    free_indices_.push_back(req_idx);
    release_slot_(req);
    any_finished = true;
  }
  return any_finished;
}

// The per-row part of update_from_output: append each row's tokens, advance
// num_computed where the row's commit did not, and finish requests. Returns
// whether any request left the running set. kTrackFrames is frames_on_():
// compiled twice, so the synchronous and plain async folds carry none of the
// tracked-row code (measured: about 7 instructions per row otherwise).
template <bool kTrackFrames>
bool SchedulerCore::fold_rows_(const ModelOutput &output, int64_t now_ns) {
  const bool spec_ragged = (output.accepted_counts != nullptr);
  bool any_finished = false;
  for (int32_t i = 0; i < output.num_requests; ++i) {
    int32_t req_idx = output.req_indices ? output.req_indices[i] : -1;
    if (req_idx < 0) {
      auto it = req_id_to_idx_.find(output.req_ids[i]);
      if (it == req_id_to_idx_.end()) {
        // A3.2: an output frame for an id we no longer track (request
        // fully retired before this fold arrived). Tolerated + counted.
        ++stale_frames_dropped_;
        continue;
      }
      req_idx = it->second;
    }
    RequestState &req = requests_[req_idx];
    if (req.req_id != output.req_ids[i]) {
      // The driver passed the row's index, and that index now belongs to
      // another request: this row's request was aborted after schedule() and
      // add_request reused its index. The frame is stale, as on the id-lookup
      // path above.
      ++stale_frames_dropped_;
      continue;
    }
    // State checkpoints: the step that copied the restored state ran, so the
    // plane's hold ends (the plane stays cached on its block). Only once the
    // plane was handed to a row (ckpt_restore_plane back to -1).
    if (req.ckpt_restore_tokens > 0 && req.ckpt_restore_plane < 0) {
      block_mgr_.release_checkpoint(req_idx, req.ckpt_restore_tokens);
      req.ckpt_restore_tokens = 0;
    }
    if (req.status == RequestState::FINISHED)
      continue;
    if (req.status == RequestState::FINISHING) {
      // A3.1 drain: this fold resolves one in-flight row of a request that
      // already finished/aborted. The token is post-death — drop it (mirrors
      // vLLM's stale-frame discard); free the slot once the last outstanding
      // frame lands. A tracked request pops its oldest entry and gives back
      // one placeholder if that entry is a frame; every other request gives
      // back the row's count, as before.
      ++stale_frames_dropped_;
      if (drain_row(req, kTrackFrames && tracks_frames(true, req), output, i))
        retire_finishing_(req_idx);
      continue;
    }

    // A drafting request in overlap mode: this fold is of the request's
    // oldest in-flight row. Pop it here, before the mid-prompt gate below, so
    // a row folded after a preemption (num_computed reset to 0) still pops
    // its own entry. A frame gives back its placeholder here, so the two
    // branches below skip their own decrement for this request.
    const bool tracked = kTrackFrames && tracks_frames(true, req);
    InFlightRow row;
    if (tracked)
      row = pop_in_flight(req);

    // A row short of emit_boundary samples no real token: a prompt chunk
    // short of the prompt end (appending its token would land inside the
    // un-prefilled prompt and could early-EOS the request), and a resumed
    // request's prompt row or replay chunk short of its resume target
    // (appending would add a token the answer already has). Rows without
    // drafts have already advanced (pre-output loop, or the commit in
    // overlap mode), so such a row is exactly computed < boundary. The
    // boundary is the stored target, NOT the live prompt + output: a verify
    // row (spec_k > 0) advances num_computed only below, so it reaches this
    // gate at prompt + output - 1 and the live sum would drop every token it
    // kept; and on the async loop num_output_tokens moves while steps are in
    // flight. A verify row always starts at or past the boundary
    // (draft_slots), so this gate never drops one.
    if (req.num_computed_tokens < emit_boundary(req)) {
      continue;
    }

    if (!spec_ragged) {
      // --- Legacy / synchronous single-token path (byte-identical) ---
      // Append new token
      req.token_ids.push_back(output.new_token_ids[i]);
      req.num_output_tokens++;

      // Stamp TTFT anchor on the first generated token (0->1 transition).
      // This is the vLLM is_prefilling-gated first-token rule expressed against
      // TND's counter: exactly one branch, taken once per GENERATE request.
      if (req.num_output_tokens == 1) {
        req.first_token_ns = now_ns;
      }

      // Overlap / schedule-ahead: one in-flight placeholder for this request
      // has now been resolved into a real token (mirrors vLLM
      // _update_request_with_output: num_output_placeholders -= len(new_ids)).
      // Inert on the synchronous path where the counter is always 0.
      // A verify row that has not advanced needs its count, which this branch
      // does not have: such a fold must come in the ragged form. If one comes
      // here anyway, the process stops, in Release as in Debug. Folding it as
      // a reject would keep the host counts consistent, but the device already
      // applied the row's real accept result (KV, the stored draft, the reject
      // flag), so the next row would run on state the host does not describe.
      if (tracked && !row.advanced)
        in_flight_broken("verify row folded without accepted_counts", req.req_id);
      release_placeholders(req, tracked ? 0 : 1);

      // Advance grammar FSM if present
      if (req.grammar_state) {
        req.grammar_state->advance(output.new_token_ids[i]);
      }
    } else {
      // --- #7 spec-decode ragged path (accepted_counts != nullptr) ---
      // Append accepted_counts[i] (= accepted+1, always >= 1) real tokens from
      // the CSR slice. A verify row (spec_k > 0) advances num_computed by the
      // SAME count (NOT the K+1 it was scheduled for); a row without drafts
      // advanced in the pre-output loop. The K-accepted rejected draft KV slots
      // are logically dead and overwritten next round (free-nothing rule).
      // The trailing emitted token (recovered/bonus) becomes position 0 of the
      // NEXT verify window (token_ids[num_computed]) and is re-processed there,
      // so its KV is rewritten next step — mirroring how a plain decode step
      // re-feeds its last sampled token. See S5 worker _prepare_verify_batch.
      const int32_t cnt =
          tokens_within_output_limit(req, output.accepted_counts[i]);
      const int32_t off =
          output.new_token_ids_offset ? output.new_token_ids_offset[i] : i;

      for (int32_t t = 0; t < cnt; ++t) {
        const int32_t tok = output.new_token_ids[off + t];
        req.token_ids.push_back(tok);
        req.num_output_tokens++;
        if (req.num_output_tokens == 1) {
          req.first_token_ns = now_ns; // TTFT on the 0->1 transition
        }
        if (req.grammar_state) {
          req.grammar_state->advance(tok); // FSM advances per real token
        }
      }
      // A row without drafts (a prompt chunk, a resume replay, a 1-token row)
      // was already advanced by its scheduled length in the pre-output loop;
      // do NOT add cnt again. A tracked request (overlap mode, drafting)
      // advances here exactly when its row's commit did not: a verify row.
      // An untracked request: untracked_advances_in_fold.
      const bool advance_here =
          tracked ? !row.advanced
                  : untracked_advances_in_fold(overlap_mode_, req, fold_seq_);
      if (advance_here) {
        req.num_computed_tokens += cnt;
      }

      // Decrement placeholders by the number of resolved tokens (overlap
      // forward-compat; inert on the synchronous spec path where placeholders
      // stay 0). Clamp at 0. A tracked request released its one placeholder
      // at the pop above.
      release_placeholders(req, tracked ? 0 : cnt);

      // Cache crossed full blocks off the corrected num_computed. A verify row
      // advances only here, so this is where its blocks get cached.
      register_computed_blocks_(req_idx, req);
    }

    // v23: also enforce max_output_tokens here so the Python driver
    // doesn't need to check + call abort() per request per step.
    bool finished_now =
        output.finished[i] || (req.max_output_tokens > 0 &&
                               req.num_output_tokens >= req.max_output_tokens);

    // C++ speculative proposer incremental ingest + optional tenant-scoped
    // shared-pool publish. Runs for both plain (!spec_ragged) and ragged
    // verify folds so the prompt + newly accepted tokens are indexed before
    // the next schedule() call without scanning O(L) on decode. Ingest runs
    // BEFORE publish_shared so slot initialization never clears slot_shared_upto_.
    if (spec_proposer_ != nullptr && req.spec_slot >= 0) {
      const int32_t tok_len = static_cast<int32_t>(req.token_ids.size());
      if (!finished_now && tok_len >= 2) {
        spec_proposer_->ingest_up_to(req.spec_slot, req.req_id,
                                     req.token_ids.data(), tok_len - 1);
      }
      if (spec_proposer_->shared_pool_enabled()) {
        spec_proposer_->publish_shared(req.spec_slot, req.req_id,
                                       req.extra_key_lo, req.extra_key_hi,
                                       req.token_ids.data(), tok_len);
      }
    }

    if (finished_now) {
      if (req.num_spec_tokens > 0 && num_spec_requests_ > 0)
        --num_spec_requests_;
      drop_grammar_(req); // a finished request is never assembled again
      // Given back at once, also with a frame in flight (here and in
      // abort_request). That frame still touches the slot's speculative state:
      // its forward writes the draft, the reject flag and the shift carry. The
      // next owner must reseed the slot after that, and two things make it so:
      //   1. stream order: the next owner is admitted at a later schedule, so
      //      its first row (a prompt row: Phase 2 labels every admitted row
      //      prefill, and its _spec_seed / _clear_admitted_reject clears the
      //      flag and rewrites the draft) runs after the dead frame's forward;
      //   2. no rollback mark for a request that is not running: the frame's
      //      collect only REPORTS an EOS cut (serve.finish_verify_rows ->
      //      spec_cut_rows), and the serve loop marks it, after the fold, only
      //      for a request still RUNNING on the slot the row used
      //      (live_spec_slot, ServeLoop::mark_surviving_cuts_). This request
      //      is not RUNNING from here on, so its dead frame's cut never marks
      //      the slot, whenever that collect runs. That is what lets early
      //      collect launch a prompt step before the collect of the step in
      //      flight (ServeLoop::collect_early): the collect then runs after the
      //      new owner's seed. Until 2026-11-26 the collect marked every cut
      //      row and (2) was "a prompt step collects the step in flight first",
      //      so early collect was refused under async MTP.
      // Tests: ServeLoopAsyncA6Slot (plan-2026-11-15 §4.9, review-2026-11-21-a6
      // M1; UnderEarlyCollectADeadRowsCutMarksNoNewOwner).
      release_spec_slot_(req);
      // Report the finish NOW in both paths (timing unchanged). Capture
      // BY VALUE — on the immediate path the slot recycles right after.
      finished_.push_back(FinishedRequestInfo{
          req.req_id, req.arrival_time_ns, req.first_token_ns, now_ns,
          req.num_prompt_tokens, req.num_output_tokens});
      // Fit cap: the request leaves running_ here (FINISHING included; its
      // blocks no longer grow). Its output length feeds the estimate.
      if (req.task == TaskType::GENERATE)
        fit_observe_finish_(req);
      const int32_t released_need = req.fit_need_blocks;
      fit_release_(req);
      demand_end_(req, /*finished=*/true);
      if (req.task == TaskType::GENERATE) {
        // Fair share bound: the steps between two finishes, EMA with weight
        // 1/16; the engine's throughput as it runs now. A gap that spans an
        // idle engine is not a throughput (schedule() clears the mark).
        const int64_t at = block_mgr_.clock();
        if (fair_last_finish_step_ >= 0) {
          const double gap = double(at - fair_last_finish_step_);
          fair_finish_gap_ema_ = fair_finish_gap_ema_ < 0.0
                                     ? gap
                                     : fair_finish_gap_ema_ + (gap - fair_finish_gap_ema_) / 16.0;
        }
        fair_last_finish_step_ = at;
      }
      if (req.task == TaskType::GENERATE && req.admitted_step >= 0) {
        // Service time of one turn (first admission to finish), for the
        // stay set's rotation bound. EMA, weight 1/16; O(1).
        const double svc = double(block_mgr_.clock() - req.admitted_step);
        stay_service_ema_ = stay_services_ == 0
                                ? svc
                                : stay_service_ema_ + (svc - stay_service_ema_) / 16.0;
        ++stay_services_;
      }
      // Stay set: the conversation keeps its cached blocks for its next turn
      // (a pin; set_kv_stay_set). The request still holds them here, in the
      // FINISHING path too, so the pin takes no block from the free pool.
      const bool pinned = stay_active_() && req.task == TaskType::GENERATE &&
                          req.demand_conv >= 0 && stay_pin_(req_idx, req, released_need);
      req.demand_conv = -1;
      // A3.1: under overlap, schedule(N+1) already marked another frame in
      // flight for this request before this fold saw it finish — its blocks
      // are still being written. Defer the free to the drain path above.
      if (overlap_mode_ && req.num_output_placeholders > 0) {
        req.status = RequestState::FINISHING;
        ++num_finishing_;
        any_finished = true; // compaction must drop it from running_
        continue;
      }
      req.status = RequestState::FINISHED;
      req.num_output_placeholders = 0;
      req.in_flight.clear();
      if (!pinned) // a pin already keeps (and counts) these blocks
        linger_add_(req_idx, req);
      block_mgr_.free_request(req_idx);
      req_id_to_idx_.erase(req.req_id);
      free_indices_.push_back(req_idx);
      release_slot_(req);
      any_finished = true;
    }
  }

  return any_finished;
}

void SchedulerCore::update_from_output(const ModelOutput &output) {
  // Stamp one monotonic timestamp for this step and reuse it at every finish
  // site below (avoids 3x clock reads per step). Same clock as arrival_time_ns
  // / first_token_ns so all derived latencies are comparable.
  const int64_t now_ns =
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count();

  // #7 spec-decode ragged path: accepted_counts present. A row with drafts
  // (spec_k > 0, a verify row) was scheduled for 1 + K tokens but keeps only
  // accepted_counts[i] of them, so the per-output loop below advances it by
  // that count. Every other row keeps all the tokens it fed and advances here,
  // in the pre-output loop (advance_scheduled_rows_). Each row advances in
  // exactly one of the two loops: this is the double-advance guard.
  const bool spec_ragged = (output.accepted_counts != nullptr);

  // 1. O(N) update of computed tokens for the scheduled rows. In overlap mode
  // this advance (and the block caching) already happened in
  // commit_scheduled() at schedule time, so it is skipped here.
  ++fold_seq_;
  if (!overlap_mode_)
    advance_scheduled_rows_(spec_ragged);
  bool any_finished = !overlap_mode_ && retire_finished_embeds_(now_ns);

  // 2. Process output. A drafting request can have its rows tracked only in
  // overlap mode with set_spec_overlap_ok on (frames_on_); every other fold
  // runs the copy of the row loop compiled without the frame accounting.
  if (frames_on_())
    any_finished |= fold_rows_<true>(output, now_ns);
  else
    any_finished |= fold_rows_<false>(output, now_ns);

  // 3. Compact running_ array if needed O(N) instead of M * O(N).
  // Drops FINISHED and (A3.1) FINISHING rows — a FINISHING request must never
  // be scheduled again; it only waits for its in-flight frame(s) to drain.
  if (any_finished) {
    int32_t write_idx = 0;
    for (int32_t read_idx = 0; read_idx < static_cast<int32_t>(running_.size());
         ++read_idx) {
      int32_t req_idx = running_[read_idx];
      const auto st = requests_[req_idx].status;
      if (st != RequestState::FINISHED && st != RequestState::FINISHING) {
        running_[write_idx++] = req_idx;
      }
    }
    running_.resize(write_idx);
  }
}

int32_t SchedulerCore::mark_scheduled_ahead() {
  // Increment the in-flight placeholder count for each GENERATE decode request
  // in the batch schedule() just emitted. Skip prefill/chunked steps
  // (is_prefill == num_new > 1): those do not yet commit to a single sampled
  // output token at a known position, and vLLM likewise skips prefill chunks
  // in _update_after_schedule. One placeholder per frame, also for a verify
  // row of 1 + K tokens: the count says "a step of this request is in
  // flight", not how many tokens it will yield.
  //
  // ANTI-LIVELOCK GUARD: only mark requests that have NO outstanding in-flight
  // frame (num_output_placeholders == 0). vLLM's step_with_batch_queue can call
  // schedule() (-> step_begin -> mark_scheduled_ahead) MULTIPLE TIMES before
  // update_from_output (-> step_end) folds any prior output — the batch queue
  // parks Futures and returns None when the queue isn't full. Without this
  // guard, each call increments placeholders without decrementing (step_end
  // hasn't run), causing unbounded placeholder growth. After ~max_output_tokens
  // iterations the at-max-tokens guard (line 271-273) fires permanently, and
  // the request is stuck: step_end eventually folds 1 token but the guard stays
  // active because placeholders are still inflated. Result: 1-token-then-stop
  // for every request under Poisson mixed load (server log
  // shows schedule#5-#39 frozen at running=10/0 with zero progress).
  //
  // Inert on the sync path where mark_scheduled_ahead is never called
  // (step_initial path, placeholders stay 0). Byte-identical for vllm,
  // vllm_tnd, tnd, trt, trt_accel engines.
  int32_t marked = 0;
  for (int32_t j = 0; j < result_.num_scheduled; ++j) {
    int32_t req_idx = result_.req_indices[j];
    RequestState &req = requests_[req_idx];
    // ANTI-LIVELOCK (depth-2, v4.3.23): skip re-marking only when BOTH
    // in-flight frame slots are already filled (placeholders >= 2 = the
    // batch_queue_size=2 cap) AND at least one output token has folded
    // (num_output_tokens > 0 = decode-decode re-schedule). Allows the
    // FIRST decode after prefill (placeholders == 1 from commit (c),
    // num_output_tokens == 0 -> marked 1->2) and a SECOND consecutive
    // schedule() before a fold (placeholders == 1 < 2 -> marked 1->2).
    // This is the matching sibling of the Phase-1 skip guard at line
    // 266-271 and MUST stay in lockstep with it.
    //
    // Depth-one (v4.3.22) used `placeholders > 0` which re-marked only
    // the first decode; every subsequent decode-decode re-schedule was
    // skipped at BOTH sites, making the request ABSENT from req_ids and
    // triggering the adapter's soft-drop -> resume churn (the +47% ITL
    // p99 mechanism). Depth-2 marks the 2nd in-flight slot so the request
    // stays PRESENT every step; churn dies by construction.
    //
    // Inert on the sync path where mark_scheduled_ahead is never called
    // (step_initial path, placeholders stay 0). Byte-identical for vllm,
    // vllm_tnd, tnd, trt, trt_accel engines.
    if (marks_frame(req, result_, j)) {
      ++req.num_output_placeholders;
      ++marked;
    }
  }
  return marked;
}

void SchedulerCore::commit_scheduled() {
  if (!overlap_mode_)
    return;
  // Read once: with set_spec_overlap_ok off (plain async), no row takes the
  // tracked branch and the per-row test is one register test.
  const bool frames_on = spec_overlap_ok_;
  for (int32_t j = 0; j < result_.num_scheduled; ++j) {
    int32_t req_idx = result_.req_indices[j];
    RequestState &req = requests_[req_idx];
    const int32_t n = result_.num_scheduled_tokens[j];

    // A3.3 anti-livelock: this request was successfully scheduled this
    // step -> one grace step consumed.
    if (req.preempt_grace > 0)
      --req.preempt_grace;

    if (tracks_frames(frames_on, req)) {
      commit_tracked_row_(j, req_idx, req);
      continue;
    }

    // (a) advance num_computed at schedule time (the overlap accounting).
    req.num_computed_tokens += n;

    // (b) cache crossed full blocks — identical logic to update_from_output's
    // synchronous path, just performed here so it still happens exactly once.
    register_computed_blocks_(req_idx, req);

    // (c) bump placeholders for a prompt-completing prefill CHUNK only
    // (is_prefill: num_new > 1) that now samples its first decode token
    // (num_computed advanced to >= the full re-processed length). Decode
    // steps (num_new == 1, is_prefill false) are owned by
    // mark_scheduled_ahead which the driver calls before commit_scheduled
    // in step_begin_raw — so bumping here too would double-count (mark +1,
    // commit +1, update_from_output -1 -> unbounded growth). Intermediate
    // prefill chunks (num_computed still short of the target) sample
    // nothing and add no placeholder. The matching decrement is in
    // update_from_output when the sampled id returns.
    //
    // A3.3: the completion boundary is num_prompt_tokens + num_output_tokens,
    // NOT bare num_prompt_tokens. For a request re-prefilling after
    // preemption/resume, num_output_tokens holds the ALREADY-GENERATED
    // token count preserved across the preemption (num_computed resets to
    // 0, but num_output_tokens does not) -- the model must re-process that
    // whole prior history before it resumes sampling. Bare num_prompt_tokens
    // is the boundary ONLY for a request's very first (never-preempted)
    // prefill, where num_output_tokens is still 0 -- so this generalizes
    // the original check without changing that case. Using the stale
    // bare-num_prompt_tokens boundary fired this condition on EVERY
    // resumed re-prefill chunk once past the ORIGINAL prompt length (far
    // short of the true re-prefill target), spuriously inflating
    // num_output_placeholders across many chunks and corrupting the
    // num_new scheduling formula downstream into scheduling past the end
    // of the request's token array -- observed as a garbage token id
    // reaching the embedding lookup under a KV-pressure preemption storm
    // (device-side assert, A100, 2026-07-16).
    // The emit flag uses the stored RequestState::resume_target, set to
    // prompt + output at preemption. No emitting row folds between that
    // preemption and the replay's end, so num_output_tokens has not moved
    // and this boundary equals the target: the chunk that holds the
    // placeholder is the one row that emits.
    if (completes_output(req, result_.is_prefill[j]))
      ++req.num_output_placeholders;
  }
}

// commit_scheduled for a drafting request in overlap mode
//.
//   - A verify row (spec_k > 0) does not move num_computed and registers no
//     block: how many of its tokens it keeps is known only at its fold, which
//     advances and registers by the real count. Registering here, from a
//     guessed count, could enter a block holding a rejected draft (§4.4).
//   - Every other row advances and registers as today.
//   - The row holds a placeholder (it is a frame) when it is a decode row,
//     which mark_scheduled_ahead marked (Phase 1 already skipped every row the
//     mark guard would skip), or the chunk that completes prompt + output.
//   - A row with emits_token == 1 is folded by the async collect, so it
//     pushes an in-flight entry. An intermediate prompt chunk, and a resumed
//     request's prompt row or replay chunk short of its resume target, is
//     never folded and pushes none.
void SchedulerCore::commit_tracked_row_(int32_t j, int32_t req_idx,
                                        RequestState &req) {
  const bool verify = result_.spec_k[j] > 0;
  const bool is_prefill = result_.is_prefill[j];
  if (!verify) {
    req.num_computed_tokens += result_.num_scheduled_tokens[j];
    register_computed_blocks_(req_idx, req);
  }
  const bool completes = completes_output(req, is_prefill);
  if (completes)
    ++req.num_output_placeholders;
  // Phase 1 and Phase 2 schedule no row for a request with a full list
  // (waits_for_room), so the push has room; if it ever has not, stop rather
  // than lose an entry.
  if (result_.emits_token[j] &&
      !req.in_flight.push(InFlightRow{!is_prefill || completes, verify, !verify}))
    in_flight_broken("in-flight list full at commit", req.req_id);
  assert(req.num_output_placeholders == req.in_flight.num_frames() &&
         "one placeholder per frame in flight");
}

void SchedulerCore::undo_failed_rows(const uint64_t *req_ids,
                                     const int32_t *num_tokens,
                                     const uint8_t *requeue, int32_t n) {
  // Every row named is a restore miss: the call undoes part of the step.
  bool restore_miss_only = requeue != nullptr && n > 0;
  for (int32_t i = 0; restore_miss_only && i < n; ++i)
    restore_miss_only = requeue[i] == kUndoRestoreMiss;
  for (int32_t i = 0; i < n; ++i) {
    auto it = req_id_to_idx_.find(req_ids[i]);
    if (it == req_id_to_idx_.end())
      continue;
    const int32_t idx = it->second;
    RequestState &req = requests_[idx];
    // result_ still holds the failed step: the async fold of the step before
    // it does not write result_. A verify row of a request that tracks frames
    // did not move num_computed at commit, so there is nothing to take back.
    if (undo_takes_back(overlap_mode_, spec_overlap_ok_, result_, req))
      req.num_computed_tokens = std::max(0, req.num_computed_tokens - num_tokens[i]);
    // Every block from the one holding the first token this step computed
    // may hold what the failed forward wrote.
    block_mgr_.forget_request_hashes(idx, req.num_computed_tokens / block_size_);
    // A save plane the failed step named may never have been copied into:
    // detach it, so no hit restores what it held before, and save again on
    // the retry (the row starts at the same edge).
    // A restore plane the failed step named, for a row to rewind: the model
    // could not copy it into the slot (the plane does not hold the state at
    // the hit's token count). The row cannot run from the hit, so a requeue
    // below rewinds it to token 0 and drops that plane. Only requeue ==
    // kUndoRestoreMiss says so: an out-of-memory requeue (1) of a row with a
    // good plane keeps it.
    int32_t bad_restore_plane = -1;
    bool step_held_restore = false; // the failed step named a restore plane for this row
    if (block_mgr_.state_checkpoints_enabled()) {
      for (int32_t j = 0; j < result_.num_scheduled; ++j) {
        if (result_.req_indices[j] != idx)
          continue;
        if (result_.restore_plane[j] >= 0)
          step_held_restore = true;
        if (result_.restore_plane[j] >= 0 && requeue != nullptr && requeue[i] == kUndoRestoreMiss) {
          bad_restore_plane = result_.restore_plane[j];
          result_.restore_plane[j] = -1;
        }
        if (result_.save_plane[j] < 0)
          continue;
        block_mgr_.drop_checkpoint_plane(result_.save_plane[j]);
        result_.save_plane[j] = -1;
        req.ckpt_save_due = result_.num_computed_tokens[j];
      }
    }
    req.num_cached_blocks =
        std::min(req.num_cached_blocks, req.num_computed_tokens / block_size_);
    req.num_output_placeholders = 0;
    // Merge (pre-develop x perf/mtp): the step's frames are forgotten with
    // the placeholders, so the tracked rows go too (one placeholder per frame).
    req.in_flight.clear();
    if (req.status == RequestState::FINISHING) {
      retire_finishing_(idx); // a fold already gave it its terminal
      continue;
    }
    if (req.status != RequestState::RUNNING)
      continue;
    const bool rewind_hit = bad_restore_plane >= 0;
    if (!rewind_hit && requeue != nullptr && requeue[i] != 0 && req.num_output_tokens > 0) {
      // A row that has generated tokens stays running with its blocks: the
      // next step recomputes the same positions into the same slots. It is
      // not put back in the queue, because a re-admission's first chunk
      // stops at the bare prompt and would sample a token there (Phase 2's
      // num_new and emits_token), which a fold takes as output.
      // The plane was handed to the failed step and is not handed again, so
      // its hold ends now; the plane stays cached on its block.
      if (step_held_restore && req.ckpt_restore_tokens > 0 && req.ckpt_restore_plane < 0) {
        block_mgr_.release_checkpoint(idx, req.ckpt_restore_tokens);
        req.ckpt_restore_tokens = 0;
      }
      continue;
    }
    if (requeue != nullptr && requeue[i] != 0) {
      // As preempt_lowest_priority does: blocks back to the pool (the prefix
      // before this step stays cached), back to the waiting queue.
      block_mgr_.free_request(idx);
      fit_release_(req);
      req.status = RequestState::WAITING;
      release_spec_slot_(req); // as preempt_lowest_priority: re-taken at re-admission
      release_slot_(req);
      req.num_computed_tokens = 0;
      req.num_cached_blocks = 0;
      if (rewind_hit) {
        // free_request ended the request's hold, so the bad plane can go: no
        // later hit restores it. The request recomputes from token 0 and takes
        // no prefix hit again (ckpt_restore_missed); one with output replays
        // prompt + output, as a preemption does.
        block_mgr_.drop_checkpoint_plane(bad_restore_plane, /*drop_host_copy=*/true);
        req.ckpt_restore_plane = -1;
        req.ckpt_restore_tokens = 0;
        req.ckpt_restore_missed = true;
        if (req.num_output_tokens > 0)
          req.resume_target = req.num_prompt_tokens + req.num_output_tokens;
      }
      running_.erase(std::remove(running_.begin(), running_.end(), idx),
                     running_.end());
      req.queued_step = block_mgr_.clock();
      waiting_.push(req.priority, idx, req.client_priority);
    } else {
      abort_request(req_ids[i]);
    }
  }
  if (!restore_miss_only) {
    result_.num_scheduled = 0;
    return;
  }
  // A restore-miss undo names only some rows of the step: take those rows out
  // of result_ and keep the rest, so the fold still advances them. The kept
  // rows keep their order, as apply_decode_hold_ does.
  int32_t w = 0;
  for (int32_t j = 0; j < result_.num_scheduled; ++j) {
    if (std::find(req_ids, req_ids + n, result_.req_ids[j]) != req_ids + n) {
      result_.total_tokens -= result_.num_scheduled_tokens[j];
      continue;
    }
    if (w != j) {
      result_.req_ids[w] = result_.req_ids[j];
      result_.req_indices[w] = result_.req_indices[j];
      result_.num_scheduled_tokens[w] = result_.num_scheduled_tokens[j];
      result_.num_computed_tokens[w] = result_.num_computed_tokens[j];
      result_.is_new_request[w] = result_.is_new_request[j];
      result_.req_slot[w] = result_.req_slot[j];
      result_.restore_plane[w] = result_.restore_plane[j];
      result_.save_plane[w] = result_.save_plane[j];
      result_.is_prefill[w] = result_.is_prefill[j];
      result_.emits_token[w] = result_.emits_token[j];
      result_.spec_k[w] = result_.spec_k[j];
      result_.shift_from_carry[w] = result_.shift_from_carry[j];
      if (result_.has_cpp_drafts && result_.spec_draft_stride > 0) {
        const size_t stride = static_cast<size_t>(result_.spec_draft_stride);
        std::memcpy(result_.spec_draft_tokens.data() +
                        static_cast<size_t>(w) * stride,
                    result_.spec_draft_tokens.data() +
                        static_cast<size_t>(j) * stride,
                    stride * sizeof(int32_t));
      }
    }
    ++w;
  }
  result_.num_scheduled = w;
}

void SchedulerCore::learn_prefill_depth_cap(int32_t ctx_from, int32_t rows) {
  if (rows <= 0)
    return;
  ctx_from = std::max(0, ctx_from);
  auto &t = prefill_depth_caps_;
  // Insert or tighten the entry at ctx_from, then tighten every deeper one.
  auto it = std::lower_bound(
      t.begin(), t.end(), ctx_from,
      [](const PrefillDepthCap &e, int32_t c) { return e.ctx_from < c; });
  if (it != t.end() && it->ctx_from == ctx_from)
    it->rows = std::min(it->rows, rows);
  else
    it = t.insert(it, PrefillDepthCap{ctx_from, rows});
  for (auto j = it; j != t.end(); ++j)
    j->rows = std::min(j->rows, rows);
  // Drop every entry no tighter than the shallower one before it: that one
  // already caps those depths at fewer or equal rows.
  std::vector<PrefillDepthCap> kept;
  kept.reserve(t.size());
  for (const auto &e : t)
    if (kept.empty() || e.rows < kept.back().rows)
      kept.push_back(e);
  // Too many entries: merge the neighbours whose rows differ least. The pair
  // keeps the shallower ctx_from and the deeper (smaller) rows, so the depths
  // between them are capped tighter than before, never looser.
  while (kept.size() > kMaxPrefillDepthCaps) {
    size_t best = 1;
    for (size_t k = 2; k < kept.size(); ++k)
      if (kept[k - 1].rows - kept[k].rows < kept[best - 1].rows - kept[best].rows)
        best = k;
    kept[best - 1].rows = kept[best].rows;
    kept.erase(kept.begin() + static_cast<std::ptrdiff_t>(best));
  }
  t = std::move(kept);
}

void SchedulerCore::set_prefill_depth_caps(const std::vector<PrefillDepthCap> &caps) {
  const std::vector<PrefillDepthCap> in = caps; // `caps` may alias the table
  prefill_depth_caps_.clear();
  for (const auto &e : in)
    learn_prefill_depth_cap(e.ctx_from, e.rows);
}

int32_t SchedulerCore::prefill_rows_cap_at(int32_t start_ctx) const {
  const auto &t = prefill_depth_caps_;
  auto it = std::upper_bound(
      t.begin(), t.end(), start_ctx,
      [](int32_t c, const PrefillDepthCap &e) { return c < e.ctx_from; });
  if (it == t.begin())
    return 0;
  return std::prev(it)->rows;
}

int32_t SchedulerCore::preempt_lowest_priority(int32_t current_i) {
  if (current_i >= static_cast<int32_t>(running_.size()))
    return -1;

  int32_t worst_run_idx = -1;
  int32_t worst_req_idx = -1;

  // A3.3: under overlap, a request with in-flight placeholders cannot be
  // evicted — freeing its blocks while the GPU still writes them is the same
  // corruption as A3.1's abort case, and the resume re-prefill would race the
  // outstanding write. Such candidates become eligible one fold later (their
  // frames drain every step), so skipping them cannot deadlock: the caller
  // simply defers this admission to the next step.
  auto eligible = [&](int32_t idx) {
    const RequestState &r = requests_[idx];
    return !(overlap_mode_ &&
             (r.num_output_placeholders > 0 || r.preempt_grace > 0));
  };

  if (policy_.preempt_fn) {
    // Use custom preemption policy (ineligible victims are never offered).
    preemption_views_scratch_.clear();
    for (int32_t j = current_i; j < static_cast<int32_t>(running_.size());
         ++j) {
      if (!eligible(running_[j]))
        continue;
      preemption_views_scratch_.push_back(make_view(requests_[running_[j]]));
    }
    if (preemption_views_scratch_.empty())
      return -1;
    uint64_t victim_id = policy_.preempt_fn(preemption_views_scratch_);
    // Find the index for this req_id
    for (int32_t j = current_i; j < static_cast<int32_t>(running_.size());
         ++j) {
      if (requests_[running_[j]].req_id == victim_id && eligible(running_[j])) {
        worst_run_idx = j;
        worst_req_idx = running_[j];
        break;
      }
    }
  } else {
    // Default: evict lowest priority (highest priority value). Request
    // priority first: the largest client_priority, then the latest arrival.
    // With every client_priority at 0 this is the arrival order alone.
    double worst_priority = -std::numeric_limits<double>::infinity();
    int32_t worst_class = std::numeric_limits<int32_t>::min();
    for (int32_t j = current_i; j < static_cast<int32_t>(running_.size());
         ++j) {
      int32_t idx = running_[j];
      if (!eligible(idx))
        continue;
      const int32_t c = requests_[idx].client_priority;
      if (c > worst_class ||
          (c == worst_class && requests_[idx].priority > worst_priority)) {
        worst_class = c;
        worst_priority = requests_[idx].priority;
        worst_run_idx = j;
        worst_req_idx = idx;
      }
    }
  }

  if (worst_run_idx < 0)
    return -1;
  (void)worst_req_idx;
  preempt_running_at_(worst_run_idx);
  return worst_run_idx;
}

void SchedulerCore::preempt_running_at_(int32_t worst_run_idx) {
  const int32_t worst_req_idx = running_[worst_run_idx];
  RequestState &req = requests_[worst_req_idx];

  // Free blocks
  block_mgr_.free_request(worst_req_idx);
  fit_release_(req);

  // Move back to waiting. The slot goes back with the blocks; re-admission
  // takes a slot afresh and restarts at a block boundary, where the model
  // starts the slot's state over.
  req.status = RequestState::WAITING;
  release_spec_slot_(req); // re-taken on re-admission; the re-prefill reseeds it
  release_slot_(req);
  req.num_computed_tokens = 0;
  // The resume replays prompt + output before it samples again; rows short
  // of this target emit nothing (emit_boundary). Taken from the counts
  // folded so far. Under overlap no emitting row of this request is in
  // flight (each holds a placeholder, and `eligible` refuses those), so no
  // later fold of an older row moves num_output_tokens past it.
  req.resume_target = req.num_prompt_tokens + req.num_output_tokens;
  // free_request() above dropped the physical blocks these hashes were
  // registered against, so the cursor must rewind or the re-prefill would
  // never re-register them on the newly allocated blocks.
  req.num_cached_blocks = 0;
  running_.erase(running_.begin() + worst_run_idx);
  // queued_step stays: a preempted request keeps the age it had, so the wait
  // bound counts its whole wait and not only the part after the preemption.
  // Its conversation has a turn waiting again, so its pin (set at a later
  // finish of the same conversation) does not expire meanwhile.
  if (!stay_.empty() && req.demand_conv >= 0) {
    auto it = stay_.find(req.demand_conv);
    if (it != stay_.end())
      stay_mark_queued_(it->second, block_mgr_.clock());
  }
  waiting_.push(req.priority, worst_req_idx, req.client_priority);

  // Record preemption
  result_.preempted_req_ids[result_.num_preempted++] = req.req_id;
  // A request whose replay cannot fit in the whole pool would be re-admitted
  // and preempted again on every step, with no row that emits. End it here.
  if (outgrew_pool_(req.resume_target))
    end_out_of_pool_(worst_req_idx);
}

int64_t SchedulerCore::head_chunk_need_(const RequestState &head, int32_t *gpu_run) {
  // Blocks the head's first chunk takes from the free pool: the prompt up
  // to the end of one step's tokens past its cached prefix, less the hit
  // blocks a running request already holds on the GPU. A hit block with
  // no holder sits in the free pool (num_free_blocks counts it) and
  // leaves it when the head takes it, so it costs the pool one block. A
  // host-tier hit block needs a GPU block to be restored into, so it
  // costs one too; prefix_hit_blocks counts it only to place `start`.
  int32_t hit = 0;      // GPU or host: where the first chunk starts
  int32_t gpu_held = 0; // leading GPU hit blocks some request holds
  *gpu_run = 0;
  if (enable_caching_ && !head.block_hash_lo.empty()) {
    const int32_t nh = static_cast<int32_t>(head.block_hash_lo.size());
    hit = block_mgr_.prefix_hit_blocks(head.block_hash_lo.data(),
                                       head.block_hash_hi.data(), nh);
    if (static_cast<int32_t>(cache_probe_scratch_.size()) < nh)
      cache_probe_scratch_.resize(nh);
    *gpu_run = block_mgr_.find_longest_cache_hit(
        head.block_hash_lo.data(), head.block_hash_hi.data(), nh,
        cache_probe_scratch_.data());
    for (int32_t k = 0; k < *gpu_run; ++k)
      if (!block_mgr_.is_free_block(cache_probe_scratch_[k]))
        ++gpu_held;
  }
  const int64_t start = std::max<int64_t>(int64_t{hit} * block_size_,
                                          head.num_computed_tokens);
  const int64_t end = std::min<int64_t>(head.num_prompt_tokens,
                                        start + max_batched_tokens_);
  return std::max<int64_t>(0, (end + block_size_ - 1) / block_size_ - gpu_held);
}

bool SchedulerCore::arrival_preempt_can_admit_(int32_t head_idx, int32_t head_class) {
  const RequestState &head = requests_[head_idx];
  int32_t gpu_run = 0;
  const int64_t chunk_need = head_chunk_need_(head, &gpu_run);
  const int64_t head_fit_need = fit_cap_ ? need_blocks_(head) : 0;
  const int32_t pool = block_mgr_.num_total_blocks();
  // Victims in arrival_preempt_'s order: the largest class first, then the
  // largest priority key, then the earlier running position.
  preempt_order_scratch_.clear();
  for (int32_t j = 0; j < static_cast<int32_t>(running_.size()); ++j) {
    const RequestState &r = requests_[running_[j]];
    if (overlap_mode_ && (r.num_output_placeholders > 0 || r.preempt_grace > 0))
      continue;
    if (r.client_priority > head_class)
      preempt_order_scratch_.push_back(j);
  }
  // std::sort with the running position as the last key gives the same
  // order as a stable sort. std::stable_sort is not used: libstdc++ takes a
  // temporary heap buffer for it on every call.
  std::sort(preempt_order_scratch_.begin(), preempt_order_scratch_.end(),
            [&](int32_t a, int32_t b) {
              const RequestState &ra = requests_[running_[a]];
              const RequestState &rb = requests_[running_[b]];
              if (ra.client_priority != rb.client_priority)
                return ra.client_priority > rb.client_priority;
              if (ra.priority != rb.priority)
                return ra.priority > rb.priority;
              return a < b;
            });
  // Upper bound first, O(victims + pins + holds): every block they
  // reference freed, as if none were shared. A head that cannot be admitted
  // even then waits without the per-block walk below, which a head that
  // stays short would otherwise pay on every step.
  {
    int64_t bound = block_mgr_.num_free_blocks();
    for (const auto &kv : stay_)
      if (kv.first != head.demand_conv)
        bound += static_cast<int64_t>(kv.second.blocks.size());
    for (const int32_t idx : lpm_holders_) {
      if (idx == head_idx)
        continue;
      int32_t n = 0;
      block_mgr_.get_request_blocks(idx, &n);
      bound += n;
    }
    int64_t fit_all = 0;
    for (const int32_t j : preempt_order_scratch_) {
      int32_t n = 0;
      block_mgr_.get_request_blocks(running_[j], &n);
      bound += n;
      fit_all += requests_[running_[j]].fit_need_blocks;
    }
    const int32_t all = static_cast<int32_t>(preempt_order_scratch_.size());
    const bool rows_all = static_cast<int32_t>(running_.size()) - all < max_num_seqs_ &&
                          (!request_slots_ || static_cast<int32_t>(free_slots_.size()) + all > 0);
    const bool fit_all_ok = !fit_cap_ || !fit_cap_over_(running_need_blocks_ - fit_all,
                                                        head_fit_need, pool);
    if (all == 0 || !rows_all || !fit_all_ok || chunk_need > bound)
      return false;
  }
  if (static_cast<int32_t>(preempt_drop_scratch_.size()) < pool)
    preempt_drop_scratch_.resize(pool, 0);
  preempt_touched_scratch_.clear();
  // A held block whose last reference goes returns to the free pool. A block
  // in the head's GPU hit run that does so stays the head's cost (it now
  // leaves the free pool when the head takes it), so it adds no room.
  int64_t freed = 0;
  const BlockArena &arena = block_mgr_.arena();
  auto release = [&](const int32_t *blocks, int32_t n) {
    for (int32_t i = 0; i < n; ++i) {
      const int32_t b = blocks[i];
      if (b < 0 || b >= pool)
        continue;
      if (preempt_drop_scratch_[b] == 0)
        preempt_touched_scratch_.push_back(b);
      if (++preempt_drop_scratch_[b] == arena[b].ref_cnt)
        ++freed;
    }
  };
  // The loop drops every stay pin but the head's own, and every LPM hold but
  // the head's, before it preempts for blocks.
  for (const auto &kv : stay_)
    if (kv.first != head.demand_conv && !kv.second.blocks.empty())
      release(kv.second.blocks.data(), static_cast<int32_t>(kv.second.blocks.size()));
  for (const int32_t idx : lpm_holders_) {
    if (idx == head_idx)
      continue;
    int32_t n = 0;
    const int32_t *blocks = block_mgr_.get_request_blocks(idx, &n);
    if (blocks != nullptr)
      release(blocks, n);
  }
  const int32_t free_slots = static_cast<int32_t>(free_slots_.size());
  int64_t fit_released = 0;
  bool admits = false;
  int32_t taken = 0;
  for (const int32_t j : preempt_order_scratch_) {
    const int32_t req_idx = running_[j];
    int32_t n = 0;
    const int32_t *blocks = block_mgr_.get_request_blocks(req_idx, &n);
    if (blocks != nullptr)
      release(blocks, n);
    fit_released += requests_[req_idx].fit_need_blocks;
    ++taken;
    int64_t held_freed = 0; // head hit blocks this release frees: no room
    for (int32_t k = 0; k < gpu_run; ++k) {
      const int32_t b = cache_probe_scratch_[k];
      if (b >= 0 && b < pool && !block_mgr_.is_free_block(b) &&
          preempt_drop_scratch_[b] == arena[b].ref_cnt)
        ++held_freed;
    }
    const bool rows_ok =
        static_cast<int32_t>(running_.size()) - taken < max_num_seqs_ &&
        (!request_slots_ || free_slots + taken > 0);
    const bool fit_ok =
        !fit_cap_ || !fit_cap_over_(running_need_blocks_ - fit_released,
                                    head_fit_need, pool);
    const bool blocks_ok =
        chunk_need <= int64_t{block_mgr_.num_free_blocks()} + freed - held_freed;
    if (rows_ok && fit_ok && blocks_ok) {
      admits = true;
      break;
    }
  }
  for (const int32_t b : preempt_touched_scratch_)
    preempt_drop_scratch_[b] = 0;
  return admits;
}

int32_t SchedulerCore::arrival_preempt_() {
  int32_t preempted = 0;
  bool admit_checked = false;
  while (!waiting_.empty()) {
    const int32_t head_class = waiting_.peek_class();
    const int32_t head_idx = waiting_.peek().second;
    const RequestState &head = requests_[head_idx];
    const bool rows_short =
        static_cast<int32_t>(running_.size()) >= max_num_seqs_ ||  // pad rows sit past it
        (request_slots_ && free_slots_.empty());
    // The A1 fit cap (set_fit_cap) refuses the head while the running set's
    // projected need plus the head's overflows the pool; Phase 2 would stop
    // there, so the head counts as short. Each preemption gives back the
    // victim's projected need (fit_release_ in preempt_running_at_), and the
    // loop tests again. Only the running set's need is counted, as in
    // waiting_head_admissible: linger reservations and stay-set pins are not
    // freed by a preemption.
    const bool fit_short =
        !rows_short && fit_cap_ &&
        fit_cap_over_(running_need_blocks_, need_blocks_(head),
                      block_mgr_.num_total_blocks());
    bool blocks_short = false;
    if (!rows_short && !fit_short) {
      int32_t gpu_run = 0;
      blocks_short = head_chunk_need_(head, &gpu_run) > block_mgr_.num_free_blocks();
    }
    if (!rows_short && !fit_short && !blocks_short)
      break;
    // The victim: the largest class above the head's, latest arrival on ties.
    // Under overlap a row with a step in flight, or in its grace, is not
    // eligible (preempt_lowest_priority).
    int32_t victim = -1;
    int32_t victim_class = head_class;
    double victim_key = 0.0;
    for (int32_t j = 0; j < static_cast<int32_t>(running_.size()); ++j) {
      const RequestState &r = requests_[running_[j]];
      if (overlap_mode_ && (r.num_output_placeholders > 0 || r.preempt_grace > 0))
        continue;
      if (r.client_priority > victim_class ||
          (victim >= 0 && r.client_priority == victim_class && r.priority > victim_key)) {
        victim = j;
        victim_class = r.client_priority;
        victim_key = r.priority;
      }
    }
    if (victim < 0)
      break; // nothing of a larger class to preempt: the head waits
    // Release anything only when the pins, the holds and the victims, taken
    // in this order, can make the head admissible. The check runs before the
    // first pin or hold is dropped: a head that stays short must not cost
    // other conversations their cached KV. Checked once per call: the head
    // does not change inside the loop (the loop ends when it is admissible),
    // and the loop releases the same pins, holds and victims in the same
    // order as the simulation.
    if (!admit_checked) {
      if (!arrival_preempt_can_admit_(head_idx, head_class))
        break; // nothing makes room: the head waits, nobody loses KV
      admit_checked = true;
    }
    // As in Phase 1: short of blocks, a pin, then an LPM hold, gives way
    // before a running request is preempted.
    if (blocks_short && stay_pinned_ > 0 && stay_drop_victim_(head.demand_conv))
      continue;
    if (blocks_short && !lpm_holders_.empty() && release_worst_hold_(head_idx))
      continue;
    preempt_running_at_(victim);
    ++preempted;
    ++arrival_preemptions_;
  }
  return preempted;
}

bool SchedulerCore::outgrew_pool_(int32_t resume_target) const {
  // The replay holds resume_target tokens; the token sampled after it needs
  // one more position. Compared with the pool as it is now: a pool that
  // grows later (BlockManager::grow) is not waited for.
  const int64_t need = (int64_t{resume_target} + block_size_) / block_size_;
  return need > block_mgr_.num_total_blocks();
}

void SchedulerCore::end_out_of_pool_(int32_t req_idx) {
  const RequestState &req = requests_[req_idx];
  const int64_t now_ns =
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count();
  // Capture BY VALUE before abort_request recycles the index.
  finished_.push_back(FinishedRequestInfo{
      req.req_id, req.arrival_time_ns, req.first_token_ns, now_ns,
      req.num_prompt_tokens, req.num_output_tokens, /*pool_limit=*/true});
  // The request is WAITING with no blocks, no slot and no frame in flight
  // (preempt_running_at_ just put it there), so the abort frees it at once.
  abort_request(req.req_id);
}

const RequestState &SchedulerCore::get_request(uint64_t req_id) const {
  auto it = req_id_to_idx_.find(req_id);
  assert(it != req_id_to_idx_.end());
  return requests_[it->second];
}

std::vector<FinishedRequestInfo> SchedulerCore::drain_finished() {
  std::vector<FinishedRequestInfo> result;
  result.swap(finished_);
  return result;
}

} // namespace tnd
