#ifndef TND_ENGINE_CORE_H
#define TND_ENGINE_CORE_H

#include <cstdint>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <vector>
#include <optional>
#include <string>
#include <string_view>
#include <memory>
#include <cstdlib>
#include <stdexcept>

#include "csrc/core/batch_assembler.h"
#include "csrc/core/block_manager.h"
#include "csrc/core/scheduler_core.h"
#include "csrc/tokenize/tokenizer.h"
#include "csrc/sampling/grammar_state.h"

namespace tnd {

class EngineCore {
public:
    EngineCore(int32_t num_blocks, int32_t block_size, int32_t max_num_seqs,
               int32_t max_num_tokens, int32_t max_blocks_per_seq,
               bool enable_caching, int32_t sliding_window = 0,
               int32_t vocab_size = 0)
        : block_mgr_(num_blocks, block_size, max_num_seqs, enable_caching, sliding_window),
          scheduler_(block_mgr_, max_num_tokens, max_num_seqs, block_size,
                     enable_caching, max_blocks_per_seq),
          assembler_(max_num_seqs, max_blocks_per_seq, max_num_tokens,
                     block_size, vocab_size,
                     get_cascade_mode_env(),
                     get_cascade_min_prefix_blocks_env(),
                     get_cascade_min_seqs_env(),
                     get_cascade_max_seqs_env()),
          max_num_seqs_(max_num_seqs),
          max_blocks_per_seq_(max_blocks_per_seq),
          vocab_size_(vocab_size),
          layout_([]() -> std::optional<std::string> {
              const char* layout = std::getenv("TND_SERVE_LAYOUT");
              return layout ? std::optional<std::string>(layout) : std::nullopt;
          }()) {}

private:
    static int get_cascade_mode_env() {
        const char* env = std::getenv("TND_ENABLE_CASCADE");
        if (!env) return 1;
        std::string s(env);
        if (s == "0") return 0;
        if (s == "1") return 2;
        return 1;
    }
    static int get_cascade_min_prefix_blocks_env() {
        const char* env = std::getenv("TND_CASCADE_MIN_PREFIX_BLOCKS");
        return env ? std::atoi(env) : 48;
    }
    static int get_cascade_min_seqs_env() {
        const char* env = std::getenv("TND_CASCADE_MIN_SEQS");
        return env ? std::atoi(env) : 4;
    }
    static int get_cascade_max_seqs_env() {
        const char* env = std::getenv("TND_CASCADE_MAX_SEQS");
        return env ? std::atoi(env) : 64;
    }

public:

    void add_request_raw(uint64_t req_id, const int32_t* ptr, int32_t n,
                         int32_t max_output,
                         TaskType task = TaskType::GENERATE,
                         std::shared_ptr<GrammarState> grammar = nullptr,
                         int32_t num_spec_tokens = 0,
                         uint64_t extra_key_lo = 0, uint64_t extra_key_hi = 0,
                         int32_t eos_floor = 0, int64_t deadline_ms = 0,
                         int32_t priority = 0) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        // deadline_ms: RequestState::deadline_ms (0 = none).
        // priority: RequestState::client_priority (0 = default, lower first).
        scheduler_.add_request(req_id, ptr, n, max_output, task,
                               std::move(grammar), num_spec_tokens,
                               extra_key_lo, extra_key_hi, eos_floor, deadline_ms, priority);
    }

    void load_tokenizer(const std::string& path) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        tokenizer_ = tokenize::Tokenizer::from_pretrained(path);
    }

    void add_request_string(uint64_t req_id, const std::string& prompt,
                            int32_t max_output,
                            TaskType task = TaskType::GENERATE,
                            std::shared_ptr<GrammarState> grammar = nullptr,
                            int32_t num_spec_tokens = 0) {
        std::vector<int32_t> ids;
        {
            // Tokenization doesn't need the engine lock if tokenizer is already loaded.
            // (Assuming load_tokenizer is only called once at initialization).
            if (!tokenizer_) {
                throw std::runtime_error("Tokenizer not loaded. Call load_tokenizer first.");
            }
            ids = tokenizer_->encode(prompt);
        }

        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.add_request(req_id, ids.data(), ids.size(), max_output, task,
                               std::move(grammar), num_spec_tokens);
    }

    void abort_request(uint64_t req_id) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.abort_request(req_id);
    }

    const ScheduleResult& step_raw(int32_t n_prev, uint64_t* req_ptr, int32_t* tok_ptr, bool* fin_ptr,
                                   int32_t* indices_ptr, BatchAssembler::AssembledBatch& batch,
                                   std::vector<FinishedRequestInfo>& finished_info_local,
                                   const int32_t* accepted_counts_ptr = nullptr,
                                   const int32_t* new_token_offsets_ptr = nullptr) {
        std::lock_guard<std::mutex> lk(engine_mu_);

        if (n_prev > 0) {
            ModelOutput output;
            output.num_requests = n_prev;
            output.req_ids = req_ptr;
            output.req_indices = indices_ptr;
            output.new_token_ids = tok_ptr;
            output.finished = fin_ptr;
            // #7 spec-decode ragged output: nullptr => legacy single-token path.
            output.accepted_counts = accepted_counts_ptr;
            output.new_token_ids_offset = new_token_offsets_ptr;
            scheduler_.update_from_output(output);
        }

        finished_info_local = scheduler_.drain_finished();

        const auto& sched = scheduler_.schedule();
        if (sched.num_scheduled > 0) {
            batch = assembler_.assemble(sched, block_mgr_, scheduler_);
        }
        return sched;
    }

    const ScheduleResult& step_initial_raw(BatchAssembler::AssembledBatch& batch) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        const auto& sched = scheduler_.schedule();
        if (sched.num_scheduled > 0) {
            batch = assembler_.assemble(sched, block_mgr_, scheduler_);
        }
        return sched;
    }

    // --- EP Phase 1 convoy seam ---
    // step_raw split around the step-edge rendezvous: the serve driver folds +
    // schedules WITHOUT assembling, rendezvouses on the schedule's shape
    // (csrc/server/ep_row_shape.h: T_r = total_tokens, plus one dead position
    // per padded row under pad mode; n_prefill_rows = rows labelled prefill,
    // with drafts, or padded under pad mode), then
    // assembles padded to the group-agreed T_group. The engine lock is
    // released between the two calls (no network under the lock); nothing else
    // mutates the engine between them (admission/cancel run on the same driver
    // thread, before the step). Non-EP callers never use these — step_raw /
    // step_initial_raw above stay the only fused entries.
    // accepted_counts_ptr / new_token_offsets_ptr: the speculative (ragged)
    // output, exactly as step_raw takes it. Without them a verify row folded
    // here advanced num_computed by 1+K but appended one token.
    const ScheduleResult& step_schedule_raw(int32_t n_prev, uint64_t* req_ptr,
                                            int32_t* tok_ptr, bool* fin_ptr,
                                            int32_t* indices_ptr,
                                            std::vector<FinishedRequestInfo>& finished_info_local,
                                            const int32_t* accepted_counts_ptr = nullptr,
                                            const int32_t* new_token_offsets_ptr = nullptr) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        if (n_prev > 0) {
            ModelOutput output;
            output.num_requests = n_prev;
            output.req_ids = req_ptr;
            output.req_indices = indices_ptr;
            output.new_token_ids = tok_ptr;
            output.finished = fin_ptr;
            output.accepted_counts = accepted_counts_ptr;
            output.new_token_ids_offset = new_token_offsets_ptr;
            scheduler_.update_from_output(output);
        }
        finished_info_local = scheduler_.drain_finished();
        return scheduler_.schedule();
    }

    // Assemble the just-returned schedule with convoy pad rows appended up to
    // pad_to_tokens total tokens (BatchAssembler pad semantics; pad_as_prefill
    // is the rendezvous's group_has_prefill). pad_to_tokens == 0 degenerates
    // to the unpadded assemble — same buffers, same layout.
    void assemble_padded_raw(const ScheduleResult& sched,
                             BatchAssembler::AssembledBatch& batch,
                             int32_t pad_to_tokens, bool pad_as_prefill) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        batch = assembler_.assemble(sched, block_mgr_, scheduler_,
                                    pad_to_tokens, pad_as_prefill);
    }

    // --- Overlap / schedule-ahead (#3 P2) ---
    // The synchronous step() fuses update+schedule+assemble. The dual-stream driver
    // splits it: step_begin() schedules+assembles the NEXT batch (and, in overlap
    // mode, commits the schedule-time num_computed advance) while the GPU is still
    // running the current batch; step_end() folds the current batch's sampled tokens
    // once they return. commit_scheduled() runs AFTER assemble so the batch buffers
    // captured the pre-commit (input) positions; it is a no-op when overlap is off.
    // Async serve loop: the assembler alternates between two buffer sets, so
    // step k's batch stays valid while step k+1 is assembled and launched.
    void set_batch_double_buffer(bool on) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        assembler_.set_double_buffered(on);
    }

    // Attach the CUDA-graph planner (nullptr detaches): every assembled batch
    // then carries its plan (BatchAssembler::AssembledBatch::plan).
    void set_graph_planner(graphs::GraphPlanner* p) {
        assembler_.set_graph_planner(p);
    }

    // EP convoy: the decode plan the next padded assemble attaches
    // (BatchAssembler::set_convoy_plan). Driver thread, between the
    // rendezvous and assemble_padded_raw / assemble_ahead_padded_raw.
    void set_convoy_plan(const graphs::StepPlan& sp) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        assembler_.set_convoy_plan(sp);
    }

    void set_overlap_mode(bool on) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.set_overlap_mode(on);
    }

    // Overlap mode with drafting requests (SchedulerCore::set_spec_overlap_ok).
    // The serve loop calls it
    // only when python/tnd/serve.py granted the async loop under MTP
    // (async_spec_choice). Call before the first request.
    // Every GENERATE request holds a speculative-state slot, drafting or not
    // (SchedulerCore::set_spec_slot_every_request). Set before the first request.
    void set_spec_slot_every_request(bool on) { scheduler_.set_spec_slot_every_request(on); }
    void set_spec_overlap_ok(bool ok) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.set_spec_overlap_ok(ok);
    }

    // Model-agnostic C++ n-gram speculative proposer + online adaptive-K
    // governor (Track C PR 1). Off by default; call at startup or between
    // steps.
    void enable_ngram_proposer(const NgramProposerConfig& cfg) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.enable_ngram_proposer(cfg);
    }
    void enable_ngram_proposer(int32_t min_ngram, int32_t max_ngram,
                               int32_t max_spec_tokens,
                               int32_t slot_table_entries = 16384,
                               bool shared_pool_enabled = false,
                               int32_t shared_pool_entries = 65536,
                               bool governor_enabled = true) {
        NgramProposerConfig cfg;
        cfg.max_num_seqs = assembler_.max_num_seqs();
        cfg.min_ngram = min_ngram;
        cfg.max_ngram = max_ngram;
        cfg.max_spec_tokens = max_spec_tokens;
        cfg.slot_table_entries = slot_table_entries;
        cfg.shared_pool_enabled = shared_pool_enabled;
        cfg.shared_pool_entries = shared_pool_entries;
        cfg.governor_enabled = governor_enabled;
        enable_ngram_proposer(cfg);
    }
    void disable_ngram_proposer() {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.disable_ngram_proposer();
    }
    bool ngram_proposer_enabled() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.ngram_proposer_enabled();
    }
    void observe_spec_accepts(const int32_t* pos_drafted,
                              const int32_t* pos_accepted, int32_t k_len) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.observe_spec_accepts(pos_drafted, pos_accepted, k_len);
    }
    void observe_spec_step_time(int32_t num_decodes, int32_t num_decode_tokens,
                                double step_ms) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.observe_spec_step_time(num_decodes, num_decode_tokens, step_ms);
    }
    NgramSuffixProposer::Stats spec_proposer_stats() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        const auto* p = scheduler_.spec_proposer();
        return p ? p->stats() : NgramSuffixProposer::Stats{};
    }
    SpecBudgetGovernor::Stats spec_governor_stats() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        const auto* g = scheduler_.spec_governor();
        return g ? g->stats() : SpecBudgetGovernor::Stats{};
    }

    // BatchAssembler / SchedulerCore::set_pad_decode_rows. Before the first request.
    void set_pad_decode_rows(bool on) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.set_pad_decode_rows(on);
        assembler_.set_pad_decode_rows(on);
    }

    // The model's trash block id for the async verify rows' block-table
    // column (BatchAssembler::set_trash_block). Call before the first step.
    void set_trash_block(int32_t id) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        assembler_.set_trash_block(id);
    }

    // TEST-ONLY: SchedulerCore::set_short_reservation_for_test (T4).
    void set_short_reservation_for_test(bool on) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.set_short_reservation_for_test(on);
    }

    // L1-A phase-decoupled scheduling. Forwards to the scheduler under the engine
    // lock. enable=false restores the co-batching baseline. stride bounds the
    // worst-case prefill-admission delay to ~stride decode steps.
    void set_phase_decouple(bool enable, int32_t stride) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.set_phase_decouple(enable, stride);
    }

    // Cold-burst decode hold (SchedulerCore::set_decode_gap_bound_ms). Forwards
    // to the scheduler under the engine lock. <= 0 = off.
    void set_decode_gap_bound_ms(double ms) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.set_decode_gap_bound_ms(ms);
    }
    double decode_gap_bound_ms() {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.decode_gap_bound_ms();
    }
    int64_t decode_held_steps() {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.decode_held_steps();
    }

    // EP aligned admission. Forwards to the scheduler under the
    // engine lock: while held, waiting requests are not admitted.
    void set_hold_admission(bool hold) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.set_hold_admission(hold);
    }
    // EP aligned admission: the scheduler may admit its waiting queue's head
    // at the next schedule (SchedulerCore::waiting_head_admissible). The serve
    // loop reports it to the convoy as `wants_admit`.
    bool waiting_head_admissible() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.waiting_head_admissible();
    }
    // EP prompt rows (SchedulerCore::prompt_rows_bound / set_group_prompt_cap):
    // this rank's own memory bound from the last schedule, which the serve
    // loop reports to the convoy, and the group's smallest bound it answers.
    int32_t prompt_rows_bound() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.prompt_rows_bound();
    }
    void set_group_prompt_cap(int32_t rows) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.set_group_prompt_cap(rows);
    }
    int32_t group_prompt_cap() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.group_prompt_cap();
    }

    // EP convoy: the rows of the
    // batch kept for the convoy's prefill-shaped pad rows, ON TOP of the
    // max_num_seqs request rows (BatchAssembler::max_prefill_pad_rows:
    // max_num_tokens over one pad row's max_blocks_per_seq * block_size
    // tokens, rounded up; 1 when one pad row covers a whole step). The
    // assembler sizes every per-row buffer for them at construction
    // (BatchAssembler::max_rows), so the scheduler keeps its max_num_seqs
    // request rows. Marks the scheduler as one rank of a convoy
    // (SchedulerCore::set_ep_convoy: fair admission off). Returns the pad
    // rows. The serve loop calls it once, when a convoy of two or more ranks
    // attaches (D12).
    int32_t reserve_convoy_pad_rows() {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.set_ep_convoy(true);
        return assembler_.max_rows() - max_num_seqs_;
    }
    // F3.5: fair admission behind the convoy, priced by the group's round period
    // (SchedulerCore::note_group_step_ns) instead of this rank's local gap.
    void set_kv_fair_admission_ep(bool on) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.set_kv_fair_admission_ep(on);
    }
    bool kv_fair_admission_ep() {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.kv_fair_admission_ep();
    }
    void note_group_step_ns(int64_t ns) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.note_group_step_ns(ns);
    }
    // True when this engine is one rank of an EP convoy.
    bool ep_convoy() {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.ep_convoy();
    }
    // Rows one assembled batch can hold: max_num_seqs request rows plus the
    // convoy's pad rows (BatchAssembler::max_rows). Fixed at construction.
    // Size per-row output arrays with this, not max_num_seqs.
    int32_t batch_rows() const { return assembler_.max_rows(); }

    // Scheduler-policy access for seam-level wrappers (EP convoy F2 prefill
    // cap): the serve driver reads the current policy, wraps chunk_fn, and
    // installs the composite — scheduler internals stay untouched.
    SchedulerPolicy scheduler_policy() {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.policy();
    }
    void set_scheduler_policy(SchedulerPolicy policy) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.set_policy(std::move(policy));
    }

    // Chunked prefill: install a per-STEP budget for prefill-class tokens.
    // Bounds the SUM of prompt/replay tokens across all rows in one step, so
    // a mixed step stays decode-sized. Decode and spec-verify rows are not
    // prefill-class and pass through untouched. cap <= 0 = off (unchunked),
    // which is the default.
    //
    // NOT a per-row cap, and NOT a chunk_fn install: a per-row cap alone lets
    // Phase 2 admit many chunked rows and rebuild the monolithic step (CP512
    // measured 18 rows x <=512 = 6.5k prefill tokens in one 194 ms MIXED step
    // — see plan-chunked-prefill-generate §6). Because this is a plain member
    // write rather than a SchedulerPolicy slot, it cannot be clobbered by the
    // EP convoy wrapper's read-wrap-install of the policy, and chunk_fn stays
    // free for that seam.
    void set_max_prefill_tokens(int32_t cap) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.set_prefill_step_budget(cap);
    }

    // Memory cap on prefill rows per step — see
    // SchedulerCore::set_prefill_memory_cap. 0 = off.
    void set_prefill_memory_cap(int32_t rows) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.set_prefill_memory_cap(rows);
    }

    // The prompt budget per step from the memory the KV pool leaves — see
    // SchedulerCore::set_prompt_memory_ladder.
    void set_prompt_memory_ladder(std::vector<std::pair<int32_t, int64_t>> rungs,
                                  int32_t floor_rows) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.set_prompt_memory_ladder(std::move(rungs), floor_rows);
    }
    void set_prompt_memory_room(int64_t headroom, int64_t block_bytes, int64_t grow_room,
                                int64_t grow_chunk, int64_t reserve = 0) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.set_prompt_memory_room(headroom, block_bytes, grow_room, grow_chunk, reserve);
    }
    // {rows, want_blocks} of the last schedule(); {0, 0} when off.
    std::pair<int32_t, int32_t> prompt_memory_decision() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        const auto d = scheduler_.prompt_memory_decision();
        return {d.rows, d.want_blocks};
    }

    // A forward that ran out of GPU memory — see SchedulerCore::undo_failed_rows
    // and set_oom_prefill_cap.
    void undo_failed_rows(const uint64_t* req_ids, const int32_t* num_tokens,
                          const uint8_t* requeue, int32_t n) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.undo_failed_rows(req_ids, num_tokens, requeue, n);
    }
    void set_oom_prefill_cap(int32_t rows) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.set_oom_prefill_cap(rows);
    }
    int32_t oom_prefill_cap() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.oom_prefill_cap();
    }
    // Prompt rows per step capped by context depth — see
    // SchedulerCore::learn_prefill_depth_cap.
    void learn_prefill_depth_cap(int32_t ctx_from, int32_t rows) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.learn_prefill_depth_cap(ctx_from, rows);
    }
    int32_t prefill_rows_cap_at(int32_t start_ctx) const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.prefill_rows_cap_at(start_ctx);
    }
    void set_prefill_depth_caps(const std::vector<SchedulerCore::PrefillDepthCap>& caps) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.set_prefill_depth_caps(caps);
    }
    std::vector<SchedulerCore::PrefillDepthCap> prefill_depth_caps() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.prefill_depth_caps();
    }

    // Grow the KV pool to new_num_blocks blocks — see BlockManager::grow.
    // Between steps: the model runner calls it from the forward callback after
    // it mapped the arenas behind the new ids.
    bool grow_blocks(int32_t new_num_blocks) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return block_mgr_.grow(new_num_blocks);
    }

    // Prefill-admission cap — see SchedulerCore::set_max_prefill_seqs. The
    // benchmark measured the mechanism it replaces: with 512 KV blocks TND
    // completed 25/25/28 SWE-bench requests at c16/c32/c64, with 8,354 blocks
    // 31/14/0 — the pool size was an accidental cap on resident long prompts.
    void set_max_prefill_seqs(int32_t n) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.set_max_prefill_seqs(n);
    }
    int32_t max_prefill_seqs() const { return scheduler_.max_prefill_seqs(); }

    // Prefill chunk buckets (L1 `cut`) — see
    // SchedulerCore::set_prefill_chunk_buckets. The getter returns the list as
    // stored: ascending, positive, no duplicates.
    void set_prefill_chunk_buckets(std::vector<int32_t> buckets) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.set_prefill_chunk_buckets(std::move(buckets));
    }
    std::vector<int32_t> prefill_chunk_buckets() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.prefill_chunk_buckets();
    }

    // Per-step adaptive prefill budget (L2) — see
    // SchedulerCore::set_prefill_itl_target_ms. target_ms <= 0 = off.
    void set_prefill_itl_target_ms(double target_ms) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.set_prefill_itl_target_ms(target_ms);
    }
    double prefill_itl_target_ms() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.prefill_itl_target_ms();
    }
    // Auto-config's derived ITL target — see SchedulerCore::set_prefill_itl_auto.
    void set_prefill_itl_auto(bool on) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.set_prefill_itl_auto(on);
    }

    // One step-time sample for the L2 model — see
    // SchedulerCore::observe_prefill_step.
    void observe_prefill_step(int32_t prefill_tokens, int32_t decode_rows,
                              double step_ms) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.observe_prefill_step(prefill_tokens, decode_rows, step_ms);
    }
    // The same sample with the step's depth work — see
    // SchedulerCore::observe_prefill_step_at_depth.
    void observe_prefill_step_at_depth(int32_t prefill_tokens, int32_t decode_rows,
                                       double depth_work, double step_ms) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.observe_prefill_step_at_depth(prefill_tokens, decode_rows,
                                                 depth_work, step_ms);
    }
    SchedulerCore::PrefillTimeStats prefill_time_stats() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.prefill_time_stats();
    }
    // The depth-free prefill price in us per prompt token (0 = unmeasured): the
    // re-prefill cost F4.3's host-hit tie-break compares a restore against.
    double prefill_us_per_token() const {
        const SchedulerCore::PrefillTimeStats s = prefill_time_stats();
        return s.ready && s.b > 0.0 && std::isfinite(s.b) ? 1000.0 * s.b : 0.0;
    }

    // Whole-row prefill scheduling — see SchedulerCore::set_atomic_prefill for
    // the contract (no scheduled prefill row ever carries kv_len > q_len) and
    // the caller's budget obligation.
    void set_atomic_prefill(bool enable) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.set_atomic_prefill(enable);
    }

    // Request slots for a model that keeps state per request — see
    // SchedulerCore::set_request_slots. Call once at startup, before any
    // request is added. Off by default.
    void set_request_slots(bool enable) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.set_request_slots(enable);
        assembler_.set_request_slots(enable);
    }

    // Each batch carries the slot owner table (batch["slot_owner"],
    // BatchAssembler::set_slot_owner_table), for the hybrid linear-attention
    // model that keys a slot's state by a KV block. Needs request slots. Call
    // once at startup, before any request is added. Off by default.
    void set_slot_owner_table(bool enable) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        assembler_.set_slot_owner_table(enable);
    }

    // Window planes (BlockManager::enable_window_planes): call once at startup,
    // before any request is added. num_planes == 0 keeps them off.
    void set_window_planes(int32_t num_planes, int32_t window_tokens) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        block_mgr_.enable_window_planes(num_planes, window_tokens);
    }

    // Window ring (BlockManager::enable_window_ring), for a model whose window
    // layers keep only the KV of their last window_tokens tokens (gpt-oss).
    // Call once at startup, before any request is added. One ring per request
    // slot: max_num_seqs rings. Returns R, the ring blocks per request, which
    // the model's window KV pool must match.
    //
    // Prefix caching: a prefix hit starts a request with an empty ring, so the
    // scheduler backs each hit off by ceil(window_layers * (window_tokens - 1)
    // / B) blocks and re-runs them to refill the ring (the hit back-off above
    // BlockManager::enable_window_ring). window_layers is the model's count of
    // window layers (gpt-oss-120b: 18). Refused with prefix caching on and
    // window_layers 0: the back-off would be unknown.
    int32_t set_window_ring(int32_t window_tokens, int32_t max_step_tokens,
                            int32_t window_layers) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        if (block_mgr_.caching_enabled() && window_layers <= 0)
            throw std::logic_error(
                "window ring: prefix caching needs window_layers (the model's count of "
                "window layers) to size the hit back-off that refills the ring");
        block_mgr_.enable_window_ring(window_tokens, max_num_seqs_, max_step_tokens,
                                      window_layers);
        return block_mgr_.window_ring_blocks();
    }
    bool window_ring_enabled() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return block_mgr_.window_ring_enabled();
    }

    BlockManager::WindowPlaneStats window_plane_stats() {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return block_mgr_.window_plane_stats();
    }
    bool window_planes_enabled() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return block_mgr_.window_planes_enabled();
    }
    // Either plane kind (window planes or state checkpoints): the plane pool
    // is on, so its gauges and counters mean something.
    bool planes_enabled() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return block_mgr_.planes_enabled();
    }
    bool state_checkpoints_enabled() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return block_mgr_.state_checkpoints_enabled();
    }
    // State checkpoint planes (BlockManager::enable_state_checkpoints): call
    // once at startup, before any request is added. num_planes == 0 keeps them
    // off. The model copies its linear-attention state in and out of the plane
    // checkpoint_block / restore_checkpoint name.
    void set_state_checkpoints(int32_t num_planes) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        block_mgr_.enable_state_checkpoints(num_planes);
    }
    // Plane id the checkpoint of `req_idx` at `num_tokens` uses, or -1
    // (BlockManager::checkpoint_block).
    int32_t checkpoint_block(int32_t req_idx, int32_t num_tokens, bool turn_end = false) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return block_mgr_.checkpoint_block(req_idx, num_tokens, turn_end);
    }
    // Plane id to copy the state from, held for the request, or -1
    // (BlockManager::restore_checkpoint).
    int32_t restore_checkpoint(int32_t req_idx, int32_t num_tokens) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return block_mgr_.restore_checkpoint(req_idx, num_tokens);
    }
    // Give back the hold restore_checkpoint took (BlockManager::release_checkpoint).
    bool release_checkpoint(int32_t req_idx, int32_t num_tokens) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return block_mgr_.release_checkpoint(req_idx, num_tokens);
    }

    // Host tier of the prefix cache (BlockManager::enable_host_tier): call once
    // at startup. num_host_slots == 0 keeps it off. Every non-empty batch then
    // carries the step's copy lists (spill_* / restore_*).
    void enable_host_tier(int32_t num_host_slots, int32_t max_spill_per_step,
                          int32_t num_host_planes = -1, int32_t max_plane_spill_per_step = -1) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        block_mgr_.enable_host_tier(num_host_slots, max_spill_per_step, num_host_planes,
                                    max_plane_spill_per_step);
    }
    // The same tier, turned on by the first KvDemand check that finds demand
    // above the pool (SchedulerCore::arm_host_tier_on_demand).
    void arm_host_tier_on_demand(int32_t num_host_slots, int32_t max_spill_per_step,
                                 int32_t num_host_planes = -1,
                                 int32_t max_plane_spill_per_step = -1) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.arm_host_tier_on_demand(num_host_slots, max_spill_per_step, num_host_planes,
                                           max_plane_spill_per_step);
    }
    bool host_tier_arm_pending() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.host_tier_arm_pending();
    }
    bool take_host_tier_armed(KvDemand::Stats* out) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.take_host_tier_armed(out);
    }
    // The runner's measured restore time per block (BlockManager::set_host_restore_cost).
    void set_host_restore_cost(double us_per_block) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        block_mgr_.set_host_restore_cost(us_per_block);
    }
    double host_restore_cost() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return block_mgr_.host_restore_cost();
    }
    // The spill gate (SchedulerCore::set_host_spill_gate)
    // and the costs it prices with
    // (BlockManager::set_host_spill_cost / set_host_copy_cost /
    // set_host_recompute_floor). A new cost re-decides the gate at once.
    void set_host_spill_gate(bool on) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.set_host_spill_gate(on);
    }
    void set_host_spill_cost(double us_per_block) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        block_mgr_.set_host_spill_cost(us_per_block);
        if (scheduler_.host_spill_gate()) scheduler_.set_host_spill_gate(true);
    }
    void set_host_copy_cost(double us_per_block) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        block_mgr_.set_host_copy_cost(us_per_block);
        if (scheduler_.host_spill_gate()) scheduler_.set_host_spill_gate(true);
    }
    void set_host_recompute_floor(double us_per_block) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        block_mgr_.set_host_recompute_floor(us_per_block);
        if (scheduler_.host_spill_gate()) scheduler_.set_host_spill_gate(true);
    }
    SchedulerCore::SpillGateStats host_spill_gate_stats() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.host_spill_gate_stats();
    }
    bool take_host_spill_gate_change(SchedulerCore::SpillGateStats* out) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.take_host_spill_gate_change(out);
    }
    HostTierStats host_tier_stats() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return block_mgr_.host_tier_stats();
    }
    bool host_tier_enabled() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return block_mgr_.host_tier_enabled();
    }

    const ScheduleResult& step_begin_raw(BatchAssembler::AssembledBatch& batch) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        const auto& sched = scheduler_.schedule();
        if (sched.num_scheduled > 0) {
            batch = assembler_.assemble(sched, block_mgr_, scheduler_);
        }
        // Async overlap (#3 P2): mark in-flight output placeholders for the
        // decode requests in this batch BEFORE commit_scheduled, so the next
        // schedule-ahead sees them as occupied. Inert on the synchronous path
        // because step_begin_raw is never called there (step() fuses).
        scheduler_.mark_scheduled_ahead();
        scheduler_.commit_scheduled();
        return sched;
    }

    // step_begin_raw split around the EP convoy's rendezvous, the way
    // step_schedule_raw / assemble_padded_raw split step_raw. The async serve
    // loop schedules step k (no fold: step_end_raw folds step k-1 later),
    // rendezvouses on its shape with the engine lock released, then assembles
    // it padded to the group's T_group and marks + commits it exactly as
    // step_begin_raw does. Nothing mutates the engine between the two calls:
    // admission and cancellation run on the same driver thread, before the
    // step. With T_group == 0 (every rank scheduled nothing) the caller passes
    // pad_to_tokens = 0 on an empty schedule: no batch is assembled, and the
    // mark + commit are no-ops on an empty schedule.
    const ScheduleResult& schedule_ahead_raw() {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.schedule();
    }

    void assemble_ahead_padded_raw(const ScheduleResult& sched,
                                   BatchAssembler::AssembledBatch& batch,
                                   int32_t pad_to_tokens, bool pad_as_prefill) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        if (sched.num_scheduled > 0 || pad_to_tokens > 0) {
            batch = assembler_.assemble(sched, block_mgr_, scheduler_,
                                        pad_to_tokens, pad_as_prefill);
        }
        scheduler_.mark_scheduled_ahead();
        scheduler_.commit_scheduled();
    }

    void step_end_raw(int32_t n_prev, uint64_t* req_ptr, int32_t* tok_ptr, bool* fin_ptr,
                      int32_t* indices_ptr,
                      std::vector<FinishedRequestInfo>& finished_info_local,
                      const int32_t* accepted_counts_ptr = nullptr,
                      const int32_t* new_token_offsets_ptr = nullptr) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        if (n_prev > 0) {
            ModelOutput output;
            output.num_requests = n_prev;
            output.req_ids = req_ptr;
            output.req_indices = indices_ptr;
            output.new_token_ids = tok_ptr;
            output.finished = fin_ptr;
            // #7 spec-decode ragged output: nullptr => legacy single-token path.
            output.accepted_counts = accepted_counts_ptr;
            output.new_token_ids_offset = new_token_offsets_ptr;
            scheduler_.update_from_output(output);
        }
        finished_info_local = scheduler_.drain_finished();
    }

    // ... (rest of the methods if needed for C API)
    int32_t max_blocks_per_seq() const { return max_blocks_per_seq_; }
    int32_t vocab_size() const { return vocab_size_; }

    struct MetricsSnapshot {
        int64_t pool_tokens;
        KvDemand::Stats kv_demand;
        int32_t num_running, num_waiting, num_restoring, num_total_blocks, num_free_blocks;
        int32_t host_num_slots, host_slots_used;
        bool host_tier_enabled;
        int64_t fit_cap_refusals, draft_reserve_estimate_tokens;
        bool lpm, fit_cap, stay_set;
        int32_t lpm_holders;
        double stay_rounds;
        // Borrowed from this engine; absent if the launcher did not set it.
        std::optional<std::string_view> layout;
    };

    // One engine state observation, with no nested engine-lock acquisitions.
    MetricsSnapshot metrics_snapshot() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        const auto host = block_mgr_.host_tier_stats();
        return {scheduler_.kv_pool_tokens(), scheduler_.kv_demand_stats(),
                scheduler_.num_running(), scheduler_.num_waiting(),
                scheduler_.num_restoring(),
                block_mgr_.num_total_blocks(), block_mgr_.num_free_blocks(),
                host.num_slots, host.slots_used, block_mgr_.host_tier_enabled(),
                scheduler_.fit_cap_refusals(), scheduler_.draft_reserve_estimate_tokens(),
                scheduler_.lpm_scheduling_enabled(), scheduler_.fit_cap(),
                scheduler_.kv_stay_set(), scheduler_.num_lpm_holds(),
                scheduler_.kv_stay_rounds(),
                layout_ ? std::optional<std::string_view>(*layout_) : std::nullopt};
    }

    // The KV-tier, admission and preemption counters /metrics exposes, in one
    // engine observation.
    struct KvCounters {
        HostTierStats host;
        BlockManager::PrefixCacheStats prefix;
        int64_t fit_cap_refusals = 0, stay_drops = 0, lpm_reorders = 0;
        uint64_t evictions = 0;
    };
    // One lock acquisition per scrape; never called from the step path.
    KvCounters kv_counters() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        KvCounters c;
        c.host = block_mgr_.host_tier_stats();
        c.prefix = block_mgr_.prefix_cache_stats();
        c.fit_cap_refusals = scheduler_.fit_cap_refusals();
        c.stay_drops = scheduler_.stay_set_stats().pressure;
        c.lpm_reorders = scheduler_.lpm_reorders();
        c.evictions = block_mgr_.kv_evictions();
        return c;
    }

    int32_t num_free_blocks() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return block_mgr_.num_free_blocks();
    }
    int32_t num_total_blocks() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return block_mgr_.num_total_blocks();
    }
    // The most KV blocks one sequence can ever hold here: the pool now plus
    // what KV growth may still map (PromptMemoryBudget::growable_blocks). A
    // sequence needing more waits forever or is cut empty.
    int64_t kv_pool_ceiling_blocks() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return static_cast<int64_t>(block_mgr_.num_total_blocks()) +
               scheduler_.prompt_memory_budget().growable_blocks();
    }
    // Read-only probe for replays and tests: how many leading full blocks of
    // `tokens` the prefix cache holds now, GPU and host tier together (the
    // count the LPM reorder and the admission fast-forward see).
    int32_t probe_prefix_hit_blocks(const int32_t* tokens, int32_t n) const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        const int32_t bs = block_mgr_.block_size();
        if (n < bs) return 0;
        std::vector<uint64_t> lo(n / bs), hi(n / bs);
        BlockHasher hasher(bs);
        const int32_t full = hasher.append_tokens(tokens, n, lo.data(), hi.data());
        return block_mgr_.prefix_hit_blocks(lo.data(), hi.data(), full);
    }
    // A3.3 debug ground-truth block-ownership check (storm-test only; see
    // BlockManager::debug_validate_block_refs). Empty string = no violation.
    std::string debug_validate_block_refs() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return block_mgr_.debug_validate_block_refs();
    }
    int32_t num_running() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.num_running();
    }
    int32_t num_waiting() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.num_waiting();
    }
    // Async detached host-tier restore-ahead.
    void set_host_restore_ahead(bool on) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.set_host_restore_ahead(on);
    }
    bool host_restore_ahead() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.host_restore_ahead();
    }
    void set_host_restore_caps(int32_t max_restoring_reqs, int32_t max_restoring_blocks) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.set_host_restore_caps(max_restoring_reqs, max_restoring_blocks);
    }
    int32_t max_restoring_reqs() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.max_restoring_reqs();
    }
    int32_t max_restoring_blocks() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.max_restoring_blocks();
    }
    void complete_restores(const std::vector<int64_t>& req_ids) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.complete_restores(req_ids);
    }
    std::vector<PendingRestoreJob> take_pending_restores() {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.take_pending_restores();
    }
    bool has_pending_restores() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.has_pending_restores();
    }
    int32_t num_restoring() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.num_restoring();
    }
    int32_t num_restoring_inflight() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.num_restoring_inflight();
    }
    int32_t num_restored_ready() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.num_restored_ready();
    }
    int32_t restoring_blocks() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.restoring_blocks();
    }
    // A3.1/A3.2 overlap-lifecycle observability (storm-test assertions).
    int32_t num_finishing() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.num_finishing();
    }
    int64_t stale_frames_dropped() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.stale_frames_dropped();
    }
    int64_t eos_floor_waits() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.num_eos_floor_waits();
    }
    // SchedulerCore::live_spec_slot for n requests under one lock: slots[i] is
    // the spec slot ids[i] holds while RUNNING, else -1.
    void live_spec_slots(const uint64_t* ids, int32_t n, int32_t* slots) const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        for (int32_t i = 0; i < n; ++i) slots[i] = scheduler_.live_spec_slot(ids[i]);
    }
    // Back-compat: bare finished req-ids (list[int] on the Python side). ~6
    // callers depend on this exact shape, so it stays a uint64 vector.
    std::vector<uint64_t> drain_finished() {
        std::lock_guard<std::mutex> lk(engine_mu_);
        auto info = scheduler_.drain_finished();
        std::vector<uint64_t> ids;
        ids.reserve(info.size());
        for (const auto& f : info) ids.push_back(f.req_id);
        return ids;
    }

    // New: full timing/count snapshots for engine-side TTFT / e2e-latency.
    std::vector<FinishedRequestInfo> drain_finished_info() {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.drain_finished();
    }

    // --- B3: eviction policy + LPM scheduling forwarders ---
    // These reach the private block_mgr_/scheduler_ under the engine lock; they
    // replace the no-op EngineCorePy shims that previously shadowed them.
    void set_eviction_policy(const std::string& policy_name) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        block_mgr_.set_eviction_policy(
            BlockManager::parse_eviction_policy(policy_name));
    }
    std::string eviction_policy() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        switch (block_mgr_.eviction_policy()) {
            case EvictionPolicy::NEWEST: return "newest";
            case EvictionPolicy::LRFU: return "lrfu";
            default: return "lru";
        }
    }
    // LRFU half-life in scheduler steps, and the depth term on/off
    // (BlockManager::set_eviction_half_life / set_eviction_depth).
    void set_eviction_half_life(double steps) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        block_mgr_.set_eviction_half_life(steps);
    }
    double eviction_half_life() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return block_mgr_.eviction_half_life();
    }
    void set_eviction_depth(bool on) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        block_mgr_.set_eviction_depth(on);
    }
    bool eviction_depth() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return block_mgr_.eviction_depth();
    }
    // LRFU with window planes: plane trim (dead weight leaves first, trims end
    // on a plane) and plane protect (each chain's last plane goes last).
    // BlockManager::set_eviction_plane_trim / set_eviction_plane_protect.
    void set_eviction_plane_trim(bool on) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        block_mgr_.set_eviction_plane_trim(on);
    }
    bool eviction_plane_trim() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return block_mgr_.eviction_plane_trim();
    }
    void set_eviction_plane_protect(bool on) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        block_mgr_.set_eviction_plane_protect(on);
    }
    bool eviction_plane_protect() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return block_mgr_.eviction_plane_protect();
    }
    // Window-plane classes: end planes go after interior ones
    // (BlockManager::set_plane_classes; default on). Off only for A/B runs.
    void set_plane_classes(bool on) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        block_mgr_.set_plane_classes(on);
    }
    bool plane_classes() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return block_mgr_.plane_classes();
    }
    // Tail planes: a plane a decode step released joins the end class, up to
    // n per request (BlockManager::set_plane_tail_blocks; default 8, 0 = off).
    void set_plane_tail_blocks(int32_t n) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        block_mgr_.set_plane_tail_blocks(n);
    }
    int32_t plane_tail_blocks() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return block_mgr_.plane_tail_blocks();
    }
    // Keep the chain tree under LRU too, so dead_weight_blocks() can count
    // there (BlockManager::set_chain_tree_stats). Benchmarks only.
    void set_chain_tree_stats(bool on) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        block_mgr_.set_chain_tree_stats(on);
    }
    // Free cached blocks no hit can use (BlockManager::dead_weight_blocks). O(blocks).
    int32_t dead_weight_blocks() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return block_mgr_.dead_weight_blocks();
    }
    void enable_lpm_scheduling(bool enable) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.enable_lpm_scheduling(enable);
    }
    bool lpm_scheduling_enabled() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.lpm_scheduling_enabled();
    }
    // Score gate (SchedulerCore::set_score_gate); needs the LRFU policy.
    void set_score_gate(bool on, int32_t max_wait_steps, double protect_half_lives) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.set_score_gate(on, max_wait_steps, protect_half_lives);
    }
    int64_t score_gate_holds() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.score_gate_holds();
    }
    // Admission (SchedulerCore::set_fit_cap / set_lpm_age_steps /
    // set_lpm_hold).
    void set_fit_cap(bool on) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.set_fit_cap(on);
    }
    bool fit_cap() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.fit_cap();
    }
    int64_t running_need_blocks() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.running_need_blocks();
    }
    void set_fit_observed_output(bool on) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.set_fit_observed_output(on);
    }
    double fit_output_estimate() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.fit_output_estimate();
    }
    void set_fit_cap_linger_steps(int32_t steps) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.set_fit_cap_linger_steps(steps);
    }
    int32_t fit_cap_linger_steps() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.fit_cap_linger_steps();
    }
    int64_t held_blocks_total() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.held_blocks_total();
    }
    // KV demand of the returning conversations against the pool
    // (SchedulerCore::kv_demand_stats / take_kv_demand_warning).
    KvDemand::Stats kv_demand_stats() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.kv_demand_stats();
    }
    int64_t kv_pool_tokens() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.kv_pool_tokens();
    }
    bool take_kv_demand_warning(KvDemand::Stats* out) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.take_kv_demand_warning(out);
    }
    int64_t fit_cap_refusals() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.fit_cap_refusals();
    }
    void set_lpm_age_steps(int32_t steps) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.set_lpm_age_steps(steps);
    }
    int32_t lpm_age_steps() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.lpm_age_steps();
    }
    void set_lpm_hold(bool on) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.set_lpm_hold(on);
    }
    // Stay set (SchedulerCore::set_kv_stay_set).
    void set_kv_stay_set(bool on) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.set_kv_stay_set(on);
    }
    void set_kv_stay_rounds(double k) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.set_kv_stay_rounds(k);
    }
    void set_kv_stay_wait_factor(double c) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.set_kv_stay_wait_factor(c);
    }
    bool kv_stay_set() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.kv_stay_set();
    }
    void set_fit_cap_pass_refused(bool on) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.set_fit_cap_pass_refused(on);
    }
    // Service order and pin pass (SchedulerCore::set_kv_stay_service_order,
    // set_kv_stay_pin_pass).
    void set_kv_stay_service_order(bool on) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.set_kv_stay_service_order(on);
    }
    bool kv_stay_service_order() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.kv_stay_service_order();
    }
    void set_kv_stay_pin_pass(bool on) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.set_kv_stay_pin_pass(on);
    }
    bool kv_stay_pin_pass() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.kv_stay_pin_pass();
    }
    void set_kv_stay_min_turns(double q) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.set_kv_stay_min_turns(q);
    }
    // Fair admission (SchedulerCore::set_kv_fair_admission): on by default.
    void set_kv_fair_admission(bool on) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.set_kv_fair_admission(on);
    }
    bool kv_fair_admission() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.kv_fair_admission();
    }
    // The fair share bound's slack (SchedulerCore::set_kv_fair_share_slack); 0 = the bound of L rounds.
    void set_kv_fair_share_slack(double s) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.set_kv_fair_share_slack(s);
    }
    double kv_fair_share_slack() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.kv_fair_share_slack();
    }
    // K of the derived bound (SchedulerCore::set_kv_fair_share_turns): the replay's sweep only.
    void set_kv_fair_share_turns(double k) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.set_kv_fair_share_turns(k);
    }
    void set_kv_fair_share_floor(bool on) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.set_kv_fair_share_floor(on);
    }
    // A waiting request's own wait budget, in scheduler steps from now
    // (SchedulerCore::set_request_wait_budget_steps).
    bool set_request_wait_budget_steps(uint64_t req_id, int64_t steps) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.set_request_wait_budget_steps(req_id, steps);
    }
    SchedulerCore::StaySetStats stay_set_stats() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.stay_set_stats();
    }
    bool take_stay_rotation_notice(SchedulerCore::StaySetStats* out) {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.take_stay_rotation_notice(out);
    }
    bool lpm_hold() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.lpm_hold();
    }
    int32_t num_lpm_holds() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.num_lpm_holds();
    }
    int64_t lpm_holds_taken() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.lpm_holds_taken();
    }
    int64_t lpm_holds_yielded() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return scheduler_.lpm_holds_yielded();
    }

    // --- Prefix-cache stats + runtime flush (Gap 5) ---
    void reset_prefix_cache() {
        std::lock_guard<std::mutex> lk(engine_mu_);
        scheduler_.release_stay_set();  // pinned blocks lose their hashes too
        block_mgr_.reset_prefix_cache();
        scheduler_.on_prefix_cache_reset();  // no spill-gate outcome from the wipe
    }
    BlockManager::PrefixCacheStats prefix_cache_stats() const {
        std::lock_guard<std::mutex> lk(engine_mu_);
        return block_mgr_.prefix_cache_stats();
    }

private:
    BlockManager block_mgr_;
    SchedulerCore scheduler_;
    BatchAssembler assembler_;
    std::unique_ptr<tokenize::Tokenizer> tokenizer_;
    int32_t max_num_seqs_;
    int32_t max_blocks_per_seq_;
    int32_t vocab_size_;
    const std::optional<std::string> layout_;
    mutable std::mutex engine_mu_;
};

} // namespace tnd

#endif // TND_ENGINE_CORE_H
