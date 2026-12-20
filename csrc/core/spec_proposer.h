#pragma once

// Model-agnostic C++ speculative proposer & online adaptive-K governor
// (Track C PR 1).
//
// Zero-GIL, zero-CUDA, zero per-step heap allocations:
//   - NgramSuffixProposer: per-slot (spec_slot in [0, max_num_seqs)) fixed-
//     capacity power-of-2 open-addressing rolling-hash table (8 B/entry).
//     Matches the longest suffix in [min_ngram, max_ngram] strictly before
//     the current suffix, verifies exact token equality via std::memcmp
//     (zero false matches on hash collision), emits up to k_budget real
//     continuation tokens, and returns 0 on miss (plain 1-token decode —
//     never pads or repeats the last token).
//   - SharedNgramPool: bounded fixed-size optional cross-request fallback
//     keyed by (extra_key_lo, extra_key_hi, suffix_hash64) -> int32[K_max].
//     Strictly tenant-scoped on the full 128-bit extra_key; OFF by default.
//   - SpecBudgetGovernor: tracks per-position EMA acceptance alpha[0..K_max-1]
//     and online step-time model T(B, Q) = a + b*Q (forgetting-factor WLS),
//     choosing k_budget in [0..K_max] maximizing E[tokens(k)] / T(B, B + B*k)
//     against plain 1 / T(B, B), with periodic low-cost re-probes so it
//     recovers automatically when acceptance rises.

#include <array>
#include <cstdint>
#include <functional>
#include <vector>

namespace tnd {

struct NgramProposerConfig {
  int32_t max_num_seqs = 64;
  int32_t min_ngram = 1;
  int32_t max_ngram = 4;
  int32_t max_spec_tokens = 4;
  // Entries per request slot (rounded up to a power of 2, minimum 64).
  // 16,384 x 8 B = 128 KiB/slot (8 MiB at max_num_seqs = 64).
  // UNMEASURED: chosen so each active slot stays L2-cache resident.
  int32_t slot_table_entries = 16384;
  // Optional cross-request fallback pool, strictly tenant-scoped on
  // (extra_key_lo, extra_key_hi). Off by default.
  bool shared_pool_enabled = false;
  // Entries in SharedNgramPool when enabled (rounded up to a power of 2).
  // UNMEASURED: bounded fixed footprint (~6.5 MiB at 65,536 entries).
  int32_t shared_pool_entries = 65536;
  // Enable online SpecBudgetGovernor (adaptive k_budget in [0..max_spec_tokens]).
  bool governor_enabled = true;
};

// Bounded fixed-size cross-request fallback pool, strictly scoped by the
// request's 128-bit tenant/cache salt (extra_key_lo, extra_key_hi).
class SharedNgramPool {
 public:
  static constexpr int32_t kMaxDraftTokens = 16;
  static constexpr uint32_t kMaxProbe = 4;

  struct Stats {
    int32_t capacity = 0;
    int64_t inserts = 0;
    int64_t hits = 0;
    int64_t misses = 0;
  };

  explicit SharedNgramPool(int32_t requested_entries = 0);

  void clear();
  bool enabled() const { return !entries_.empty(); }
  int32_t capacity() const { return static_cast<int32_t>(entries_.size()); }
  Stats stats() const;

  // Store continuation drafts for (extra_key_lo, extra_key_hi, suffix_hash,
  // suffix_hash2, ngram_len). Overwrites exact key match; evicts oldest stamp
  // when all kMaxProbe slots in the window are occupied.
  void insert(uint64_t extra_key_lo, uint64_t extra_key_hi,
              uint64_t suffix_hash, uint64_t suffix_hash2, int32_t ngram_len,
              const int32_t* drafts, int32_t draft_len);

  // Look up matching tenant + dual-hash + ngram_len entry. Writes up to
  // min(k_budget, stored draft_len) tokens into out_drafts and returns count
  // (0 on miss). Two different (extra_key_lo, extra_key_hi) values can never
  // match each other even on bucket collision. Set record_stats=false when the
  // caller commits stats on row admission via record_hit()/record_misses().
  int32_t lookup(uint64_t extra_key_lo, uint64_t extra_key_hi,
                 uint64_t suffix_hash, uint64_t suffix_hash2, int32_t ngram_len,
                 int32_t k_budget, int32_t* out_drafts,
                 bool record_stats = true) const;

  void record_hit() const { ++hits_; }
  void record_misses(int32_t count) const {
    if (count > 0)
      misses_ += count;
  }

 private:
  struct Entry {
    uint64_t extra_key_lo = 0;
    uint64_t extra_key_hi = 0;
    uint64_t suffix_hash = 0;
    uint64_t suffix_hash2 = 0;
    uint32_t stamp = 0;
    uint8_t ngram_len = 0;
    uint8_t draft_len = 0;
    uint16_t valid = 0;
    int32_t drafts[kMaxDraftTokens] = {};
  };

  std::vector<Entry> entries_;
  uint32_t mask_ = 0;
  uint32_t stamp_ = 0;
  int64_t inserts_ = 0;
  mutable int64_t hits_ = 0;
  mutable int64_t misses_ = 0;
};

// Per-slot rolling-hash suffix proposer. Pooled once at construction: zero
// heap allocations during ingest() or propose().
class NgramSuffixProposer {
 public:
  static constexpr int32_t kMaxSupportedNgram = 32;
  static constexpr int32_t kMaxSupportedSpec = 64;
  static constexpr uint32_t kMaxProbe = 4;

  // Compact 8-byte open-addressing table entry.
  //   tag == 0: empty slot.
  //   tag != 0: non-zero upper 32 bits of the 64-bit n-gram hash.
  //   end_pos:  inclusive end index of the n-gram in the request's token_ids.
  struct Entry {
    uint32_t tag;
    uint32_t end_pos;
  };
  static_assert(sizeof(Entry) == 8, "NgramSuffixProposer::Entry must be 8 bytes");

  struct Stats {
    int32_t max_num_seqs = 0;
    int32_t min_ngram = 0;
    int32_t max_ngram = 0;
    int32_t max_spec_tokens = 0;
    int32_t slot_table_entries = 0;
    bool shared_pool_enabled = false;
    int64_t proposals = 0;
    int64_t slot_hits = 0;
    int64_t shared_hits = 0;
    int64_t misses = 0;
    int64_t hash_collisions_rejected = 0;
    int64_t total_draft_tokens = 0;
    int64_t tokens_ingested = 0;
  };

  enum class HitSource : uint8_t {
    kNone = 0,
    kSlot = 1,
    kShared = 2,
  };

  struct ProposalOutcome {
    HitSource source = HitSource::kNone;
    int32_t draft_tokens = 0;
    int32_t shared_misses = 0;
  };

  // Test-only hash injection for forced hash-collision verification.
  using HashFn = std::function<uint64_t(const int32_t* ngram, int32_t n)>;

  explicit NgramSuffixProposer(const NgramProposerConfig& cfg);

  // Mark slot for lazy clear (O(1): zero memset until next ingest into slot).
  void reset_slot(int32_t slot);
  void reset_all();

  // Incrementally ingest n-grams ending at inclusive positions
  // [slot_indexed_upto, target_end_excl). Calling with target_end_excl = len - 1
  // indexes every position strictly before the current suffix so the suffix at
  // len - 1 never overwrites its own earlier occurrence.
  void ingest_up_to(int32_t slot, uint64_t req_id, const int32_t* tokens,
                    int32_t target_end_excl);

  // Propose up to k_budget real continuation tokens for request `req_id` in
  // `slot` from its full confirmed token history `tokens[0..len-1]`.
  //
  // Scans n from min(max_ngram, len - 1) down to min_ngram. Each table probe
  // verifies exact token equality via std::memcmp (zero false matches on hash
  // collision). Emits k_row = min(k_budget, len - 1 - pos) real continuation
  // tokens into out_drafts[0..k_row-1]. Falls back to tenant-scoped
  // SharedNgramPool on per-slot miss when enabled. Returns 0 on miss (never
  // emits repeated/padded tokens). When `record_stats` is false, stats are
  // deferred into `*out_outcome` so SchedulerCore can commit them via
  // `record_proposal()` only after the row passes allocation and is admitted
  // (preventing double-counting across preemption/stay-drop retries).
  int32_t propose(int32_t slot, uint64_t req_id, const int32_t* tokens,
                  int32_t len, int32_t k_budget, int32_t* out_drafts,
                  uint64_t extra_key_lo = 0, uint64_t extra_key_hi = 0,
                  bool record_stats = true,
                  ProposalOutcome* out_outcome = nullptr);

  int32_t propose(int32_t slot, uint64_t req_id,
                  const std::vector<int32_t>& token_ids, int32_t k_budget,
                  int32_t* out_drafts, uint64_t extra_key_lo = 0,
                  uint64_t extra_key_hi = 0, bool record_stats = true,
                  ProposalOutcome* out_outcome = nullptr) {
    return propose(slot, req_id, token_ids.data(),
                   static_cast<int32_t>(token_ids.size()), k_budget, out_drafts,
                   extra_key_lo, extra_key_hi, record_stats, out_outcome);
  }

  // Commit deferred proposal stats from a `propose(..., /*record_stats=*/false)`
  // call once the row is admitted.
  void record_proposal(const ProposalOutcome& outcome);

  // Publish newly confirmed n-gram -> continuation entries for this request
  // into the tenant-scoped SharedNgramPool. No-op when shared_pool_enabled is
  // false.
  void publish_shared(int32_t slot, uint64_t req_id, uint64_t extra_key_lo,
                      uint64_t extra_key_hi, const int32_t* tokens,
                      int32_t len);

  // Test hook: override the 64-bit n-gram hash function (nullptr restores the
  // default fast rolling hash).
  void set_hash_override_for_test(HashFn fn) { hash_override_ = std::move(fn); }

  int32_t max_num_seqs() const { return max_num_seqs_; }
  int32_t min_ngram() const { return min_ngram_; }
  int32_t max_ngram() const { return max_ngram_; }
  int32_t max_spec_tokens() const { return max_spec_tokens_; }
  int32_t slot_table_entries() const { return static_cast<int32_t>(slot_cap_); }
  bool shared_pool_enabled() const { return shared_pool_.enabled(); }
  SharedNgramPool& shared_pool() { return shared_pool_; }
  const SharedNgramPool& shared_pool() const { return shared_pool_; }
  Stats stats() const;

  // Deterministic 64-bit hash helpers (exposed for SharedNgramPool & tests).
  static uint64_t mix_token(int32_t tok);
  static uint64_t hash_ngram_primary(const int32_t* ngram, int32_t n);
  static uint64_t hash_ngram_secondary(const int32_t* ngram, int32_t n);

 private:
  void ensure_slot_ready_(int32_t slot, uint64_t req_id, int32_t target_len);
  void insert_entry_(Entry* table, uint64_t hash, uint32_t end_pos) const;
  bool probe_exact_(const Entry* table, uint64_t hash, const int32_t* tokens,
                    int32_t len, int32_t n, uint32_t* out_pos) const;

  int32_t max_num_seqs_ = 0;
  int32_t min_ngram_ = 1;
  int32_t max_ngram_ = 4;
  int32_t max_spec_tokens_ = 4;
  uint32_t slot_cap_ = 0;
  uint32_t slot_mask_ = 0;

  // Single flat pool of [max_num_seqs_ * slot_cap_] 8-byte entries.
  std::vector<Entry> pool_;
  std::vector<uint64_t> slot_req_id_;
  std::vector<int32_t> slot_indexed_upto_;
  std::vector<int32_t> slot_shared_upto_;
  std::vector<uint8_t> slot_needs_clear_;

  SharedNgramPool shared_pool_;
  HashFn hash_override_;

  // Counters
  int64_t proposals_ = 0;
  int64_t slot_hits_ = 0;
  int64_t shared_hits_ = 0;
  int64_t misses_ = 0;
  mutable int64_t hash_collisions_rejected_ = 0;
  int64_t total_draft_tokens_ = 0;
  int64_t tokens_ingested_ = 0;
};

// Online adaptive-K governor.
//
// Tracks per-position acceptance probability alpha[p] = P(accepted >= p + 1 |
// spec_k >= p + 1) via EMA, and online decode/verify step time T(B, Q) = a + b*Q
// (Q = total decode + verify query tokens) via forgetting-factor weighted least
// squares. Picks:
//
//   k* = argmax_{k in [0..K_max]}  E_batch[tokens(k)] / T(B, B + ceil(B*hf*k))
//
// where E[tokens(k)] = 1 + sum_{p=0}^{k-1} alpha_mono[p] and
// E_batch[tokens(k)] = (1 - hf)*1 + hf*E[tokens(k)] = 1 + hf*(E[tokens(k)] - 1),
// compared against plain decode 1 / T(B, B). When disabled (k* == 0) or capped
// below K_max, issues a low-cost periodic re-probe so the governor recovers
// when acceptance rises.
class SpecBudgetGovernor {
 public:
  static constexpr int32_t kMaxK = 64;

  struct Config {
    // UNMEASURED: EMA weight for normal acceptance updates.
    double ema_weight = 0.15;
    // UNMEASURED: elevated EMA weight during a re-probe step so recovery after
    // acceptance rises does not stall across multiple silent windows.
    double reprobe_ema_weight = 0.50;
    // UNMEASURED: optimistic initial acceptance prior per position before
    // observations arrive.
    double init_alpha = 0.50;
    // UNMEASURED: decode steps between low-cost re-probes when disabled or
    // capped below K_max.
    int32_t reprobe_interval_steps = 32;
    // UNMEASURED: pre-calibration relative cost roofline knee batch size
    // T_rel(B, Q) = 1.0 + Q / unmeasured_roofline_batch. Replaced automatically
    // by the online WLS fit T(B, Q) = a + b*Q once min_time_samples decode/
    // verify steps with distinct Q have been timed.
    double unmeasured_roofline_batch = 32.0;
    // UNMEASURED: minimum fractional throughput gain required over plain decode
    // (k = 0) before engaging drafting.
    double min_gain_margin = 0.01;
    // UNMEASURED: forgetting factor for the 2x2 online step-time WLS fit.
    double time_forget = 0.98;
    // UNMEASURED: decode-only step-time samples required before trusting the
    // online WLS fit.
    int64_t min_time_samples = 8;
  };

  struct Stats {
    int32_t k_max = 0;
    int32_t last_k = 0;
    bool disabled = false;
    bool time_model_ready = false;
    double time_a = 0.0;
    double time_b = 0.0;
    int64_t time_samples = 0;
    int64_t total_verify_rows = 0;
    int64_t disabled_steps = 0;
    int64_t reprobe_count = 0;
    std::vector<double> alpha;
  };

  explicit SpecBudgetGovernor(int32_t k_max);
  SpecBudgetGovernor(int32_t k_max, const Config& cfg);

  // Record one step's verify outcomes aggregated by draft position:
  // pos_drafted[p] = how many verify rows drafted at least p+1 tokens;
  // pos_accepted[p] = how many of those accepted draft position p.
  void observe_accepts(const int32_t* pos_drafted, const int32_t* pos_accepted,
                       int32_t k_len);

  // Convenience single-row observer: row drafted `row_k` tokens and accepted
  // `accepted_drafts` in [0, row_k].
  void observe_row(int32_t row_k, int32_t accepted_drafts);

  // Record one decode-only step's wall time (prefill steps should not be passed
  // so prompt spikes do not distort the decode/verify cost curve).
  void observe_step_time(int32_t num_decode_rows, int32_t num_decode_tokens,
                         double step_ms);

  // Pick this step's draft budget k_budget in [0, k_max] for `num_decode_rows`
  // active decode rows. `hit_fraction` in (0, 1] optionally scales expected
  // extra draft tokens per row (1.0 = conservative all-hit assumption).
  int32_t choose_k(int32_t num_decode_rows, double hit_fraction = 1.0);

  double alpha(int32_t pos) const;
  double expected_tokens(int32_t k) const;
  double predict_step_ms(int32_t num_decode_rows, int32_t total_tokens) const;
  bool time_model_ready() const;
  int32_t k_max() const { return k_max_; }
  int32_t last_k() const { return last_k_; }
  bool disabled() const { return last_k_ == 0 && k_max_ > 0; }
  int64_t reprobe_count() const { return reprobe_count_; }
  int64_t disabled_steps() const { return disabled_steps_; }
  int64_t total_verify_rows() const { return total_verify_rows_; }
  Stats stats() const;

 private:
  static constexpr double kQScale = 64.0;
  static constexpr double kPivotTol = 1e-9;

  int32_t optimal_k_no_probe_(int32_t num_decode_rows,
                              double hit_fraction) const;
  bool solve_time_2x2_();

  int32_t k_max_ = 0;
  Config cfg_;

  std::array<double, kMaxK> alpha_{};
  std::array<int64_t, kMaxK> pos_obs_{};
  int64_t total_verify_rows_ = 0;

  // 2x2 WLS normal equations for T(Q) = theta_[0] + theta_[1] * (Q / kQScale)
  double s_[2][2] = {};
  double r_[2] = {};
  double theta_[2] = {};
  bool time_solved_ = false;
  int64_t time_samples_ = 0;

  int32_t last_k_ = 0;
  int32_t steps_since_probe_ = 0;
  int32_t steps_since_up_probe_ = 0;
  bool in_reprobe_ = false;
  int64_t disabled_steps_ = 0;
  int64_t reprobe_count_ = 0;
};

}  // namespace tnd
