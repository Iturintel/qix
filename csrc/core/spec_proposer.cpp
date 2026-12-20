#include "csrc/core/spec_proposer.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace tnd {

namespace {

uint32_t next_pow2_u32(int32_t v, uint32_t min_cap) {
  if (v <= static_cast<int32_t>(min_cap))
    return min_cap;
  uint32_t x = static_cast<uint32_t>(v) - 1u;
  x |= x >> 1;
  x |= x >> 2;
  x |= x >> 4;
  x |= x >> 8;
  x |= x >> 16;
  return x + 1u;
}

inline uint64_t splitmix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

inline uint64_t rotl64(uint64_t x, int r) {
  return (x << r) | (x >> (64 - r));
}

inline uint64_t finalize_ngram_hash(uint64_t acc, int32_t n) {
  return splitmix64(acc ^ (static_cast<uint64_t>(n) * 0xd6e8feb86659fd93ULL));
}

inline uint64_t shared_bucket_hash(uint64_t extra_key_lo, uint64_t extra_key_hi,
                                   uint64_t suffix_hash, int32_t n) {
  uint64_t h = splitmix64(extra_key_lo ^ 0x243f6a8885a308d3ULL);
  h = splitmix64(h ^ extra_key_hi ^ 0x13198a2e03707344ULL);
  h = splitmix64(h ^ suffix_hash ^
                 (static_cast<uint64_t>(n) * 0xa4093822299f31d0ULL));
  return h;
}

}  // namespace

// ============================================================================
// SharedNgramPool
// ============================================================================

SharedNgramPool::SharedNgramPool(int32_t requested_entries) {
  if (requested_entries <= 0)
    return;
  const uint32_t cap = next_pow2_u32(requested_entries, 64u);
  entries_.resize(cap);
  mask_ = cap - 1u;
}

void SharedNgramPool::clear() {
  if (!entries_.empty()) {
    std::memset(entries_.data(), 0, entries_.size() * sizeof(Entry));
  }
  stamp_ = 0;
}

SharedNgramPool::Stats SharedNgramPool::stats() const {
  return Stats{
      static_cast<int32_t>(entries_.size()),
      inserts_,
      hits_,
      misses_,
  };
}

void SharedNgramPool::insert(uint64_t extra_key_lo, uint64_t extra_key_hi,
                             uint64_t suffix_hash, uint64_t suffix_hash2,
                             int32_t ngram_len, const int32_t* drafts,
                             int32_t draft_len) {
  if (entries_.empty() || drafts == nullptr || draft_len <= 0 ||
      ngram_len <= 0 || ngram_len > 255) {
    return;
  }
  const int32_t clamped = std::min(draft_len, kMaxDraftTokens);
  const uint64_t bh =
      shared_bucket_hash(extra_key_lo, extra_key_hi, suffix_hash, ngram_len);
  const uint32_t base = static_cast<uint32_t>(bh) & mask_;
  const uint32_t my_stamp = ++stamp_;

  uint32_t victim = base;
  uint32_t oldest_stamp = UINT32_MAX;
  for (uint32_t d = 0; d < kMaxProbe; ++d) {
    const uint32_t idx = (base + d) & mask_;
    Entry& e = entries_[idx];
    if (!e.valid) {
      victim = idx;
      break;
    }
    if (e.extra_key_lo == extra_key_lo && e.extra_key_hi == extra_key_hi &&
        e.suffix_hash == suffix_hash && e.suffix_hash2 == suffix_hash2 &&
        e.ngram_len == static_cast<uint8_t>(ngram_len)) {
      victim = idx;
      break;
    }
    if (e.stamp < oldest_stamp) {
      oldest_stamp = e.stamp;
      victim = idx;
    }
  }

  Entry& dst = entries_[victim];
  dst.extra_key_lo = extra_key_lo;
  dst.extra_key_hi = extra_key_hi;
  dst.suffix_hash = suffix_hash;
  dst.suffix_hash2 = suffix_hash2;
  dst.stamp = my_stamp;
  dst.ngram_len = static_cast<uint8_t>(ngram_len);
  dst.draft_len = static_cast<uint8_t>(clamped);
  dst.valid = 1;
  std::memcpy(dst.drafts, drafts,
              static_cast<size_t>(clamped) * sizeof(int32_t));
  ++inserts_;
}

int32_t SharedNgramPool::lookup(uint64_t extra_key_lo, uint64_t extra_key_hi,
                                uint64_t suffix_hash, uint64_t suffix_hash2,
                                int32_t ngram_len, int32_t k_budget,
                                int32_t* out_drafts, bool record_stats) const {
  if (entries_.empty() || k_budget <= 0 || out_drafts == nullptr ||
      ngram_len <= 0 || ngram_len > 255) {
    return 0;
  }
  const uint64_t bh =
      shared_bucket_hash(extra_key_lo, extra_key_hi, suffix_hash, ngram_len);
  const uint32_t base = static_cast<uint32_t>(bh) & mask_;
  for (uint32_t d = 0; d < kMaxProbe; ++d) {
    const Entry& e = entries_[(base + d) & mask_];
    if (!e.valid)
      break;
    if (e.extra_key_lo == extra_key_lo && e.extra_key_hi == extra_key_hi &&
        e.suffix_hash == suffix_hash && e.suffix_hash2 == suffix_hash2 &&
        e.ngram_len == static_cast<uint8_t>(ngram_len)) {
      const int32_t k_row =
          std::min(k_budget, static_cast<int32_t>(e.draft_len));
      std::memcpy(out_drafts, e.drafts,
                  static_cast<size_t>(k_row) * sizeof(int32_t));
      if (record_stats)
        ++hits_;
      return k_row;
    }
  }
  if (record_stats)
    ++misses_;
  return 0;
}

// ============================================================================
// NgramSuffixProposer
// ============================================================================

uint64_t NgramSuffixProposer::mix_token(int32_t tok) {
  return splitmix64(static_cast<uint64_t>(static_cast<uint32_t>(tok)));
}

uint64_t NgramSuffixProposer::hash_ngram_primary(const int32_t* ngram,
                                                 int32_t n) {
  uint64_t h = 0x517cc1b727220a95ULL;
  for (int32_t k = 1; k <= n; ++k) {
    const uint64_t t = mix_token(ngram[n - k]);
    h = rotl64(h, 13) * 0x9e3779b185ebca87ULL ^ t;
  }
  return finalize_ngram_hash(h, n);
}

uint64_t NgramSuffixProposer::hash_ngram_secondary(const int32_t* ngram,
                                                   int32_t n) {
  uint64_t h = 0x94d049bb133111ebULL;
  for (int32_t k = 1; k <= n; ++k) {
    const uint64_t t =
        splitmix64(static_cast<uint64_t>(static_cast<uint32_t>(ngram[n - k])) ^
                   0x6c62272e07bb0142ULL);
    h = rotl64(h, 19) * 0xbf58476d1ce4e5b9ULL ^ t;
  }
  return splitmix64(h ^ (static_cast<uint64_t>(n) * 0x517cc1b727220a95ULL));
}

NgramSuffixProposer::NgramSuffixProposer(const NgramProposerConfig& cfg)
    : max_num_seqs_(cfg.max_num_seqs),
      min_ngram_(cfg.min_ngram),
      max_ngram_(cfg.max_ngram),
      max_spec_tokens_(cfg.max_spec_tokens),
      slot_cap_(next_pow2_u32(cfg.slot_table_entries, 64u)),
      slot_mask_(slot_cap_ - 1u),
      shared_pool_(cfg.shared_pool_enabled ? cfg.shared_pool_entries : 0) {
  if (max_num_seqs_ <= 0) {
    throw std::invalid_argument("NgramSuffixProposer: max_num_seqs must be > 0");
  }
  if (min_ngram_ < 1 || max_ngram_ < min_ngram_ ||
      max_ngram_ > kMaxSupportedNgram) {
    throw std::invalid_argument(
        "NgramSuffixProposer: require 1 <= min_ngram <= max_ngram <= " +
        std::to_string(kMaxSupportedNgram));
  }
  if (max_spec_tokens_ < 1 || max_spec_tokens_ > kMaxSupportedSpec) {
    throw std::invalid_argument(
        "NgramSuffixProposer: require 1 <= max_spec_tokens <= " +
        std::to_string(kMaxSupportedSpec));
  }
  pool_.assign(static_cast<size_t>(max_num_seqs_) * slot_cap_, Entry{0u, 0u});
  slot_req_id_.assign(static_cast<size_t>(max_num_seqs_), 0u);
  slot_indexed_upto_.assign(static_cast<size_t>(max_num_seqs_), 0);
  slot_shared_upto_.assign(static_cast<size_t>(max_num_seqs_), 0);
  slot_needs_clear_.assign(static_cast<size_t>(max_num_seqs_), 0);
}

void NgramSuffixProposer::reset_slot(int32_t slot) {
  if (slot < 0 || slot >= max_num_seqs_)
    return;
  const size_t s = static_cast<size_t>(slot);
  slot_req_id_[s] = 0u;
  slot_indexed_upto_[s] = 0;
  slot_shared_upto_[s] = 0;
  slot_needs_clear_[s] = 1;
}

void NgramSuffixProposer::reset_all() {
  for (int32_t s = 0; s < max_num_seqs_; ++s)
    reset_slot(s);
  shared_pool_.clear();
}

void NgramSuffixProposer::ensure_slot_ready_(int32_t slot, uint64_t req_id,
                                             int32_t target_len) {
  const size_t s = static_cast<size_t>(slot);
  const bool reset_needed = slot_needs_clear_[s] != 0 ||
                            slot_req_id_[s] != req_id ||
                            target_len < slot_indexed_upto_[s];
  if (!reset_needed)
    return;
  Entry* table = pool_.data() + s * slot_cap_;
  std::memset(table, 0, static_cast<size_t>(slot_cap_) * sizeof(Entry));
  slot_req_id_[s] = req_id;
  slot_indexed_upto_[s] = 0;
  slot_shared_upto_[s] = 0;
  slot_needs_clear_[s] = 0;
}

void NgramSuffixProposer::insert_entry_(Entry* table, uint64_t hash,
                                        uint32_t end_pos) const {
  const uint32_t base = static_cast<uint32_t>(hash) & slot_mask_;
  uint32_t tag = static_cast<uint32_t>(hash >> 32);
  if (tag == 0u)
    tag = 1u;

  uint32_t victim = base;
  uint32_t oldest_pos = UINT32_MAX;
  for (uint32_t d = 0; d < kMaxProbe; ++d) {
    const uint32_t idx = (base + d) & slot_mask_;
    Entry& e = table[idx];
    if (e.tag == 0u) {
      e.tag = tag;
      e.end_pos = end_pos;
      return;
    }
    if (e.tag == tag) {
      // Most recent occurrence wins.
      e.end_pos = end_pos;
      return;
    }
    if (e.end_pos < oldest_pos) {
      oldest_pos = e.end_pos;
      victim = idx;
    }
  }
  table[victim] = Entry{tag, end_pos};
}

bool NgramSuffixProposer::probe_exact_(const Entry* table, uint64_t hash,
                                       const int32_t* tokens, int32_t len,
                                       int32_t n, uint32_t* out_pos) const {
  const uint32_t base = static_cast<uint32_t>(hash) & slot_mask_;
  uint32_t tag = static_cast<uint32_t>(hash >> 32);
  if (tag == 0u)
    tag = 1u;

  bool found = false;
  uint32_t best_pos = 0u;
  const int32_t* suffix_ptr = tokens + (len - n);
  const size_t nbytes = static_cast<size_t>(n) * sizeof(int32_t);

  for (uint32_t d = 0; d < kMaxProbe; ++d) {
    const Entry& e = table[(base + d) & slot_mask_];
    if (e.tag == 0u)
      break;
    if (e.tag != tag)
      continue;
    const uint32_t pos = e.end_pos;
    // Must be an earlier occurrence ending strictly before the current suffix
    // (pos + 1 < len) with at least n tokens ending at pos (pos + 1 >= n).
    if (pos + 1u < static_cast<uint32_t>(n) ||
        pos + 1u >= static_cast<uint32_t>(len)) {
      ++hash_collisions_rejected_;
      continue;
    }
    const int32_t match_start = static_cast<int32_t>(pos) + 1 - n;
    if (std::memcmp(tokens + match_start, suffix_ptr, nbytes) == 0) {
      if (!found || pos > best_pos) {
        best_pos = pos;
        found = true;
      }
    } else {
      ++hash_collisions_rejected_;
    }
  }
  if (found)
    *out_pos = best_pos;
  return found;
}

void NgramSuffixProposer::ingest_up_to(int32_t slot, uint64_t req_id,
                                       const int32_t* tokens,
                                       int32_t target_end_excl) {
  if (slot < 0 || slot >= max_num_seqs_ || tokens == nullptr ||
      target_end_excl <= 0) {
    return;
  }
  ensure_slot_ready_(slot, req_id, target_end_excl);
  const size_t s = static_cast<size_t>(slot);
  const int32_t start = slot_indexed_upto_[s];
  if (start >= target_end_excl)
    return;

  Entry* table = pool_.data() + s * slot_cap_;
  if (!hash_override_) {
    for (int32_t p = start; p < target_end_excl; ++p) {
      uint64_t h = 0x517cc1b727220a95ULL;
      const int32_t n_hi = std::min(max_ngram_, p + 1);
      for (int32_t n = 1; n <= n_hi; ++n) {
        const uint64_t t = mix_token(tokens[p + 1 - n]);
        h = rotl64(h, 13) * 0x9e3779b185ebca87ULL ^ t;
        if (n >= min_ngram_) {
          insert_entry_(table, finalize_ngram_hash(h, n),
                        static_cast<uint32_t>(p));
        }
      }
    }
  } else {
    for (int32_t p = start; p < target_end_excl; ++p) {
      const int32_t n_hi = std::min(max_ngram_, p + 1);
      for (int32_t n = min_ngram_; n <= n_hi; ++n) {
        const uint64_t hn = hash_override_(tokens + (p + 1 - n), n);
        insert_entry_(table, hn, static_cast<uint32_t>(p));
      }
    }
  }
  tokens_ingested_ += (target_end_excl - start);
  slot_indexed_upto_[s] = target_end_excl;
}

void NgramSuffixProposer::publish_shared(int32_t slot, uint64_t req_id,
                                         uint64_t extra_key_lo,
                                         uint64_t extra_key_hi,
                                         const int32_t* tokens, int32_t len) {
  if (!shared_pool_.enabled() || slot < 0 || slot >= max_num_seqs_ ||
      tokens == nullptr || len < 2) {
    return;
  }
  const int32_t end_excl = len - 1;
  // Initialize/clear slot state first so calling publish_shared before
  // ingest_up_to from any standalone caller never gets clobbered (and never
  // resets slot_shared_upto_ to 0) on a subsequent ingest_up_to.
  ensure_slot_ready_(slot, req_id, end_excl);
  const size_t s = static_cast<size_t>(slot);
  if (end_excl < slot_shared_upto_[s]) {
    slot_shared_upto_[s] = 0;
  }
  if (slot_shared_upto_[s] >= end_excl) {
    return;
  }
  // Every position p < len - 1 has at least 1 confirmed continuation token;
  // rewind by max_spec_tokens_ so tail entries whose continuation grew by new
  // tokens get refreshed with longer drafts.
  const int32_t from = std::max(0, slot_shared_upto_[s] - max_spec_tokens_);
  const int32_t max_store =
      std::min(max_spec_tokens_, SharedNgramPool::kMaxDraftTokens);

  for (int32_t p = from; p < end_excl; ++p) {
    const int32_t draft_len = std::min(max_store, len - 1 - p);
    if (draft_len <= 0)
      continue;
    const int32_t n_hi = std::min(max_ngram_, p + 1);
    uint64_t h1 = 0x517cc1b727220a95ULL;
    uint64_t h2 = 0x94d049bb133111ebULL;
    for (int32_t n = 1; n <= n_hi; ++n) {
      const int32_t tok = tokens[p + 1 - n];
      const uint64_t t1 = mix_token(tok);
      const uint64_t t2 = splitmix64(
          static_cast<uint64_t>(static_cast<uint32_t>(tok)) ^
          0x6c62272e07bb0142ULL);
      h1 = rotl64(h1, 13) * 0x9e3779b185ebca87ULL ^ t1;
      h2 = rotl64(h2, 19) * 0xbf58476d1ce4e5b9ULL ^ t2;
      if (n >= min_ngram_) {
        const uint64_t fh1 =
            hash_override_ ? hash_override_(tokens + (p + 1 - n), n)
                           : finalize_ngram_hash(h1, n);
        const uint64_t fh2 = splitmix64(
            h2 ^ (static_cast<uint64_t>(n) * 0x517cc1b727220a95ULL));
        shared_pool_.insert(extra_key_lo, extra_key_hi, fh1, fh2, n,
                            tokens + p + 1, draft_len);
      }
    }
  }
  slot_shared_upto_[s] = end_excl;
}

void NgramSuffixProposer::record_proposal(const ProposalOutcome& outcome) {
  ++proposals_;
  if (outcome.shared_misses > 0)
    shared_pool_.record_misses(outcome.shared_misses);
  if (outcome.source == HitSource::kSlot && outcome.draft_tokens > 0) {
    ++slot_hits_;
    total_draft_tokens_ += outcome.draft_tokens;
  } else if (outcome.source == HitSource::kShared && outcome.draft_tokens > 0) {
    ++shared_hits_;
    total_draft_tokens_ += outcome.draft_tokens;
    shared_pool_.record_hit();
  } else {
    ++misses_;
  }
}

int32_t NgramSuffixProposer::propose(int32_t slot, uint64_t req_id,
                                     const int32_t* tokens, int32_t len,
                                     int32_t k_budget, int32_t* out_drafts,
                                     uint64_t extra_key_lo,
                                     uint64_t extra_key_hi, bool record_stats,
                                     ProposalOutcome* out_outcome) {
  ProposalOutcome outcome{};
  auto finish = [&](int32_t k_row) -> int32_t {
    if (out_outcome != nullptr)
      *out_outcome = outcome;
    if (record_stats)
      record_proposal(outcome);
    return k_row;
  };
  if (slot < 0 || slot >= max_num_seqs_ || tokens == nullptr ||
      out_drafts == nullptr || len < 2 || k_budget <= 0) {
    return finish(0);
  }
  const int32_t budget = std::min(k_budget, max_spec_tokens_);

  // Index everything strictly before the current suffix (positions 0 .. len-2).
  ingest_up_to(slot, req_id, tokens, len - 1);

  const int32_t n_hi = std::min(max_ngram_, len - 1);
  if (n_hi < min_ngram_) {
    return finish(0);
  }

  // Compute suffix hashes for n = 1 .. n_hi into stack buffers (zero alloc).
  uint64_t suffix_h1[kMaxSupportedNgram + 1];
  uint64_t suffix_h2[kMaxSupportedNgram + 1];
  const bool need_h2 = shared_pool_.enabled();

  if (!hash_override_) {
    uint64_t h1 = 0x517cc1b727220a95ULL;
    uint64_t h2 = 0x94d049bb133111ebULL;
    for (int32_t n = 1; n <= n_hi; ++n) {
      const int32_t tok = tokens[len - n];
      h1 = rotl64(h1, 13) * 0x9e3779b185ebca87ULL ^ mix_token(tok);
      suffix_h1[n] = finalize_ngram_hash(h1, n);
      if (need_h2) {
        const uint64_t t2 = splitmix64(
            static_cast<uint64_t>(static_cast<uint32_t>(tok)) ^
            0x6c62272e07bb0142ULL);
        h2 = rotl64(h2, 19) * 0xbf58476d1ce4e5b9ULL ^ t2;
        suffix_h2[n] = splitmix64(
            h2 ^ (static_cast<uint64_t>(n) * 0x517cc1b727220a95ULL));
      }
    }
  } else {
    for (int32_t n = min_ngram_; n <= n_hi; ++n) {
      suffix_h1[n] = hash_override_(tokens + (len - n), n);
      if (need_h2) {
        suffix_h2[n] = hash_ngram_secondary(tokens + (len - n), n);
      }
    }
  }

  const Entry* table = pool_.data() + static_cast<size_t>(slot) * slot_cap_;

  // 1. Per-slot rolling table: longest match down to min_ngram.
  for (int32_t n = n_hi; n >= min_ngram_; --n) {
    uint32_t pos = 0u;
    if (probe_exact_(table, suffix_h1[n], tokens, len, n, &pos)) {
      const int32_t avail = len - 1 - static_cast<int32_t>(pos);
      const int32_t k_row = std::min(budget, avail);
      if (k_row > 0) {
        std::memcpy(out_drafts, tokens + pos + 1,
                    static_cast<size_t>(k_row) * sizeof(int32_t));
        outcome.source = HitSource::kSlot;
        outcome.draft_tokens = k_row;
        return finish(k_row);
      }
    }
  }

  // 2. Optional tenant-scoped SharedNgramPool fallback on per-slot miss.
  if (shared_pool_.enabled()) {
    for (int32_t n = n_hi; n >= min_ngram_; --n) {
      const int32_t k_row = shared_pool_.lookup(
          extra_key_lo, extra_key_hi, suffix_h1[n], suffix_h2[n], n, budget,
          out_drafts, /*record_stats=*/false);
      if (k_row > 0) {
        outcome.source = HitSource::kShared;
        outcome.draft_tokens = k_row;
        return finish(k_row);
      }
      ++outcome.shared_misses;
    }
  }

  // Miss -> plain 1-token decode (never emit repeated tokens).
  return finish(0);
}

NgramSuffixProposer::Stats NgramSuffixProposer::stats() const {
  return Stats{
      max_num_seqs_,
      min_ngram_,
      max_ngram_,
      max_spec_tokens_,
      static_cast<int32_t>(slot_cap_),
      shared_pool_.enabled(),
      proposals_,
      slot_hits_,
      shared_hits_,
      misses_,
      hash_collisions_rejected_,
      total_draft_tokens_,
      tokens_ingested_,
  };
}

// ============================================================================
// SpecBudgetGovernor
// ============================================================================

SpecBudgetGovernor::SpecBudgetGovernor(int32_t k_max)
    : SpecBudgetGovernor(k_max, Config{}) {}

SpecBudgetGovernor::SpecBudgetGovernor(int32_t k_max, const Config& cfg)
    : k_max_(std::clamp(k_max, 0, kMaxK)), cfg_(cfg), last_k_(k_max_) {
  const double init_a = std::clamp(cfg_.init_alpha, 0.0, 1.0);
  alpha_.fill(init_a);
  pos_obs_.fill(0);
}

void SpecBudgetGovernor::observe_accepts(const int32_t* pos_drafted,
                                         const int32_t* pos_accepted,
                                         int32_t k_len) {
  if (pos_drafted == nullptr || pos_accepted == nullptr || k_max_ <= 0)
    return;
  const int32_t limit = std::min(k_len, k_max_);
  if (limit <= 0)
    return;

  if (pos_drafted[0] > 0)
    total_verify_rows_ += pos_drafted[0];

  for (int32_t p = 0; p < limit; ++p) {
    const int32_t d = pos_drafted[p];
    if (d <= 0)
      continue;
    const int32_t a = std::clamp(pos_accepted[p], 0, d);
    const double batch_rate =
        static_cast<double>(a) / static_cast<double>(d);
    const double base_w =
        (in_reprobe_ && batch_rate > alpha_[p]) ? cfg_.reprobe_ema_weight
                                                : cfg_.ema_weight;
    // Multiple rows in one step tighten the effective weight smoothly without
    // losing single-step stability: w_eff = 1 - (1 - w)^d.
    const double w = 1.0 - std::pow(1.0 - std::clamp(base_w, 0.01, 1.0),
                                    static_cast<double>(d));
    alpha_[p] = (1.0 - w) * alpha_[p] + w * batch_rate;
    pos_obs_[p] += d;
  }
  in_reprobe_ = false;
}

void SpecBudgetGovernor::observe_row(int32_t row_k, int32_t accepted_drafts) {
  if (row_k <= 0 || k_max_ <= 0)
    return;
  const int32_t k = std::min(row_k, k_max_);
  const int32_t acc = std::clamp(accepted_drafts, 0, k);
  int32_t drafted[kMaxK];
  int32_t accepted[kMaxK];
  for (int32_t p = 0; p < k; ++p) {
    drafted[p] = 1;
    accepted[p] = (p < acc) ? 1 : 0;
  }
  observe_accepts(drafted, accepted, k);
}

bool SpecBudgetGovernor::solve_time_2x2_() {
  const double a00 = s_[0][0];
  const double a01 = s_[0][1];
  const double a11 = s_[1][1];
  const double scale = std::max(std::fabs(a00), std::fabs(a11));
  if (!(scale > 0.0))
    return false;
  const double det = a00 * a11 - a01 * a01;
  if (!(std::fabs(det) > kPivotTol * scale * scale))
    return false;
  const double t0 = (a11 * r_[0] - a01 * r_[1]) / det;
  const double t1 = (a00 * r_[1] - a01 * r_[0]) / det;
  if (!std::isfinite(t0) || !std::isfinite(t1))
    return false;
  theta_[0] = t0;
  theta_[1] = t1;
  return true;
}

void SpecBudgetGovernor::observe_step_time(int32_t num_decode_rows,
                                           int32_t num_decode_tokens,
                                           double step_ms) {
  if (num_decode_rows <= 0 || num_decode_tokens < num_decode_rows ||
      !(step_ms > 0.0) || !std::isfinite(step_ms)) {
    return;
  }
  const double x0 = 1.0;
  const double x1 = static_cast<double>(num_decode_tokens) / kQScale;
  const double f = std::clamp(cfg_.time_forget, 0.5, 0.9999);
  s_[0][0] = f * s_[0][0] + x0 * x0;
  s_[0][1] = f * s_[0][1] + x0 * x1;
  s_[1][0] = s_[0][1];
  s_[1][1] = f * s_[1][1] + x1 * x1;
  r_[0] = f * r_[0] + x0 * step_ms;
  r_[1] = f * r_[1] + x1 * step_ms;
  ++time_samples_;
  time_solved_ = solve_time_2x2_();
}

bool SpecBudgetGovernor::time_model_ready() const {
  return time_samples_ >= cfg_.min_time_samples && time_solved_ &&
         theta_[0] > 0.0 && theta_[1] >= 0.0;
}

double SpecBudgetGovernor::alpha(int32_t pos) const {
  if (pos < 0 || pos >= k_max_)
    return 0.0;
  return alpha_[static_cast<size_t>(pos)];
}

double SpecBudgetGovernor::expected_tokens(int32_t k) const {
  const int32_t kk = std::clamp(k, 0, k_max_);
  double sum = 1.0;
  double cap = 1.0;
  for (int32_t p = 0; p < kk; ++p) {
    // Enforce monotone survival probability P(A >= p+1) <= P(A >= p).
    cap = std::min(cap, std::clamp(alpha_[static_cast<size_t>(p)], 0.0, 1.0));
    sum += cap;
  }
  return sum;
}

double SpecBudgetGovernor::predict_step_ms(int32_t /*num_decode_rows*/,
                                           int32_t total_tokens) const {
  const double q = static_cast<double>(std::max(total_tokens, 1));
  if (time_model_ready()) {
    return theta_[0] + (theta_[1] / kQScale) * q;
  }
  // Pre-calibration fallback cost ratio (UNMEASURED: replaced automatically
  // once online WLS T(B, Q) = a + b*Q solves).
  const double knee = std::max(cfg_.unmeasured_roofline_batch, 1.0);
  return 1.0 + q / knee;
}

int32_t SpecBudgetGovernor::optimal_k_no_probe_(int32_t num_decode_rows,
                                                double hit_fraction) const {
  if (k_max_ <= 0 || num_decode_rows <= 0)
    return 0;
  const double hf = std::clamp(hit_fraction, 0.05, 1.0);
  const double t_plain = predict_step_ms(num_decode_rows, num_decode_rows);
  if (!(t_plain > 0.0))
    return 0;
  const double plain_rate = 1.0 / t_plain;
  double best_rate = plain_rate * (1.0 + std::max(cfg_.min_gain_margin, 0.0));
  int32_t best_k = 0;

  double prev_alpha = 1.0;
  for (int32_t k = 1; k <= k_max_; ++k) {
    const double a_k = std::min(
        prev_alpha, std::clamp(alpha_[static_cast<size_t>(k - 1)], 0.0, 1.0));
    prev_alpha = a_k;
    if (a_k <= 1e-6)
      break;
    const int32_t extra_drafts = static_cast<int32_t>(
        std::ceil(static_cast<double>(num_decode_rows) * hf * k));
    const int32_t q = num_decode_rows + extra_drafts;
    const double t_k = predict_step_ms(num_decode_rows, q);
    if (!(t_k > 0.0))
      continue;
    // Scale expected tokens consistently with hit_fraction hf:
    // (1 - hf) * 1.0 + hf * expected_tokens(k) = 1.0 + hf * (expected_tokens(k) - 1.0).
    const double exp_tok = 1.0 + hf * (expected_tokens(k) - 1.0);
    const double rate = exp_tok / t_k;
    if (rate > best_rate) {
      best_rate = rate;
      best_k = k;
    }
  }
  return best_k;
}

int32_t SpecBudgetGovernor::choose_k(int32_t num_decode_rows,
                                     double hit_fraction) {
  if (k_max_ <= 0 || num_decode_rows <= 0) {
    last_k_ = 0;
    in_reprobe_ = false;
    return 0;
  }

  const int32_t best_k = optimal_k_no_probe_(num_decode_rows, hit_fraction);
  const int32_t interval = std::max(cfg_.reprobe_interval_steps, 1);

  if (best_k == 0) {
    ++disabled_steps_;
    ++steps_since_probe_;
    steps_since_up_probe_ = 0;
    if (steps_since_probe_ >= interval) {
      steps_since_probe_ = 0;
      in_reprobe_ = true;
      ++reprobe_count_;
      // UNMEASURED: low-cost re-probe threshold (batch <= 8 probes up to 2
      // draft tokens, larger batch probes 1) so recovery is fast while wasting
      // minimal verify compute.
      const int32_t probe_k =
          num_decode_rows <= 8 ? std::min(k_max_, 2) : std::min(k_max_, 1);
      last_k_ = probe_k;
      return probe_k;
    }
    in_reprobe_ = false;
    last_k_ = 0;
    return 0;
  }

  steps_since_probe_ = 0;
  if (best_k < k_max_) {
    ++steps_since_up_probe_;
    if (steps_since_up_probe_ >= interval) {
      steps_since_up_probe_ = 0;
      in_reprobe_ = true;
      ++reprobe_count_;
      last_k_ = best_k + 1;
      return last_k_;
    }
  } else {
    steps_since_up_probe_ = 0;
  }
  in_reprobe_ = false;
  last_k_ = best_k;
  return best_k;
}

SpecBudgetGovernor::Stats SpecBudgetGovernor::stats() const {
  Stats s;
  s.k_max = k_max_;
  s.last_k = last_k_;
  s.disabled = disabled();
  s.time_model_ready = time_model_ready();
  s.time_a = time_solved_ ? theta_[0] : 0.0;
  s.time_b = time_solved_ ? (theta_[1] / kQScale) : 0.0;
  s.time_samples = time_samples_;
  s.total_verify_rows = total_verify_rows_;
  s.disabled_steps = disabled_steps_;
  s.reprobe_count = reprobe_count_;
  s.alpha.resize(static_cast<size_t>(k_max_));
  for (int32_t p = 0; p < k_max_; ++p)
    s.alpha[static_cast<size_t>(p)] = alpha_[static_cast<size_t>(p)];
  return s;
}

}  // namespace tnd
