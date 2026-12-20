#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <numeric>
#include <vector>

#include <gtest/gtest.h>

#include "csrc/core/batch_assembler.h"
#include "csrc/core/block_manager.h"
#include "csrc/core/engine_core.h"
#include "csrc/core/scheduler_core.h"
#include "csrc/core/spec_proposer.h"
#include "csrc/server/serve_loop.h"

namespace tnd {
namespace {

// Reference O(L) scanner matching python/tnd/ngram_proposer.py semantics on hit,
// with Track C's exact no-fake-padding rule on tail/miss:
//   - Longest n in [min_n, max_n] strictly before the current suffix wins.
//   - Most recent match position wins on ties.
//   - Returns min(k_budget, L - 1 - end_pos) real continuation tokens.
//   - Returns 0 on miss (NEVER pads or repeats the last token).
std::vector<int32_t> reference_suffix_match(const std::vector<int32_t>& tokens,
                                            int32_t min_n, int32_t max_n,
                                            int32_t k_budget) {
  const int32_t L = static_cast<int32_t>(tokens.size());
  if (k_budget <= 0 || L < min_n + 1)
    return {};
  const int32_t hi_n = std::min(max_n, L - 1);
  for (int32_t n = hi_n; n >= min_n; --n) {
    const int32_t* suffix = tokens.data() + (L - n);
    for (int32_t end_pos = L - 2; end_pos >= n - 1; --end_pos) {
      const int32_t start = end_pos - n + 1;
      if (std::memcmp(tokens.data() + start, suffix,
                      static_cast<size_t>(n) * sizeof(int32_t)) == 0) {
        const int32_t avail = L - 1 - end_pos;
        const int32_t emit = std::min(k_budget, avail);
        return std::vector<int32_t>(tokens.begin() + end_pos + 1,
                                    tokens.begin() + end_pos + 1 + emit);
      }
    }
  }
  return {};
}

// Helper to fold a single ragged speculative step on SchedulerCore.
void fold_step_ragged(SchedulerCore& sched,
                      const std::vector<uint64_t>& ids,
                      const std::vector<std::vector<int32_t>>& emitted,
                      const std::vector<bool>& finished_flags) {
  const int32_t n = static_cast<int32_t>(ids.size());
  std::vector<int32_t> acc(n, 0);
  std::vector<int32_t> off(n + 1, 0);
  std::vector<int32_t> flat;
  auto fin = std::make_unique<bool[]>(n);
  for (int32_t i = 0; i < n; ++i) {
    acc[i] = static_cast<int32_t>(emitted[i].size());
    off[i + 1] = off[i] + acc[i];
    flat.insert(flat.end(), emitted[i].begin(), emitted[i].end());
    fin[i] = finished_flags[i];
  }
  ModelOutput out;
  out.num_requests = n;
  out.req_ids = const_cast<uint64_t*>(ids.data());
  out.req_indices = nullptr;
  out.new_token_ids = flat.data();
  out.finished = fin.get();
  out.accepted_counts = acc.data();
  out.new_token_ids_offset = off.data();
  sched.update_from_output(out);
}

// =========================================================================
// 1. NgramSuffixProposer exact parity vs NgramProposer semantics
// =========================================================================

TEST(SpecProposerTest, ExactParityLongestRecencyTailAndMiss) {
  NgramProposerConfig cfg;
  cfg.max_num_seqs = 8;
  cfg.min_ngram = 1;
  cfg.max_ngram = 4;
  cfg.max_spec_tokens = 4;
  cfg.slot_table_entries = 1024;
  NgramSuffixProposer proposer(cfg);

  int32_t out[8] = {};

  // Case 1: Longest n-gram preferred over shorter n-gram.
  // [10, 20, 30, 40, 100, 101, 102, 103,  20, 30, 40, 200, 201,  10, 20, 30, 40]
  // 4-gram (10,20,30,40) continues with [100,101,102,103];
  // 3-gram (20,30,40) appears more recently and continues with [200,201].
  // Longest n=4 MUST win.
  std::vector<int32_t> seq1 = {10, 20, 30, 40, 100, 101, 102, 103,
                               20, 30, 40, 200, 201, 10, 20, 30, 40};
  int32_t k = proposer.propose(0, /*req_id=*/1, seq1, /*k_budget=*/4, out);
  auto ref = reference_suffix_match(seq1, 1, 4, 4);
  ASSERT_EQ(k, static_cast<int32_t>(ref.size()));
  EXPECT_EQ(std::vector<int32_t>(out, out + k),
            (std::vector<int32_t>{100, 101, 102, 103}));

  // Case 2: Most recent occurrence wins for the same n-gram length.
  std::vector<int32_t> seq2 = {7, 8, 9, 11, 12, 13, 14,
                               7, 8, 9, 21, 22, 23, 24,
                               7, 8, 9};
  k = proposer.propose(1, /*req_id=*/2, seq2, 4, out);
  ref = reference_suffix_match(seq2, 1, 4, 4);
  ASSERT_EQ(k, 4);
  EXPECT_EQ(std::vector<int32_t>(out, out + k), ref);
  EXPECT_EQ(std::vector<int32_t>(out, out + k),
            (std::vector<int32_t>{21, 22, 23, 24}));

  // Case 3: Tail truncation — only 2 real continuation tokens exist after match,
  // even though k_budget == 4. Must emit k_row == 2 (NO fake/repeated padding).
  std::vector<int32_t> seq3 = {1, 2, 3, 40, 41, 2, 3};
  // Suffix (2, 3) matches at end_pos = 2; avail = L - 1 - 2 = 7 - 1 - 2 = 4?
  // Wait: tokens after pos 2 are [40, 41, 2, 3], length 4! Let's make avail == 2:
  // [9, 5, 6, 77, 5, 6]: L=6, suffix (5,6) matches at end_pos=2 -> avail = 6 - 1 - 2 = 3.
  // For avail == 2 with n=2: [5, 6, 5, 6] -> L=4, match at end_pos=1 -> avail = 4-1-1 = 2 ([5, 6]).
  // For avail == 1 with n=1: [9, 9] -> L=2, match at end_pos=0 -> avail = 1 ([9]).
  std::vector<int32_t> seq3_avail2 = {5, 6, 5, 6};
  std::fill(std::begin(out), std::end(out), -99);
  k = proposer.propose(2, /*req_id=*/3, seq3_avail2, 4, out);
  ref = reference_suffix_match(seq3_avail2, 1, 4, 4);
  ASSERT_EQ(k, 2);
  EXPECT_EQ(std::vector<int32_t>(out, out + k), ref);
  EXPECT_EQ(out[2], -99);  // untouched past k_row

  // Case 4: Strict miss -> returns 0 (plain 1-token decode, never repeats last token).
  std::vector<int32_t> seq4 = {10, 11, 12, 13, 14, 15, 16};
  std::fill(std::begin(out), std::end(out), -77);
  k = proposer.propose(3, /*req_id=*/4, seq4, 4, out);
  EXPECT_EQ(k, 0);
  EXPECT_EQ(out[0], -77);

  // Case 5: Randomized fuzz parity against O(L) reference scanner (large table,
  // zero eviction) across growing histories (verifies incremental ingestion).
  NgramProposerConfig fuzz_cfg;
  fuzz_cfg.max_num_seqs = 2;
  fuzz_cfg.min_ngram = 2;
  fuzz_cfg.max_ngram = 4;
  fuzz_cfg.max_spec_tokens = 4;
  fuzz_cfg.slot_table_entries = 4096;
  NgramSuffixProposer fuzz_proposer(fuzz_cfg);

  uint64_t rng = 0x123456789ABCDEF0ULL;
  auto next_tok = [&]() -> int32_t {
    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    // Small vocab (12) so 2..4-grams hit often, mixed with unique spikes.
    return static_cast<int32_t>((rng >> 33) % 12);
  };
  std::vector<int32_t> hist;
  for (int step = 0; step < 300; ++step) {
    hist.push_back(next_tok());
    const int32_t budget = 1 + (step % 4);
    const int32_t got_k =
        fuzz_proposer.propose(0, /*req_id=*/42, hist, budget, out);
    const auto expected = reference_suffix_match(hist, 2, 4, budget);
    ASSERT_EQ(got_k, static_cast<int32_t>(expected.size())) << "step=" << step;
    EXPECT_EQ(std::vector<int32_t>(out, out + got_k), expected) << "step=" << step;
  }
}

// =========================================================================
// 2. Forced hash-collision rejection via exact std::memcmp
// =========================================================================

TEST(SpecProposerTest, ForcedHashCollisionRejectedByExactMemcmp) {
  NgramProposerConfig cfg;
  cfg.max_num_seqs = 4;
  cfg.min_ngram = 2;
  cfg.max_ngram = 3;
  cfg.max_spec_tokens = 4;
  cfg.slot_table_entries = 256;
  NgramSuffixProposer proposer(cfg);

  int32_t out[4] = {};

  // Scenario A: Full 64-bit hash collision on EVERY n-gram (same bucket AND
  // same 32-bit tag). Distinct tokens must return k = 0 (zero false matches).
  proposer.set_hash_override_for_test(
      [](const int32_t*, int32_t) -> uint64_t { return 0xDEADBEEF12345678ULL; });
  std::vector<int32_t> no_match = {100, 101, 102, 103, 104, 105, 106, 107};
  const int32_t k0 = proposer.propose(0, /*req_id=*/1, no_match, 4, out);
  EXPECT_EQ(k0, 0);
  EXPECT_GT(proposer.stats().hash_collisions_rejected, 0);

  // Scenario B: Forced 64-bit collision on 3-grams, genuine match on 2-gram.
  // The 3-gram probe hits a colliding tag, rejects it via exact memcmp, and
  // falls through cleanly to the genuine 2-gram (50, 51) -> [88, 89, 50, 51].
  const int64_t rej_before = proposer.stats().hash_collisions_rejected;
  proposer.set_hash_override_for_test(
      [](const int32_t* ng, int32_t n) -> uint64_t {
        if (n == 3)
          return 0xCAFEBABE00000007ULL;
        return NgramSuffixProposer::hash_ngram_primary(ng, n);
      });
  std::vector<int32_t> fallthrough = {50, 51, 88, 89, 50, 51};
  const int32_t k1 = proposer.propose(1, /*req_id=*/2, fallthrough, 4, out);
  ASSERT_EQ(k1, 4);
  EXPECT_EQ(std::vector<int32_t>(out, out + k1),
            (std::vector<int32_t>{88, 89, 50, 51}));
  EXPECT_GT(proposer.stats().hash_collisions_rejected, rej_before);

  // Scenario C: Forced bucket collision (distinct 2-grams and 3-grams collide
  // on bucket 5 with distinct upper tags within the kMaxProbe=4 window) —
  // genuine match coexists with colliders and returns exact continuation.
  proposer.set_hash_override_for_test(
      [](const int32_t* ng, int32_t n) -> uint64_t {
        const uint64_t h = NgramSuffixProposer::hash_ngram_primary(ng, n);
        return (h & 0xFFFFFFFF00000000ULL) | 0x5ULL;
      });
  // Only 3 distinct n-grams ingested before suffix (11,22) at end_pos 4:
  // end_pos=1: (11,22); end_pos=2: (22,33),(11,22,33); end_pos=3: (33,11),(22,33,11) -> 5 > 4.
  // Use a 4-token sequence {11, 22, 33, 11, 22} with min=2, max=2 (only 3
  // ingested 2-grams: (11,22), (22,33), (33,11) — all fit in bucket 5's 4-slot
  // probe window alongside each other!).
  NgramProposerConfig cfg_c = cfg;
  cfg_c.min_ngram = 2;
  cfg_c.max_ngram = 2;
  NgramSuffixProposer proposer_c(cfg_c);
  proposer_c.set_hash_override_for_test(
      [](const int32_t* ng, int32_t n) -> uint64_t {
        const uint64_t h = NgramSuffixProposer::hash_ngram_primary(ng, n);
        return (h & 0xFFFFFFFF00000000ULL) | 0x5ULL;
      });
  std::vector<int32_t> bucket_coll = {11, 22, 33, 11, 22};
  const int32_t k2 = proposer_c.propose(2, /*req_id=*/3, bucket_coll, 3, out);
  ASSERT_EQ(k2, 3);
  EXPECT_EQ(std::vector<int32_t>(out, out + k2),
            (std::vector<int32_t>{33, 11, 22}));
}

// =========================================================================
// 3. Tenant extra_key isolation on SharedNgramPool (direct & via SchedulerCore)
// =========================================================================

TEST(SpecProposerTest, SharedPoolTenantIsolationDirect) {
  SharedNgramPool pool(256);
  ASSERT_TRUE(pool.enabled());

  const int32_t drafts_a[4] = {10, 20, 30, 40};
  const int32_t drafts_b[4] = {91, 92, 93, 94};
  const uint64_t h1 = 0x1122334455667788ULL;
  const uint64_t h2 = 0x99AABBCCDDEEFF00ULL;

  // Insert for tenant A (0xAAA, 0xBBB) and tenant B (0xAAA, 0xCCC — differs
  // ONLY in extra_key_hi!).
  pool.insert(0xAAAULL, 0xBBBULL, h1, h2, 3, drafts_a, 4);
  pool.insert(0xAAAULL, 0xCCCULL, h1, h2, 3, drafts_b, 4);

  int32_t out[4] = {};
  // Tenant A gets A's drafts.
  ASSERT_EQ(pool.lookup(0xAAAULL, 0xBBBULL, h1, h2, 3, 4, out), 4);
  EXPECT_EQ(std::vector<int32_t>(out, out + 4),
            (std::vector<int32_t>{10, 20, 30, 40}));

  // Tenant B gets B's drafts.
  ASSERT_EQ(pool.lookup(0xAAAULL, 0xCCCULL, h1, h2, 3, 4, out), 4);
  EXPECT_EQ(std::vector<int32_t>(out, out + 4),
            (std::vector<int32_t>{91, 92, 93, 94}));

  // Tenant C (different lo) and default tenant (0, 0) MUST miss.
  EXPECT_EQ(pool.lookup(0xDDDULL, 0xBBBULL, h1, h2, 3, 4, out), 0);
  EXPECT_EQ(pool.lookup(0ULL, 0ULL, h1, h2, 3, 4, out), 0);
}

TEST(SpecProposerTest, SharedPoolTenantIsolationEndToEndInScheduler) {
  BlockManager bm(/*num_blocks=*/64, /*block_size=*/16, /*max_num_seqs=*/8,
                  /*enable_caching=*/false);
  SchedulerCore sched(bm, /*max_batched_tokens=*/512, /*max_num_seqs=*/8,
                      /*block_size=*/16, /*enable_caching=*/false);

  NgramProposerConfig cfg;
  cfg.max_num_seqs = 8;
  cfg.min_ngram = 3;
  cfg.max_ngram = 4;
  cfg.max_spec_tokens = 3;
  cfg.shared_pool_enabled = true;
  cfg.shared_pool_entries = 1024;
  cfg.governor_enabled = false;
  sched.enable_ngram_proposer(cfg);

  // Tenant A request 1 establishes pattern [100, 101, 102] -> [201, 202, 203].
  std::vector<int32_t> p1 = {100, 101, 102, 201, 202, 203};
  sched.add_request(/*req_id=*/1, p1.data(), static_cast<int32_t>(p1.size()),
                    /*max_output_tokens=*/2, TaskType::GENERATE, nullptr,
                    /*num_spec_tokens=*/3, /*extra_key_lo=*/0x1111ULL,
                    /*extra_key_hi=*/0x2222ULL);
  const auto& s1 = sched.schedule();
  ASSERT_EQ(s1.num_scheduled, 1);
  // Fold 1 token and finish req 1 so its prompt + output are published to Tenant A's shared pool.
  fold_step_ragged(sched, {1}, {{204}}, {true});
  sched.drain_finished();

  // Tenant A request 2 arrives with prompt [500, 501, 100, 101] and emits 102
  // on prefill -> suffix is [100, 101, 102], NOT in its own history, so ONLY
  // Tenant A's shared pool can hit!
  std::vector<int32_t> p2 = {500, 501, 100, 101};
  sched.add_request(/*req_id=*/2, p2.data(), static_cast<int32_t>(p2.size()),
                    /*max_output_tokens=*/8, TaskType::GENERATE, nullptr,
                    /*num_spec_tokens=*/3, /*extra_key_lo=*/0x1111ULL,
                    /*extra_key_hi=*/0x2222ULL);
  // Tenant B request 3 arrives with the EXACT SAME tokens under a different tenant key.
  sched.add_request(/*req_id=*/3, p2.data(), static_cast<int32_t>(p2.size()),
                    /*max_output_tokens=*/8, TaskType::GENERATE, nullptr,
                    /*num_spec_tokens=*/3, /*extra_key_lo=*/0x9999ULL,
                    /*extra_key_hi=*/0x8888ULL);

  // Step 1: prefill req 2 and req 3; both emit 102 so suffix becomes [100, 101, 102].
  const auto& s2 = sched.schedule();
  ASSERT_EQ(s2.num_scheduled, 2);
  fold_step_ragged(sched, {2, 3}, {{102}, {102}}, {false, false});

  // Step 2: decode. Req 2 (Tenant A) hits shared pool with [201, 202, 203];
  // Req 3 (Tenant B) MUST miss (spec_k == 0).
  const auto& s3 = sched.schedule();
  ASSERT_EQ(s3.num_scheduled, 2);
  int32_t k_tenant_a = -1, k_tenant_b = -1;
  std::vector<int32_t> drafts_tenant_a;
  for (int32_t i = 0; i < s3.num_scheduled; ++i) {
    if (s3.req_ids[i] == 2) {
      k_tenant_a = s3.spec_k[i];
      const int32_t* d =
          s3.spec_draft_tokens.data() + i * s3.spec_draft_stride;
      drafts_tenant_a.assign(d, d + k_tenant_a);
    } else if (s3.req_ids[i] == 3) {
      k_tenant_b = s3.spec_k[i];
    }
  }
  EXPECT_EQ(k_tenant_a, 3);
  EXPECT_EQ(drafts_tenant_a, (std::vector<int32_t>{201, 202, 203}));
  EXPECT_EQ(k_tenant_b, 0);
  EXPECT_GE(sched.spec_proposer()->stats().shared_hits, 1);
}

// =========================================================================
// 4. Incremental ingest + ragged fold + preemption + abort + slot reuse
// =========================================================================

TEST(SpecProposerTest, SchedulerLifecycleFoldPreemptAbortAndSlotReuse) {
  // Small block pool (6 blocks x 16 = 96 tokens) to trigger preemption cleanly.
  BlockManager bm(/*num_blocks=*/6, /*block_size=*/16, /*max_num_seqs=*/2,
                  /*enable_caching=*/false);
  SchedulerCore sched(bm, /*max_batched_tokens=*/128, /*max_num_seqs=*/2,
                      /*block_size=*/16, /*enable_caching=*/false);

  NgramProposerConfig cfg;
  cfg.max_num_seqs = 2;
  cfg.min_ngram = 2;
  cfg.max_ngram = 3;
  cfg.max_spec_tokens = 3;
  cfg.governor_enabled = false;
  sched.enable_ngram_proposer(cfg);

  // Req 1 has repeating pattern [10, 11, 12, 13, 14, 15, 10, 11] (ends with 10,11).
  std::vector<int32_t> p1 = {10, 11, 12, 13, 14, 15, 10, 11};
  sched.add_request(1, p1.data(), static_cast<int32_t>(p1.size()), 32,
                    TaskType::GENERATE, nullptr, 3);
  // Req 2 has unique tokens (will miss -> spec_k = 0).
  std::vector<int32_t> p2 = {200, 201, 202, 203, 204, 205, 206, 207};
  sched.add_request(2, p2.data(), static_cast<int32_t>(p2.size()), 32,
                    TaskType::GENERATE, nullptr, 3);

  // Prefill both: neither drafts during prefill.
  {
    const auto& s = sched.schedule();
    ASSERT_EQ(s.num_scheduled, 2);
    EXPECT_EQ(s.spec_k[0], 0);
    EXPECT_EQ(s.spec_k[1], 0);
    // Req 1 emits 12 (history now ends with 10,11,12 -> continuation 13,14,15).
    // Req 2 emits 208 (unique -> miss).
    fold_step_ragged(sched, {1, 2}, {{12}, {208}}, {false, false});
  }

  // Decode step: Req 1 hits with k=3 ([13, 14, 15]); Req 2 misses with k=0!
  {
    const auto& s = sched.schedule();
    ASSERT_EQ(s.num_scheduled, 2);
    for (int32_t i = 0; i < s.num_scheduled; ++i) {
      if (s.req_ids[i] == 1) {
        EXPECT_EQ(s.spec_k[i], 3);
        EXPECT_EQ(s.num_scheduled_tokens[i], 4);
        EXPECT_FALSE(s.is_prefill[i]);
        const int32_t* d = s.spec_draft_tokens.data() + i * s.spec_draft_stride;
        EXPECT_EQ(std::vector<int32_t>(d, d + 3),
                  (std::vector<int32_t>{13, 14, 15}));
      } else {
        EXPECT_EQ(s.spec_k[i], 0);
        EXPECT_EQ(s.num_scheduled_tokens[i], 1);
        EXPECT_FALSE(s.is_prefill[i]);
      }
    }
    // Partial accept on Req 1: accepts 13, 14 then recovers 10 -> 3 tokens folded.
    // Req 2 emits 209.
    fold_step_ragged(sched, {1, 2}, {{13, 14, 10}, {209}}, {false, false});
  }

  // Abort Req 1 and verify slot is freed and reused cleanly by Req 3 with
  // completely disjoint tokens (must NEVER see Req 1's [10, 11, 12] table!).
  const int32_t slot_before = sched.get_request(1).spec_slot;
  ASSERT_GE(slot_before, 0);
  sched.abort_request(1);

  // Req 3 starts with [900, 901, 10, 11] and emits 12 on prefill -> suffix
  // [10, 11, 12] existed in Req 1 (same slot_before) but NOT in Req 3!
  std::vector<int32_t> p3 = {900, 901, 10, 11};
  sched.add_request(3, p3.data(), static_cast<int32_t>(p3.size()), 32,
                    TaskType::GENERATE, nullptr, 3);
  {
    const auto& s = sched.schedule();
    ASSERT_EQ(s.num_scheduled, 2);
    // Req 3 must have taken the freed spec_slot.
    EXPECT_EQ(sched.get_request(3).spec_slot, slot_before);
    fold_step_ragged(sched, {2, 3}, {{210}, {12}}, {false, false});
  }
  {
    const auto& s = sched.schedule();
    ASSERT_EQ(s.num_scheduled, 2);
    for (int32_t i = 0; i < s.num_scheduled; ++i) {
      if (s.req_ids[i] == 3) {
        // Must be a MISS (spec_k == 0): Req 1's table was cleanly reset!
        EXPECT_EQ(s.spec_k[i], 0);
      }
    }
    fold_step_ragged(sched, {2, 3}, {{211}, {999}}, {false, false});
  }

  // Now force a preemption of Req 3 by growing Req 2 until pool runs dry.
  // Free blocks currently: 6 - 1 (req 2) - 1 (req 3) = 4 blocks = 64 tokens.
  // Append enough tokens to Req 2 so it needs all 6 blocks -> preempts Req 3.
  sched.abort_request(2);
  sched.abort_request(3);

  // Fill 4 blocks with Req 4 (64 tokens) and 2 blocks with Req 5 (17 tokens),
  // so after prefill folds 1 token, Req 4 hits pos 64 (needs block 5) and
  // preempts Req 5!
  std::vector<int32_t> p4(64, 7);
  for (int i = 0; i < 64; ++i) p4[i] = 1000 + i;
  std::vector<int32_t> p5 = {40, 41, 42, 43, 44, 40, 41, 42, 43, 44,
                             40, 41, 42, 43, 44, 40, 41};  // 17 tokens -> 2 blocks
  sched.add_request(4, p4.data(), static_cast<int32_t>(p4.size()), 32,
                    TaskType::GENERATE, nullptr, 3);
  sched.add_request(5, p5.data(), static_cast<int32_t>(p5.size()), 32,
                    TaskType::GENERATE, nullptr, 3);
  // Prefill both (4 blocks + 2 blocks = 6 blocks total — pool full!).
  {
    const auto& s = sched.schedule();
    ASSERT_EQ(s.num_scheduled, 2);
    fold_step_ragged(sched, {4, 5}, {{2000}, {42}}, {false, false});
  }
  // Next decode: Req 4 needs its 5th block (pos 64) -> preempts Req 5!
  {
    const auto& s = sched.schedule();
    EXPECT_GE(s.num_preempted, 1);
    EXPECT_EQ(sched.get_request(5).status, RequestState::WAITING);
    EXPECT_EQ(sched.get_request(5).spec_slot, -1);
    // Finish Req 4 to free blocks so Req 5 re-admits and resumes cleanly.
    fold_step_ragged(sched, {4}, {{2001}}, {true});
    sched.drain_finished();
  }
  // Req 5 re-admits: Step A replays its 17 prompt tokens (spec_k == 0,
  // emits_token == 0 because num_computed 17 < resume_target 18).
  {
    const auto& s = sched.schedule();
    ASSERT_EQ(s.num_scheduled, 1);
    EXPECT_EQ(s.req_ids[0], 5u);
    EXPECT_EQ(s.spec_k[0], 0);
    EXPECT_EQ(s.emits_token[0], 0);
    EXPECT_GE(sched.get_request(5).spec_slot, 0);
    fold_step_ragged(sched, {5}, {{999}}, {false});
  }
  // Step B replays its 1 previously generated token (42), reaching
  // resume_target == 18 (still spec_k == 0, emits_token == 1), and emits 43.
  {
    const auto& s = sched.schedule();
    ASSERT_EQ(s.num_scheduled, 1);
    EXPECT_EQ(s.req_ids[0], 5u);
    EXPECT_EQ(s.spec_k[0], 0);
    EXPECT_EQ(s.emits_token[0], 1);
    fold_step_ragged(sched, {5}, {{43}}, {false});
  }
  // Step C: generating past resume_target! History ends with [40, 41, 42, 43],
  // which matches earlier [40, 41, 42, 43] -> drafts [44, 40, 41]!
  {
    const auto& s = sched.schedule();
    ASSERT_EQ(s.num_scheduled, 1);
    EXPECT_EQ(s.req_ids[0], 5u);
    EXPECT_EQ(s.spec_k[0], 3);
    const int32_t* d = s.spec_draft_tokens.data();
    EXPECT_EQ(std::vector<int32_t>(d, d + 3), (std::vector<int32_t>{44, 40, 41}));
  }
}

// =========================================================================
// 5. End-to-end EngineCore + BatchAssembler zero-Python draft injection
//    (and bit-identical 0-fill when disabled)
// =========================================================================

TEST(SpecProposerTest, EngineCoreAndBatchAssemblerZeroPythonDraftInjection) {
  EngineCore engine(/*num_blocks=*/64, /*block_size=*/16, /*max_num_seqs=*/8,
                    /*max_num_tokens=*/512, /*max_blocks_per_seq=*/16,
                    /*vocab_size=*/0, /*enable_caching=*/false);
  engine.enable_ngram_proposer(/*min_ngram=*/2, /*max_ngram=*/4,
                               /*max_spec_tokens=*/4,
                               /*slot_table_entries=*/1024,
                               /*shared_pool_enabled=*/false,
                               /*shared_pool_entries=*/0,
                               /*governor_enabled=*/false);
  ASSERT_TRUE(engine.ngram_proposer_enabled());

  // Req 1: repeating pattern -> will hit with drafts [31, 32, 33, 34].
  std::vector<int32_t> p1 = {10, 20, 30, 31, 32, 33, 34, 10, 20};
  // Req 2: unique tokens -> will miss -> spec_k == 0 (1-token decode).
  std::vector<int32_t> p2 = {500, 501, 502, 503, 504, 505};
  engine.add_request_raw(1, p1.data(), static_cast<int32_t>(p1.size()), 16,
                         TaskType::GENERATE, nullptr, /*num_spec_tokens=*/4);
  engine.add_request_raw(2, p2.data(), static_cast<int32_t>(p2.size()), 16,
                         TaskType::GENERATE, nullptr, /*num_spec_tokens=*/4);

  BatchAssembler::AssembledBatch batch{};
  std::vector<FinishedRequestInfo> fin_info;
  // Step 1: prefill both.
  engine.step_raw(0, nullptr, nullptr, nullptr, nullptr, batch, fin_info);
  ASSERT_EQ(batch.num_reqs, 2);
  EXPECT_EQ(batch.num_prefills, 2);
  EXPECT_EQ(batch.num_decodes, 0);

  // Step 2: fold first tokens (Req 1 -> 30 completing suffix [10,20,30];
  // Req 2 -> 506 unique) and assemble next batch directly.
  uint64_t prev_ids[2] = {1, 2};
  int32_t prev_toks[2] = {30, 506};
  bool prev_fin[2] = {false, false};
  int32_t prev_acc[2] = {1, 1};
  int32_t prev_off[3] = {0, 1, 2};
  engine.step_raw(2, prev_ids, prev_toks, prev_fin, nullptr, batch, fin_info,
                  prev_acc, prev_off);

  ASSERT_EQ(batch.num_reqs, 2);
  EXPECT_EQ(batch.num_prefills, 0);
  EXPECT_EQ(batch.num_decodes, 2);
  EXPECT_EQ(batch.num_spec_rows, 1);

  // BatchAssembler reorders: 1-token decode (Req 2, spec_k == 0) at row 0,
  // verify row (Req 1, spec_k == 4) at row 1!
  EXPECT_EQ(batch.req_ids[0], 2u);
  EXPECT_EQ(batch.spec_k[0], 0);
  EXPECT_EQ(batch.query_start_loc[1] - batch.query_start_loc[0], 1);
  EXPECT_EQ(batch.token_ids[batch.query_start_loc[0]], 506);

  EXPECT_EQ(batch.req_ids[1], 1u);
  EXPECT_EQ(batch.spec_k[1], 4);
  const int32_t lo = batch.query_start_loc[1];
  const int32_t hi = batch.query_start_loc[2];
  ASSERT_EQ(hi - lo, 5);
  // Confirmed token + 4 C++-injected drafts directly in pinned S.token_ids!
  EXPECT_EQ(batch.token_ids[lo + 0], 30);
  EXPECT_EQ(batch.token_ids[lo + 1], 31);
  EXPECT_EQ(batch.token_ids[lo + 2], 32);
  EXPECT_EQ(batch.token_ids[lo + 3], 33);
  EXPECT_EQ(batch.token_ids[lo + 4], 34);

  const auto pstats = engine.spec_proposer_stats();
  EXPECT_EQ(pstats.proposals, 2);
  EXPECT_EQ(pstats.slot_hits, 1);
  EXPECT_EQ(pstats.misses, 1);
  EXPECT_EQ(pstats.total_draft_tokens, 4);
}

TEST(SpecProposerTest, DisabledDefaultKeepsZeroFillBitIdentical) {
  EngineCore engine(/*num_blocks=*/32, /*block_size=*/16, /*max_num_seqs=*/4,
                    /*max_num_tokens=*/256, /*max_blocks_per_seq=*/8,
                    /*vocab_size=*/0, /*enable_caching=*/false);
  ASSERT_FALSE(engine.ngram_proposer_enabled());

  std::vector<int32_t> p1 = {10, 20, 30, 31, 32, 10, 20};
  engine.add_request_raw(1, p1.data(), static_cast<int32_t>(p1.size()), 16,
                         TaskType::GENERATE, nullptr, /*num_spec_tokens=*/3);

  BatchAssembler::AssembledBatch batch{};
  std::vector<FinishedRequestInfo> fin_info;
  engine.step_raw(0, nullptr, nullptr, nullptr, nullptr, batch, fin_info);

  uint64_t prev_ids[1] = {1};
  int32_t prev_toks[1] = {30};
  bool prev_fin[1] = {false};
  int32_t prev_acc[1] = {1};
  int32_t prev_off[2] = {0, 1};
  engine.step_raw(1, prev_ids, prev_toks, prev_fin, nullptr, batch, fin_info,
                  prev_acc, prev_off);

  ASSERT_EQ(batch.num_reqs, 1);
  EXPECT_EQ(batch.spec_k[0], 3);
  const int32_t lo = batch.query_start_loc[0];
  const int32_t hi = batch.query_start_loc[1];
  ASSERT_EQ(hi - lo, 4);
  EXPECT_EQ(batch.token_ids[lo + 0], 30);
  // Disabled default: draft slots stay zero-filled for external/MTP proposers.
  EXPECT_EQ(batch.token_ids[lo + 1], 0);
  EXPECT_EQ(batch.token_ids[lo + 2], 0);
  EXPECT_EQ(batch.token_ids[lo + 3], 0);
}

// =========================================================================
// 6. SpecBudgetGovernor: low acceptance, high batch, WLS fit, re-probe recovery
// =========================================================================

TEST(SpecBudgetGovernorTest, DisablesOnLowAcceptanceAndRecoversOnReprobe) {
  SpecBudgetGovernor::Config cfg;
  cfg.reprobe_interval_steps = 8;
  SpecBudgetGovernor gov(/*k_max=*/4, cfg);

  // Initially optimistic (init_alpha = 0.50) at small batch B = 1 -> drafts!
  EXPECT_GT(gov.choose_k(/*batch_size=*/1), 0);

  // Feed 30 steps of near-zero acceptance (0/8 accepted at all positions).
  const int32_t drafted[4] = {8, 8, 8, 8};
  const int32_t zero_acc[4] = {0, 0, 0, 0};
  for (int s = 0; s < 30; ++s) {
    gov.observe_accepts(drafted, zero_acc, 4);
  }

  // Must disable drafting (choose_k == 0) while alpha stays near zero.
  const int32_t k_disabled = gov.choose_k(/*batch_size=*/4);
  EXPECT_EQ(k_disabled, 0);
  EXPECT_TRUE(gov.stats().disabled);

  // Advance until periodic re-probe fires (reprobe_interval_steps = 8).
  bool saw_reprobe = false;
  for (int step = 0; step < 16; ++step) {
    const int32_t k = gov.choose_k(/*batch_size=*/4);
    if (k > 0) {
      saw_reprobe = true;
      // Acceptance suddenly rises (100% accepted on re-probe!).
      const int32_t probe_d[4] = {4, 0, 0, 0};
      const int32_t probe_a[4] = {4, 0, 0, 0};
      gov.observe_accepts(probe_d, probe_a, 4);
      break;
    }
  }
  ASSERT_TRUE(saw_reprobe);
  EXPECT_GE(gov.stats().reprobe_count, 1);

  // After a successful re-probe, governor recovers immediately to k >= 1!
  const int32_t k_recovered = gov.choose_k(/*batch_size=*/4);
  EXPECT_GT(k_recovered, 0);
  EXPECT_FALSE(gov.stats().disabled);
}

TEST(SpecBudgetGovernorTest, AdaptsToHighBatchAndMeasuredStepTimeSlope) {
  SpecBudgetGovernor gov(/*k_max=*/4);

  // Moderate acceptance: alpha ~ 0.35 at pos 0, decaying across positions.
  const int32_t drafted[4] = {10, 10, 10, 10};
  const int32_t mod_acc[4] = {4, 2, 1, 0};
  for (int s = 0; s < 20; ++s) {
    gov.observe_accepts(drafted, mod_acc, 4);
  }

  // Pre-calibration: small batch B=1 drafts, large compute-bound batch B=128
  // disables because T_rel(B, B+B*k) grows steeply relative to E[tokens(k)].
  EXPECT_GT(gov.choose_k(/*batch_size=*/1), 0);
  EXPECT_EQ(gov.choose_k(/*batch_size=*/128), 0);

  // Now feed online measured step times representing a strongly compute-bound
  // regime: T(B, Q) = 1.0 + 0.50 * Q ms (every extra query token costs +50% of
  // fixed overhead!).
  for (int s = 0; s < 12; ++s) {
    gov.observe_step_time(8, 8, 1.0 + 0.50 * 8.0);
    gov.observe_step_time(8, 32, 1.0 + 0.50 * 32.0);
  }
  const auto st_compute = gov.stats();
  EXPECT_TRUE(st_compute.time_model_ready);
  EXPECT_NEAR(st_compute.time_a, 1.0, 0.15);
  EXPECT_NEAR(st_compute.time_b, 0.50, 0.05);
  // With steep slope b=0.50 and alpha_0=0.4, at B=8:
  // plain: 1 / (1 + 4) = 0.20 tok/ms; k=1: 1.4 / (1 + 8) = 0.155 tok/ms -> k=0!
  EXPECT_EQ(gov.choose_k(/*batch_size=*/8), 0);

  // Contrast with a memory-bandwidth-bound model: T(B, Q) = 10.0 + 0.02 * Q ms.
  SpecBudgetGovernor gov_bw(/*k_max=*/4);
  for (int s = 0; s < 20; ++s)
    gov_bw.observe_accepts(drafted, mod_acc, 4);
  for (int s = 0; s < 12; ++s) {
    gov_bw.observe_step_time(8, 8, 10.0 + 0.02 * 8.0);
    gov_bw.observe_step_time(8, 32, 10.0 + 0.02 * 32.0);
  }
  EXPECT_TRUE(gov_bw.stats().time_model_ready);
  // Nearly flat step time -> drafting k >= 2 easily beats plain decode!
  EXPECT_GE(gov_bw.choose_k(/*batch_size=*/8), 2);
}

TEST(SpecProposerTest, ServeLoopFeedsGovernorAcceptsAndStepTime) {
  server::ServeConfig cfg;
  cfg.num_blocks = 32;
  cfg.block_size = 16;
  cfg.max_num_seqs = 4;
  cfg.max_num_tokens = 256;
  cfg.max_blocks_per_seq = 8;
  cfg.enable_caching = false;
  cfg.num_spec_tokens = 4;

  // Stub forward: returns exact drafts (accepting every C++-proposed draft)
  // on verify rows, and returns 30 on prefill so prompt [10,20,30,31,32,33,34,10,20]
  // triggers a 4-token draft hit on the next step.
  int saw_verify_steps = 0;
  server::ForwardSampleFn fwd = [&](const BatchAssembler::AssembledBatch& b,
                                    const server::ServerSamplingParams&,
                                    const std::vector<std::vector<int32_t>>*,
                                    const server::RowSampling*,
                                    uint64_t* out_ids, int32_t* out_toks,
                                    bool* out_fin, int32_t* out_acc,
                                    int32_t* out_new_ids,
                                    int32_t* out_new_off) -> int32_t {
    int32_t cursor = 0;
    if (out_new_off) out_new_off[0] = 0;
    for (int32_t i = 0; i < b.num_reqs; ++i) {
      out_ids[i] = b.req_ids[i];
      out_fin[i] = false;
      const int32_t k = b.spec_k ? b.spec_k[i] : 0;
      const int32_t lo = b.query_start_loc[i];
      if (k > 0) {
        ++saw_verify_steps;
        // Echo all k C++-proposed draft tokens + bonus token 35!
        for (int32_t j = 0; j < k; ++j)
          out_new_ids[cursor++] = b.token_ids[lo + 1 + j];
        out_new_ids[cursor++] = 35;
        out_acc[i] = k + 1;
        out_toks[i] = b.token_ids[lo + 1];
      } else {
        out_new_ids[cursor++] = 30;
        out_acc[i] = 1;
        out_toks[i] = 30;
      }
      if (out_new_off) out_new_off[i + 1] = cursor;
    }
    return b.num_reqs;
  };
  server::DecodeFn dec = [](const std::vector<int32_t>& ids) {
    return std::string(ids.size(), 'x');
  };

  server::ServeLoop loop(cfg, fwd, dec);
  loop.enable_ngram_proposer(/*min_ngram=*/2, /*max_ngram=*/4,
                             /*max_spec_tokens=*/4);
  ASSERT_TRUE(loop.ngram_proposer_enabled());
  loop.open_for_test();

  auto sink = std::make_shared<server::CollectingSink>();
  server::ServerSamplingParams sp;
  sp.temperature = 0.0f;  // greedy admission (Track C PR 1)
  sp.max_new_tokens = 12;
  std::vector<int32_t> prompt = {10, 20, 30, 31, 32, 33, 34, 10, 20};
  auto sub = loop.submit(prompt, sp, sink);
  ASSERT_TRUE(sub.accepted);

  loop.run_until_drained_for_test(/*max_steps=*/16);
  EXPECT_GE(saw_verify_steps, 1);

  const auto pstats = loop.spec_proposer_stats();
  EXPECT_GE(pstats.slot_hits, 1);

  const auto gstats = loop.spec_governor_stats();
  EXPECT_GE(gstats.total_verify_rows, 1);
  EXPECT_GE(gstats.time_samples, 1);
  // Acceptance on position 0 was 100%, so alpha[0] moved above init_alpha (0.50).
  ASSERT_FALSE(gstats.alpha.empty());
  EXPECT_GT(gstats.alpha[0], 0.50);
}

// =========================================================================
// 7. CPU speed test: L = 131,072, bs = 64 completes in < 5 ms
// =========================================================================

TEST(SpecProposerTest, CpuSpeed131072Batch64Under5Ms) {
  constexpr int32_t kBatchSize = 64;
  constexpr int32_t kSeqLen = 131072;
  constexpr int32_t kSpecK = 4;

  NgramProposerConfig cfg;
  cfg.max_num_seqs = kBatchSize;
  cfg.min_ngram = 1;
  cfg.max_ngram = 4;
  cfg.max_spec_tokens = kSpecK;
  cfg.slot_table_entries = 16384;
  cfg.shared_pool_enabled = false;
  NgramSuffixProposer proposer(cfg);

  // Build 64 realistic 131,072-token sequences (code-like repeating blocks +
  // diverse vocabulary) and perform one-time prefill ingest (mirroring
  // fold_rows_ after prefill).
  std::vector<std::vector<int32_t>> seqs(kBatchSize);
  for (int32_t b = 0; b < kBatchSize; ++b) {
    seqs[b].resize(kSeqLen);
    uint64_t s = 0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(b + 1);
    for (int32_t i = 0; i < kSeqLen; ++i) {
      if ((i & 255) < 64 && i >= 1024) {
        // Periodic copy blocks so both hits and misses occur in steady state.
        seqs[b][i] = seqs[b][i - 1024];
      } else {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        seqs[b][i] = static_cast<int32_t>((s * 2685821657736338717ULL) % 32768);
      }
    }
  }

  const auto t_ingest0 = std::chrono::steady_clock::now();
  for (int32_t b = 0; b < kBatchSize; ++b) {
    proposer.ingest_up_to(b, static_cast<uint64_t>(b + 1), seqs[b].data(),
                          kSeqLen - 1);
  }
  const auto t_ingest1 = std::chrono::steady_clock::now();
  const double cold_ingest_ms =
      std::chrono::duration<double, std::milli>(t_ingest1 - t_ingest0).count();

  // Measure steady-state decode steps at L = 131,072, bs = 64: each step
  // appends 1 newly generated token to every sequence, ingests incrementally,
  // and proposes up to K=4 drafts across all 64 slots.
  constexpr int kSteps = 50;
  std::vector<double> step_ms;
  step_ms.reserve(kSteps);
  int32_t out[kSpecK] = {};
  int64_t total_drafts = 0;

  for (int step = 0; step < kSteps; ++step) {
    for (int32_t b = 0; b < kBatchSize; ++b) {
      // Half the batch repeats an earlier 4-gram; half emits a fresh token.
      int32_t next_tok = (b & 1) ? seqs[b][kSeqLen - 1024 + step]
                                 : (50000 + b * 100 + step);
      seqs[b].push_back(next_tok);
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (int32_t b = 0; b < kBatchSize; ++b) {
      total_drafts += proposer.propose(
          b, static_cast<uint64_t>(b + 1), seqs[b].data(),
          static_cast<int32_t>(seqs[b].size()), kSpecK, out);
    }
    const auto t1 = std::chrono::steady_clock::now();
    step_ms.push_back(
        std::chrono::duration<double, std::milli>(t1 - t0).count());
  }

  std::vector<double> sorted = step_ms;
  std::sort(sorted.begin(), sorted.end());
  const double median_ms = sorted[sorted.size() / 2];
  const double max_ms = sorted.back();
  const double mean_ms =
      std::accumulate(step_ms.begin(), step_ms.end(), 0.0) / step_ms.size();

  std::printf(
      "[SpecProposerPerf] L=%d bs=%d K=%d: steady-state decode step "
      "median=%.4f ms mean=%.4f ms max=%.4f ms (cold 8.4M-tok prefill ingest=%.2f ms, "
      "drafts=%lld)\n",
      kSeqLen, kBatchSize, kSpecK, median_ms, mean_ms, max_ms, cold_ingest_ms,
      static_cast<long long>(total_drafts));
  std::fflush(stdout);

  EXPECT_GT(total_drafts, 0);
  EXPECT_LT(median_ms, 5.0);
  EXPECT_LT(max_ms, 5.0);
}

// =========================================================================
// 8. Independent audit regression tests (MEDIUM 1, MEDIUM 2, LOW b/c/d)
// =========================================================================

// MEDIUM 1: SharedNgramPool must NOT double-publish the prompt across prefill
// fold + subsequent decode step, and standalone publish_shared() before
// ingest_up_to() must not have slot_shared_upto_ clobbered.
TEST(SpecProposerTest, SharedPoolDoesNotDoublePublishAcrossPrefillAndDecode) {
  // Part A: End-to-end SchedulerCore prefill fold -> decode fold.
  BlockManager bm(/*num_blocks=*/64, /*block_size=*/16, /*max_num_seqs=*/4,
                  /*enable_caching=*/false);
  SchedulerCore sched(bm, /*max_batched_tokens=*/512, /*max_num_seqs=*/4,
                      /*block_size=*/16, /*enable_caching=*/false);

  NgramProposerConfig cfg;
  cfg.max_num_seqs = 4;
  cfg.min_ngram = 3;
  cfg.max_ngram = 4;
  cfg.max_spec_tokens = 3;
  cfg.shared_pool_enabled = true;
  cfg.shared_pool_entries = 4096;
  cfg.governor_enabled = false;
  sched.enable_ngram_proposer(cfg);

  // 100-token prompt (all unique tokens so decode emits 1 token on miss).
  std::vector<int32_t> prompt(100);
  std::iota(prompt.begin(), prompt.end(), 1000);
  sched.add_request(/*req_id=*/1, prompt.data(),
                    static_cast<int32_t>(prompt.size()),
                    /*max_output_tokens=*/16, TaskType::GENERATE, nullptr,
                    /*num_spec_tokens=*/3, /*extra_key_lo=*/0xABCDULL,
                    /*extra_key_hi=*/0x1234ULL);

  // Step 1: prefill -> fold 1st token (len = 101, end_excl = 100).
  {
    const auto& s = sched.schedule();
    ASSERT_EQ(s.num_scheduled, 1);
    fold_step_ragged(sched, {1}, {{2000}}, {false});
  }
  // Exact inserts for len=101, min_ngram=3, max_ngram=4:
  // p=2 has 1 n-gram (n=3), p=3..99 (97 positions) have 2 n-grams (n=3,4) -> 195.
  const int64_t inserts_after_prefill =
      sched.spec_proposer()->shared_pool().stats().inserts;
  EXPECT_EQ(inserts_after_prefill, 195);

  // Step 2: decode -> fold 2nd token (len = 102, end_excl = 101).
  // Must publish ONLY the tail [100 - max_spec_tokens .. 101) = 4 positions
  // x 2 n-grams = 8 inserts (NOT re-publishing O(L) = 197 inserts!).
  {
    const auto& s = sched.schedule();
    ASSERT_EQ(s.num_scheduled, 1);
    fold_step_ragged(sched, {1}, {{2001}}, {false});
  }
  const int64_t inserts_after_decode =
      sched.spec_proposer()->shared_pool().stats().inserts;
  EXPECT_EQ(inserts_after_decode - inserts_after_prefill, 8);

  // Part B: Direct standalone caller calling publish_shared() BEFORE ingest_up_to().
  NgramSuffixProposer direct(cfg);
  std::vector<int32_t> toks(101);
  std::iota(toks.begin(), toks.end(), 3000);
  direct.publish_shared(/*slot=*/0, /*req_id=*/77, 0x55ULL, 0x66ULL,
                        toks.data(), static_cast<int32_t>(toks.size()));
  const int64_t direct_first = direct.shared_pool().stats().inserts;
  EXPECT_EQ(direct_first, 195);

  // Subsequent ingest_up_to MUST NOT clobber slot_shared_upto_.
  direct.ingest_up_to(/*slot=*/0, /*req_id=*/77, toks.data(),
                      static_cast<int32_t>(toks.size()) - 1);

  // Re-publishing with the exact same length is a no-op (0 extra inserts).
  direct.publish_shared(/*slot=*/0, /*req_id=*/77, 0x55ULL, 0x66ULL,
                        toks.data(), static_cast<int32_t>(toks.size()));
  EXPECT_EQ(direct.shared_pool().stats().inserts, direct_first);

  // Appending 1 new token publishes ONLY the 4-position tail (8 inserts).
  toks.push_back(9999);
  direct.publish_shared(/*slot=*/0, /*req_id=*/77, 0x55ULL, 0x66ULL,
                        toks.data(), static_cast<int32_t>(toks.size()));
  EXPECT_EQ(direct.shared_pool().stats().inserts - direct_first, 8);
}

// MEDIUM 2: SpecBudgetGovernor::optimal_k_no_probe_ must scale both the
// numerator (expected_tokens) and denominator (extra_drafts) by hit_fraction.
TEST(SpecBudgetGovernorTest, LowHitFractionScalesNumeratorAndDenominator) {
  SpecBudgetGovernor::Config cfg;
  cfg.min_gain_margin = 0.01;
  cfg.reprobe_interval_steps = 1000;
  SpecBudgetGovernor gov_compute(/*k_max=*/4, cfg);

  // Drive alpha to [0.40, 0.0, 0.0, 0.0].
  const int32_t d[4] = {100, 100, 100, 100};
  const int32_t a[4] = {40, 0, 0, 0};
  for (int s = 0; s < 40; ++s)
    gov_compute.observe_accepts(d, a, 4);

  // Compute-bound time model: T(B, Q) = 1.0 + 1.0 * Q ms.
  // At B = 8, hit_fraction = 0.25:
  //   plain: Q = 8 -> T = 9.0 -> rate = 1.0 / 9.0 = 0.1111
  //   k = 1: extra_drafts = ceil(8 * 0.25 * 1) = 2 -> Q = 10 -> T = 11.0
  //   Scaled numerator: 1.0 + 0.25 * 0.40 = 1.10 -> rate = 1.10 / 11.0 = 0.1000 < 0.1111 -> k = 0!
  //   (Unscaled numerator 1.40 / 11.0 = 0.1273 would have falsely picked k = 1.)
  for (int s = 0; s < 12; ++s) {
    gov_compute.observe_step_time(8, 8, 1.0 + 1.0 * 8.0);
    gov_compute.observe_step_time(8, 16, 1.0 + 1.0 * 16.0);
  }
  ASSERT_TRUE(gov_compute.stats().time_model_ready);
  EXPECT_EQ(gov_compute.choose_k(/*num_decode_rows=*/8, /*hit_fraction=*/0.25), 0);

  // Contrast with a memory-bandwidth-bound regime: T(B, Q) = 10.0 + 0.02 * Q ms,
  // alpha = [0.60, 0.40, 0.0, 0.0]. Even at hit_fraction = 0.25:
  //   plain: 1.0 / 10.16 = 0.0984
  //   k = 2: (1 + 0.25 * (0.6 + 0.4)) / (10.0 + 0.02 * 12) = 1.25 / 10.24 = 0.1221 -> k = 2!
  SpecBudgetGovernor gov_bw(/*k_max=*/4, cfg);
  const int32_t a_bw[4] = {60, 40, 0, 0};
  for (int s = 0; s < 40; ++s)
    gov_bw.observe_accepts(d, a_bw, 4);
  for (int s = 0; s < 12; ++s) {
    gov_bw.observe_step_time(8, 8, 10.0 + 0.02 * 8.0);
    gov_bw.observe_step_time(8, 32, 10.0 + 0.02 * 32.0);
  }
  ASSERT_TRUE(gov_bw.stats().time_model_ready);
  EXPECT_EQ(gov_bw.choose_k(/*num_decode_rows=*/8, /*hit_fraction=*/0.25), 2);
}

// LOW (b): BatchAssembler::write_draft_slots handles copy_count == 0 safely
// (clears stale slot 0 for in-flight target token and places drafts at offset 1).
TEST(SpecProposerTest, WriteDraftSlotsCopyCountZeroPlacesDraftsAtOffsetOne) {
  BlockManager bm(/*num_blocks=*/16, /*block_size=*/16, /*max_num_seqs=*/4,
                  /*enable_caching=*/false);
  SchedulerCore sched(bm, /*max_batched_tokens=*/128, /*max_num_seqs=*/4,
                      /*block_size=*/16, /*enable_caching=*/false);
  BatchAssembler assembler(/*max_num_seqs=*/4, /*max_blocks_per_seq=*/4,
                           /*max_num_tokens=*/128, /*block_size=*/16);

  std::vector<int32_t> prompt = {10, 20, 30, 40};
  sched.add_request(/*req_id=*/1, prompt.data(),
                    static_cast<int32_t>(prompt.size()), /*max_output_tokens=*/16);
  const auto& s0 = sched.schedule();
  ASSERT_EQ(s0.num_scheduled, 1);

  // Assemble a normal prefill first so S.token_ids[0] holds non-zero stale value 10.
  auto b0 = assembler.assemble(s0, bm, sched);
  ASSERT_EQ(b0.token_ids[0], 10);

  // Build a synthetic verify ScheduleResult where num_computed == token_ids.size()
  // so copy_count == 0 (in-flight slot 0) with 3 C++ drafts [77, 88, 99].
  ScheduleResult synthetic = s0;
  synthetic.num_scheduled = 1;
  synthetic.total_tokens = 4;
  synthetic.num_scheduled_tokens[0] = 4;
  synthetic.num_computed_tokens[0] = static_cast<int32_t>(prompt.size());
  synthetic.is_prefill[0] = false;
  synthetic.spec_k[0] = 3;
  synthetic.has_cpp_drafts = true;
  synthetic.spec_draft_stride = 4;
  synthetic.spec_draft_tokens = {77, 88, 99, 111};

  auto b1 = assembler.assemble(synthetic, bm, sched);
  ASSERT_EQ(b1.num_reqs, 1);
  ASSERT_EQ(b1.num_tokens, 4);
  EXPECT_EQ(b1.row_token_in_flight[0], 1);
  // Slot 0 cleared (never overwritten by draft 0); drafts placed at offsets 1..3.
  EXPECT_EQ(b1.token_ids[0], 0);
  EXPECT_EQ(b1.token_ids[1], 77);
  EXPECT_EQ(b1.token_ids[2], 88);
  EXPECT_EQ(b1.token_ids[3], 99);
}

// LOW (b): Mutual exclusion between SchedulerCore::set_spec_overlap_ok(true)
// and host-side enable_ngram_proposer (both orderings + ServeLoop async refusal).
TEST(SpecProposerTest, OverlapSpecMutualExclusionWithCppProposer) {
  BlockManager bm(/*num_blocks=*/16, /*block_size=*/16, /*max_num_seqs=*/4,
                  /*enable_caching=*/false);
  SchedulerCore sched1(bm, /*max_batched_tokens=*/128, /*max_num_seqs=*/4,
                       /*block_size=*/16, /*enable_caching=*/false);
  NgramProposerConfig cfg;
  cfg.max_num_seqs = 4;
  sched1.enable_ngram_proposer(cfg);
  EXPECT_THROW(sched1.set_spec_overlap_ok(true), std::logic_error);
  EXPECT_NO_THROW(sched1.set_spec_overlap_ok(false));

  SchedulerCore sched2(bm, /*max_batched_tokens=*/128, /*max_num_seqs=*/4,
                       /*block_size=*/16, /*enable_caching=*/false);
  sched2.set_spec_overlap_ok(true);
  EXPECT_THROW(sched2.enable_ngram_proposer(cfg), std::logic_error);

  // ServeLoop::set_async_forward also refuses async spec when cpp_spec_proposer_ is on.
  server::ServeConfig scfg;
  scfg.num_blocks = 32;
  scfg.block_size = 16;
  scfg.max_num_seqs = 4;
  scfg.max_num_tokens = 256;
  scfg.max_blocks_per_seq = 8;
  scfg.enable_caching = false;
  scfg.num_spec_tokens = 1;
  scfg.async_spec = true;
  scfg.spec_trash_block = 31;
  server::ForwardSampleFn fwd = [](const BatchAssembler::AssembledBatch&,
                                   const server::ServerSamplingParams&,
                                   const std::vector<std::vector<int32_t>>*,
                                   const server::RowSampling*, uint64_t*,
                                   int32_t*, bool*, int32_t*, int32_t*,
                                   int32_t*) -> int32_t { return 0; };
  server::DecodeFn dec = [](const std::vector<int32_t>&) { return std::string(); };
  server::ServeLoop loop(scfg, fwd, dec);
  loop.enable_ngram_proposer(1, 4, 1);
  server::AsyncForwardFns afns;
  afns.launch = [](const BatchAssembler::AssembledBatch&,
                   const server::ServerSamplingParams&,
                   const server::RowSampling*, int32_t) {};
  afns.collect = [](int32_t, uint64_t*, int32_t*, bool*) -> int32_t { return 0; };
  EXPECT_FALSE(loop.set_async_forward(afns));
  EXPECT_FALSE(loop.async_active());
}

// LOW (c): ServeLoop::enable_ngram_proposer clamps max_spec_tokens against
// cfg_.num_spec_tokens when positive so upper governor alpha slots are never
// left unobserved.
TEST(SpecProposerTest, ServeLoopClampsMaxSpecTokensToConfigNumSpecTokens) {
  server::ServeConfig cfg;
  cfg.num_blocks = 32;
  cfg.block_size = 16;
  cfg.max_num_seqs = 4;
  cfg.max_num_tokens = 256;
  cfg.max_blocks_per_seq = 8;
  cfg.enable_caching = false;
  cfg.num_spec_tokens = 2;

  server::ForwardSampleFn fwd = [](const BatchAssembler::AssembledBatch&,
                                   const server::ServerSamplingParams&,
                                   const std::vector<std::vector<int32_t>>*,
                                   const server::RowSampling*, uint64_t*,
                                   int32_t*, bool*, int32_t*, int32_t*,
                                   int32_t*) -> int32_t { return 0; };
  server::DecodeFn dec = [](const std::vector<int32_t>&) { return std::string(); };

  server::ServeLoop loop(cfg, fwd, dec);
  // Requesting max_spec_tokens=6 when cfg.num_spec_tokens=2 must clamp to 2.
  loop.enable_ngram_proposer(/*min_ngram=*/1, /*max_ngram=*/4,
                             /*max_spec_tokens=*/6);
  EXPECT_EQ(loop.spec_proposer_stats().max_spec_tokens, 2);
  const auto gstats = loop.spec_governor_stats();
  EXPECT_EQ(gstats.k_max, 2);
  EXPECT_EQ(gstats.alpha.size(), 2u);
}

// LOW (d): Preemption/retry (--i; continue) inside SchedulerCore Phase 1 must
// NOT double-count proposer proposals, hits, misses, or draft tokens.
TEST(SpecProposerTest, NoDoubleCountingOnPreemptionRetry) {
  // 6 blocks x 16 tokens = 96 tokens total.
  BlockManager bm(/*num_blocks=*/6, /*block_size=*/16, /*max_num_seqs=*/2,
                  /*enable_caching=*/false);
  SchedulerCore sched(bm, /*max_batched_tokens=*/128, /*max_num_seqs=*/2,
                      /*block_size=*/16, /*enable_caching=*/false);

  NgramProposerConfig cfg;
  cfg.max_num_seqs = 2;
  cfg.min_ngram = 2;
  cfg.max_ngram = 3;
  cfg.max_spec_tokens = 3;
  cfg.governor_enabled = false;
  sched.enable_ngram_proposer(cfg);

  // Req 1: 64 tokens (4 full blocks) ending with a repeating pattern so its
  // decode step hits with spec_k = 3 AND needs block #5 -> forces preemption
  // of Req 2 + retry (--i; continue)!
  std::vector<int32_t> p1(64);
  for (int i = 0; i < 64; ++i) p1[i] = 1000 + i;
  // Seed [70, 71, 72, 81, 82, 83] early, and end prompt with [70, 71].
  p1[10] = 70; p1[11] = 71; p1[12] = 72;
  p1[13] = 81; p1[14] = 82; p1[15] = 83;
  p1[62] = 70; p1[63] = 71;

  // Req 2: 17 tokens -> 2 blocks (fills remaining 2 blocks -> pool 6/6 full).
  std::vector<int32_t> p2(17);
  std::iota(p2.begin(), p2.end(), 5000);

  sched.add_request(/*req_id=*/1, p1.data(), static_cast<int32_t>(p1.size()),
                    32, TaskType::GENERATE, nullptr, /*num_spec_tokens=*/3);
  sched.add_request(/*req_id=*/2, p2.data(), static_cast<int32_t>(p2.size()),
                    32, TaskType::GENERATE, nullptr, /*num_spec_tokens=*/3);

  // Step 1: prefill both; Req 1 emits 72 so suffix becomes [70, 71, 72] ->
  // drafts [81, 82, 83] on decode!
  {
    const auto& s = sched.schedule();
    ASSERT_EQ(s.num_scheduled, 2);
    fold_step_ragged(sched, {1, 2}, {{72}, {6000}}, {false, false});
  }

  const auto before = sched.spec_proposer()->stats();
  EXPECT_EQ(before.proposals, 0);

  // Step 2: Req 1 hits with spec_k = 3, fails allocate_slots (needs block 5),
  // preempts Req 2, retries (--i; continue), and succeeds! Must count ONCE.
  {
    const auto& s = sched.schedule();
    ASSERT_EQ(s.num_preempted, 1);
    ASSERT_EQ(s.num_scheduled, 1);
    EXPECT_EQ(s.req_ids[0], 1u);
    EXPECT_EQ(s.spec_k[0], 3);
  }
  const auto after_hit = sched.spec_proposer()->stats();
  EXPECT_EQ(after_hit.proposals - before.proposals, 1);
  EXPECT_EQ(after_hit.slot_hits - before.slot_hits, 1);
  EXPECT_EQ(after_hit.misses - before.misses, 0);
  EXPECT_EQ(after_hit.total_draft_tokens - before.total_draft_tokens, 3);

  // Also verify a MISSING decode row triggering preemption + retry counts ONCE.
  sched.abort_request(1);
  sched.abort_request(2);
  std::vector<int32_t> p3(64);
  std::iota(p3.begin(), p3.end(), 10000);  // all unique -> miss (spec_k == 0)
  std::vector<int32_t> p4(17);
  std::iota(p4.begin(), p4.end(), 20000);
  sched.add_request(/*req_id=*/3, p3.data(), static_cast<int32_t>(p3.size()),
                    32, TaskType::GENERATE, nullptr, /*num_spec_tokens=*/3);
  sched.add_request(/*req_id=*/4, p4.data(), static_cast<int32_t>(p4.size()),
                    32, TaskType::GENERATE, nullptr, /*num_spec_tokens=*/3);
  {
    const auto& s = sched.schedule();
    ASSERT_EQ(s.num_scheduled, 2);
    fold_step_ragged(sched, {3, 4}, {{19999}, {29999}}, {false, false});
  }
  const auto before_miss = sched.spec_proposer()->stats();
  {
    const auto& s = sched.schedule();
    ASSERT_EQ(s.num_preempted, 1);
    ASSERT_EQ(s.num_scheduled, 1);
    EXPECT_EQ(s.req_ids[0], 3u);
    EXPECT_EQ(s.spec_k[0], 0);
  }
  const auto after_miss = sched.spec_proposer()->stats();
  EXPECT_EQ(after_miss.proposals - before_miss.proposals, 1);
  EXPECT_EQ(after_miss.slot_hits - before_miss.slot_hits, 0);
  EXPECT_EQ(after_miss.misses - before_miss.misses, 1);
  EXPECT_EQ(after_miss.total_draft_tokens - before_miss.total_draft_tokens, 0);
}

}  // namespace
}  // namespace tnd
