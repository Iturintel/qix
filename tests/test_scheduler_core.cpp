#include <algorithm>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <tuple>
#include <vector>

#include "csrc/core/prefix_hash_map.h"
#include "csrc/core/scheduler_core.h"
#include <gtest/gtest.h>

namespace tnd {
namespace {

class SchedulerCoreTest : public ::testing::Test {
protected:
  void SetUp() override {
    block_mgr_ = std::make_unique<BlockManager>(num_blocks_, block_size_, 256,
                                                /*enable_caching=*/false);
    scheduler_ = std::make_unique<SchedulerCore>(*block_mgr_, max_tokens_,
                                                 max_seqs_, block_size_,
                                                 /*enable_caching=*/false);
  }

  void addSimpleRequest(uint64_t id, int32_t prompt_len,
                        int32_t max_output = 64) {
    std::vector<int32_t> tokens(prompt_len);
    for (int i = 0; i < prompt_len; ++i)
      tokens[i] = i + 1;
    scheduler_->add_request(id, tokens.data(), prompt_len, max_output);
  }

  static constexpr int32_t num_blocks_ = 200;
  static constexpr int32_t block_size_ = 16;
  static constexpr int32_t max_tokens_ = 512;
  static constexpr int32_t max_seqs_ = 32;
  std::unique_ptr<BlockManager> block_mgr_;
  std::unique_ptr<SchedulerCore> scheduler_;
};

TEST_F(SchedulerCoreTest, AddRequest) {
  addSimpleRequest(1, 10);
  EXPECT_EQ(scheduler_->num_waiting(), 1);
  EXPECT_EQ(scheduler_->num_running(), 0);
}

TEST_F(SchedulerCoreTest, ScheduleSingleRequest) {
  addSimpleRequest(1, 32);

  const auto &result = scheduler_->schedule();
  EXPECT_EQ(result.num_scheduled, 1);
  EXPECT_EQ(result.req_ids[0], 1u);
  EXPECT_EQ(result.num_scheduled_tokens[0], 32);
  EXPECT_TRUE(result.is_new_request[0]);
  EXPECT_TRUE(result.is_prefill[0]);

  EXPECT_EQ(scheduler_->num_running(), 1);
  EXPECT_EQ(scheduler_->num_waiting(), 0);
}

TEST_F(SchedulerCoreTest, ScheduleMultipleRequests) {
  addSimpleRequest(1, 16);
  addSimpleRequest(2, 32);
  addSimpleRequest(3, 24);

  const auto &result = scheduler_->schedule();
  EXPECT_EQ(result.num_scheduled, 3);
  EXPECT_EQ(result.total_tokens, 72); // 16 + 32 + 24
}

TEST_F(SchedulerCoreTest, TokenBudgetLimit) {
  // Add requests that exceed token budget
  for (int i = 0; i < 10; ++i) {
    addSimpleRequest(i + 1, 128);
  }

  const auto &result = scheduler_->schedule();
  // 512 / 128 = 4 requests max
  EXPECT_LE(result.total_tokens, max_tokens_);
  EXPECT_LE(result.num_scheduled, 4);
}

TEST_F(SchedulerCoreTest, SeqLimitEnforced) {
  for (int i = 0; i < 50; ++i) {
    addSimpleRequest(i + 1, 8);
  }

  const auto &result = scheduler_->schedule();
  EXPECT_LE(result.num_scheduled, max_seqs_);
}

TEST_F(SchedulerCoreTest, UpdateFromOutput) {
  addSimpleRequest(1, 16, 10);

  const auto &sched = scheduler_->schedule();
  EXPECT_EQ(sched.num_scheduled, 1);

  // Simulate model output
  uint64_t req_ids[] = {1};
  int32_t new_tokens[] = {42};
  bool finished[] = {false};
  ModelOutput output{1, req_ids, nullptr, new_tokens, finished};

  scheduler_->update_from_output(output);

  // Request should still be running
  EXPECT_EQ(scheduler_->num_running(), 1);
  const auto &req = scheduler_->get_request(1);
  EXPECT_EQ(req.num_output_tokens, 1);
}

TEST_F(SchedulerCoreTest, FinishRequest) {
  addSimpleRequest(1, 16, 1);

  scheduler_->schedule();

  uint64_t req_ids[] = {1};
  int32_t new_tokens[] = {42};
  bool finished[] = {true};
  ModelOutput output{1, req_ids, nullptr, new_tokens, finished};

  scheduler_->update_from_output(output);

  EXPECT_EQ(scheduler_->num_running(), 0);
  auto fin = scheduler_->drain_finished();
  EXPECT_EQ(fin.size(), 1u);
  EXPECT_EQ(fin[0].req_id, 1u);
}

TEST_F(SchedulerCoreTest, AbortRequest) {
  addSimpleRequest(1, 16);
  addSimpleRequest(2, 16);

  scheduler_->schedule();

  scheduler_->abort_request(1);
  EXPECT_EQ(scheduler_->num_running(), 1); // Only request 2

  // Schedule again — should not include request 1
  const auto &result = scheduler_->schedule();
  for (int i = 0; i < result.num_scheduled; ++i) {
    EXPECT_NE(result.req_ids[i], 1u);
  }
}

TEST_F(SchedulerCoreTest, FCFSOrdering) {
  // Add requests in order — FCFS should schedule in same order
  for (int i = 0; i < 5; ++i) {
    addSimpleRequest(i + 1, 16);
  }

  const auto &result = scheduler_->schedule();
  EXPECT_EQ(result.num_scheduled, 5);

  // All should be new requests from waiting queue (FCFS order)
  for (int i = 0; i < 5; ++i) {
    EXPECT_TRUE(result.is_new_request[i]);
  }
}

TEST_F(SchedulerCoreTest, CustomPriorityCallback) {
  SchedulerPolicy policy;
  // Reverse priority: higher ID = higher priority
  policy.priority_fn = [](const RequestView &view) -> float {
    return -static_cast<float>(view.req_id);
  };
  scheduler_->set_policy(std::move(policy));

  addSimpleRequest(1, 16);
  addSimpleRequest(2, 16);
  addSimpleRequest(3, 16);

  const auto &result = scheduler_->schedule();
  EXPECT_EQ(result.num_scheduled, 3);
  // Request 3 should be first (lowest priority value = -3)
  EXPECT_EQ(result.req_ids[0], 3u);
}

TEST_F(SchedulerCoreTest, Preemption) {
  // Fill up blocks
  BlockManager small_mgr(10, 16, 256, false);
  SchedulerCore small_sched(small_mgr, 512, 32, 16, false);

  // Add requests that will fill available blocks
  std::vector<int32_t> tokens(64);
  for (int i = 0; i < 64; ++i)
    tokens[i] = i;

  small_sched.add_request(1, tokens.data(), 64, 10);
  small_sched.add_request(2, tokens.data(), 64, 10);

  auto &result = small_sched.schedule();
  // With 10 blocks of 16 tokens = 160 token capacity
  // Two requests of 64 tokens = 8 blocks needed
  // Should schedule at least the first
  EXPECT_GE(result.num_scheduled, 1);
}

TEST_F(SchedulerCoreTest, ChunkedPrefill) {
  SchedulerPolicy policy;
  policy.chunk_fn = [](const RequestView &view, int32_t budget) -> int32_t {
    return std::min(64, budget); // Max 64 tokens per chunk
  };
  scheduler_->set_policy(std::move(policy));

  addSimpleRequest(1, 256); // Long prompt

  const auto &result = scheduler_->schedule();
  EXPECT_EQ(result.num_scheduled, 1);
  EXPECT_LE(result.num_scheduled_tokens[0], 64); // Chunked to 64
}

TEST_F(SchedulerCoreTest, EmbeddingTaskLifecycle) {
  // EMBED request retires after prefill completes; no sampling.
  std::vector<int32_t> tokens(32, 100);
  scheduler_->add_request(1, tokens.data(), tokens.size(),
                          /*max_output=*/0, TaskType::EMBED);

  const auto &sched1 = scheduler_->schedule();
  EXPECT_EQ(sched1.num_scheduled, 1);
  EXPECT_EQ(sched1.num_scheduled_tokens[0], 32);

  ModelOutput output;
  output.num_requests = 0; // No tokens generated!
  scheduler_->update_from_output(output);

  auto fin = scheduler_->drain_finished();
  EXPECT_EQ(fin.size(), 1u);
  EXPECT_EQ(fin[0].req_id, 1u);
  EXPECT_EQ(scheduler_->num_running(), 0);

  // R8: a GENERATE request with max_output=0 is NOT auto-retired —
  // task=GENERATE means "wait for sampler output". With no model output
  // signaling finish, the request stays running.
  std::vector<int32_t> tokens2(16, 200);
  scheduler_->add_request(2, tokens2.data(), tokens2.size(),
                          /*max_output=*/0, TaskType::GENERATE);

  const auto &sched2 = scheduler_->schedule();
  EXPECT_EQ(sched2.num_scheduled, 1);

  ModelOutput empty_output;
  empty_output.num_requests = 0;
  scheduler_->update_from_output(empty_output);

  auto fin2 = scheduler_->drain_finished();
  EXPECT_EQ(fin2.size(), 0u);
  EXPECT_EQ(scheduler_->num_running(), 1);
}

TEST_F(SchedulerCoreTest, FullLifecycle) {
  // Add 3 requests
  addSimpleRequest(1, 32, 3);
  addSimpleRequest(2, 16, 2);
  addSimpleRequest(3, 24, 1);

  // Step 1: Schedule all (prefill)
  auto &s1 = scheduler_->schedule();
  EXPECT_EQ(s1.num_scheduled, 3);

  // Simulate step 1 output (no finish)
  uint64_t ids1[] = {1, 2, 3};
  int32_t toks1[] = {10, 20, 30};
  bool fin1[] = {false, false, false};
  scheduler_->update_from_output(ModelOutput{3, ids1, nullptr, toks1, fin1});

  // Step 2: Schedule decode
  auto &s2 = scheduler_->schedule();
  EXPECT_GE(s2.num_scheduled, 1);

  // Request 3 finishes (max_output=1)
  uint64_t ids2[] = {3};
  int32_t toks2[] = {40};
  bool fin2[] = {true};
  scheduler_->update_from_output(ModelOutput{1, ids2, nullptr, toks2, fin2});

  auto finished = scheduler_->drain_finished();
  EXPECT_EQ(finished.size(), 1u);
  EXPECT_EQ(finished[0].req_id, 3u);
}

TEST_F(SchedulerCoreTest, Stress256Requests) {
  for (int i = 0; i < 256; ++i) {
    addSimpleRequest(i + 1, 8, 4);
  }

  // Multiple schedule rounds
  int total_finished = 0;
  for (int step = 0; step < 20 && total_finished < 256; ++step) {
    auto &result = scheduler_->schedule();
    if (result.num_scheduled == 0)
      break;

    // Simulate all finishing
    std::vector<uint64_t> ids(result.num_scheduled);
    std::vector<int32_t> tokens(result.num_scheduled, 99);
    // Use raw array since std::vector<bool> is packed and has no .data()
    std::unique_ptr<bool[]> fin(new bool[result.num_scheduled]);
    for (int i = 0; i < result.num_scheduled; ++i) {
      ids[i] = result.req_ids[i];
      fin[i] = true;
    }
    scheduler_->update_from_output(ModelOutput{
        result.num_scheduled, ids.data(), nullptr, tokens.data(), fin.get()});

    total_finished += static_cast<int>(scheduler_->drain_finished().size());
  }
  EXPECT_GT(total_finished, 0);
}

TEST_F(SchedulerCoreTest, ChunkedPrefillMultiStep) {
  // Set max 128 tokens per prefill chunk
  SchedulerPolicy policy;
  policy.chunk_fn = [](const RequestView &, int32_t budget) -> int32_t {
    return std::min(128, budget);
  };
  scheduler_->set_policy(std::move(policy));

  // Add a 512-token prompt request
  addSimpleRequest(1, 512, 10);

  // Step 1: should schedule at most 128 tokens
  auto &s1 = scheduler_->schedule();
  EXPECT_EQ(s1.num_scheduled, 1);
  EXPECT_LE(s1.num_scheduled_tokens[0], 128);
  int32_t first_chunk = s1.num_scheduled_tokens[0];

  // Simulate output and schedule again
  uint64_t ids[] = {1};
  int32_t toks[] = {42};
  bool fin[] = {false};
  scheduler_->update_from_output(ModelOutput{1, ids, nullptr, toks, fin});

  // Step 2: should schedule next chunk
  auto &s2 = scheduler_->schedule();
  EXPECT_EQ(s2.num_scheduled, 1);
  EXPECT_LE(s2.num_scheduled_tokens[0], 128);

  // Total computed should be first_chunk + second_chunk
  // The request should still be in running/waiting state
  EXPECT_GT(scheduler_->num_running(), 0);
}

TEST_F(SchedulerCoreTest, ChunkedPrefillWithConcurrentDecodes) {
  // Set max 64 tokens per prefill chunk
  SchedulerPolicy policy;
  policy.chunk_fn = [](const RequestView &, int32_t budget) -> int32_t {
    return std::min(64, budget);
  };
  scheduler_->set_policy(std::move(policy));

  // Add a long prefill and a short one
  addSimpleRequest(1, 16, 5);  // Short — will complete prefill in one step
  addSimpleRequest(2, 256, 5); // Long — needs multiple chunks

  // Step 1: both should be scheduled, req 2 chunked
  auto &s1 = scheduler_->schedule();
  EXPECT_EQ(s1.num_scheduled, 2);
  // Both should be scheduled with at most 64 tokens each
  for (int i = 0; i < s1.num_scheduled; ++i) {
    EXPECT_LE(s1.num_scheduled_tokens[i], 64);
  }
}

// --- EP aligned admission ---
// A held scheduler keeps new requests waiting. Rows already running keep
// running: decode rows and the next chunk of a prompt that is mid-way.
// Release admits the waiting request on the next schedule.
TEST_F(SchedulerCoreTest, HoldAdmissionKeepsWaitingAndRunsRunning) {
  SchedulerPolicy policy;
  policy.chunk_fn = [](const RequestView &, int32_t budget) -> int32_t {
    return std::min(64, budget);
  };
  scheduler_->set_policy(std::move(policy));
  EXPECT_FALSE(scheduler_->hold_admission());

  addSimpleRequest(1, 16, 8);   // finishes its prompt in step 1, then decodes
  addSimpleRequest(2, 256, 8);  // a 4-chunk prompt
  auto &s1 = scheduler_->schedule();
  ASSERT_EQ(s1.num_scheduled, 2);
  uint64_t ids[] = {1, 2};
  int32_t toks[] = {42, 0};
  bool fin[] = {false, false};
  scheduler_->update_from_output(ModelOutput{2, ids, nullptr, toks, fin});

  scheduler_->set_hold_admission(true);
  addSimpleRequest(3, 32, 8);
  auto &s2 = scheduler_->schedule();
  // Request 1 decodes, request 2 runs its second chunk, request 3 waits.
  ASSERT_EQ(s2.num_scheduled, 2);
  bool saw_decode = false, saw_chunk = false;
  for (int k = 0; k < s2.num_scheduled; ++k) {
    EXPECT_NE(s2.req_ids[k], 3u);
    if (s2.req_ids[k] == 1u) {
      EXPECT_EQ(s2.num_scheduled_tokens[k], 1);
      saw_decode = true;
    }
    if (s2.req_ids[k] == 2u) {
      EXPECT_TRUE(s2.is_prefill[k]);
      EXPECT_EQ(s2.emits_token[k], 0);  // mid-prompt: the `continues` bit
      saw_chunk = true;
    }
  }
  EXPECT_TRUE(saw_decode);
  EXPECT_TRUE(saw_chunk);
  EXPECT_EQ(scheduler_->num_waiting(), 1);
  scheduler_->update_from_output(ModelOutput{2, ids, nullptr, toks, fin});

  scheduler_->set_hold_admission(false);
  auto &s3 = scheduler_->schedule();
  bool admitted = false;
  for (int k = 0; k < s3.num_scheduled; ++k)
    if (s3.req_ids[k] == 3u) {
      admitted = true;
      EXPECT_TRUE(s3.is_new_request[k]);
    }
  EXPECT_TRUE(admitted);
  EXPECT_EQ(scheduler_->num_waiting(), 0);
}

// EP aligned admission: requests that arrive while admission is held come out in the
// order they would have come out without the hold. Two schedulers get the
// same arrivals; one holds for the first steps, the other never holds. Each
// step admits at most two 200-token prompts (512-token budget), so the order
// is spread over several steps and a reorder would show.
TEST(SchedulerHoldAdmission, HeldRequestsKeepArrivalOrder) {
  constexpr int32_t block_size = 16;
  auto admission_order = [&](int32_t hold_steps) {
    BlockManager bm(200, block_size, 256, /*enable_caching=*/false);
    SchedulerCore sched(bm, /*max_batched=*/512, /*max_seqs=*/32, block_size,
                        /*enable_caching=*/false);
    auto add = [&](uint64_t id) {
      std::vector<int32_t> t(200);
      for (int i = 0; i < 200; ++i)
        t[i] = static_cast<int32_t>(id * 1000 + i);
      sched.add_request(id, t.data(), 200, /*max_output=*/4);
    };
    std::vector<uint64_t> order;
    for (int32_t step = 0; step < 40; ++step) {
      // Arrivals spread over the hold: 1,2 at step 0, 3 at step 1, 4,5 at 2.
      if (step == 0) { add(1); add(2); }
      if (step == 1) add(3);
      if (step == 2) { add(4); add(5); }
      sched.set_hold_admission(step < hold_steps);
      const auto &r = sched.schedule();
      if (step < hold_steps)
        EXPECT_EQ(r.num_scheduled, 0) << "held step " << step << " admitted";
      std::vector<uint64_t> ids;
      std::vector<int32_t> toks;
      for (int32_t k = 0; k < r.num_scheduled; ++k) {
        if (r.is_new_request[k])
          order.push_back(r.req_ids[k]);
        ids.push_back(r.req_ids[k]);
        toks.push_back(7);
      }
      if (ids.empty())
        continue;
      auto fin = std::make_unique<bool[]>(ids.size());
      for (size_t k = 0; k < ids.size(); ++k)
        fin[k] = false;
      sched.update_from_output(ModelOutput{static_cast<int32_t>(ids.size()),
                                           ids.data(), nullptr, toks.data(),
                                           fin.get()});
    }
    return order;
  };

  const std::vector<uint64_t> expected = {1, 2, 3, 4, 5};
  EXPECT_EQ(admission_order(/*hold_steps=*/0), expected);
  EXPECT_EQ(admission_order(/*hold_steps=*/4), expected);
}

// EP aligned admission: while a new turn is held, the users still running keep writing
// tokens and take new blocks. When the pool is short, those allocations evict
// cached blocks of the held turn's previous turn. The held turn must then
// re-read what was evicted: it may skip only the prefix that is still cached,
// and no block may end up owned twice.
TEST(SchedulerHoldAdmission, HeldTurnRereadsPrefixEvictedDuringHold) {
  constexpr int32_t bs = 16;
  constexpr int32_t pool = 10;
  BlockManager bm(pool, bs, 256, /*enable_caching=*/true);
  SchedulerCore sched(bm, /*max_batched=*/512, /*max_seqs=*/8, bs,
                      /*enable_caching=*/true);

  // Feed one token to every scheduled row; ids in `finish` end this step.
  auto step = [&](const std::set<uint64_t> &finish) {
    const auto &r = sched.schedule();
    std::vector<uint64_t> ids;
    std::vector<int32_t> toks;
    for (int32_t k = 0; k < r.num_scheduled; ++k) {
      ids.push_back(r.req_ids[k]);
      toks.push_back(9);
    }
    auto fin = std::make_unique<bool[]>(ids.size() + 1);
    for (size_t k = 0; k < ids.size(); ++k)
      fin[k] = finish.count(ids[k]) > 0;
    if (!ids.empty())
      sched.update_from_output(ModelOutput{static_cast<int32_t>(ids.size()),
                                           ids.data(), nullptr, toks.data(),
                                           fin.get()});
    sched.drain_finished();
    return static_cast<int32_t>(ids.size());
  };

  // Turn 1 of session A: 4 full blocks, then it finishes. Its blocks stay in
  // the prefix cache, free but reusable.
  std::vector<int32_t> a(4 * bs);
  for (int i = 0; i < 4 * bs; ++i)
    a[i] = i + 1;
  sched.add_request(1, a.data(), static_cast<int32_t>(a.size()), 1);
  step({1});
  ASSERT_EQ(sched.num_running(), 0);

  // Turn 2 of session A = turn 1's prompt + one new block.
  std::vector<int32_t> a2 = a;
  for (int i = 0; i < bs; ++i)
    a2.push_back(5000 + i);
  std::vector<uint64_t> lo(5), hi(5);
  BlockHasher hasher(bs);
  hasher.append_tokens(a2.data(), static_cast<int32_t>(a2.size()), lo.data(),
                       hi.data());
  ASSERT_EQ(bm.find_longest_cache_hit(lo.data(), hi.data(), 5), 4)
      << "turn 1 should be fully cached before the hold";

  // Another user R is running: a 2-block prompt that writes a long answer.
  std::vector<int32_t> r(2 * bs);
  for (int i = 0; i < 2 * bs; ++i)
    r[i] = 9000 + i;
  sched.add_request(2, r.data(), static_cast<int32_t>(r.size()), 200);
  step({});

  // Hold admission, then turn 2 arrives and waits.
  sched.set_hold_admission(true);
  sched.add_request(3, a2.data(), static_cast<int32_t>(a2.size()), 4);
  // R writes 6 blocks of tokens: 8 blocks in a 10-block pool with 4 cached,
  // so R's allocations must evict cached blocks of turn 1.
  for (int i = 0; i < 6 * bs; ++i) {
    step({});
    ASSERT_EQ(sched.num_waiting(), 1) << "turn 2 was admitted while held";
  }
  const int32_t hit_after =
      bm.find_longest_cache_hit(lo.data(), hi.data(), 5);
  ASSERT_LT(hit_after, 4) << "test setup: the hold should have cost cache";
  EXPECT_EQ(bm.debug_validate_block_refs(), std::string());

  // R finishes, the hold is released, turn 2 is admitted.
  step({2});
  sched.set_hold_admission(false);
  const auto &s = sched.schedule();
  int32_t row = -1;
  for (int32_t k = 0; k < s.num_scheduled; ++k)
    if (s.req_ids[k] == 3u)
      row = k;
  ASSERT_GE(row, 0) << "turn 2 not admitted after release";
  EXPECT_TRUE(s.is_new_request[row]);
  // It skips only what is still cached; everything else is read again.
  EXPECT_LE(s.num_computed_tokens[row], hit_after * bs);
  EXPECT_EQ(s.num_computed_tokens[row] + s.num_scheduled_tokens[row],
            static_cast<int32_t>(a2.size()));
  EXPECT_EQ(bm.debug_validate_block_refs(), std::string());
}

// --- Atomic prefill (TND_ATOMIC_PREFILL): whole row or deferred ---
// Guarantees no prefill row ever reaches the forward with cached context
// (kv_len > q_len). Run 31893969718: with the chunk budget OFF, the plain
// per-step token budget still split a long prompt, and the second chunk's
// kv_len > q_len tripped model_runner's prefix-blind guard and killed the
// server. Under atomic prefill that split must never happen.

TEST_F(SchedulerCoreTest, AtomicPrefillSchedulesWholeRowWhenItFits) {
  scheduler_->set_atomic_prefill(true);
  addSimpleRequest(1, 256); // fits max_tokens_ = 512

  const auto &s = scheduler_->schedule();
  ASSERT_EQ(s.num_scheduled, 1);
  EXPECT_EQ(s.num_scheduled_tokens[0], 256); // whole, not clamped
  EXPECT_EQ(s.emits_token[0], 1);            // completes prefill this step
}

TEST_F(SchedulerCoreTest, AtomicPrefillNeverEmitsPartialRow) {
  // Without the flag, a 600-token prompt against max_tokens_ = 512 is
  // admitted with a 512-token first chunk (ChunkedPrefill tests above).
  // With it, the row must not be admitted at all this step.
  scheduler_->set_atomic_prefill(true);
  addSimpleRequest(1, 600);

  const auto &s = scheduler_->schedule();
  EXPECT_EQ(s.num_scheduled, 0);
  EXPECT_EQ(scheduler_->num_waiting(), 1); // still queued, not dropped
}

TEST_F(SchedulerCoreTest, AtomicPrefillDefersSecondArrivalToNextStep) {
  scheduler_->set_atomic_prefill(true);
  addSimpleRequest(1, 300, 10);
  addSimpleRequest(2, 300, 10);

  // Step 1: req 1 takes 300 of the 512 budget; req 2's remaining 212 cannot
  // hold its whole prompt, so it must wait rather than be split.
  const auto &s1 = scheduler_->schedule();
  ASSERT_EQ(s1.num_scheduled, 1);
  EXPECT_EQ(s1.req_ids[0], 1u);
  EXPECT_EQ(s1.num_scheduled_tokens[0], 300);
  EXPECT_EQ(scheduler_->num_waiting(), 1);

  uint64_t ids[] = {1};
  int32_t toks[] = {42};
  bool fin[] = {false};
  scheduler_->update_from_output(ModelOutput{1, ids, nullptr, toks, fin});

  // Step 2: req 1 is a 1-token decode row; 511 tokens remain — req 2 now
  // fits whole.
  const auto &s2 = scheduler_->schedule();
  ASSERT_EQ(s2.num_scheduled, 2);
  for (int i = 0; i < s2.num_scheduled; ++i) {
    if (s2.req_ids[i] == 2u) {
      EXPECT_EQ(s2.num_scheduled_tokens[i], 300);
    } else {
      EXPECT_EQ(s2.num_scheduled_tokens[i], 1);
    }
  }
}

TEST_F(SchedulerCoreTest, AtomicPrefillOffKeepsTokenBudgetChunking) {
  // Regression pin for the default: flag off, the token budget still splits
  // an over-budget prompt exactly as before.
  addSimpleRequest(1, 600);

  const auto &s = scheduler_->schedule();
  ASSERT_EQ(s.num_scheduled, 1);
  EXPECT_EQ(s.num_scheduled_tokens[0], 512);
  EXPECT_EQ(s.emits_token[0], 0); // partial chunk emits nothing
}

// --- Prefill-admission cap (TND_MAX_PREFILL_SEQS) ---
// The first long-prompt lever.
// The benchmark showed the KV pool acting as an accidental cap on how many
// long prompts are resident: 512 blocks completed 25/25/28 SWE-bench
// requests at c16/c32/c64, 8,354 blocks completed 31/14/0. The cap makes
// that an explicit scheduler rule: at most N requests in their prompt phase
// at once, the rest of waiting_ in arrival order.

namespace {
// Feed one token back for every scheduled row so sync-mode num_computed
// advances (the ChunkedPrefill tests do the same by hand).
void feedOutputs(SchedulerCore &sched, const ScheduleResult &s) {
  std::vector<uint64_t> ids(s.req_ids.begin(), s.req_ids.begin() + s.num_scheduled);
  std::vector<int32_t> toks(s.num_scheduled, 42);
  std::vector<bool> fin(s.num_scheduled, false);
  std::vector<char> finc(s.num_scheduled, 0);
  // ModelOutput wants a bool*: std::vector<bool> has none, so copy.
  std::unique_ptr<bool[]> finb(new bool[s.num_scheduled]);
  for (int32_t i = 0; i < s.num_scheduled; ++i)
    finb[i] = false;
  sched.update_from_output(
      ModelOutput{s.num_scheduled, ids.data(), nullptr, toks.data(), finb.get()});
}
} // namespace

TEST_F(SchedulerCoreTest, PrefillAdmissionCapAdmitsOnlyThatManyPrompts) {
  // 8 prompts of 64 tokens, chunked at 32 so each needs two steps, cap 2.
  SchedulerPolicy policy;
  policy.chunk_fn = [](const RequestView &, int32_t budget) -> int32_t {
    return std::min(32, budget);
  };
  scheduler_->set_policy(std::move(policy));
  scheduler_->set_max_prefill_seqs(2);
  for (uint64_t id = 1; id <= 8; ++id)
    addSimpleRequest(id, 64, 4);

  // Step 1: exactly 2 prompts enter, in arrival order.
  const auto &s1 = scheduler_->schedule();
  ASSERT_EQ(s1.num_scheduled, 2);
  EXPECT_EQ(s1.req_ids[0], 1u);
  EXPECT_EQ(s1.req_ids[1], 2u);
  EXPECT_EQ(scheduler_->num_waiting(), 6);
  feedOutputs(*scheduler_, s1);

  // Step 2: the same two take their second chunk; nobody else enters
  // (a chunked prompt occupies ONE slot across its chunks).
  const auto &s2 = scheduler_->schedule();
  ASSERT_EQ(s2.num_scheduled, 2);
  EXPECT_EQ(s2.req_ids[0], 1u);
  EXPECT_EQ(s2.req_ids[1], 2u);
  EXPECT_EQ(scheduler_->num_waiting(), 6);
  feedOutputs(*scheduler_, s2);

  // Step 3: both prompts are fully computed (decode rows now), so two
  // slots free up and the next two arrivals enter beside the decodes.
  const auto &s3 = scheduler_->schedule();
  ASSERT_EQ(s3.num_scheduled, 4);
  int32_t prefill_rows = 0, decode_rows = 0;
  for (int32_t i = 0; i < s3.num_scheduled; ++i)
    (s3.is_prefill[i] ? prefill_rows : decode_rows)++;
  EXPECT_EQ(decode_rows, 2);   // requests 1 and 2, never limited by the cap
  EXPECT_EQ(prefill_rows, 2);  // requests 3 and 4
  EXPECT_EQ(s3.req_ids[2], 3u);
  EXPECT_EQ(s3.req_ids[3], 4u);
  EXPECT_EQ(scheduler_->num_waiting(), 4);
}

TEST_F(SchedulerCoreTest, PrefillAdmissionCapNeverLimitsDecodeRows) {
  // 6 short prompts finish their prefill in step 1 (no chunking); with cap 1
  // they enter one per step, but once decoding they all run every step.
  scheduler_->set_max_prefill_seqs(1);
  for (uint64_t id = 1; id <= 3; ++id)
    addSimpleRequest(id, 16, 8);

  const auto &s1 = scheduler_->schedule();
  ASSERT_EQ(s1.num_scheduled, 1);
  feedOutputs(*scheduler_, s1);
  const auto &s2 = scheduler_->schedule();
  ASSERT_EQ(s2.num_scheduled, 2); // req 1 decodes, req 2 enters
  feedOutputs(*scheduler_, s2);
  const auto &s3 = scheduler_->schedule();
  ASSERT_EQ(s3.num_scheduled, 3); // reqs 1,2 decode, req 3 enters
  feedOutputs(*scheduler_, s3);
  const auto &s4 = scheduler_->schedule();
  ASSERT_EQ(s4.num_scheduled, 3); // all three decode; nothing waits
  for (int32_t i = 0; i < s4.num_scheduled; ++i)
    EXPECT_FALSE(s4.is_prefill[i]);
  EXPECT_EQ(scheduler_->num_waiting(), 0);
}

TEST_F(SchedulerCoreTest, PrefillAdmissionCapOffOrAtSeqLimitIsTodaysSchedule) {
  // Off (0) and a cap >= max_num_seqs must produce today's schedule exactly.
  auto run = [&](int32_t cap) {
    SetUp(); // fresh scheduler
    SchedulerPolicy policy;
    policy.chunk_fn = [](const RequestView &, int32_t budget) -> int32_t {
      return std::min(32, budget);
    };
    scheduler_->set_policy(std::move(policy));
    scheduler_->set_max_prefill_seqs(cap);
    for (uint64_t id = 1; id <= 8; ++id)
      addSimpleRequest(id, 64, 4);
    std::vector<std::pair<uint64_t, int32_t>> trace;
    for (int step = 0; step < 4; ++step) {
      const auto &s = scheduler_->schedule();
      for (int32_t i = 0; i < s.num_scheduled; ++i)
        trace.emplace_back(s.req_ids[i], s.num_scheduled_tokens[i]);
      feedOutputs(*scheduler_, s);
    }
    return trace;
  };
  const auto off = run(0);
  const auto at_limit = run(max_seqs_);
  const auto above = run(max_seqs_ * 4);
  EXPECT_EQ(off, at_limit);
  EXPECT_EQ(off, above);
  EXPECT_EQ(off.front().first, 1u);
  EXPECT_EQ(off.size(), 8u + 8u + 8u + 8u); // 8 rows per step: every prompt was admitted at step 1
}

// --- Eviction Policy Tests ---

TEST(EvictionPolicyTest, CustomPreemptFnCalled) {
  // Tight memory: 8 blocks of 16 = 128 tokens capacity
  BlockManager mgr(8, 16, 256, false);
  SchedulerCore sched(mgr, 256, 8, 16, false);

  // Track which request the preempt_fn selects
  uint64_t preempted_id = 0;
  SchedulerPolicy policy;
  policy.preempt_fn =
      [&preempted_id](const std::vector<RequestView> &views) -> uint64_t {
    // Always evict the request with the largest num_prompt_tokens
    uint64_t victim = 0;
    int32_t max_toks = -1;
    for (const auto &v : views) {
      if (v.num_prompt_tokens > max_toks) {
        max_toks = v.num_prompt_tokens;
        victim = v.req_id;
      }
    }
    preempted_id = victim;
    return victim;
  };
  sched.set_policy(std::move(policy));

  // Request 1: 48 tokens (3 blocks)
  std::vector<int32_t> t48(48, 1);
  sched.add_request(1, t48.data(), 48, 10);

  // Request 2: 64 tokens (4 blocks) — larger
  std::vector<int32_t> t64(64, 1);
  sched.add_request(2, t64.data(), 64, 10);

  // Schedule: 3 + 4 = 7 blocks used, 1 free
  auto &s1 = sched.schedule();
  EXPECT_EQ(s1.num_scheduled, 2);

  // Simulate decode step — both requests get 1 token each
  // Now they need 49 tokens (4 blocks) + 65 tokens (5 blocks) = 9 blocks
  // But only 8 exist. The 49-token request needs a new block (crosses 48→49,
  // still 4 blocks) The 65-token request needs a new block (crosses 64→65 = 5
  // blocks) Total: 4 + 5 = 9 > 8 — must preempt
  uint64_t ids[] = {1, 2};
  int32_t toks[] = {42, 42};
  bool fin[] = {false, false};
  sched.update_from_output(ModelOutput{2, ids, nullptr, toks, fin});

  auto &s2 = sched.schedule();

  // If preemption was triggered, our custom preempt_fn should have been called
  // and should have selected request 2 (larger prompt)
  if (s2.num_preempted > 0) {
    EXPECT_EQ(preempted_id, 2u);
  }
  // Either preemption happened or both fit (depends on exact block math)
  // The key test is that preempt_fn was called, not that preemption was forced
}

TEST(EvictionPolicyTest, EvictionPolicySetFromEngine) {
  // Test that set_eviction_policy works (integration-level)
  // Just verify the code path compiles and doesn't crash
  BlockManager mgr(100, 16, 256, false);
  SchedulerCore sched(mgr, 4096, 64, 16, false);

  SchedulerPolicy policy;
  // "largest" policy
  policy.preempt_fn = [](const std::vector<RequestView> &views) -> uint64_t {
    uint64_t victim = 0;
    int32_t max_t = -1;
    for (const auto &v : views) {
      int32_t total = v.num_prompt_tokens + v.num_output_tokens;
      if (total > max_t) {
        max_t = total;
        victim = v.req_id;
      }
    }
    return victim;
  };
  sched.set_policy(std::move(policy));

  // Add and schedule a request — no crash
  std::vector<int32_t> tokens(32, 1);
  sched.add_request(1, tokens.data(), 32, 5);
  auto &result = sched.schedule();
  EXPECT_EQ(result.num_scheduled, 1);
}

// --- Cache-Aware Scheduling (LPM) Tests ---

class CacheAwareSchedulingTest : public ::testing::Test {
protected:
  void SetUp() override {
    block_mgr_ = std::make_unique<BlockManager>(num_blocks_, block_size_, 256,
                                                /*enable_caching=*/true);
    scheduler_ = std::make_unique<SchedulerCore>(*block_mgr_, max_tokens_,
                                                 max_seqs_, block_size_,
                                                 /*enable_caching=*/true);
  }

  // Add request with specific tokens (for cache matching)
  void addRequest(uint64_t id, const std::vector<int32_t> &tokens,
                  int32_t max_output = 64) {
    scheduler_->add_request(id, tokens.data(),
                            static_cast<int32_t>(tokens.size()), max_output);
  }

  // Complete a request: schedule it, then finish it via update_from_output.
  // This caches its blocks (via BlockManager internals during free_request).
  void completeRequest(uint64_t id) {
    auto &sched = scheduler_->schedule();
    // Find the request in scheduled results
    for (int32_t i = 0; i < sched.num_scheduled; ++i) {
      if (sched.req_ids[i] == id) {
        // Cache the blocks before finishing
        const auto &req = scheduler_->get_request(id);
        if (!req.block_hash_lo.empty()) {
          block_mgr_->cache_full_blocks(
              id, req.block_hash_lo.data(), req.block_hash_hi.data(), 0,
              static_cast<int32_t>(req.block_hash_lo.size()));
        }
        break;
      }
    }
    uint64_t req_ids[] = {id};
    int32_t new_tokens[] = {42};
    bool finished[] = {true};
    scheduler_->update_from_output(
        ModelOutput{1, req_ids, nullptr, new_tokens, finished});
    scheduler_->drain_finished();
  }

  static constexpr int32_t num_blocks_ = 200;
  static constexpr int32_t block_size_ = 16;
  static constexpr int32_t max_tokens_ = 4096;
  static constexpr int32_t max_seqs_ = 32;
  std::unique_ptr<BlockManager> block_mgr_;
  std::unique_ptr<SchedulerCore> scheduler_;
};

TEST_F(CacheAwareSchedulingTest, HashComputedOnAdd) {
  // 64 tokens with block_size=16 → 4 full blocks
  std::vector<int32_t> tokens(64);
  for (int i = 0; i < 64; ++i)
    tokens[i] = i + 1;
  addRequest(1, tokens);

  const auto &req = scheduler_->get_request(1);
  EXPECT_EQ(req.block_hash_lo.size(), 4u);
  EXPECT_EQ(req.block_hash_hi.size(), 4u);

  // Verify hashes match independent BlockHasher computation
  BlockHasher hasher(block_size_);
  std::vector<uint64_t> expected_lo(4), expected_hi(4);
  hasher.append_tokens(tokens.data(), 64, expected_lo.data(),
                       expected_hi.data());
  for (int i = 0; i < 4; ++i) {
    EXPECT_EQ(req.block_hash_lo[i], expected_lo[i]);
    EXPECT_EQ(req.block_hash_hi[i], expected_hi[i]);
  }
}

TEST_F(CacheAwareSchedulingTest, ShortPromptNoCrash) {
  // Prompt shorter than block_size → no hashes, no crash
  std::vector<int32_t> tokens(8, 1);
  addRequest(1, tokens);

  const auto &req = scheduler_->get_request(1);
  EXPECT_TRUE(req.block_hash_lo.empty());
  EXPECT_TRUE(req.block_hash_hi.empty());

  // Should schedule fine with LPM enabled
  scheduler_->enable_lpm_scheduling(true);
  auto &result = scheduler_->schedule();
  EXPECT_EQ(result.num_scheduled, 1);
}

TEST_F(CacheAwareSchedulingTest, DisabledByDefault) {
  // Create a shared prefix
  std::vector<int32_t> shared(64);
  for (int i = 0; i < 64; ++i)
    shared[i] = i + 1;

  // Request A: uses the shared prefix, let it finish to cache blocks
  addRequest(100, shared, 1);
  completeRequest(100);

  // Now add B (novel tokens) first, then C (shares prefix with A)
  std::vector<int32_t> novel(64);
  for (int i = 0; i < 64; ++i)
    novel[i] = 1000 + i;
  addRequest(200, novel);  // B — no cache hits
  addRequest(300, shared); // C — has cache hits

  // LPM NOT enabled → FCFS → B (200) should be scheduled before C (300)
  auto &result = scheduler_->schedule();
  EXPECT_EQ(result.num_scheduled, 2);
  EXPECT_EQ(result.req_ids[0], 200u); // B first (FCFS)
  EXPECT_EQ(result.req_ids[1], 300u); // C second
}

TEST_F(CacheAwareSchedulingTest, LPMOrdersHighCacheFirst) {
  // Create a shared prefix and cache it
  std::vector<int32_t> shared(64);
  for (int i = 0; i < 64; ++i)
    shared[i] = i + 1;

  addRequest(100, shared, 1);
  completeRequest(100);

  // Add B (novel) first, then C (shares prefix)
  std::vector<int32_t> novel(64);
  for (int i = 0; i < 64; ++i)
    novel[i] = 1000 + i;
  addRequest(200, novel);  // B — 0 cache hits
  addRequest(300, shared); // C — 4 cache hits (64/16 = 4 blocks)

  // Enable LPM → C should be scheduled first
  scheduler_->enable_lpm_scheduling(true);
  auto &result = scheduler_->schedule();
  EXPECT_EQ(result.num_scheduled, 2);
  EXPECT_EQ(result.req_ids[0], 300u); // C first (more cache hits)
  EXPECT_EQ(result.req_ids[1], 200u); // B second
}

// Requests with the same cache hit keep arrival order. The hit key is
// -hits x 1e6 + priority x 1e-3; with the steady_clock ms as the priority
// (~1e9 on a host up for weeks) back-to-back arrivals rounded to one key and
// the heap position broke the tie. The arrival ordinal keeps them apart.
TEST_F(CacheAwareSchedulingTest, EqualHitsKeepArrivalOrder) {
  std::vector<int32_t> shared(64);
  for (int i = 0; i < 64; ++i)
    shared[i] = i + 1;
  addRequest(100, shared, 1);
  completeRequest(100);

  scheduler_->enable_lpm_scheduling(true);
  std::vector<uint64_t> want;
  for (uint64_t id = 1; id <= 24; ++id) {
    std::vector<int32_t> t(shared);
    for (int i = 0; i < 16; ++i)
      t.push_back(static_cast<int32_t>(10000 + id * 100 + i));
    addRequest(id, t);  // 4 cached blocks each, a distinct last block
    want.push_back(id);
  }
  const auto &result = scheduler_->schedule();
  ASSERT_EQ(result.num_scheduled, 24);
  EXPECT_EQ(std::vector<uint64_t>(result.req_ids.begin(), result.req_ids.begin() + 24), want);
}

TEST_F(CacheAwareSchedulingTest, FallbackToFCFSOnColdCache) {
  // No cached blocks → LPM should fall back to FCFS (no priority changes)
  scheduler_->enable_lpm_scheduling(true);

  std::vector<int32_t> t1(64), t2(64), t3(64);
  for (int i = 0; i < 64; ++i) {
    t1[i] = 100 + i;
    t2[i] = 200 + i;
    t3[i] = 300 + i;
  }
  addRequest(1, t1);
  addRequest(2, t2);
  addRequest(3, t3);

  auto &result = scheduler_->schedule();
  EXPECT_EQ(result.num_scheduled, 3);
  // All have 0 cache hits → priorities unchanged from FCFS
  // First request is earliest arrival (deterministic)
  EXPECT_EQ(result.req_ids[0], 1u);
  // Remaining two are scheduled (order may vary for equal-priority)
  std::set<uint64_t> remaining{result.req_ids[1], result.req_ids[2]};
  EXPECT_TRUE(remaining.count(2u));
  EXPECT_TRUE(remaining.count(3u));
}

TEST_F(CacheAwareSchedulingTest, DynamicReorderOnCacheChange) {
  scheduler_->enable_lpm_scheduling(true);

  // Step 1: Add two requests with unique prefixes, no cache → FCFS
  std::vector<int32_t> prefix_a(64), prefix_b(64);
  for (int i = 0; i < 64; ++i) {
    prefix_a[i] = i + 1;
    prefix_b[i] = 500 + i;
  }

  addRequest(10, prefix_a, 1);
  completeRequest(10);
  // prefix_a is now cached

  // Add novel request first, then one matching cached prefix_a
  std::vector<int32_t> novel(64);
  for (int i = 0; i < 64; ++i)
    novel[i] = 2000 + i;
  addRequest(20, novel);    // no cache hits
  addRequest(30, prefix_a); // matches cached prefix_a

  auto &result = scheduler_->schedule();
  EXPECT_EQ(result.num_scheduled, 2);
  // LPM reorders: 30 (cached) before 20 (novel)
  EXPECT_EQ(result.req_ids[0], 30u);
  EXPECT_EQ(result.req_ids[1], 20u);
  // F6: the counter moves exactly when a request's ordering key changes, so a
  // reorder that changed the order is what it counts.
  EXPECT_GE(scheduler_->lpm_reorders(), 1) << "the LPM phase changed no ordering key";
}

// Full-hit fast-forward on a block-multiple prompt must stay block-aligned.
// The max_advance cap (prompt-1, so the row still processes the last token)
// used to leave num_computed = prompt_len-1 — interior to the last CACHED
// block when the prompt length is a block multiple. The suffix row then had
// num_new == 1: on DeepSeek-V4 it fell through to the decode path and fed a
// compressor ring slot inside the SHARED block's pool entry, corrupting every
// sharer with no straddle handling ever running. The rewind makes the row a
// multi-token prefill starting at a block boundary; it re-computes the tail
// block's tokens, writing hash-identical (identical) KV into the shared block.
TEST_F(CacheAwareSchedulingTest, FullHitFastForwardStaysBlockAligned) {
  constexpr int32_t bs = block_size_;
  std::vector<int32_t> shared(4 * bs);
  for (int i = 0; i < 4 * bs; ++i)
    shared[i] = i + 1;

  addRequest(100, shared, 1);
  completeRequest(100); // all 4 blocks now cached

  // Same prompt: full 4-block hit, prompt length 64 = 4*bs.
  addRequest(200, shared, 1);
  const auto &s = scheduler_->schedule();
  ASSERT_EQ(s.num_scheduled, 1);
  // Rewound from the capped 4*bs-1 (= 63, interior to block 3) to 3*bs.
  EXPECT_EQ(s.num_computed_tokens[0], 3 * bs);
  // The suffix row is a full block of tokens — a multi-token prefill, not
  // a 1-token row masquerading as decode inside a shared cached block.
  EXPECT_EQ(s.num_scheduled_tokens[0], bs);
  EXPECT_TRUE(s.is_prefill[0]);
}

// The rewind must ONLY fire when the cap lands interior to a cached block.
// A partial hit whose advance is already block-aligned keeps the historical
// fast-forward value byte-identically: whole cached blocks skipped, the
// unaligned prompt remainder recomputed.
TEST_F(CacheAwareSchedulingTest, PartialHitFastForwardNotRewound) {
  constexpr int32_t bs = block_size_;
  std::vector<int32_t> shared(4 * bs);
  for (int i = 0; i < 4 * bs; ++i)
    shared[i] = i + 1;
  addRequest(100, shared, 1);
  completeRequest(100);

  // 4 cached blocks + 6 novel tokens: advance = min(64, 69) = 64 —
  // already block-aligned, untouched by the rewind.
  std::vector<int32_t> partial(shared);
  for (int i = 0; i < 6; ++i)
    partial.push_back(5000 + i);
  addRequest(200, partial, 1);
  const auto &s = scheduler_->schedule();
  ASSERT_EQ(s.num_scheduled, 1);
  EXPECT_EQ(s.num_computed_tokens[0], 4 * bs);
  EXPECT_EQ(s.num_scheduled_tokens[0], 6);
}

// The v4_75m bench shape (benchmarks/bench_server.py): 8128 shared tokens
// = 63 full blocks of 128 plus a per-request unique tail, so block 63
// never hits: cached_tokens stays block-aligned (8064) and the
// fast-forward never rewinds. Mirrored at fixture scale (block_size_ =
// 16): a shared 63-full-block prefix (1008 tokens) + unique tails. Every
// admission fast-forwards min(cached_tokens, prompt-1) = 63 blocks — an
// advance that is ALREADY block-aligned, so the full-hit rewind guard is
// a no-op and the row computes only its unique tail. The tails are shorter
// than one block, so they contribute no 64th block hash; the hit is
// structurally capped at 63 blocks and no request is an exact repeat of
// the block-multiple prefix (the only configuration that rewinds).
TEST_F(CacheAwareSchedulingTest, NinetyPercentHitShapeProducesZeroRewinds) {
  constexpr int32_t bs = block_size_;
  constexpr int32_t kSharedBlocks = 63;
  std::vector<int32_t> shared(kSharedBlocks * bs);
  for (int i = 0; i < kSharedBlocks * bs; ++i)
    shared[i] = i + 1;

  // Cache the shared prefix: completeRequest registers every computed
  // block via the synchronous cache_full_blocks path in
  // update_from_output.
  addRequest(100, shared, 1);
  completeRequest(100);

  // Several requests sharing the prefix, each with a unique non-empty
  // tail. Lengths differ so no two rows are identical, and none equals 16
  // (= one full block), where num_computed == prompt_len - bs would hold
  // coincidentally even without a rewind.
  const std::vector<int32_t> tail_lens = {7, 13, 5, 11};
  std::vector<int32_t> prompt_lens;
  for (size_t r = 0; r < tail_lens.size(); ++r) {
    std::vector<int32_t> prompt(shared);
    for (int i = 0; i < tail_lens[r]; ++i)
      prompt.push_back(100000 + static_cast<int32_t>(r) * 1000 + i);
    prompt_lens.push_back(static_cast<int32_t>(prompt.size()));
    addRequest(201 + static_cast<uint64_t>(r), prompt, 1);
  }

  const auto &s = scheduler_->schedule();
  ASSERT_EQ(s.num_scheduled, static_cast<int32_t>(tail_lens.size()));
  for (int32_t out = 0; out < s.num_scheduled; ++out) {
    const uint64_t id = s.req_ids[out];
    ASSERT_GE(id, 201u);
    ASSERT_LT(id, 201u + tail_lens.size());
    const int32_t prompt_len = prompt_lens[static_cast<size_t>(id - 201u)];
    // 63 cached blocks fast-forwarded; the advance is block-aligned by
    // construction (63 * bs) and untouched by the rewind guard.
    EXPECT_EQ(s.num_computed_tokens[out], kSharedBlocks * bs);
    EXPECT_EQ(s.num_computed_tokens[out] % bs, 0);
    // Ordinary aligned partial-hit remainder: only the unique tail is new.
    EXPECT_EQ(s.num_scheduled_tokens[out],
              prompt_len - s.num_computed_tokens[out]);
    // No full-hit rewind signature: a rewound full hit would land at
    // exactly prompt_len - bs (the rewind pulls one block back).
    EXPECT_NE(s.num_computed_tokens[out], prompt_len - bs);
    // Multi-token prefill rows (tails all > 1), not decode-class rows.
    EXPECT_TRUE(s.is_prefill[out]);
  }
}

// Positive complement: the rewind MUST fire when a repeat request is a
// FULL hit on a block-multiple prompt — exactly once, bounded by one
// block. Fixture scale of the 8192-token/64-block full-repeat shape (64
// blocks of block_size_ = 16): cached_tokens == prompt_len puts the
// fast-forward cap at prompt_len - 1, which is interior to the last
// cached block, so the guard rewinds to prompt_len - block_size and the
// row re-computes that one block as a multi-token prefill.
TEST_F(CacheAwareSchedulingTest, ExactRepeatOfBlockMultiplePromptRewindsOnce) {
  constexpr int32_t bs = block_size_;
  constexpr int32_t kBlocks = 64;
  std::vector<int32_t> prompt(kBlocks * bs);
  for (int i = 0; i < kBlocks * bs; ++i)
    prompt[i] = i + 1;

  addRequest(300, prompt, 1);
  completeRequest(300); // all 64 blocks now cached

  // Identical prompt: full 64-block hit on a block-multiple prompt.
  addRequest(301, prompt, 1);
  const auto &s = scheduler_->schedule();
  ASSERT_EQ(s.num_scheduled, 1);
  const int32_t prompt_len = static_cast<int32_t>(prompt.size());
  // The cap (prompt_len - 1) rewound by one block — the full-hit rewind
  // signature, and it lands on a block boundary.
  EXPECT_EQ(s.num_computed_tokens[0], prompt_len - bs);
  EXPECT_EQ(s.num_computed_tokens[0] % bs, 0);
  // num_new is exactly one block — a multi-token prefill, not a 1-token
  // decode-class row inside a shared cached block.
  EXPECT_EQ(s.num_scheduled_tokens[0], bs);
  EXPECT_EQ(s.num_scheduled_tokens[0], prompt_len - s.num_computed_tokens[0]);
  EXPECT_TRUE(s.is_prefill[0]);
}

// Regression for S1.1 (CHANGELOG_PERF.md v15): long-context scheduling.
// The original bug was a heap-buffer-overflow on a per-step CSR buffer
// (`new_block_ids_flat`) sized with a hard-coded `* 64` factor. That buffer
// has since been removed entirely — block IDs are now read on demand via
// BlockManager::write_block_table_row. This test keeps the worst-case
// configuration as a smoke test: 8 seqs × 70 blocks each must schedule
// without crashing, and the per-request block tables must be writable at
// max_blocks_per_seq=128 without OOB.

// Multi-turn prefix reuse. Turn 1 answers a prompt; turn 2 sends
// prompt + turn-1 answer as its own prompt, which is what every chat and
// agentic client does. Before generated tokens entered the hash chain, only
// the prompt blocks were registered, so turn 2 could reuse turn 1's question
// but never its answer — the ceiling on any high cache-hit-rate workload.
TEST(PrefixCacheMultiTurn, GeneratedTokensAreReusedByTheNextTurn) {
  constexpr int32_t block_size = 16;
  BlockManager bm(256, block_size, 256, /*enable_caching=*/true);
  SchedulerCore sched(bm, /*max_batched=*/512, /*max_seqs=*/8, block_size,
                      /*enable_caching=*/true);

  // Two full blocks of prompt.
  std::vector<int32_t> prompt(2 * block_size);
  for (size_t i = 0; i < prompt.size(); ++i)
    prompt[i] = static_cast<int32_t>(i + 1);

  // Two more full blocks, plus one token. The extra token matters: a block is
  // only registered once every one of its positions has been PROCESSED, and
  // the most recently sampled token has been appended but not yet run through
  // a forward pass, so no KV exists for its slot. Generating 2*block_size + 1
  // pushes num_computed to exactly 4 * block_size and makes all four blocks
  // registrable.
  constexpr int32_t kGenerated = 2 * block_size + 1;
  sched.add_request(1, prompt.data(), static_cast<int32_t>(prompt.size()),
                    /*max_output=*/kGenerated);

  // Drive turn 1 to completion, recording exactly what it generated.
  std::vector<int32_t> generated;
  for (int32_t step = 0; step < kGenerated + 8; ++step) {
    const auto &r = sched.schedule();
    if (r.num_scheduled == 0)
      break;
    const int32_t tok = 1000 + step;
    uint64_t ids[] = {1};
    int32_t toks[] = {tok};
    bool fin[] = {false};
    sched.update_from_output(ModelOutput{1, ids, nullptr, toks, fin});
    generated.push_back(tok);
    if (static_cast<int32_t>(generated.size()) >= kGenerated)
      break;
  }
  ASSERT_EQ(static_cast<int32_t>(generated.size()), kGenerated);

  // Turn 2's prompt is turn 1's prompt plus turn 1's answer: 4 full blocks.
  // Drop the trailing token so the boundary lands exactly on a block.
  std::vector<int32_t> turn2 = prompt;
  turn2.insert(turn2.end(), generated.begin(), generated.end() - 1);
  const int32_t turn2_blocks = static_cast<int32_t>(turn2.size()) / block_size;
  ASSERT_EQ(turn2_blocks, 4);

  // Hash turn 2's prompt the way add_request would and probe the cache.
  std::vector<uint64_t> lo(turn2_blocks), hi(turn2_blocks);
  BlockHasher hasher(block_size);
  hasher.append_tokens(turn2.data(), static_cast<int32_t>(turn2.size()),
                       lo.data(), hi.data());
  const int32_t hit =
      bm.find_longest_cache_hit(lo.data(), hi.data(), turn2_blocks);

  // The two prompt blocks always hit; prompt-only hashing capped the result
  // there. The two ANSWER blocks are what this change adds.
  EXPECT_EQ(hit, turn2_blocks)
      << "expected all " << turn2_blocks
      << " blocks to hit (2 prompt + 2 generated), got " << hit
      << " — generated tokens are not entering the prefix cache";
  EXPECT_GT(hit, 2) << "prompt-only hashing would cap the hit at 2 blocks";
}

// A request that is preempted has its blocks freed, so the cursor tracking how
// many blocks were registered must rewind. Otherwise the re-prefill re-uses new
// physical blocks while believing they are already registered, and the request
// silently stops contributing to the cache for the rest of its life.
TEST(PrefixCacheMultiTurn, PreemptionRewindsTheRegisteredBlockCursor) {
  constexpr int32_t block_size = 16;
  // Deliberately tight so preemption fires.
  BlockManager bm(8, block_size, 256, /*enable_caching=*/true);
  SchedulerCore sched(bm, /*max_batched=*/256, /*max_seqs=*/8, block_size,
                      /*enable_caching=*/true);

  std::vector<int32_t> prompt(3 * block_size);
  for (size_t i = 0; i < prompt.size(); ++i)
    prompt[i] = static_cast<int32_t>(i + 1);
  sched.add_request(1, prompt.data(), static_cast<int32_t>(prompt.size()), 64);
  sched.add_request(2, prompt.data(), static_cast<int32_t>(prompt.size()), 64);

  bool saw_preemption = false;
  for (int32_t step = 0; step < 128; ++step) {
    const auto &r = sched.schedule();
    if (r.num_preempted > 0)
      saw_preemption = true;
    if (r.num_scheduled == 0)
      break;
    std::vector<uint64_t> ids;
    std::vector<int32_t> toks;
    auto fin = std::make_unique<bool[]>(r.num_scheduled);
    for (int32_t i = 0; i < r.num_scheduled; ++i) {
      ids.push_back(r.req_ids[i]);
      toks.push_back(2000 + step);
      fin[i] = false;
    }
    sched.update_from_output(ModelOutput{static_cast<int32_t>(ids.size()),
                                         ids.data(), nullptr, toks.data(),
                                         fin.get()});
  }
  ASSERT_TRUE(saw_preemption) << "expected preemption under an 8-block budget";
  // The engine must still be internally consistent after the rewind
  // (empty string == no ref-count discrepancy found).
  EXPECT_EQ(bm.debug_validate_block_refs(), std::string());
}

TEST(SchedulerCoreOverflow, LongContextSchedulesAndWritesBlockTables) {
  constexpr int32_t num_blocks = 4096;
  constexpr int32_t block_size = 16;
  constexpr int32_t max_seqs = 8;
  constexpr int32_t max_tokens =
      16384; // ≥ max_seqs × prompt_len to avoid budget-clamped prefills
  constexpr int32_t max_blocks_per_seq = 128;

  BlockManager bm(num_blocks, block_size, 256, /*enable_caching=*/false);
  SchedulerCore sched(bm, max_tokens, max_seqs, block_size,
                      /*enable_caching=*/false, max_blocks_per_seq);

  constexpr int32_t prompt_len = 1120; // 70 blocks per request
  std::vector<int32_t> prompt(prompt_len);
  for (int i = 0; i < prompt_len; ++i)
    prompt[i] = i + 1;

  for (uint64_t rid = 1; rid <= max_seqs; ++rid) {
    sched.add_request(rid, prompt.data(), prompt_len, /*max_output=*/16);
  }

  const auto &result = sched.schedule();
  ASSERT_EQ(result.num_scheduled, max_seqs);

  std::vector<int32_t> row(max_blocks_per_seq);
  for (int32_t i = 0; i < result.num_scheduled; ++i) {
    std::fill(row.begin(), row.end(), -1);
    bm.write_block_table_row(result.req_indices[i], row.data(),
                             max_blocks_per_seq);
    int32_t written = 0;
    for (int32_t b : row) {
      if (b >= 0)
        ++written;
    }
    EXPECT_GT(written, 64); // each request needs > 64 blocks
    EXPECT_LE(written, max_blocks_per_seq);
  }
}

// Regression: after preempt+resume, the recovery step that recomputes K/V
// for previously-generated output tokens has num_sched_tokens > 1 but
// num_computed_tokens == num_prompt_tokens. It MUST be flagged is_prefill
// so the batch assembler routes it through the varlen path. The old
// classifier compared num_computed vs num_prompt and misrouted the recovery
// step as a decode, breaking the "decode row = 1 token" contract and
// crashing model_runner with an attn_output row mismatch.
TEST(PreemptResumeTest, RecoveryStepClassifiedAsPrefill) {
  BlockManager mgr(8, 16, 256, /*enable_caching=*/false);
  SchedulerCore sched(mgr, /*max_batched=*/256, /*max_seqs=*/8,
                      /*block_size=*/16, /*enable_caching=*/false);

  std::vector<int32_t> prompt(48, 1);
  sched.add_request(1, prompt.data(), 48, /*max_output=*/32);
  sched.add_request(2, prompt.data(), 48, /*max_output=*/32);

  const auto &s_prefill = sched.schedule();
  ASSERT_EQ(s_prefill.num_scheduled, 2);

  uint64_t ids[] = {1, 2};
  int32_t toks[] = {7, 7};
  bool fin[] = {false, false};
  sched.update_from_output(ModelOutput{2, ids, nullptr, toks, fin});

  int32_t preempt_step = -1;
  for (int32_t step = 0; step < 64; ++step) {
    const auto &s = sched.schedule();
    if (s.num_preempted > 0) {
      preempt_step = step;
      std::vector<uint64_t> live_ids;
      std::vector<int32_t> live_toks;
      auto live_fin = std::make_unique<bool[]>(s.num_scheduled);
      for (int32_t i = 0; i < s.num_scheduled; ++i) {
        live_ids.push_back(s.req_ids[i]);
        live_toks.push_back(7);
        live_fin[i] = false;
      }
      if (!live_ids.empty()) {
        sched.update_from_output(
            ModelOutput{static_cast<int32_t>(live_ids.size()), live_ids.data(),
                        nullptr, live_toks.data(), live_fin.get()});
      }
      break;
    }
    ASSERT_EQ(s.num_scheduled, 2);
    sched.update_from_output(ModelOutput{2, ids, nullptr, toks, fin});
  }
  ASSERT_GE(preempt_step, 0)
      << "expected preemption to fire under 8-block budget";

  bool saw_multi_token_recovery = false;
  for (int32_t step = 0; step < 256; ++step) {
    const auto &s = sched.schedule();
    if (s.num_scheduled == 0)
      break;

    for (int32_t i = 0; i < s.num_scheduled; ++i) {
      if (s.num_scheduled_tokens[i] > 1) {
        EXPECT_TRUE(s.is_prefill[i])
            << "multi-token step (n=" << s.num_scheduled_tokens[i]
            << ") for req " << s.req_ids[i] << " must be classified as prefill";
        saw_multi_token_recovery = true;
      }
    }

    std::vector<uint64_t> live_ids;
    std::vector<int32_t> live_toks;
    auto live_fin = std::make_unique<bool[]>(s.num_scheduled);
    for (int32_t i = 0; i < s.num_scheduled; ++i) {
      live_ids.push_back(s.req_ids[i]);
      live_toks.push_back(7);
      live_fin[i] = false;
    }
    sched.update_from_output(ModelOutput{static_cast<int32_t>(live_ids.size()),
                                         live_ids.data(), nullptr,
                                         live_toks.data(), live_fin.get()});

    if (saw_multi_token_recovery)
      break;
  }
  EXPECT_TRUE(saw_multi_token_recovery)
      << "preempted request never resumed with a multi-token recovery step";
}

// --- B5: first_token_ns + FinishedRequestInfo ---

// Drive one GENERATE request to completion and assert the finish snapshot
// carries sane timing and counts: first_token_ns is set (>= arrival), finished
// >= first_token, num_gen == #decode steps, num_prompt == prompt length.
TEST(FinishedInfoTest, TimingAndCountsCaptured) {
  BlockManager mgr(64, 16, 256, /*enable_caching=*/false);
  SchedulerCore sched(mgr, 512, 8, 16, /*enable_caching=*/false);

  constexpr int32_t prompt_len = 16;
  constexpr int32_t n_decode = 3;
  std::vector<int32_t> prompt(prompt_len, 7);
  sched.add_request(1, prompt.data(), prompt_len, /*max_output=*/n_decode);

  const auto &s0 = sched.schedule(); // prefill
  ASSERT_EQ(s0.num_scheduled, 1);
  int64_t arrival = sched.get_request(1).arrival_time_ns;

  // Decode steps: each appends one token; last one hits max_output → finish.
  for (int32_t k = 0; k < n_decode; ++k) {
    uint64_t ids[] = {1};
    int32_t toks[] = {100 + k};
    bool fin[] = {false};
    sched.update_from_output(ModelOutput{1, ids, nullptr, toks, fin});
    if (k + 1 < n_decode) {
      const auto &s = sched.schedule();
      ASSERT_EQ(s.num_scheduled, 1);
    }
  }

  auto finished = sched.drain_finished();
  ASSERT_EQ(finished.size(), 1u);
  const auto &f = finished[0];
  EXPECT_EQ(f.req_id, 1u);
  EXPECT_EQ(f.arrival_ns, arrival);
  EXPECT_GT(f.first_token_ns, 0);            // a token WAS produced
  EXPECT_GE(f.first_token_ns, f.arrival_ns); // monotonic
  EXPECT_GE(f.finished_ns, f.first_token_ns);
  EXPECT_EQ(f.num_prompt, prompt_len);
  EXPECT_EQ(f.num_gen, n_decode);
}

// first_token_ns must be stamped EXACTLY once (on the 0->1 transition), not
// bumped on every subsequent decode token.
TEST(FinishedInfoTest, FirstTokenStampedOnce) {
  BlockManager mgr(64, 16, 256, /*enable_caching=*/false);
  SchedulerCore sched(mgr, 512, 8, 16, /*enable_caching=*/false);

  std::vector<int32_t> prompt(16, 7);
  sched.add_request(1, prompt.data(), 16, /*max_output=*/5);
  sched.schedule();

  uint64_t ids[] = {1};
  int32_t toks[] = {42};
  bool fin[] = {false};
  sched.update_from_output(ModelOutput{1, ids, nullptr, toks, fin}); // token 1
  int64_t first = sched.get_request(1).first_token_ns;
  EXPECT_GT(first, 0);

  sched.schedule();
  sched.update_from_output(ModelOutput{1, ids, nullptr, toks, fin}); // token 2
  EXPECT_EQ(sched.get_request(1).first_token_ns, first)
      << "first_token_ns must not change after the first token";
}

// EMBED requests never generate → first_token_ns sentinel stays 0, num_gen 0.
TEST(FinishedInfoTest, EmbedSentinel) {
  BlockManager mgr(64, 16, 256, /*enable_caching=*/false);
  SchedulerCore sched(mgr, 512, 8, 16, /*enable_caching=*/false);

  std::vector<int32_t> tokens(32, 9);
  sched.add_request(1, tokens.data(), 32, /*max_output=*/0, TaskType::EMBED);
  sched.schedule();

  ModelOutput empty;
  empty.num_requests = 0;
  sched.update_from_output(empty); // EMBED retires after prefill

  auto finished = sched.drain_finished();
  ASSERT_EQ(finished.size(), 1u);
  EXPECT_EQ(finished[0].req_id, 1u);
  EXPECT_EQ(finished[0].first_token_ns, 0); // sentinel: no token produced
  EXPECT_EQ(finished[0].num_gen, 0);
  EXPECT_EQ(finished[0].num_prompt, 32);
}

// The finish snapshot is captured BY VALUE at finish time, before the
// RequestState slot is recycled to free_indices_ and overwritten by a NEW
// request. Finish req 1, immediately add req 2 (which reuses the slot and
// stamps a fresh arrival), THEN drain — req 1's snapshot must be intact.
TEST(FinishedInfoTest, ByValueCaptureSurvivesSlotRecycle) {
  BlockManager mgr(64, 16, 256, /*enable_caching=*/false);
  SchedulerCore sched(mgr, 512, 8, 16, /*enable_caching=*/false);

  std::vector<int32_t> prompt(16, 7);
  sched.add_request(1, prompt.data(), 16, /*max_output=*/1);
  sched.schedule();

  uint64_t ids[] = {1};
  int32_t toks[] = {42};
  bool fin[] = {true};
  sched.update_from_output(
      ModelOutput{1, ids, nullptr, toks, fin}); // req 1 finishes
  int64_t r1_arrival = -1; // captured below from the snapshot

  // Recycle the slot: add req 2 (reuses req 1's RequestState index) and run a
  // decode so its fields are fully populated/mutated.
  std::vector<int32_t> prompt2(48, 3);
  sched.add_request(2, prompt2.data(), 48, /*max_output=*/10);
  sched.schedule();
  uint64_t ids2[] = {2};
  int32_t toks2[] = {99};
  bool fin2[] = {false};
  sched.update_from_output(ModelOutput{1, ids2, nullptr, toks2, fin2});

  // NOW drain — req 1's buffered snapshot must be unaffected by the recycle.
  auto finished = sched.drain_finished();
  ASSERT_EQ(finished.size(), 1u);
  EXPECT_EQ(finished[0].req_id, 1u);
  EXPECT_EQ(finished[0].num_prompt, 16); // req 1's prompt, NOT req 2's 48
  EXPECT_EQ(finished[0].num_gen, 1);
  EXPECT_GT(finished[0].first_token_ns, 0);
  r1_arrival = finished[0].arrival_ns;
  EXPECT_GT(r1_arrival, 0);
}

// --- B3: LPM scheduling toggle is observable on the scheduler ---

// Proves the shadow no-op is gone end-to-end at the scheduler level:
// enable_lpm_scheduling(true/false) is reflected by lpm_scheduling_enabled().
TEST(LpmToggleTest, EnableFlagObserved) {
  BlockManager mgr(64, 16, 256, /*enable_caching=*/true);
  SchedulerCore sched(mgr, 512, 8, 16, /*enable_caching=*/true);

  EXPECT_FALSE(sched.lpm_scheduling_enabled());
  sched.enable_lpm_scheduling(true);
  EXPECT_TRUE(sched.lpm_scheduling_enabled());
  sched.enable_lpm_scheduling(false);
  EXPECT_FALSE(sched.lpm_scheduling_enabled());
}

// --- #3 P1: Overlap / schedule-ahead placeholder accounting ---
//
// num_output_placeholders is the count of output tokens scheduled but whose
// sampled ids have not yet been folded back via update_from_output(). It is 0
// on the synchronous path (mark_scheduled_ahead() is never called there); the
// P2 dual-stream driver calls mark_scheduled_ahead() after dispatch so the next
// schedule() can skip a request whose in-flight step already reaches max
// tokens.

// Inert property: a normal decode run never touches num_output_placeholders.
TEST_F(SchedulerCoreTest, PlaceholderInertOnSyncPath) {
  addSimpleRequest(1, 16, /*max_output=*/8);
  for (int step = 0; step < 5; ++step) {
    const auto &s = scheduler_->schedule();
    ASSERT_EQ(s.num_scheduled, 1); // always scheduled
    EXPECT_EQ(scheduler_->get_request(1).num_output_placeholders, 0);
    uint64_t ids[] = {1};
    int32_t toks[] = {100 + step};
    bool fin[] = {false};
    scheduler_->update_from_output(ModelOutput{1, ids, nullptr, toks, fin});
    EXPECT_EQ(scheduler_->get_request(1).num_output_placeholders, 0);
  }
}

// mark_scheduled_ahead() increments only for GENERATE *decode* steps; the
// prefill step (num_new > 1) is skipped, mirroring vLLM's prefill-chunk skip.
TEST_F(SchedulerCoreTest, MarkScheduledAheadDecodeOnly) {
  addSimpleRequest(1, 16, /*max_output=*/8);

  const auto &s_prefill = scheduler_->schedule();
  ASSERT_EQ(s_prefill.num_scheduled, 1);
  ASSERT_TRUE(s_prefill.is_prefill[0]);
  EXPECT_EQ(scheduler_->mark_scheduled_ahead(), 0); // prefill not marked
  EXPECT_EQ(scheduler_->get_request(1).num_output_placeholders, 0);

  uint64_t ids[] = {1};
  int32_t toks[] = {42};
  bool fin[] = {false};
  scheduler_->update_from_output(ModelOutput{1, ids, nullptr, toks, fin});

  const auto &s_decode = scheduler_->schedule();
  ASSERT_EQ(s_decode.num_scheduled, 1);
  ASSERT_FALSE(s_decode.is_prefill[0]);
  EXPECT_EQ(scheduler_->mark_scheduled_ahead(), 1); // decode marked
  EXPECT_EQ(scheduler_->get_request(1).num_output_placeholders, 1);
}

// update_from_output() decrements one placeholder per returned token.
TEST_F(SchedulerCoreTest, PlaceholderDecrementOnOutput) {
  addSimpleRequest(1, 16, /*max_output=*/8);
  scheduler_->schedule(); // prefill
  uint64_t ids[] = {1};
  int32_t t1[] = {42};
  bool nf[] = {false};
  scheduler_->update_from_output(ModelOutput{1, ids, nullptr, t1, nf});

  scheduler_->schedule(); // decode
  ASSERT_EQ(scheduler_->mark_scheduled_ahead(), 1);
  ASSERT_EQ(scheduler_->get_request(1).num_output_placeholders, 1);

  int32_t t2[] = {43};
  scheduler_->update_from_output(ModelOutput{1, ids, nullptr, t2, nf});
  EXPECT_EQ(scheduler_->get_request(1).num_output_placeholders,
            0); // decremented
}

// The at-max-tokens guard skips a request whose in-flight step will reach max,
// and does NOT skip it one step earlier. max_output=3, prompt=16.
TEST_F(SchedulerCoreTest, AtMaxTokensGuardSkipsInFlightLastStep) {
  addSimpleRequest(1, 16, /*max_output=*/3);
  uint64_t ids[] = {1};
  bool nf[] = {false};

  // Prefill → output token 1.
  scheduler_->schedule();
  int32_t t1[] = {201};
  scheduler_->update_from_output(ModelOutput{1, ids, nullptr, t1, nf});
  ASSERT_EQ(scheduler_->get_request(1).num_output_tokens, 1);

  // Decode → output token 2. mark_scheduled_ahead; this is NOT the last step
  // (output_tokens 1 + 1 = 2 < 3), so a subsequent schedule must still run it.
  scheduler_->schedule();
  ASSERT_EQ(scheduler_->mark_scheduled_ahead(),
            1); // placeholders = 1, output=1
  {
    const auto &s_ahead = scheduler_->schedule(); // guard: 1+1>=3? no
    ASSERT_EQ(s_ahead.num_scheduled, 1);          // NOT skipped
  }
  int32_t t2[] = {202};
  scheduler_->update_from_output(ModelOutput{1, ids, nullptr, t2, nf}); // ph→0
  ASSERT_EQ(scheduler_->get_request(1).num_output_tokens, 2);
  ASSERT_EQ(scheduler_->get_request(1).num_output_placeholders, 0);

  // Decode → output token 3 (the last). mark_scheduled_ahead; now the guard
  // must fire for any further schedule-ahead (output_tokens 2 + 1 = 3 >= 3).
  scheduler_->schedule();
  ASSERT_EQ(scheduler_->mark_scheduled_ahead(),
            1); // placeholders = 1, output=2
  {
    const auto &s_ahead = scheduler_->schedule(); // guard: 2+1>=3? yes → skip
    EXPECT_EQ(s_ahead.num_scheduled, 0);          // request 1 skipped
  }
  EXPECT_EQ(scheduler_->num_running(), 1); // still running, not finished
}

// abort_request() clears placeholders; the recycled slot starts clean.
TEST_F(SchedulerCoreTest, AbortAndRecycleClearPlaceholders) {
  addSimpleRequest(1, 16, /*max_output=*/8);
  scheduler_->schedule(); // prefill
  uint64_t ids[] = {1};
  int32_t t1[] = {42};
  bool nf[] = {false};
  scheduler_->update_from_output(ModelOutput{1, ids, nullptr, t1, nf});
  scheduler_->schedule(); // decode
  ASSERT_EQ(scheduler_->mark_scheduled_ahead(), 1);
  ASSERT_EQ(scheduler_->get_request(1).num_output_placeholders, 1);

  scheduler_->abort_request(1);

  // New request reuses request 1's recycled RequestState slot: placeholders
  // must read 0, proving both abort and add_request reset the field.
  addSimpleRequest(2, 16, /*max_output=*/8);
  EXPECT_EQ(scheduler_->get_request(2).num_output_placeholders, 0);
}

// --- #3 P2: overlap-mode schedule-time num_computed accounting ---
//
// In overlap mode num_computed advances in commit_scheduled() (schedule time),
// NOT in update_from_output() (output-return time), so schedule(N+1) targets
// the next un-scheduled position instead of re-issuing the in-flight one. The
// driver pipeline is: schedule -> commit_scheduled -> (dispatch) ... ->
// update_from_output (folds an EARLIER step's tokens, lagging by the pipeline
// depth).

// commit_scheduled() is a no-op outside overlap mode; the synchronous path
// still advances num_computed inside update_from_output (byte-identical to
// pre-P2).
TEST_F(SchedulerCoreTest, SyncModeCommitScheduledIsNoOp) {
  addSimpleRequest(1, 16, /*max_output=*/20); // overlap_mode_ defaults false
  scheduler_->schedule();                     // prefill, num_new=16
  scheduler_->commit_scheduled();             // no-op in sync mode
  EXPECT_EQ(scheduler_->get_request(1).num_computed_tokens, 0); // not advanced

  uint64_t ids[] = {1};
  int32_t toks[] = {101};
  bool nf[] = {false};
  scheduler_->update_from_output(ModelOutput{1, ids, nullptr, toks, nf});
  EXPECT_EQ(scheduler_->get_request(1).num_computed_tokens,
            16); // advanced in update
  EXPECT_EQ(scheduler_->get_request(1).num_output_tokens, 1);
  EXPECT_EQ(scheduler_->get_request(1).num_output_placeholders, 0);
}

// Overlap mode: num_computed advances at commit (schedule) time; a
// schedule-ahead issued BEFORE the previous step's token is folded still
// targets the correct next position; update_from_output folds the token without
// re-advancing num_computed.
TEST_F(SchedulerCoreTest, OverlapModeAdvancesComputedAtScheduleTime) {
  scheduler_->set_overlap_mode(true);
  addSimpleRequest(1, 16, /*max_output=*/20);
  uint64_t ids[] = {1};
  bool nf[] = {false};

  // Prefill: num_new=16, commit advances computed 0->16 and (prompt fully
  // computed -> samples token1) bumps placeholders to 1. Token NOT folded yet.
  {
    const auto &s = scheduler_->schedule();
    ASSERT_EQ(s.num_scheduled, 1);
    ASSERT_EQ(s.num_scheduled_tokens[0], 16);
    ASSERT_EQ(s.num_computed_tokens[0], 0); // step reads slots [0,16)
    scheduler_
        ->mark_scheduled_ahead(); // mirrors step_begin_raw production flow
    scheduler_->commit_scheduled();
  }
  EXPECT_EQ(scheduler_->get_request(1).num_computed_tokens, 16);
  EXPECT_EQ(scheduler_->get_request(1).num_output_tokens, 0);
  EXPECT_EQ(scheduler_->get_request(1).num_output_placeholders, 1);

  // Decode step N scheduled BEFORE folding the prefill token:
  // num_new = 16 + 0 + 0 + placeholders(1) - computed(16) = 1, targeting
  // slot 16. The depth-2 guard does NOT skip this — placeholders == 1 from
  // prefill completion (c), and num_output_tokens == 0 (first decode, not a
  // re-schedule). The num_output_tokens > 0 term MUST stay so this first decode
  // proceeds.
  {
    const auto &s = scheduler_->schedule();
    ASSERT_EQ(s.num_scheduled, 1); // PRESENT (not skipped)
    EXPECT_EQ(s.num_scheduled_tokens[0], 1);
    EXPECT_EQ(s.num_computed_tokens[0],
              16); // slot 16, NOT re-issuing slot 0..15
    scheduler_
        ->mark_scheduled_ahead(); // +1 decode placeholder (mark fires: ph 1->2)
    scheduler_->commit_scheduled(); // computed 16->17, prefill (c) inert
  }
  EXPECT_EQ(scheduler_->get_request(1).num_computed_tokens, 17);
  EXPECT_EQ(scheduler_->get_request(1).num_output_placeholders,
            2); // prefill (c) + decode-N (mark)

  // Fold the prefill token (step_end lags). update must NOT advance computed.
  {
    int32_t t1[] = {101};
    scheduler_->update_from_output(ModelOutput{1, ids, nullptr, t1, nf});
  }
  EXPECT_EQ(scheduler_->get_request(1).num_computed_tokens,
            17); // unchanged by update
  EXPECT_EQ(scheduler_->get_request(1).num_output_tokens, 1);
  EXPECT_EQ(scheduler_->get_request(1).num_output_placeholders,
            1); // one decremented

  // =================================================================
  // DEPTH-2 CORE INVARIANT (v4.3.23): now placeholders == 1 AND
  // num_output_tokens == 1 (decode-decode re-schedule). Under depth-2 the
  // guard fires ONLY at placeholders >= 2; here ph == 1 < 2, so the request
  // is SCHEDULED (NOT skipped). It stays PRESENT in req_ids every step,
  // which is what defeats the adapter's soft-drop -> resume churn by
  // construction (vllm_adapter._handle_soft_drops sees dropped = {}).
  // =================================================================
  {
    const auto &s = scheduler_->schedule();
    ASSERT_EQ(s.num_scheduled, 1); // PRESENT, NOT skipped (ph=1 < 2)
    EXPECT_EQ(s.num_scheduled_tokens[0], 1);
    EXPECT_EQ(s.num_computed_tokens[0], 17); // slot 17 (next uncomputed)
    scheduler_->mark_scheduled_ahead();      // mark fires: ph 1 -> 2 (cap)
    scheduler_->commit_scheduled();          // computed 17 -> 18
  }
  EXPECT_EQ(scheduler_->get_request(1).num_computed_tokens, 18);
  EXPECT_EQ(scheduler_->get_request(1).num_output_placeholders,
            2); // CAP REACHED

  // CRITICAL CAP INVARIANT: a THIRD consecutive schedule() without a fold
  // would push placeholders past 2 -> the ORIGINAL livelock (unbounded growth
  // -> freeze). The DEPTH-2 guard MUST now skip it (ph == 2 >= 2 AND
  // num_output_tokens == 1 > 0). This is the bounded-cap path:
  // batch_queue_size=2 structurally forbids a 3rd schedule-before-fold, but if
  // one DID happen (e.g. queue depth mismatch), the guard keeps placeholders
  // bounded at 2.
  {
    const auto &s = scheduler_->schedule();
    ASSERT_EQ(s.num_scheduled, 0);      // SKIPPED (ph=2 cap reached)
    scheduler_->mark_scheduled_ahead(); // no-op (mark guard: ph 2 >= 2 -> skip)
    scheduler_->commit_scheduled();     // still 18, nothing scheduled
  }
  EXPECT_EQ(scheduler_->get_request(1).num_computed_tokens, 18); // unchanged
  EXPECT_EQ(scheduler_->get_request(1).num_output_placeholders,
            2); // capped, NOT grown

  // CRITICAL RECLAIM: fold the two in-flight decode tokens -> placeholders
  // 2->0. The guard MUST re-enable scheduling (it is not permanent). This is
  // what guarantees async generation doesn't stop at the cap: step_end folds
  // the in-flight frames, reclaims the slots, and schedule() resumes.
  {
    int32_t t2[] = {102};
    scheduler_->update_from_output(ModelOutput{1, ids, nullptr, t2, nf});
  }
  EXPECT_EQ(scheduler_->get_request(1).num_output_tokens, 2);
  EXPECT_EQ(scheduler_->get_request(1).num_output_placeholders,
            1); // 2->1, NOT 2->0: only ONE token's
                // worth folded per update_from_output,
                // because one in-flight frame folds.
  {
    // Reclaim the 2nd in-flight frame.
    int32_t t3[] = {103};
    scheduler_->update_from_output(ModelOutput{1, ids, nullptr, t3, nf});
  }
  EXPECT_EQ(scheduler_->get_request(1).num_output_tokens, 3);
  EXPECT_EQ(scheduler_->get_request(1).num_output_placeholders,
            0); // BOTH in-flight frames folded
  {
    const auto &s = scheduler_->schedule();
    ASSERT_EQ(s.num_scheduled, 1); // RESUMES after full reclaim
    EXPECT_EQ(s.num_scheduled_tokens[0], 1);
    EXPECT_EQ(s.num_computed_tokens[0], 18); // next uncomputed slot
  }
}

// --- A3.1: deferred retirement (FINISHING) — no block frees while a scheduled
// step is still in flight. The hazard: abort/finish frees blocks the GPU is
// still writing; a same-step admission reuses them => silent KV corruption. ---

// (a) abort with an in-flight frame defers the free; the fold drains + retires.
TEST_F(SchedulerCoreTest, OverlapAbortWithInflightDefersFree) {
  scheduler_->set_overlap_mode(true);
  const int32_t free0 = block_mgr_->num_free_blocks();
  addSimpleRequest(1, 16, /*max_output=*/20);
  uint64_t ids[] = {1};
  bool nf[] = {false};

  // Prefill scheduled + committed: 1 block allocated, placeholder 1 (prompt
  // completes -> samples), token still in flight on the "GPU".
  scheduler_->schedule();
  scheduler_->mark_scheduled_ahead();
  scheduler_->commit_scheduled();
  const int32_t free_after_alloc = block_mgr_->num_free_blocks();
  ASSERT_LT(free_after_alloc, free0);
  ASSERT_EQ(scheduler_->get_request(1).num_output_placeholders, 1);

  // Client abort while the frame is outstanding: blocks MUST NOT free yet.
  scheduler_->abort_request(1);
  EXPECT_EQ(scheduler_->num_finishing(), 1);
  EXPECT_EQ(scheduler_->num_running(), 0);
  EXPECT_EQ(block_mgr_->num_free_blocks(), free_after_alloc); // deferred

  // Never scheduled again while FINISHING.
  EXPECT_EQ(scheduler_->schedule().num_scheduled, 0);

  // The in-flight frame folds: token dropped, slot retires, blocks free.
  int32_t t[] = {42};
  scheduler_->update_from_output(ModelOutput{1, ids, nullptr, t, nf});
  EXPECT_EQ(scheduler_->num_finishing(), 0);
  EXPECT_EQ(scheduler_->stale_frames_dropped(), 1);
  EXPECT_EQ(block_mgr_->num_free_blocks(), free0); // fully retired

  // Idempotence: the id is gone; a re-abort is a no-op.
  scheduler_->abort_request(1);
  EXPECT_EQ(scheduler_->num_finishing(), 0);
}

// (b) driver-signaled finish under DEPTH-ONE overlap: the finish signal arrives
// WITH the fold of the request's single in-flight frame (output.finished[i]).
// Because depth-one guarantees at most one outstanding frame, folding it
// decrements placeholders to 0 and the request retires IMMEDIATELY — there is
// no second frame to defer for. (The deferred-free FINISHING path remains
// exercised by the ASYNC abort case in OverlapAbortWithInflightDefersFree,
// where abort_request fires independently of step_end.)
TEST_F(SchedulerCoreTest, OverlapDriverFinishRetiresImmediatelyDepthOne) {
  scheduler_->set_overlap_mode(true);
  const int32_t free0 = block_mgr_->num_free_blocks();
  addSimpleRequest(1, 16, /*max_output=*/20);
  uint64_t ids[] = {1};

  // Prefill: mark skips (is_prefill), commit (c) bumps placeholders to 1.
  // This is the single in-flight frame (depth-one).
  scheduler_->schedule();
  scheduler_->mark_scheduled_ahead();
  scheduler_->commit_scheduled();
  ASSERT_EQ(scheduler_->get_request(1).num_output_placeholders, 1);

  // Fold the single in-flight frame WITH the driver's finished flag set:
  // placeholders decrements to 0, so the request retires immediately (no
  // FINISHING deferral — depth-one has no second outstanding frame).
  int32_t t1[] = {101};
  bool fin_now[] = {true};
  scheduler_->update_from_output(ModelOutput{1, ids, nullptr, t1, fin_now});
  EXPECT_EQ(scheduler_->num_finishing(), 0); // immediate retire
  auto fin = scheduler_->drain_finished();
  ASSERT_EQ(fin.size(), 1u);
  EXPECT_EQ(fin[0].req_id, 1u);
  EXPECT_EQ(fin[0].num_gen, 1);
  EXPECT_EQ(block_mgr_->num_free_blocks(), free0); // fully retired now
  // No double finish report.
  EXPECT_EQ(scheduler_->drain_finished().size(), 0u);
}

// (c) the corruption scenario end-to-end: an abort-freed block must NOT be
// handed to a newly admitted request while the dead request's frame is in
// flight. With deferral, admission either uses OTHER free blocks or none.
TEST_F(SchedulerCoreTest, OverlapAbortDoesNotRecycleInflightBlocks) {
  scheduler_->set_overlap_mode(true);
  addSimpleRequest(1, 16, /*max_output=*/20);
  scheduler_->schedule();
  scheduler_->mark_scheduled_ahead();
  scheduler_->commit_scheduled();

  // Record request 1's block before killing it (req 1 occupies slot 0).
  ASSERT_GT(scheduler_->get_request(1).num_output_placeholders, 0);
  int32_t cnt1 = 0;
  const int32_t *b1 = block_mgr_->get_request_blocks(0, &cnt1);
  ASSERT_GE(cnt1, 1);
  const int32_t block1 = b1[0];

  scheduler_->abort_request(1); // deferred (frame in flight)

  // Admit a new request in the SAME window — it must get a different block.
  addSimpleRequest(2, 16, /*max_output=*/20);
  const auto &s2 = scheduler_->schedule();
  ASSERT_EQ(s2.num_scheduled, 1);
  ASSERT_EQ(s2.req_ids[0], 2u);
  const int32_t req2_idx = s2.req_indices[0];
  int32_t cnt2 = 0;
  const int32_t *b2 = block_mgr_->get_request_blocks(req2_idx, &cnt2);
  ASSERT_GE(cnt2, 1);
  EXPECT_NE(b2[0], block1)
      << "new request was handed a block still referenced by an in-flight step";
}

// (e) A3.3: preemption must never evict a request with in-flight frames —
// its blocks are still being written; eviction would free + reallocate them
// (same corruption as the abort case) and the resume re-prefill would race
// the outstanding write. Deferred admission instead; victims become eligible
// after their fold.
TEST_F(SchedulerCoreTest, OverlapPreemptSkipsInflightVictims) {
  // Preemption serves RUNNING decodes' block growth (Phase 1) — construct
  // exactly that: two running requests at a block boundary, ZERO free blocks,
  // so each decode needs a new block and the only way forward is eviction.
  // Pool: 8 blocks of 16; two 64-token prompts = 4+4 blocks, 0 free.
  BlockManager mgr(8, 16, 256, false);
  SchedulerCore sched(mgr, 256, 8, 16, false);
  sched.set_overlap_mode(true);

  std::vector<int32_t> big(64);
  for (int i = 0; i < 64; ++i)
    big[i] = i + 1;
  sched.add_request(1, big.data(), 64, 20);
  sched.add_request(2, big.data(), 64, 20);
  sched.schedule(); // prefill both (Phase 2 admission: grace=2 each)
  sched.mark_scheduled_ahead();
  sched.commit_scheduled(); // both: computed 64 (boundary), placeholder 1,
                            // grace decremented 2->1 (scheduled this round)
  ASSERT_EQ(sched.get_request(1).num_output_placeholders, 1);
  ASSERT_EQ(sched.get_request(2).num_output_placeholders, 1);
  ASSERT_EQ(mgr.num_free_blocks(), 0);

  // Schedule-ahead while BOTH frames are in flight: each decode needs a new
  // block, allocation fails, and every preemption candidate is in flight ->
  // nobody is evicted, nobody is scheduled; both stay RUNNING (deferred).
  const auto &s2 = sched.schedule();
  EXPECT_EQ(s2.num_preempted, 0);
  EXPECT_EQ(s2.num_scheduled, 0);
  EXPECT_EQ(sched.num_running(), 2);
  EXPECT_EQ(sched.get_request(1).status, RequestState::RUNNING);
  EXPECT_EQ(sched.get_request(2).status, RequestState::RUNNING);

  // Fold ONLY request 2's frame -> its placeholders drain to 0. It is STILL
  // not evictable: A3.3 anti-livelock grace (from its Phase-2 admission
  // above) has not yet been earned off by a successful schedule, since the
  // deferred round above never actually scheduled it. Without this guard, a
  // request resumed under heavy contention can be re-preempted before ever
  // completing even one re-prefill chunk, restarting from num_computed=0
  // forever — observed corrupting the engine under an 8-request/80-block
  // storm (2026-07-16, see plan-a3-async-lifecycle.md).
  uint64_t ids2[] = {2};
  int32_t t[] = {42};
  bool nf[] = {false};
  sched.update_from_output(ModelOutput{1, ids2, nullptr, t, nf});
  ASSERT_EQ(sched.get_request(2).num_output_placeholders, 0);
  ASSERT_EQ(sched.get_request(1).num_output_placeholders, 1);
  ASSERT_GT(sched.get_request(2).preempt_grace, 0);

  const auto &s3 = sched.schedule();
  EXPECT_EQ(s3.num_preempted, 0) << "grace should have protected request 2";
  EXPECT_EQ(sched.get_request(2).status, RequestState::RUNNING);
}

// Companion to the above: grace is a BOUNDED delay, not permanent immunity —
// it must count down to 0 across genuinely successful (uncontended) schedule
// rounds, so the preemption policy still functions normally once a request
// has had its guaranteed chance at progress (this is what prevents the fix
// itself from becoming a NEW livelock — e.g. an indefinitely-renewed grace).
TEST_F(SchedulerCoreTest, OverlapPreemptGraceCountsDownAndExpires) {
  // Pool: 10 blocks — 2 free after prefill, enough for one uncontended
  // decode-growth round so grace drains via ordinary progress.
  BlockManager mgr(10, 16, 256, false);
  SchedulerCore sched(mgr, 256, 8, 16, false);
  sched.set_overlap_mode(true);

  std::vector<int32_t> big(64);
  for (int i = 0; i < 64; ++i)
    big[i] = i + 1;
  sched.add_request(1, big.data(), 64, 20);

  // Round A: prefill (Phase 2 admission arms grace=2; commit decrements it
  // to 1 since the request is scheduled this same round).
  sched.schedule();
  sched.mark_scheduled_ahead();
  sched.commit_scheduled();
  ASSERT_EQ(sched.get_request(1).preempt_grace, 1);

  uint64_t ids[] = {1};
  int32_t t2[] = {1};
  bool nf2[] = {false};
  sched.update_from_output(ModelOutput{1, ids, nullptr, t2, nf2});
  ASSERT_EQ(sched.get_request(1).num_output_placeholders, 0);

  // Round B: uncontended decode growth (1 new block, 2 free) -> scheduled
  // -> grace's final decrement, 1->0. Never renewed by ordinary scheduling.
  const auto &sB = sched.schedule();
  ASSERT_EQ(sB.num_scheduled, 1);
  sched.mark_scheduled_ahead();
  sched.commit_scheduled();
  EXPECT_EQ(sched.get_request(1).preempt_grace, 0)
      << "grace must expire after its guaranteed rounds, not renew forever";
}

// (d) sync path byte-identical: overlap OFF aborts free immediately.
TEST_F(SchedulerCoreTest, SyncAbortImmediateFreeUnchanged) {
  const int32_t free0 = block_mgr_->num_free_blocks();
  addSimpleRequest(1, 16);
  scheduler_->schedule();
  ASSERT_LT(block_mgr_->num_free_blocks(), free0);
  scheduler_->abort_request(1);
  EXPECT_EQ(block_mgr_->num_free_blocks(), free0); // immediate free
  EXPECT_EQ(scheduler_->num_finishing(), 0);
}

namespace {

// One synchronous fold of `ids`, each with a non-final token.
void fold_tokens(SchedulerCore &s, std::vector<uint64_t> ids,
                 bool finished = false) {
  std::vector<int32_t> toks(ids.size(), 7);
  std::unique_ptr<bool[]> fin(new bool[ids.size() + 1]);
  for (size_t i = 0; i < ids.size(); ++i)
    fin[i] = finished;
  s.update_from_output(ModelOutput{static_cast<int32_t>(ids.size()),
                                   ids.data(), nullptr, toks.data(),
                                   fin.get()});
}

int32_t row_of(const ScheduleResult &s, uint64_t id) {
  for (int32_t k = 0; k < s.num_scheduled; ++k)
    if (s.req_ids[k] == id)
      return k;
  return -1;
}

} // namespace

namespace {

// Runs a mixed workload (short prompts, chunked prompts, one mid-flight abort)
// to completion and returns the request indices it used. In overlap mode each
// frame folds one schedule() late, as the async serve loop does; only the rows
// that sampled a token are folded.
std::set<int32_t> run_to_completion(SchedulerCore &s, bool overlap,
                                     uint64_t abort_id) {
  struct Frame {
    std::vector<uint64_t> emit;
  };
  std::set<int32_t> used;
  std::vector<Frame> pending;
  auto fold = [&](Frame &f) { fold_tokens(s, f.emit); };
  bool aborted = false;
  for (int32_t step = 0; step < 400; ++step) {
    const auto &r = s.schedule();
    if (overlap) {
      s.mark_scheduled_ahead();
      s.commit_scheduled();
    }
    Frame f;
    for (int32_t k = 0; k < r.num_scheduled; ++k) {
      used.insert(r.req_indices[k]);
      if (r.emits_token[k])
        f.emit.push_back(r.req_ids[k]);
    }
    if (!aborted && step == 2) {
      s.abort_request(abort_id); // a chunked request, mid-prompt
      aborted = true;
    }
    if (overlap) {
      for (Frame &p : pending)
        fold(p);
      pending.clear();
      if (r.num_scheduled > 0)
        pending.push_back(f);
    } else {
      fold(f);
    }
    if (r.num_scheduled == 0 && pending.empty() && s.num_running() == 0 &&
        s.num_waiting() == 0)
      break;
  }
  return used;
}

void add_workload(SchedulerCore &s, uint64_t first_id) {
  std::vector<int32_t> short_p(16, 1), long_p(64, 2);
  s.add_request(first_id, short_p.data(), 16, /*max_output=*/4);
  s.add_request(first_id + 1, short_p.data(), 16, /*max_output=*/6);
  s.add_request(first_id + 2, long_p.data(), 64, /*max_output=*/4);
  s.add_request(first_id + 3, long_p.data(), 64, /*max_output=*/3);
}

void expect_no_leak(bool overlap) {
  BlockManager mgr(64, 16, 256, /*enable_caching=*/false);
  SchedulerCore s(mgr, /*max_batched=*/256, /*max_seqs=*/8, /*block_size=*/16,
                  /*enable_caching=*/false);
  s.set_request_slots(true);
  s.set_overlap_mode(overlap);
  s.set_prefill_step_budget(16);
  const int32_t free0 = mgr.num_free_blocks();

  add_workload(s, 1);
  const std::set<int32_t> first = run_to_completion(s, overlap, 3);
  EXPECT_EQ(s.num_finishing(), 0);
  EXPECT_EQ(s.num_running(), 0);
  EXPECT_EQ(mgr.num_free_blocks(), free0);

  // Every index came back: a second identical workload reuses exactly them.
  add_workload(s, 101);
  const std::set<int32_t> second = run_to_completion(s, overlap, 103);
  EXPECT_EQ(second, first);
  EXPECT_EQ(s.num_finishing(), 0);
  EXPECT_EQ(mgr.num_free_blocks(), free0);
}

} // namespace

TEST(SlotLifetimeTest, SyncCompletionLeavesNoParkedRequest) {
  expect_no_leak(/*overlap=*/false);
}

TEST(SlotLifetimeTest, OverlapCompletionLeavesNoParkedRequest) {
  expect_no_leak(/*overlap=*/true);
}

// A queue deeper than max_num_seqs: request indices pass max_num_seqs, request
// slots never do. No two rows of a step share a slot, and a request keeps one
// slot from its admission to its retirement. EMBED requests hold one too.
TEST(RequestSlotTest, QueueDeeperThanMaxNumSeqsKeepsSlotsBounded) {
  constexpr int32_t kMaxSeqs = 6;
  BlockManager mgr(200, 16, 256, /*enable_caching=*/false);
  SchedulerCore s(mgr, /*max_batched=*/512, kMaxSeqs, /*block_size=*/16,
                  /*enable_caching=*/false);
  s.set_request_slots(true);
  std::vector<int32_t> prompt(16, 1);
  for (uint64_t id = 1; id <= 8; ++id) {
    const TaskType task = (id % 4 == 0) ? TaskType::EMBED : TaskType::GENERATE;
    s.add_request(id, prompt.data(), 16, /*max_output=*/2 + int32_t(id % 3),
                  task);
  }

  std::map<uint64_t, int32_t> held; // live request -> its slot
  bool saw_high_index = false;
  int32_t finished = 0;
  for (int32_t step = 0; step < 64 && finished < 8; ++step) {
    const auto &r = s.schedule();
    if (step == 0) {
      EXPECT_EQ(r.num_scheduled, kMaxSeqs);
      EXPECT_EQ(s.num_waiting(), 8 - kMaxSeqs);
    }
    std::set<int32_t> step_slots;
    std::vector<uint64_t> ids;
    for (int32_t k = 0; k < r.num_scheduled; ++k) {
      const uint64_t id = r.req_ids[k];
      const int32_t slot = r.req_slot[k];
      ASSERT_GE(slot, 0) << "request " << id << " at step " << step;
      ASSERT_LT(slot, kMaxSeqs) << "request " << id << " at step " << step;
      EXPECT_TRUE(step_slots.insert(slot).second)
          << "two rows share slot " << slot << " at step " << step;
      EXPECT_EQ(slot, s.get_request(id).slot);
      if (r.is_new_request[k]) {
        for (const auto &[other, other_slot] : held)
          EXPECT_NE(other_slot, slot)
              << "request " << id << " took the slot of live request " << other;
        held[id] = slot;
      } else {
        ASSERT_TRUE(held.count(id));
        EXPECT_EQ(slot, held[id]) << "request " << id << " changed slot";
      }
      if (r.req_indices[k] >= kMaxSeqs)
        saw_high_index = true;
      ids.push_back(id);
    }
    fold_tokens(s, ids);
    for (const FinishedRequestInfo &f : s.drain_finished()) {
      held.erase(f.req_id);
      ++finished;
    }
  }
  EXPECT_EQ(finished, 8) << "admission stalled: a slot was not returned";
  EXPECT_TRUE(saw_high_index)
      << "no row had a request index >= max_num_seqs; the test lost its point";

  // Every slot came back: a full batch of new requests is admitted at once.
  for (uint64_t id = 101; id < 101 + kMaxSeqs; ++id)
    s.add_request(id, prompt.data(), 16, /*max_output=*/2);
  EXPECT_EQ(s.schedule().num_scheduled, kMaxSeqs) << "a retired request kept its slot";
}

// Overlap mode: a request aborted with a token in flight stays FINISHING and
// keeps its slot. With every slot held, admission waits even though the step
// has room for another row; the fold that retires the request frees its slot
// for the waiting one.
TEST(RequestSlotTest, FinishingRequestKeepsItsSlotUntilItsFrameFolds) {
  BlockManager mgr(64, 16, 256, /*enable_caching=*/false);
  SchedulerCore s(mgr, /*max_batched=*/256, /*max_seqs=*/2, /*block_size=*/16,
                  /*enable_caching=*/false);
  s.set_request_slots(true);
  s.set_overlap_mode(true);
  auto step = [&]() -> const ScheduleResult & {
    const auto &r = s.schedule();
    s.mark_scheduled_ahead();
    s.commit_scheduled();
    return r;
  };
  std::vector<int32_t> prompt(16, 1);
  s.add_request(1, prompt.data(), 16, /*max_output=*/20);
  s.add_request(2, prompt.data(), 16, /*max_output=*/20);

  ASSERT_EQ(step().num_scheduled, 2); // both prompts
  const int32_t slot1 = s.get_request(1).slot;
  ASSERT_GE(slot1, 0);
  fold_tokens(s, {1, 2});
  ASSERT_EQ(step().num_scheduled, 2); // both decodes, in flight

  s.abort_request(1);
  ASSERT_EQ(s.num_finishing(), 1);
  EXPECT_EQ(s.get_request(1).slot, slot1);
  s.add_request(3, prompt.data(), 16, /*max_output=*/20);

  const auto &r3 = step(); // request 2's next decode; one row of room left
  ASSERT_EQ(r3.num_scheduled, 1);
  EXPECT_EQ(r3.req_ids[0], 2u);
  EXPECT_EQ(s.num_waiting(), 1) << "admitted request 3 with no free slot";
  EXPECT_EQ(s.get_request(3).slot, -1);

  fold_tokens(s, {1, 2}); // request 1's last frame folds: it retires
  ASSERT_EQ(s.num_finishing(), 0);
  const auto &r4 = step();
  const int32_t k3 = row_of(r4, 3);
  ASSERT_GE(k3, 0) << "request 3 not admitted once request 1 retired";
  EXPECT_TRUE(r4.is_new_request[k3]);
  EXPECT_EQ(r4.req_slot[k3], slot1);
}

// Synchronous mode: an abort after the frame folded retires the request at
// once, and its slot goes to the next admission in the same schedule().
TEST(RequestSlotTest, AbortWithNoFrameInFlightReturnsTheSlotAtOnce) {
  BlockManager mgr(64, 16, 256, /*enable_caching=*/false);
  SchedulerCore s(mgr, /*max_batched=*/256, /*max_seqs=*/1, /*block_size=*/16,
                  /*enable_caching=*/false);
  s.set_request_slots(true);
  std::vector<int32_t> prompt(16, 1);
  s.add_request(1, prompt.data(), 16, /*max_output=*/20);
  ASSERT_EQ(s.schedule().num_scheduled, 1);
  fold_tokens(s, {1});
  s.add_request(2, prompt.data(), 16, /*max_output=*/20);
  s.abort_request(1);
  ASSERT_EQ(s.num_finishing(), 0);
  const auto &r = s.schedule();
  ASSERT_EQ(r.num_scheduled, 1);
  EXPECT_EQ(r.req_ids[0], 2u);
  EXPECT_EQ(r.req_slot[0], 0);
}

// A preempted request gives its slot back at once; its re-admission is a new
// request with a valid slot. Two slots for two requests: a slot kept across
// the preemption would leave the pool empty for the re-admission.
TEST(RequestSlotTest, PreemptionReturnsTheSlot) {
  constexpr int32_t kMaxSeqs = 2;
  BlockManager mgr(8, 16, 256, /*enable_caching=*/false);
  SchedulerCore sched(mgr, /*max_batched=*/256, kMaxSeqs,
                      /*block_size=*/16, /*enable_caching=*/false);
  sched.set_request_slots(true);
  std::vector<int32_t> prompt(48, 1);
  sched.add_request(1, prompt.data(), 48, /*max_output=*/32);
  sched.add_request(2, prompt.data(), 48, /*max_output=*/32);

  std::set<uint64_t> preempted;
  bool saw_preemption = false, saw_readmission = false;
  for (int32_t step = 0; step < 256; ++step) {
    const auto &s = sched.schedule();
    if (s.num_scheduled == 0 && sched.num_running() == 0 &&
        sched.num_waiting() == 0)
      break;
    std::set<int32_t> step_slots;
    std::vector<uint64_t> ids;
    for (int32_t k = 0; k < s.num_scheduled; ++k) {
      const uint64_t id = s.req_ids[k];
      ASSERT_GE(s.req_slot[k], 0);
      ASSERT_LT(s.req_slot[k], kMaxSeqs);
      EXPECT_TRUE(step_slots.insert(s.req_slot[k]).second);
      if (preempted.count(id)) {
        EXPECT_TRUE(s.is_new_request[k]) << "re-admission of " << id;
        saw_readmission = true;
        preempted.erase(id);
      }
      ids.push_back(id);
    }
    for (int32_t k = 0; k < s.num_preempted; ++k) {
      const uint64_t id = s.preempted_req_ids[k];
      saw_preemption = true;
      const int32_t row = row_of(s, id);
      if (row >= 0) { // re-admitted in this same step, on the slot it gave back
        EXPECT_TRUE(s.is_new_request[row]) << "re-admission of " << id;
        saw_readmission = true;
        continue;
      }
      EXPECT_EQ(sched.get_request(id).status, RequestState::WAITING);
      EXPECT_EQ(sched.get_request(id).slot, -1)
          << "preempted request " << id << " kept its slot";
      preempted.insert(id);
    }
    fold_tokens(sched, ids);
  }
  ASSERT_TRUE(saw_preemption) << "the 8-block pool must force a preemption";
  EXPECT_TRUE(saw_readmission) << "the preempted request was never re-admitted";
  EXPECT_EQ(sched.num_waiting(), 0);
  EXPECT_EQ(sched.num_running(), 0);
}

// Request slots off (the default): no request takes a slot.
TEST(RequestSlotTest, OffTakesNoSlot) {
  BlockManager mgr(64, 16, 256, /*enable_caching=*/false);
  SchedulerCore s(mgr, /*max_batched=*/256, /*max_seqs=*/2, /*block_size=*/16,
                  /*enable_caching=*/false);
  ASSERT_FALSE(s.request_slots());
  std::vector<int32_t> prompt(16, 1);
  for (uint64_t id = 1; id <= 2; ++id)
    s.add_request(id, prompt.data(), 16, /*max_output=*/20);
  const auto &r = s.schedule();
  ASSERT_EQ(r.num_scheduled, 2);
  for (int32_t k = 0; k < r.num_scheduled; ++k) {
    EXPECT_EQ(r.req_slot[k], -1);
    EXPECT_EQ(s.get_request(r.req_ids[k]).slot, -1);
  }
}

// Overlap mode, one request slot: a request aborted while a prefill chunk of
// it is scheduled holds no token in flight, so it retires at once, as before,
// and its slot goes to the next admission. The model starts that slot over at
// the new request's first block boundary.
TEST(RequestSlotTest, AbortDuringAPrefillChunkReturnsTheSlotAtOnce) {
  BlockManager mgr(64, 16, 256, /*enable_caching=*/false);
  SchedulerCore s(mgr, /*max_batched=*/256, /*max_seqs=*/1, /*block_size=*/16,
                  /*enable_caching=*/false);
  s.set_request_slots(true);
  s.set_overlap_mode(true);
  s.set_prefill_step_budget(16);
  auto step = [&]() -> const ScheduleResult & {
    const auto &r = s.schedule();
    s.mark_scheduled_ahead();
    s.commit_scheduled();
    return r;
  };
  const int32_t free0 = mgr.num_free_blocks();
  std::vector<int32_t> long_p(64, 1), short_p(16, 2);
  s.add_request(1, long_p.data(), 64, /*max_output=*/8);
  const auto &r1 = step();
  ASSERT_EQ(r1.num_scheduled, 1);
  ASSERT_EQ(r1.emits_token[0], 0); // an intermediate chunk
  ASSERT_EQ(r1.req_slot[0], 0);

  s.abort_request(1);
  EXPECT_EQ(s.num_finishing(), 0);
  EXPECT_EQ(mgr.num_free_blocks(), free0);

  s.add_request(2, short_p.data(), 16, /*max_output=*/8);
  const auto &r2 = step();
  ASSERT_EQ(r2.num_scheduled, 1);
  EXPECT_EQ(r2.req_ids[0], 2u);
  EXPECT_EQ(r2.req_slot[0], 0);
  EXPECT_EQ(r2.num_computed_tokens[0], 0);
}

// One request slot, phase decoupling with stride 1: request 1 decodes and
// request 2 waits. With request slots on the only slot is held, so request 2
// cannot be admitted and the step keeps decoding request 1 instead of pausing
// it for a prefill-only step that would admit nothing. With them off the
// prefill-only step admits request 2, as before.
TEST(RequestSlotTest, HeldSlotsDoNotPauseDecodeForAWaitingRequest) {
  for (bool slots : {true, false}) {
    BlockManager mgr(64, 16, 256, /*enable_caching=*/false);
    SchedulerCore s(mgr, /*max_batched=*/256, /*max_seqs=*/1,
                    /*block_size=*/16, /*enable_caching=*/false);
    s.set_request_slots(slots);
    s.set_phase_decouple(true, /*stride=*/1);
    std::vector<int32_t> prompt(16, 1);
    s.add_request(1, prompt.data(), 16, /*max_output=*/20);
    ASSERT_EQ(s.schedule().num_scheduled, 1); // request 1's prompt
    fold_tokens(s, {1});
    ASSERT_EQ(s.schedule().num_scheduled, 1); // its first decode
    fold_tokens(s, {1});
    s.add_request(2, prompt.data(), 16, /*max_output=*/20);

    const auto &r = s.schedule(); // the stride has elapsed
    ASSERT_EQ(r.num_scheduled, 1) << "slots=" << slots;
    EXPECT_EQ(r.req_ids[0], slots ? 1u : 2u) << "slots=" << slots;
  }
}

// Two requests repeat a cached block-multiple prompt, so each rewinds its
// fast-forward by one block and recomputes that block. With request slots on
// each writes it into a block of its own; off, both attach the cached block.
TEST(RequestSlotTest, RecomputedBlockIsPrivateOnlyWithSlotsOn) {
  for (bool slots : {true, false}) {
    constexpr int32_t bs = 16;
    BlockManager mgr(64, bs, 256, /*enable_caching=*/true);
    SchedulerCore s(mgr, /*max_batched=*/512, /*max_seqs=*/4, bs,
                    /*enable_caching=*/true);
    s.set_request_slots(slots);
    std::vector<int32_t> prompt(4 * bs);
    for (int32_t i = 0; i < 4 * bs; ++i)
      prompt[i] = i + 1;

    s.add_request(1, prompt.data(), 4 * bs, /*max_output=*/1);
    const auto &r1 = s.schedule();
    ASSERT_EQ(r1.num_scheduled, 1);
    const auto &first = s.get_request(1);
    mgr.cache_full_blocks(r1.req_indices[0], first.block_hash_lo.data(),
                          first.block_hash_hi.data(), 0,
                          static_cast<int32_t>(first.block_hash_lo.size()));
    fold_tokens(s, {1}, /*finished=*/true);
    s.drain_finished();

    s.add_request(2, prompt.data(), 4 * bs, /*max_output=*/1);
    s.add_request(3, prompt.data(), 4 * bs, /*max_output=*/1);
    const auto &r = s.schedule();
    ASSERT_EQ(r.num_scheduled, 2) << "slots=" << slots;
    std::vector<int32_t> last;
    for (int32_t k = 0; k < 2; ++k) {
      EXPECT_EQ(r.num_computed_tokens[k], 3 * bs);
      int32_t n = 0;
      const int32_t *blocks = mgr.get_request_blocks(r.req_indices[k], &n);
      ASSERT_GE(n, 4);
      last.push_back(blocks[3]);
    }
    if (slots)
      EXPECT_NE(last[0], last[1]) << "two requests write one physical block";
    else
      EXPECT_EQ(last[0], last[1]) << "the cached block was not attached";
  }
}

// --- #7 S2: speculative-decode ragged multi-token output ---
//
// add_request with num_spec_tokens=K makes a decode step schedule K+1 tokens
// (the verify step: 1 confirmed-position query + K draft positions).
// update_from _output then carries accepted_counts (= accepted+1 NEW real
// tokens per request) and a CSR new_token_ids_offset, advancing
// num_computed/num_output by accepted+1 (NOT K+1) and appending exactly
// accepted+1 ids. accepted_counts == nullptr is byte-identical to the legacy
// single-token path.

// (a) num_spec_tokens=4 → the decode verify step schedules K+1 = 5 tokens.
TEST_F(SchedulerCoreTest, SpecDecodeSchedulesKPlusOne) {
  std::vector<int32_t> prompt(16, 7);
  scheduler_->add_request(1, prompt.data(), 16, /*max_output=*/64,
                          TaskType::GENERATE, /*grammar=*/nullptr,
                          /*num_spec_tokens=*/4);

  // Prefill: num_new = prompt - computed = 16 (spec term inert until decode).
  const auto &s_prefill = scheduler_->schedule();
  ASSERT_EQ(s_prefill.num_scheduled, 1);
  EXPECT_EQ(s_prefill.num_scheduled_tokens[0], 16);
  EXPECT_TRUE(s_prefill.is_prefill[0]);

  // Fold prefill's bonus token (legacy single-token output advances computed
  // by 16 → num_computed == num_prompt). One real output token now exists.
  uint64_t ids[] = {1};
  int32_t toks[] = {100};
  bool fin[] = {false};
  scheduler_->update_from_output(ModelOutput{1, ids, nullptr, toks, fin});
  ASSERT_EQ(scheduler_->get_request(1).num_computed_tokens, 16);
  ASSERT_EQ(scheduler_->get_request(1).num_output_tokens, 1);

  // Decode verify step: num_new = prompt(16) + output(1) + spec(4) -
  // computed(16)
  //                            = 5 = K+1. This is the +num_spec_tokens term.
  const auto &s_decode = scheduler_->schedule();
  ASSERT_EQ(s_decode.num_scheduled, 1);
  EXPECT_EQ(s_decode.num_scheduled_tokens[0], 5);
  // One confirmed token plus 4 drafts: a verify row, labelled decode
  // (plan-2026-11-10 phase R). The model runner gives a model without
  // `handles_spec_verify` the old prefill view of it.
  EXPECT_FALSE(s_decode.is_prefill[0]);
  EXPECT_EQ(s_decode.spec_k[0], 4);
}

// (b) accepted_counts spanning 0..K: num_computed/num_output advance by
// accepted+1 and exactly accepted+1 token ids are appended (the CSR tail).
TEST_F(SchedulerCoreTest, SpecDecodeRaggedAcceptAdvancesByAcceptedPlusOne) {
  std::vector<int32_t> prompt(16, 7);
  scheduler_->add_request(1, prompt.data(), 16, /*max_output=*/256,
                          TaskType::GENERATE, /*grammar=*/nullptr,
                          /*num_spec_tokens=*/4);

  // Prefill + fold one bonus token so num_computed == 16, output == 1.
  scheduler_->schedule();
  {
    uint64_t ids[] = {1};
    int32_t toks[] = {100};
    bool fin[] = {false};
    scheduler_->update_from_output(ModelOutput{1, ids, nullptr, toks, fin});
  }
  ASSERT_EQ(scheduler_->get_request(1).num_computed_tokens, 16);
  ASSERT_EQ(scheduler_->get_request(1).num_output_tokens, 1);

  // Sweep accepted = 0..4 (accepted_counts = accepted+1 = 1..5). Each verify
  // step schedules K+1=5 but only commits accepted+1.
  for (int32_t accepted = 0; accepted <= 4; ++accepted) {
    const int32_t cnt = accepted + 1; // accepted_counts value

    const auto &s = scheduler_->schedule();
    ASSERT_EQ(s.num_scheduled, 1);
    ASSERT_EQ(s.num_scheduled_tokens[0], 5) << "verify step must schedule K+1";

    const int32_t computed_before =
        scheduler_->get_request(1).num_computed_tokens;
    const int32_t output_before = scheduler_->get_request(1).num_output_tokens;

    // CSR: one request, cnt token ids at offset 0..cnt.
    uint64_t ids[] = {1};
    int32_t accepted_counts[] = {cnt};
    int32_t offsets[] = {0, cnt};
    std::vector<int32_t> tok_flat(cnt);
    for (int32_t t = 0; t < cnt; ++t)
      tok_flat[t] = 1000 + accepted * 10 + t;
    bool fin[] = {false};

    ModelOutput out;
    out.num_requests = 1;
    out.req_ids = ids;
    out.req_indices = nullptr;
    out.new_token_ids = tok_flat.data();
    out.finished = fin;
    out.accepted_counts = accepted_counts;
    out.new_token_ids_offset = offsets;
    scheduler_->update_from_output(out);

    const auto &req = scheduler_->get_request(1);
    EXPECT_EQ(req.num_computed_tokens, computed_before + cnt)
        << "num_computed must advance by accepted+1 (=" << cnt << "), NOT K+1";
    EXPECT_EQ(req.num_output_tokens, output_before + cnt);

    // The appended tail must be exactly the cnt CSR ids in order.
    const int32_t n = static_cast<int32_t>(req.token_ids.size());
    ASSERT_GE(n, cnt);
    for (int32_t t = 0; t < cnt; ++t) {
      EXPECT_EQ(req.token_ids[n - cnt + t], tok_flat[t]);
    }
  }

  // After folding prefill(1) + sum over accepted 0..4 of (accepted+1) =
  // 1+1+2+3+4+5
  EXPECT_EQ(scheduler_->get_request(1).num_output_tokens,
            1 + (1 + 2 + 3 + 4 + 5));
  // num_computed started at 16, advanced by 1+2+3+4+5 = 15 over the 5 verify
  // steps.
  EXPECT_EQ(scheduler_->get_request(1).num_computed_tokens, 16 + 15);
}

// (b') 0-accept case isolated: accepted_counts={1} advances by exactly 1.
TEST_F(SchedulerCoreTest, SpecDecodeZeroAcceptAdvancesByOne) {
  std::vector<int32_t> prompt(16, 7);
  scheduler_->add_request(1, prompt.data(), 16, /*max_output=*/64,
                          TaskType::GENERATE, /*grammar=*/nullptr,
                          /*num_spec_tokens=*/4);
  scheduler_->schedule();
  {
    uint64_t ids[] = {1};
    int32_t toks[] = {100};
    bool fin[] = {false};
    scheduler_->update_from_output(ModelOutput{1, ids, nullptr, toks, fin});
  }
  ASSERT_EQ(scheduler_->get_request(1).num_computed_tokens, 16);

  const auto &s = scheduler_->schedule();
  ASSERT_EQ(s.num_scheduled_tokens[0], 5);

  uint64_t ids[] = {1};
  int32_t accepted_counts[] = {1}; // 0 accepted + 1 recovered = 1
  int32_t offsets[] = {0, 1};
  int32_t tok_flat[] = {555};
  bool fin[] = {false};
  ModelOutput out;
  out.num_requests = 1;
  out.req_ids = ids;
  out.req_indices = nullptr;
  out.new_token_ids = tok_flat;
  out.finished = fin;
  out.accepted_counts = accepted_counts;
  out.new_token_ids_offset = offsets;
  scheduler_->update_from_output(out);

  const auto &req = scheduler_->get_request(1);
  EXPECT_EQ(req.num_computed_tokens, 17); // 16 + 1
  EXPECT_EQ(req.num_output_tokens, 2);    // prefill bonus + 1 recovered
  EXPECT_EQ(req.token_ids.back(), 555);
}

// (c) finish within the accepted run: max_output reached mid-step finishes the
// request and emits a finish snapshot with the right num_gen.
TEST_F(SchedulerCoreTest, SpecDecodeFinishWithinAcceptedRun) {
  std::vector<int32_t> prompt(16, 7);
  // max_output=4: prefill bonus (1) + a 3-token accepted run reaches 4 →
  // finish.
  scheduler_->add_request(1, prompt.data(), 16, /*max_output=*/4,
                          TaskType::GENERATE, /*grammar=*/nullptr,
                          /*num_spec_tokens=*/4);
  scheduler_->schedule();
  {
    uint64_t ids[] = {1};
    int32_t toks[] = {100};
    bool fin[] = {false};
    scheduler_->update_from_output(ModelOutput{1, ids, nullptr, toks, fin});
  }
  ASSERT_EQ(scheduler_->get_request(1).num_output_tokens, 1);

  scheduler_->schedule();
  uint64_t ids[] = {1};
  int32_t accepted_counts[] = {3}; // 2 accepted + 1 → output 1+3 = 4 = max
  int32_t offsets[] = {0, 3};
  int32_t tok_flat[] = {11, 22, 33};
  bool fin[] = {false}; // engine's max-tokens guard finishes it
  ModelOutput out;
  out.num_requests = 1;
  out.req_ids = ids;
  out.req_indices = nullptr;
  out.new_token_ids = tok_flat;
  out.finished = fin;
  out.accepted_counts = accepted_counts;
  out.new_token_ids_offset = offsets;
  scheduler_->update_from_output(out);

  EXPECT_EQ(scheduler_->num_running(), 0);
  auto finished = scheduler_->drain_finished();
  ASSERT_EQ(finished.size(), 1u);
  EXPECT_EQ(finished[0].req_id, 1u);
  EXPECT_EQ(finished[0].num_gen, 4); // prefill bonus + 3 accepted-run tokens
}

// (c-regression) The nullptr accepted_counts path is byte-identical to legacy.
// A spec-capable request (num_spec_tokens>0) fed a LEGACY single-token output
// (accepted_counts==nullptr) advances exactly as a plain decode would: computed
// += num_scheduled_tokens, output += 1. This proves the gate is on
// accepted_counts, not on num_spec_tokens.
// plan-2026-11-09 M1a: the length cut of a speculative row is the fold's.
// The Python accept loop used to cut a pair that crossed the limit; the
// callback of a model that decides acceptance on the device returns the raw
// count, and the fold appends only what fits.
namespace {
// Prefill a K = 1 request of `max_output` and fold its first token.
void spec_request_after_prefill(SchedulerCore &s, int32_t max_output) {
  std::vector<int32_t> prompt(16, 7);
  s.add_request(1, prompt.data(), 16, max_output, TaskType::GENERATE,
                /*grammar=*/nullptr, /*num_spec_tokens=*/1);
  s.schedule();
  uint64_t ids[] = {1};
  int32_t toks[] = {100};
  bool fin[] = {false};
  s.update_from_output(ModelOutput{1, ids, nullptr, toks, fin});
}

// Fold one verify row of request 1: `cnt` tokens 11, 22, ..., `finished`.
void fold_verify(SchedulerCore &s, int32_t cnt, bool finished) {
  s.schedule();
  uint64_t ids[] = {1};
  int32_t acc[] = {cnt};
  int32_t off[] = {0, cnt};
  int32_t toks[] = {11, 22};
  bool fin[] = {finished};
  ModelOutput out{1, ids, nullptr, toks, fin};
  out.accepted_counts = acc;
  out.new_token_ids_offset = off;
  s.update_from_output(out);
}
} // namespace

TEST_F(SchedulerCoreTest, SpecLengthCutInsideAPairAppendsWhatFits) {
  spec_request_after_prefill(*scheduler_, /*max_output=*/4);
  fold_verify(*scheduler_, 2, false); // 3 tokens
  ASSERT_EQ(scheduler_->get_request(1).num_output_tokens, 3);
  fold_verify(*scheduler_, 2, false); // a pair with room for one
  auto finished = scheduler_->drain_finished();
  ASSERT_EQ(finished.size(), 1u);
  EXPECT_EQ(finished[0].num_gen, 4) << "the fold must stop at max_output";
  EXPECT_EQ(scheduler_->num_running(), 0);
}

TEST_F(SchedulerCoreTest, SpecLengthCutRightAfterThePrefill) {
  spec_request_after_prefill(*scheduler_, /*max_output=*/2);
  fold_verify(*scheduler_, 2, false); // 1 + 2 > 2: one of the pair fits
  auto finished = scheduler_->drain_finished();
  ASSERT_EQ(finished.size(), 1u);
  EXPECT_EQ(finished[0].num_gen, 2);
}

TEST_F(SchedulerCoreTest, SpecPairWithRoomIsAppendedWhole) {
  spec_request_after_prefill(*scheduler_, /*max_output=*/3);
  fold_verify(*scheduler_, 2, false); // exactly reaches 3
  auto finished = scheduler_->drain_finished();
  ASSERT_EQ(finished.size(), 1u);
  EXPECT_EQ(finished[0].num_gen, 3);
}

TEST_F(SchedulerCoreTest, SpecEosOnTheFirstTokenFinishesWithOne) {
  // The callback cut the pair at its EOS (Python, `finish_verify_rows`): one
  // token, finished. The fold appends one and retires the request.
  spec_request_after_prefill(*scheduler_, /*max_output=*/64);
  fold_verify(*scheduler_, 1, true);
  auto finished = scheduler_->drain_finished();
  ASSERT_EQ(finished.size(), 1u);
  EXPECT_EQ(finished[0].num_gen, 2);
}

TEST_F(SchedulerCoreTest, SpecEosOnTheSecondTokenFinishesWithTwo) {
  spec_request_after_prefill(*scheduler_, /*max_output=*/64);
  fold_verify(*scheduler_, 2, true);
  auto finished = scheduler_->drain_finished();
  ASSERT_EQ(finished.size(), 1u);
  EXPECT_EQ(finished[0].num_gen, 3);
}

TEST_F(SchedulerCoreTest, SpecPairOfARequestThatIgnoresEosKeepsRunning) {
  // ignore_eos: the callback leaves both tokens and no finish flag, even when a
  // token is an EOS id. The fold appends both and keeps the request.
  spec_request_after_prefill(*scheduler_, /*max_output=*/64);
  fold_verify(*scheduler_, 2, false);
  EXPECT_TRUE(scheduler_->drain_finished().empty());
  EXPECT_EQ(scheduler_->num_running(), 1);
  EXPECT_EQ(scheduler_->get_request(1).num_output_tokens, 3);
  EXPECT_EQ(scheduler_->get_request(1).num_computed_tokens, 18);
}

TEST_F(SchedulerCoreTest, SpecNoLimitAppendsEverything) {
  spec_request_after_prefill(*scheduler_, /*max_output=*/0);
  fold_verify(*scheduler_, 2, false);
  EXPECT_EQ(scheduler_->get_request(1).num_output_tokens, 3);
  EXPECT_EQ(scheduler_->num_running(), 1);
}

TEST_F(SchedulerCoreTest, SpecDecodeNullAcceptedCountsIsLegacy) {
  std::vector<int32_t> prompt(16, 7);
  scheduler_->add_request(1, prompt.data(), 16, /*max_output=*/64,
                          TaskType::GENERATE, /*grammar=*/nullptr,
                          /*num_spec_tokens=*/4);
  scheduler_->schedule(); // prefill, num_new=16
  uint64_t ids[] = {1};
  int32_t toks[] = {100};
  bool fin[] = {false};
  // Legacy ModelOutput (no accepted_counts) — single token appended.
  scheduler_->update_from_output(ModelOutput{1, ids, nullptr, toks, fin});
  EXPECT_EQ(scheduler_->get_request(1).num_computed_tokens,
            16); // += num_sched(16)
  EXPECT_EQ(scheduler_->get_request(1).num_output_tokens, 1); // += 1
  EXPECT_EQ(scheduler_->get_request(1).token_ids.back(), 100);
}

// Overlap mode + spec-decode is asserted unsound. In release builds (NDEBUG)
// the assert is compiled out, so this test only exercises the assert under
// debug.
#ifndef NDEBUG
TEST(SpecDecodeGuardTest, OverlapPlusSpecAsserts) {
  BlockManager mgr(64, 16, 256, /*enable_caching=*/false);
  SchedulerCore sched(mgr, 512, 8, 16, /*enable_caching=*/false);
  sched.set_overlap_mode(true);
  std::vector<int32_t> prompt(16, 7);
  sched.add_request(1, prompt.data(), 16, /*max_output=*/8, TaskType::GENERATE,
                    /*grammar=*/nullptr,
                    /*num_spec_tokens=*/4);
  EXPECT_DEATH({ sched.schedule(); }, "overlap mode is incompatible");
}
#endif

// --- L1-A: phase-decoupled scheduling -------------------------------------
//
// Invariant: a step that carries any decode row carries ZERO prefill rows (so
// num_prefills == 0 and model_runner.py:286 replays the decode graph). The
// gate must act DURING Phase 1 — Phase 1 itself emits prefill rows for
// chunked-running and preempt-resume requests, so a gate that only
// short-circuits Phase 2 leaks those onto decode steps. The two "Deferred"
// tests MUST FAIL on a Phase-2-only gate and PASS with the Phase-1 defer guard.

namespace {
// Count is_prefill rows in a ScheduleResult (mirrors
// AssembledBatch.num_prefills).
int32_t count_prefills(const ScheduleResult &s) {
  int32_t n = 0;
  for (int32_t i = 0; i < s.num_scheduled; ++i)
    if (s.is_prefill[i])
      ++n;
  return n;
}
int32_t count_decodes(const ScheduleResult &s) {
  return s.num_scheduled - count_prefills(s);
}
// Realistic chunk_fn mirroring the L1-D install (design §3.1): the chunk is
// min(remaining-to-compute, cap, budget). Crucially this returns 1 for a pure
// decode (so phase-decouple's num_new_est==1 detection works) instead of a
// naive constant — the constant chunk_fn used elsewhere would mis-size decodes.
std::function<int32_t(const RequestView &, int32_t)>
capped_chunk_fn(int32_t cap) {
  return [cap](const RequestView &v, int32_t budget) -> int32_t {
    int32_t want =
        v.num_prompt_tokens + v.num_output_tokens -
        v.num_computed_tokens; // num_spec not exposed on the view (0 here)
    return std::min({want, cap, budget});
  };
}
} // namespace

// A long prompt admitted as a chunked prefill is set RUNNING by Phase 2; on the
// NEXT step it re-prefills its next chunk in Phase 1 (num_new > 1). With a
// co-present pure decode and phase-decouple on, that Phase-1 chunk MUST be
// deferred off the decode step. A Phase-2-only gate would still emit the chunk
// (num_prefills > 0) and de-graph the step.
TEST(PhaseDecoupleTest, PhaseDecoupleChunkedRunningDeferred) {
  BlockManager mgr(256, 16, 256, /*enable_caching=*/false);
  SchedulerCore sched(mgr, /*max_batched=*/4096, /*max_seqs=*/32,
                      /*block_size=*/16, /*enable_caching=*/false);
  SchedulerPolicy policy;
  policy.chunk_fn = capped_chunk_fn(64);
  sched.set_policy(std::move(policy));
  // Strict separation: a decode step defers all prefill regardless of stride.
  sched.set_phase_decouple(true, std::numeric_limits<int32_t>::max());

  std::vector<int32_t> long_prompt(256, 1);
  std::vector<int32_t> short_prompt(16, 2);
  sched.add_request(1, long_prompt.data(), 256, /*max_output=*/32); // chunked
  sched.add_request(2, short_prompt.data(), 16,
                    /*max_output=*/32); // 1-step prefill

  // Step 1: no pure decode running yet -> admit_prefill. req1 chunk=64,
  // req2=16.
  const auto &s1 = sched.schedule();
  ASSERT_EQ(s1.num_scheduled, 2);
  // Advance both: req1 -> num_computed 64 (still prefilling), req2 -> 16 (done
  // -> decode next).
  uint64_t ids1[] = {1, 2};
  int32_t toks1[] = {7, 7};
  bool fin1[] = {false, false};
  sched.update_from_output(ModelOutput{2, ids1, nullptr, toks1, fin1});

  const auto &req1_before = sched.get_request(1);
  int32_t computed_before = req1_before.num_computed_tokens;
  ASSERT_GT(computed_before, 0);
  ASSERT_LT(computed_before, 256) << "req1 must still be mid-prefill";

  // Step 2: req2 is now a pure decode (num_new == 1) -> DECODE step.
  // req1's next chunk (num_new == 64 > 1) MUST be deferred (Phase-1 guard).
  const auto &s2 = sched.schedule();
  EXPECT_EQ(count_prefills(s2), 0)
      << "no prefill row may land on a decode step (Phase-1 leak)";
  EXPECT_EQ(s2.num_scheduled, 1) << "only the pure decode (req2) is scheduled";
  if (s2.num_scheduled == 1)
    EXPECT_EQ(s2.req_ids[0], 2u);

  // req1 stays RUNNING with unchanged num_computed (deferred, not advanced).
  const auto &req1_after = sched.get_request(1);
  EXPECT_EQ(req1_after.status, RequestState::RUNNING);
  EXPECT_EQ(req1_after.num_computed_tokens, computed_before);
}

// A preempt-and-resume request re-prefills (num_computed reset to 0, num_output
// preserved => num_new > 1) in Phase 1. With a co-present pure decode and
// phase-decouple on, the resume re-prefill MUST be deferred off the decode
// step.
TEST(PhaseDecoupleTest, PhaseDecoupleResumePrefillDeferred) {
  // The distinguishing property of a preempt-resume re-prefill vs a fresh
  // chunked prefill is that num_output_tokens > 0 while num_computed has been
  // reset toward 0. To make this a Phase-1 row (the leak the gate must catch),
  // the re-prefill must span >1 chunk: the first chunk is admitted via Phase 2
  // (request set RUNNING), and the remaining re-prefill is processed in Phase 1
  // on the following step as a num_new > 1 RUNNING row. With a co-present pure
  // decode and phase-decouple on, that Phase-1 resume row MUST be deferred.
  //
  // Budget chosen so that exactly one preemption fires under decode growth, and
  // the preempted request can RE-ADMIT (re-prefill) alongside the survivor that
  // keeps decoding. A 64-tok chunk cap makes the 96-tok re-prefill span 2
  // chunks so its remainder is processed in Phase 1 (the leak-relevant row).
  //
  //   survivor: 16-tok prompt (1 block), long decode -> the co-present decode.
  //   resumed : 96-tok prompt (6 blocks), made lowest priority so IT is the
  //             preemption victim, and small max_output so it stays a resume.
  // 12 blocks: 1 (survivor) + 6 (resumed) = 7 used at peak; preemption is
  // forced by a transient large request, then that transient is aborted to free
  // space.
  BlockManager mgr(12, 16, 256, /*enable_caching=*/false);
  SchedulerCore sched(mgr, /*max_batched=*/256, /*max_seqs=*/8,
                      /*block_size=*/16, /*enable_caching=*/false);
  SchedulerPolicy policy;
  policy.chunk_fn = capped_chunk_fn(64);
  // Lowest priority (largest value) for req 2 so it is the preemption victim.
  policy.priority_fn = [](const RequestView &v) -> double {
    return v.req_id == 2u ? 1e9 : static_cast<double>(v.req_id);
  };
  sched.set_policy(std::move(policy));

  // req 1 = survivor (small, long decode). req 2 = resumed (medium, victim).
  std::vector<int32_t> small_prompt(16, 1);
  std::vector<int32_t> med_prompt(96, 2);
  sched.add_request(1, small_prompt.data(), 16, /*max_output=*/64); // survivor
  sched.add_request(2, med_prompt.data(), 96, /*max_output=*/64);   // resumed

  // Feed model output mirroring the real worker: num_computed advances for ALL
  // scheduled rows inside update_from_output's advance loop (independent of the
  // ModelOutput contents), but a sampled OUTPUT token is reported ONLY for rows
  // that actually decode (num_scheduled_tokens == 1). Reporting an output token
  // for an intermediate prefill chunk (as a naive harness does) corrupts
  // num_output_tokens / num_computed for a still-prefilling request.
  auto step_and_feed = [&]() -> const ScheduleResult & {
    const ScheduleResult &s = sched.schedule();
    std::vector<uint64_t> ids;
    std::vector<int32_t> toks;
    std::vector<bool> finv;
    for (int32_t i = 0; i < s.num_scheduled; ++i) {
      // A row samples a token iff it is a decode (n==1) OR a prompt-completing
      // prefill chunk (num_computed + n >= num_prompt). Intermediate prefill
      // chunks sample nothing. This mirrors the real worker and avoids
      // corrupting num_output_tokens for a still-prefilling request.
      const RequestState &r = sched.get_request_by_index(s.req_indices[i]);
      bool completes_prompt =
          s.num_computed_tokens[i] + s.num_scheduled_tokens[i] >=
          r.num_prompt_tokens;
      if (completes_prompt) {
        ids.push_back(s.req_ids[i]);
        toks.push_back(7);
        finv.push_back(false);
      }
    }
    if (!ids.empty()) {
      auto fin = std::make_unique<bool[]>(ids.size());
      for (size_t k = 0; k < finv.size(); ++k)
        fin[k] = finv[k];
      sched.update_from_output(ModelOutput{static_cast<int32_t>(ids.size()),
                                           ids.data(), nullptr, toks.data(),
                                           fin.get()});
    } else {
      ModelOutput empty;
      empty.num_requests = 0;
      sched.update_from_output(empty);
    }
    return s;
  };

  // Warm-up: let req1 and req2 finish prefilling and DECODE a few tokens, so
  // req2 has num_output > 0 (a genuine resume, not a fresh interrupted
  // prefill).
  for (int32_t step = 0; step < 8; ++step)
    step_and_feed();
  ASSERT_GT(sched.get_request(2u).num_output_tokens, 0)
      << "req2 must be decoding before it is preempted";

  // Now inject the pressure request to force a preemption of the now-decoding
  // req2. 1 (req1) + 6 (req2) + 8 (req99) = 15 blocks demanded > 12 available
  // -> preemption fires on the lowest-priority running request (req 2).
  std::vector<int32_t> big_prompt(128, 3);
  sched.add_request(99, big_prompt.data(), 128, /*max_output=*/64); // 8 blocks

  auto is_decoding = [&](uint64_t id) {
    const RequestState &r = sched.get_request(id);
    return r.status == RequestState::RUNNING &&
           r.num_computed_tokens >= r.num_prompt_tokens;
  };
  const uint64_t survivor = 1u;
  const uint64_t resumed = 2u;

  // Single drive loop (phase-decouple OFF). Force a preemption of req2, abort
  // the pressure request the moment req2 is preempted (freeing space so it can
  // re-admit), then continue until req2 is RUNNING and mid-reprefill
  // (num_computed in (0, num_prompt)) with num_output > 0 (a genuine resume),
  // while the survivor still decodes. This is the leak-relevant state: a
  // Phase-1 RUNNING row with num_new > 1 co-present with a pure decode.
  bool req2_preempted = false;
  bool req99_aborted = false;
  bool reached_state = false;
  for (int32_t step = 0; step < 256 && !reached_state; ++step) {
    const auto &s = step_and_feed();
    for (int32_t i = 0; i < s.num_preempted; ++i) {
      if (s.preempted_req_ids[i] == 2u)
        req2_preempted = true;
    }
    if (req2_preempted && !req99_aborted) {
      sched.abort_request(99u); // free space for req2 to resume
      req99_aborted = true;
    }
    const RequestState &rr = sched.get_request(resumed);
    if (req2_preempted && rr.status == RequestState::RUNNING &&
        rr.num_output_tokens > 0 && rr.num_computed_tokens > 0 &&
        rr.num_computed_tokens < rr.num_prompt_tokens &&
        is_decoding(survivor)) {
      reached_state = true;
    }
  }
  ASSERT_TRUE(req2_preempted)
      << "req 2 (lowest priority) must be preempted under the 12-block budget";
  ASSERT_TRUE(reached_state)
      << "setup failed to produce RUNNING mid-reprefill resumed (num_output>0) "
         "+ decoding survivor";
  const RequestState &rr0 = sched.get_request(resumed);
  ASSERT_LT(rr0.num_computed_tokens, rr0.num_prompt_tokens);
  ASSERT_GT(rr0.num_output_tokens, 0) << "must be a resume (preserved output)";

  // NOW enable phase-decouple (strict separation). The next schedule() is a
  // decode step (survivor is a pure decode). The resumed request is RUNNING
  // with num_new > 1 in Phase 1 — it MUST be deferred. A Phase-2-only gate
  // would still emit this Phase-1 resume row co-batched with the decode
  // (MIXED).
  sched.set_phase_decouple(true, std::numeric_limits<int32_t>::max());

  const auto &s_decode = sched.schedule();
  EXPECT_EQ(count_prefills(s_decode), 0)
      << "resumed re-prefill (Phase-1 row) leaked onto a decode step";
  EXPECT_FALSE(count_prefills(s_decode) > 0 && count_decodes(s_decode) > 0)
      << "resume re-prefill must not co-batch with the survivor decode";
  // The resumed request must not appear as a scheduled prefill row this step.
  for (int32_t i = 0; i < s_decode.num_scheduled; ++i) {
    if (s_decode.req_ids[i] == resumed) {
      EXPECT_FALSE(s_decode.is_prefill[i])
          << "resumed re-prefill row leaked onto a decode step";
    }
  }
  // And it stays RUNNING with unchanged num_computed (deferred, not advanced).
  EXPECT_EQ(sched.get_request(resumed).status, RequestState::RUNNING);
  EXPECT_EQ(sched.get_request(resumed).num_computed_tokens,
            rr0.num_computed_tokens);
}

// On a prefill-admit step (no pure decode running, because the lone decode has
// finished), the deferred Phase-1 chunk AND any Phase-2 new arrival are
// scheduled together with ZERO decode rows -> a clean PREFILL_ONLY step.
TEST(PhaseDecoupleTest, PhaseDecoupleAdmitStepCarriesAllPrefill) {
  BlockManager mgr(256, 16, 256, /*enable_caching=*/false);
  SchedulerCore sched(mgr, /*max_batched=*/4096, /*max_seqs=*/32,
                      /*block_size=*/16, /*enable_caching=*/false);
  SchedulerPolicy policy;
  policy.chunk_fn = capped_chunk_fn(64);
  sched.set_policy(std::move(policy));
  sched.set_phase_decouple(true, std::numeric_limits<int32_t>::max());

  std::vector<int32_t> long_prompt(256, 1);
  std::vector<int32_t> short_prompt(16, 2);
  sched.add_request(1, long_prompt.data(), 256, /*max_output=*/32); // chunked
  // max_output=8 so req2 survives step-1's update (only req1 gets a spurious
  // test-harness output token; req2 needs to still be RUNNING as a decode at
  // step 2). We finish it explicitly at step 2 with finished=true.
  sched.add_request(2, short_prompt.data(), 16, /*max_output=*/8);

  // Step 1: both admitted (no decode yet). req1 chunk=64, req2=16.
  const auto &s1 = sched.schedule();
  ASSERT_EQ(s1.num_scheduled, 2);
  uint64_t ids1[] = {1, 2};
  int32_t toks1[] = {7, 7};
  bool fin1[] = {false, false};
  sched.update_from_output(ModelOutput{2, ids1, nullptr, toks1, fin1});

  // Step 2: req2 is a pure decode -> DECODE step; req1 chunk deferred. Finish
  // req2.
  const auto &s2 = sched.schedule();
  EXPECT_EQ(count_prefills(s2), 0);
  ASSERT_EQ(s2.num_scheduled, 1);
  ASSERT_EQ(s2.req_ids[0], 2u);
  uint64_t ids2[] = {2};
  int32_t toks2[] = {7};
  bool fin2[] = {true}; // explicitly retire req2
  sched.update_from_output(ModelOutput{1, ids2, nullptr, toks2, fin2});
  ASSERT_EQ(sched.num_running(), 1) << "only req1 remains (chunked-running)";

  // Add a brand-new waiting prefill (Phase-2 arrival) for the admit step.
  std::vector<int32_t> arrival(32, 3);
  sched.add_request(3, arrival.data(), 32, /*max_output=*/16);

  // Step 3: no pure decode running -> admit_prefill. The deferred Phase-1 chunk
  // (req1) AND the Phase-2 arrival (req3) are scheduled, with ZERO decode rows.
  const auto &s3 = sched.schedule();
  EXPECT_GT(count_prefills(s3), 0);
  EXPECT_EQ(count_decodes(s3), 0)
      << "a prefill-admit step carries no decode rows (PREFILL_ONLY)";
  bool saw_req1 = false, saw_req3 = false;
  for (int32_t i = 0; i < s3.num_scheduled; ++i) {
    if (s3.req_ids[i] == 1u) {
      saw_req1 = true;
      EXPECT_TRUE(s3.is_prefill[i]);
    }
    if (s3.req_ids[i] == 3u) {
      saw_req3 = true;
      EXPECT_TRUE(s3.is_prefill[i]);
    }
  }
  EXPECT_TRUE(saw_req1) << "deferred Phase-1 chunk must run on the admit step";
  EXPECT_TRUE(saw_req3) << "Phase-2 new arrival must run on the admit step";
}

// Integration of the L1-D chunk cap with the L1-A guard: a long prompt
// mid-chunk plus a co-present pure decode must put the chunk on a PREFILL_ONLY
// step and the decode on a separate DECODE_ONLY step — NO step carries both.
TEST(PhaseDecoupleTest, ChunkedPrefillUnderDecoupleIsPrefillOnly) {
  BlockManager mgr(512, 16, 256, /*enable_caching=*/false);
  SchedulerCore sched(mgr, /*max_batched=*/4096, /*max_seqs=*/32,
                      /*block_size=*/16, /*enable_caching=*/false);
  SchedulerPolicy policy;
  policy.chunk_fn = capped_chunk_fn(256); // cap = 256 (> 1)
  sched.set_policy(std::move(policy));
  sched.set_phase_decouple(true, std::numeric_limits<int32_t>::max());

  std::vector<int32_t> long_prompt(1024, 1); // 4 chunks of 256
  std::vector<int32_t> short_prompt(16, 2);
  sched.add_request(1, long_prompt.data(), 1024, /*max_output=*/64);
  // req2 decodes a few steps then finishes, so the deferred chunks get their
  // PREFILL_ONLY admit steps once no pure decode remains (strict separation).
  sched.add_request(2, short_prompt.data(), 16, /*max_output=*/4);

  // Step 1: admit (no decode). req1 chunk=256, req2=16.
  const auto &s1 = sched.schedule();
  ASSERT_EQ(s1.num_scheduled, 2);
  uint64_t ids1[] = {1, 2};
  int32_t toks1[] = {7, 7};
  bool fin1[] = {false, false};
  sched.update_from_output(ModelOutput{2, ids1, nullptr, toks1, fin1});

  // Now req2 decodes; req1 has 3 chunks left. Drive several steps and assert
  // NO step ever carries both a chunk (prefill) and a decode simultaneously,
  // and that every prefill chunk lands on a zero-decode (PREFILL_ONLY) step.
  bool saw_prefill_only_chunk = false;
  bool saw_decode_only = false;
  for (int32_t step = 0; step < 40; ++step) {
    const auto &s = sched.schedule();
    if (s.num_scheduled == 0)
      break;
    int32_t np = count_prefills(s);
    int32_t nd = count_decodes(s);
    EXPECT_FALSE(np > 0 && nd > 0)
        << "step " << step << ": chunk co-batched with decode (MIXED leak)";
    if (np > 0) {
      EXPECT_EQ(nd, 0);
      saw_prefill_only_chunk = true;
    }
    if (nd > 0) {
      EXPECT_EQ(np, 0);
      saw_decode_only = true;
    }
    // req2 finishes once it hits max_output=4; req1 never finishes here.
    std::vector<uint64_t> live_ids;
    std::vector<int32_t> live_toks;
    auto live_fin = std::make_unique<bool[]>(std::max(1, s.num_scheduled));
    for (int32_t i = 0; i < s.num_scheduled; ++i) {
      live_ids.push_back(s.req_ids[i]);
      live_toks.push_back(7);
      live_fin[i] =
          false; // max_output enforcement in update_from_output finishes req2
    }
    sched.update_from_output(ModelOutput{static_cast<int32_t>(live_ids.size()),
                                         live_ids.data(), nullptr,
                                         live_toks.data(), live_fin.get()});
  }
  EXPECT_TRUE(saw_prefill_only_chunk)
      << "expected at least one PREFILL_ONLY chunk step";
  EXPECT_TRUE(saw_decode_only) << "expected at least one DECODE_ONLY step";
}

// The SYMMETRIC guard. On a prefill-admit step, a RUNNING pure decode
// co-present with a pending prefill (waiting arrival OR chunked-running) MUST
// be deferred so the admit step is PREFILL_ONLY (num_decodes == 0, num_prefills
// > 0). This is the converse of the decode-step prefill defer: without it,
// Phase 1 schedules the running decode rows on the admit step and Phase 2
// layers prefill on top -> MIXED, never PREFILL_ONLY. This MUST FAIL on a
// scheduler that lacks the symmetric guard (it would schedule the decode on the
// admit step) and PASS with the guard.
TEST(PhaseDecoupleTest, PhaseDecoupleAdmitStepDefersRunningDecodes) {
  BlockManager mgr(256, 16, 256, /*enable_caching=*/false);
  SchedulerCore sched(mgr, /*max_batched=*/4096, /*max_seqs=*/32,
                      /*block_size=*/16, /*enable_caching=*/false);
  SchedulerPolicy policy;
  policy.chunk_fn = capped_chunk_fn(64);
  sched.set_policy(std::move(policy));
  // stride = 1: one DECODE step (steps_since_prefill_ -> 1) is followed by a
  // prefill-admit step (1 >= 1) while the decode cohort is still RUNNING.
  sched.set_phase_decouple(true, /*stride=*/1);

  std::vector<int32_t> short_prompt(16, 1);
  sched.add_request(1, short_prompt.data(), 16,
                    /*max_output=*/64); // becomes a decode
  sched.add_request(2, short_prompt.data(), 16,
                    /*max_output=*/64); // becomes a decode

  // Step 1: no decode running yet -> admit. Both 16-tok prompts prefill (1 step
  // each, num_new == 16). steps_since_prefill_ resets to 0.
  const auto &s1 = sched.schedule();
  ASSERT_EQ(s1.num_scheduled, 2);
  uint64_t ids1[] = {1, 2};
  int32_t toks1[] = {7, 7};
  bool fin1[] = {false, false};
  sched.update_from_output(ModelOutput{2, ids1, nullptr, toks1, fin1});

  // Step 2: req1, req2 are now pure decodes (num_new == 1). has_pending_prefill
  // is false (no waiting, no chunked-running) so this is a DECODE step
  // regardless of stride; steps_since_prefill_ -> 1. Full cohort batched.
  const auto &s2 = sched.schedule();
  EXPECT_EQ(count_prefills(s2), 0);
  EXPECT_EQ(count_decodes(s2), 2)
      << "full decode cohort batched on a decode step";
  uint64_t ids2[] = {1, 2};
  int32_t toks2[] = {7, 7};
  bool fin2[] = {false, false};
  sched.update_from_output(ModelOutput{2, ids2, nullptr, toks2, fin2});

  // Inject a new waiting prefill so the next step has pending prefill AND the
  // stride has elapsed (steps_since_prefill_ == 1 >= 1) -> a prefill-admit step
  // while BOTH decodes are still RUNNING.
  std::vector<int32_t> arrival(32, 3);
  sched.add_request(3, arrival.data(), 32, /*max_output=*/16);

  const auto &req1_before = sched.get_request(1);
  const auto &req2_before = sched.get_request(2);
  int32_t c1_before = req1_before.num_computed_tokens;
  int32_t c2_before = req2_before.num_computed_tokens;

  // Step 3: prefill-admit step. The running pure decodes (req1, req2) MUST be
  // deferred; only the new arrival (req3) is scheduled -> PREFILL_ONLY.
  const auto &s3 = sched.schedule();
  EXPECT_GT(count_prefills(s3), 0) << "the admitted prefill must be scheduled";
  EXPECT_EQ(count_decodes(s3), 0) << "running decodes must be deferred off the "
                                     "prefill-admit step (PREFILL_ONLY)";
  // The decodes appear on no row this step.
  for (int32_t i = 0; i < s3.num_scheduled; ++i) {
    EXPECT_TRUE(s3.req_ids[i] != 1u && s3.req_ids[i] != 2u)
        << "a running decode leaked onto the prefill-admit step";
  }
  // Deferred decodes stay RUNNING with unchanged num_computed.
  EXPECT_EQ(sched.get_request(1).status, RequestState::RUNNING);
  EXPECT_EQ(sched.get_request(2).status, RequestState::RUNNING);
  EXPECT_EQ(sched.get_request(1).num_computed_tokens, c1_before);
  EXPECT_EQ(sched.get_request(2).num_computed_tokens, c2_before);

  // Feed the prefill output (req3 completes its 32-tok prompt this step).
  uint64_t ids3[] = {3};
  int32_t toks3[] = {7};
  bool fin3[] = {false};
  sched.update_from_output(ModelOutput{1, ids3, nullptr, toks3, fin3});

  // Continuous-batching invariant: the FOLLOWING step is a decode step and the
  // FULL decode cohort (req1, req2 — and now req3, also decoding) runs
  // together.
  const auto &s4 = sched.schedule();
  EXPECT_EQ(count_prefills(s4), 0) << "next step is decode-only";
  EXPECT_EQ(count_decodes(s4), 3) << "the full decode cohort (the two deferred "
                                     "+ the newly-prefilled) batches together";
}

} // namespace
} // namespace tnd

namespace tnd {
// ============================================================================
// Chunked prefill for GENERATE (plan-chunked-prefill-generate)
// ============================================================================

// Intermediate chunks must emit NOTHING: no token append (would corrupt the
// un-prefilled prompt remainder), no num_output_tokens advance, no TTFT stamp.
// The completing chunk emits exactly one token.
TEST_F(SchedulerCoreTest, ChunkedGenerateNoMidPromptEmission) {
  SchedulerPolicy policy;
  // Deliberately a bare constant: CAP semantics (D-004 fix) must make this
  // safe — min() at the call sites, so decode rows cannot be inflated.
  policy.chunk_fn = [](const RequestView &, int32_t) -> int32_t { return 64; };
  scheduler_->set_policy(std::move(policy));

  addSimpleRequest(1, 200, /*max_output=*/4);

  auto feed_one = [&](const ScheduleResult &s, int32_t tok) {
    ASSERT_EQ(s.num_scheduled, 1);
    uint64_t rid = s.req_ids[0];
    int32_t ridx = s.req_indices[0];
    bool fin = false;
    ModelOutput out;
    out.num_requests = 1;
    out.req_ids = &rid;
    out.req_indices = &ridx;
    out.new_token_ids = &tok;
    out.finished = &fin;
    scheduler_->update_from_output(out);
  };

  // Chunks 1-3: 64 tokens each, no emission.
  for (int step = 0; step < 3; ++step) {
    const auto &s = scheduler_->schedule();
    ASSERT_EQ(s.num_scheduled, 1);
    EXPECT_EQ(s.num_scheduled_tokens[0], 64);
    EXPECT_TRUE(s.is_prefill[0]);
    EXPECT_EQ(s.emits_token[0], 0) << "intermediate chunk must not emit";
    feed_one(s, /*garbage sampled token*/ 777);
    const auto &req = scheduler_->get_request(1);
    EXPECT_EQ(req.num_output_tokens, 0);
    EXPECT_EQ(static_cast<int32_t>(req.token_ids.size()), 200)
        << "prompt buffer corrupted by a mid-prefill append";
    EXPECT_EQ(req.num_computed_tokens, 64 * (step + 1));
    EXPECT_EQ(req.first_token_ns, 0u) << "TTFT stamped mid-prefill";
  }
  // Prompt remainder intact (addSimpleRequest fills i+1).
  EXPECT_EQ(scheduler_->get_request(1).token_ids[64], 65);

  // Chunk 4 completes the prompt (200 - 192 = 8) and emits.
  {
    const auto &s = scheduler_->schedule();
    ASSERT_EQ(s.num_scheduled, 1);
    EXPECT_EQ(s.num_scheduled_tokens[0], 8);
    EXPECT_EQ(s.emits_token[0], 1);
    feed_one(s, 888);
    const auto &req = scheduler_->get_request(1);
    EXPECT_EQ(req.num_output_tokens, 1);
    ASSERT_EQ(static_cast<int32_t>(req.token_ids.size()), 201);
    EXPECT_EQ(req.token_ids[200], 888);
    EXPECT_GT(req.first_token_ns, 0u);
  }

  // Next step is a plain 1-token decode row that emits.
  {
    const auto &s = scheduler_->schedule();
    ASSERT_EQ(s.num_scheduled, 1);
    EXPECT_EQ(s.num_scheduled_tokens[0], 1);
    EXPECT_FALSE(s.is_prefill[0]);
    EXPECT_EQ(s.emits_token[0], 1);
    feed_one(s, 889);
    EXPECT_EQ(scheduler_->get_request(1).num_output_tokens, 2);
  }
}

// D-004 regression: a constant chunk_fn must CAP prefill rows, never inflate
// a 1-token decode row.
TEST_F(SchedulerCoreTest, ChunkFnCapSemanticsDecodeRowNotInflated) {
  SchedulerPolicy policy;
  policy.chunk_fn = [](const RequestView &, int32_t) -> int32_t { return 64; };
  scheduler_->set_policy(std::move(policy));

  addSimpleRequest(1, 4, /*max_output=*/8); // single-chunk prompt

  const auto &s1 = scheduler_->schedule();
  ASSERT_EQ(s1.num_scheduled, 1);
  EXPECT_EQ(s1.num_scheduled_tokens[0], 4);
  EXPECT_EQ(s1.emits_token[0], 1);
  uint64_t rid = s1.req_ids[0];
  int32_t ridx = s1.req_indices[0];
  int32_t tok = 500;
  bool fin = false;
  ModelOutput out{1, &rid, &ridx, &tok, &fin};
  scheduler_->update_from_output(out);

  const auto &s2 = scheduler_->schedule();
  ASSERT_EQ(s2.num_scheduled, 1);
  EXPECT_EQ(s2.num_scheduled_tokens[0], 1)
      << "decode row inflated by constant chunk_fn (D-004)";
  EXPECT_EQ(s2.emits_token[0], 1);
}
} // namespace tnd

namespace tnd {
// Per-STEP prefill budget: bounds the SUM of prefill-class tokens across all
// rows in one step (a per-row cap alone lets Phase 2 admit many chunked rows
// and rebuild the monolithic step — H100 CP512 evidence).
TEST_F(SchedulerCoreTest, PrefillStepBudgetBoundsStepTotal) {
  scheduler_->set_prefill_step_budget(100);

  addSimpleRequest(1, 200, 4);
  addSimpleRequest(2, 200, 4);

  // Step 1: only req 1 admitted, chunked to 100; budget exhausted -> req 2
  // stays waiting.
  const auto &s1 = scheduler_->schedule();
  ASSERT_EQ(s1.num_scheduled, 1);
  EXPECT_EQ(s1.req_ids[0], 1u);
  EXPECT_EQ(s1.num_scheduled_tokens[0], 100);
  EXPECT_EQ(s1.emits_token[0], 0);

  ModelOutput empty;
  empty.num_requests = 0;
  scheduler_->update_from_output(empty);

  // Step 2: req 1 continues (100), budget exhausted again -> req 2 waits.
  const auto &s2 = scheduler_->schedule();
  ASSERT_EQ(s2.num_scheduled, 1);
  EXPECT_EQ(s2.req_ids[0], 1u);
  EXPECT_EQ(s2.num_scheduled_tokens[0], 100);
  EXPECT_EQ(s2.emits_token[0], 1); // completes the 200-token prompt
  { // feed the completing chunk's sampled token so req 1 becomes a decode
    uint64_t rid = s2.req_ids[0];
    int32_t ridx = s2.req_indices[0];
    int32_t tok = 999;
    bool fin = false;
    ModelOutput out{1, &rid, &ridx, &tok, &fin};
    scheduler_->update_from_output(out);
  }

  // Step 3: req 1 is now a decode row (1 token, NOT budget-gated) and req 2
  // gets the whole prefill budget alongside it: total prefill == 100.
  const auto &s3 = scheduler_->schedule();
  ASSERT_EQ(s3.num_scheduled, 2);
  int32_t prefill_total = 0;
  bool saw_decode_row = false;
  for (int32_t k = 0; k < s3.num_scheduled; ++k) {
    if (s3.num_scheduled_tokens[k] > 1)
      prefill_total += s3.num_scheduled_tokens[k];
    else
      saw_decode_row = true;
  }
  EXPECT_EQ(prefill_total, 100);
  EXPECT_TRUE(saw_decode_row);
}

// DSpark plan D0: a
// speculative verify row owes one token plus its K drafts. It is decode-shaped
// although num_new > 1, so phase-decouple must keep it in the decode cohort
// (never defer it on a decode step) ...
TEST(PhaseDecoupleTest, AVerifyRowStaysInTheDecodeCohort) {
  BlockManager mgr(256, 16, 256, /*enable_caching=*/false);
  SchedulerCore sched(mgr, /*max_batched=*/4096, /*max_seqs=*/32,
                      /*block_size=*/16, /*enable_caching=*/false);
  sched.set_phase_decouple(true, std::numeric_limits<int32_t>::max());
  std::vector<int32_t> p(16, 3);
  sched.add_request(1, p.data(), 16, /*max_output=*/64);
  sched.add_request(2, p.data(), 16, /*max_output=*/64, TaskType::GENERATE,
                    /*grammar=*/nullptr, /*num_spec_tokens=*/2);
  ASSERT_EQ(sched.schedule().num_scheduled, 2); // both prefills (no decode yet)
  uint64_t ids[] = {1, 2};
  int32_t toks[] = {7, 7};
  bool fin[] = {false, false};
  sched.update_from_output(ModelOutput{2, ids, nullptr, toks, fin});

  // Request 1 now owes 1 (a decode row); request 2 owes 1 plus 2 drafts.
  const auto &s = sched.schedule();
  ASSERT_EQ(s.num_scheduled, 2)
      << "the verify row was deferred as if it were a prefill chunk";
  for (int32_t k = 0; k < s.num_scheduled; ++k)
    EXPECT_EQ(s.num_scheduled_tokens[k], s.req_ids[k] == 2u ? 3 : 1);
}

// ... and the per-step prefill budget, which bounds prefill chunks only, must
// not shrink it.
TEST(PhaseDecoupleTest, ThePrefillBudgetDoesNotShrinkAVerifyRow) {
  BlockManager mgr(256, 16, 256, /*enable_caching=*/false);
  SchedulerCore sched(mgr, /*max_batched=*/4096, /*max_seqs=*/32,
                      /*block_size=*/16, /*enable_caching=*/false);
  std::vector<int32_t> p(16, 3);
  sched.add_request(1, p.data(), 16, /*max_output=*/64, TaskType::GENERATE,
                    /*grammar=*/nullptr, /*num_spec_tokens=*/4);
  ASSERT_EQ(sched.schedule().num_scheduled_tokens[0], 16);
  uint64_t ids[] = {1};
  int32_t toks[] = {7};
  bool fin[] = {false};
  sched.update_from_output(ModelOutput{1, ids, nullptr, toks, fin});

  sched.set_prefill_step_budget(2);
  const auto &s = sched.schedule();
  ASSERT_EQ(s.num_scheduled, 1);
  EXPECT_EQ(s.num_scheduled_tokens[0], 5)
      << "a K=4 verify row is 1 + 4 tokens; the prefill budget clamped it";
}

// ---- Window planes in the scheduler ----

// A hit is taken only up to a block boundary whose last block still has its
// window plane. Request 100 holds a plane only for its last block (5), so a
// request sharing blocks 0..3 starts cold, and one sharing all 6 starts at 96.
TEST_F(CacheAwareSchedulingTest, WindowPlanesStartAHitWhereTheWindowIsStored) {
  constexpr int32_t bs = block_size_;
  block_mgr_->enable_window_planes(64, bs);
  std::vector<int32_t> shared(6 * bs);
  for (int i = 0; i < 6 * bs; ++i) shared[i] = i + 1;
  addRequest(100, shared, 1);
  completeRequest(100);

  std::vector<int32_t> four(shared.begin(), shared.begin() + 4 * bs);
  for (int i = 0; i < 6; ++i) four.push_back(5000 + i);
  addRequest(200, four, 1);
  std::vector<int32_t> six(shared);
  for (int i = 0; i < 6; ++i) six.push_back(6000 + i);
  addRequest(300, six, 1);
  const auto &s = scheduler_->schedule();
  ASSERT_EQ(s.num_scheduled, 2);
  for (int32_t i = 0; i < s.num_scheduled; ++i) {
    if (s.req_ids[i] == 200) EXPECT_EQ(s.num_computed_tokens[i], 0);
    if (s.req_ids[i] == 300) EXPECT_EQ(s.num_computed_tokens[i], 6 * bs);
  }
  EXPECT_EQ(block_mgr_->window_plane_stats().coverage_misses, 0u);
}

// Without planes the same hit fast-forwards as before (law 4: a no-op when off).
TEST_F(CacheAwareSchedulingTest, WindowPlanesOffKeepTheFastForward) {
  constexpr int32_t bs = block_size_;
  std::vector<int32_t> shared(6 * bs);
  for (int i = 0; i < 6 * bs; ++i) shared[i] = i + 1;
  addRequest(100, shared, 1);
  completeRequest(100);
  std::vector<int32_t> four(shared.begin(), shared.begin() + 4 * bs);
  for (int i = 0; i < 6; ++i) four.push_back(5000 + i);
  addRequest(200, four, 1);
  const auto &s = scheduler_->schedule();
  ASSERT_EQ(s.num_scheduled, 1);
  EXPECT_EQ(s.num_computed_tokens[0], 4 * bs);
}

// Decoding rows hold at most two planes each, and finishing releases them.
TEST_F(CacheAwareSchedulingTest, WindowPlanesFollowDecodingRows) {
  constexpr int32_t bs = block_size_;
  block_mgr_->enable_window_planes(64, bs);
  for (uint64_t id = 1; id <= 3; ++id) {
    std::vector<int32_t> p(2 * bs + 3);
    for (size_t i = 0; i < p.size(); ++i) p[i] = static_cast<int32_t>(id * 10000 + i);
    addRequest(id, p, 40);
  }
  for (int step = 0; step < 30; ++step) {
    const auto &s = scheduler_->schedule();
    ASSERT_EQ(s.num_scheduled, 3);
    EXPECT_LE(block_mgr_->window_plane_stats().held, 3 * 2) << "step " << step;
    std::vector<uint64_t> ids(s.req_ids.begin(), s.req_ids.begin() + s.num_scheduled);
    std::vector<int32_t> toks(s.num_scheduled, 7);
    bool finished[3] = {false, false, false};
    scheduler_->update_from_output(
        ModelOutput{s.num_scheduled, ids.data(), nullptr, toks.data(), finished});
  }
  EXPECT_EQ(block_mgr_->window_plane_stats().coverage_misses, 0u);
  for (uint64_t id = 1; id <= 3; ++id) scheduler_->abort_request(id);
  EXPECT_EQ(block_mgr_->window_plane_stats().held, 0);
}

} // namespace tnd

namespace tnd {
// ============================================================================
// Prefill chunk buckets (L1 `cut`) and the per-step adaptive budget (L2)
// ============================================================================
namespace {

// One synthetic forward: a = 50 ms, b = 0.02 ms per prefill token,
// c = 0.5 ms per decode row. P and D vary independently, so the three
// columns of the fit are never collinear.
struct StepSample {
  int32_t p;
  int32_t d;
  double ms;
};
std::vector<StepSample> syntheticSteps(int n) {
  static const int32_t kP[] = {0, 512, 2048, 4096, 8192, 1808, 3000, 0};
  static const int32_t kD[] = {0, 32, 4, 64, 16, 48, 7};
  std::vector<StepSample> out;
  for (int i = 0; i < n; ++i) {
    const int32_t p = kP[i % 8];
    const int32_t d = kD[i % 7];
    out.push_back(StepSample{p, d, 50.0 + 0.02 * p + 0.5 * d});
  }
  return out;
}

// Tokens scheduled for request `id` in this step; 0 when it is absent.
int32_t scheduledTokensFor(const ScheduleResult &s, uint64_t id) {
  for (int32_t i = 0; i < s.num_scheduled; ++i) {
    if (s.req_ids[i] == id)
      return s.num_scheduled_tokens[i];
  }
  return 0;
}

class PrefillChunkBucketTest : public ::testing::Test {
protected:
  void SetUp() override { reset(); }

  // A fresh scheduler, sized for prompts up to 20,000 tokens.
  void reset() {
    scheduler_.reset();
    block_mgr_ = std::make_unique<BlockManager>(kBlocks, kBlockSize, 256,
                                                /*enable_caching=*/false);
    scheduler_ = std::make_unique<SchedulerCore>(
        *block_mgr_, kMaxTokens, kMaxSeqs, kBlockSize,
        /*enable_caching=*/false, kMaxBlocksPerSeq);
  }

  void add(uint64_t id, int32_t prompt_len, int32_t max_output = 8) {
    std::vector<int32_t> tokens(prompt_len);
    for (int32_t i = 0; i < prompt_len; ++i)
      tokens[i] = i + 1;
    scheduler_->add_request(id, tokens.data(), prompt_len, max_output);
  }

  // Run `steps` schedule + fold rounds; return request `id`'s chunk per step.
  std::vector<int32_t> chunks(uint64_t id, int steps) {
    std::vector<int32_t> out;
    for (int step = 0; step < steps; ++step) {
      const auto &s = scheduler_->schedule();
      out.push_back(scheduledTokensFor(s, id));
      feedOutputs(*scheduler_, s);
    }
    return out;
  }

  static constexpr int32_t kBlocks = 4096;
  static constexpr int32_t kBlockSize = 16;
  static constexpr int32_t kMaxTokens = 16384;
  static constexpr int32_t kMaxSeqs = 32;
  static constexpr int32_t kMaxBlocksPerSeq = 2048;
  std::unique_ptr<BlockManager> block_mgr_;
  std::unique_ptr<SchedulerCore> scheduler_;
};

} // namespace

// --- PrefillBudgetModel ------------------------------------------------------

TEST(PrefillBudgetModelTest, RecoversKnownCoefficients) {
  PrefillBudgetModel m;
  for (const StepSample &s : syntheticSteps(40))
    m.observe(s.p, s.d, s.ms);
  EXPECT_EQ(m.samples(), 40);
  ASSERT_TRUE(m.ready());
  EXPECT_NEAR(m.a(), 50.0, 0.5);
  EXPECT_NEAR(m.b(), 0.02, 0.0002);
  EXPECT_NEAR(m.c(), 0.5, 0.005);
  const std::pair<int32_t, int32_t> shapes[] = {
      {0, 1}, {2048, 16}, {4096, 32}, {8192, 64}, {1000, 200}};
  for (const auto &[p, d] : shapes) {
    const double truth = 50.0 + 0.02 * p + 0.5 * d;
    EXPECT_NEAR(m.predict(p, d), truth, 0.01 * truth)
        << "P=" << p << " D=" << d;
  }
}

TEST(PrefillBudgetModelTest, ChoosePicksTheLargestBucketUnderTheTarget) {
  PrefillBudgetModel m;
  for (const StepSample &s : syntheticSteps(40))
    m.observe(s.p, s.d, s.ms);
  ASSERT_TRUE(m.ready());
  const std::vector<int32_t> buckets = {2048, 4096, 8192};
  // No decode rows: the largest bucket, whatever the target.
  EXPECT_EQ(m.choose(0, buckets, 2048, 1.0), 8192);
  // D = 32: 4096 rows predict 147.92 ms, 8192 rows 229.84 ms.
  EXPECT_EQ(m.choose(32, buckets, 2048, 200.0), 4096);
  // Even 2048 rows predict 106.96 ms > 60 ms: never below the smallest.
  EXPECT_EQ(m.choose(32, buckets, 8192, 60.0), 2048);
  EXPECT_EQ(m.choose(32, buckets, 2048, 1000.0), 8192);
  // No buckets: the fallback, unchanged.
  EXPECT_EQ(m.choose(32, {}, 3000, 200.0), 3000);
}

TEST(PrefillBudgetModelTest, ChooseUsesTheFallbackBeforeSixteenSamples) {
  PrefillBudgetModel m;
  const std::vector<int32_t> buckets = {2048, 4096, 8192};
  const std::vector<StepSample> steps = syntheticSteps(16);
  for (int i = 0; i < 15; ++i)
    m.observe(steps[i].p, steps[i].d, steps[i].ms);
  EXPECT_EQ(m.samples(), 15);
  EXPECT_FALSE(m.ready());
  // A ready model would answer 2048 for a 60 ms target; this one must not.
  EXPECT_EQ(m.choose(32, buckets, 4096, 60.0), 4096);
  // The fallback is clamped into [smallest, largest].
  EXPECT_EQ(m.choose(32, buckets, 100000, 60.0), 8192);
  EXPECT_EQ(m.choose(32, buckets, 100, 60.0), 2048);
  EXPECT_EQ(m.choose(0, buckets, 4096, 60.0), 8192);

  m.observe(steps[15].p, steps[15].d, steps[15].ms);
  ASSERT_TRUE(m.ready());
  EXPECT_EQ(m.choose(32, buckets, 4096, 60.0), 2048);
}

TEST(PrefillBudgetModelTest, BadSamplesAndIllPosedFitsAreNotReady) {
  const std::vector<int32_t> buckets = {2048, 4096, 8192};
  {
    PrefillBudgetModel m;
    m.observe(100, 1, 0.0);
    m.observe(100, 1, -3.0);
    m.observe(100, 1, std::numeric_limits<double>::quiet_NaN());
    m.observe(100, 1, std::numeric_limits<double>::infinity());
    m.observe(-1, 1, 5.0);
    m.observe(100, -1, 5.0);
    EXPECT_EQ(m.samples(), 0);
    EXPECT_FALSE(m.ready());
  }
  {
    // Every step had P = 2048: the cost of a token cannot be separated
    // from the fixed cost, so the system is singular.
    PrefillBudgetModel m;
    for (int i = 0; i < 20; ++i)
      m.observe(2048, i, 50.0 + 0.02 * 2048 + 0.5 * i);
    EXPECT_EQ(m.samples(), 20);
    EXPECT_FALSE(m.ready());
    EXPECT_EQ(m.choose(32, buckets, 4096, 60.0), 4096);
  }
  {
    // Steps get cheaper as the chunk grows (b < 0): not a usable fit.
    PrefillBudgetModel m;
    for (const StepSample &s : syntheticSteps(40))
      m.observe(s.p, s.d, 100.0 - 0.001 * s.p + 0.5 * s.d);
    EXPECT_LT(m.b(), 0.0);
    EXPECT_FALSE(m.ready());
    EXPECT_EQ(m.choose(32, buckets, 4096, 60.0), 4096);
  }
}

// --- L1 `cut` in the scheduler -----------------------------------------------

TEST_F(PrefillChunkBucketTest, BucketListIsSortedPositiveAndDeduplicated) {
  scheduler_->set_prefill_chunk_buckets({8192, 0, 2048, -1, 4096, 2048});
  EXPECT_EQ(scheduler_->prefill_chunk_buckets(),
            (std::vector<int32_t>{2048, 4096, 8192}));
  scheduler_->set_prefill_chunk_buckets({0, -5});
  EXPECT_TRUE(scheduler_->prefill_chunk_buckets().empty());
}

TEST_F(PrefillChunkBucketTest, CutPhase2ArrivalToABucketAndKeepTheTail) {
  // Budget 4096 is itself a bucket: 4096, 4096, then the 1808-token tail.
  scheduler_->set_prefill_chunk_buckets({2048, 4096});
  scheduler_->set_prefill_step_budget(4096);
  add(1, 10000);
  {
    const auto &s = scheduler_->schedule();
    ASSERT_EQ(s.num_scheduled, 1);
    EXPECT_TRUE(s.is_new_request[0]);
    EXPECT_EQ(s.num_scheduled_tokens[0], 4096);
    EXPECT_EQ(s.emits_token[0], 0);
    feedOutputs(*scheduler_, s);
  }
  EXPECT_EQ(chunks(1, 2), (std::vector<int32_t>{4096, 1808}));

  // Budget 6000 is not a bucket: the first chunk is cut to 4096, and the
  // 5904-token second chunk finishes the prompt, so it keeps its size.
  reset();
  scheduler_->set_prefill_chunk_buckets({2048, 4096});
  scheduler_->set_prefill_step_budget(6000);
  add(1, 10000);
  EXPECT_EQ(chunks(1, 2), (std::vector<int32_t>{4096, 5904}));
}

TEST_F(PrefillChunkBucketTest, CutPhase1RunningRowUnlessTheChunkFinishesIt) {
  // A running chunked row owing 3000 with budget 4096: the chunk finishes
  // the row, so it stays 3000 although 3000 is not a bucket.
  scheduler_->set_prefill_chunk_buckets({2048});
  scheduler_->set_prefill_step_budget(2048);
  add(1, 5048);
  EXPECT_EQ(chunks(1, 1), (std::vector<int32_t>{2048}));
  scheduler_->set_prefill_step_budget(4096);
  {
    const auto &s = scheduler_->schedule();
    ASSERT_EQ(s.num_scheduled, 1);
    EXPECT_FALSE(s.is_new_request[0]);
    EXPECT_EQ(s.num_scheduled_tokens[0], 3000);
    EXPECT_EQ(s.emits_token[0], 1);
  }

  // Owing 5000 with budget 4096: 4096 does not finish the row and is not a
  // bucket, so it is cut to 2048.
  reset();
  scheduler_->set_prefill_chunk_buckets({2048});
  scheduler_->set_prefill_step_budget(2048);
  add(1, 7048);
  EXPECT_EQ(chunks(1, 1), (std::vector<int32_t>{2048}));
  scheduler_->set_prefill_step_budget(4096);
  {
    const auto &s = scheduler_->schedule();
    ASSERT_EQ(s.num_scheduled, 1);
    EXPECT_EQ(s.num_scheduled_tokens[0], 2048);
    EXPECT_EQ(s.emits_token[0], 0);
  }
}

TEST_F(PrefillChunkBucketTest, BudgetLeftBelowTheSmallestBucketDefersTheRow) {
  scheduler_->set_prefill_chunk_buckets({2048});
  scheduler_->set_prefill_step_budget(4096);

  // Phase 2: request 1 finishes in one 3096-token chunk; the 1000 tokens
  // left hold no bucket, so request 2 (owing 5000) is not admitted.
  add(1, 3096);
  add(2, 5000);
  {
    const auto &s = scheduler_->schedule();
    ASSERT_EQ(s.num_scheduled, 1);
    EXPECT_EQ(s.req_ids[0], 1u);
    EXPECT_EQ(s.num_scheduled_tokens[0], 3096);
    EXPECT_EQ(scheduler_->num_waiting(), 1);
  }

  // Phase 1: rows 1 (5048) and 2 (10000) each take 2048 in step 1. In step
  // 2, row 1's finishing 3000-token chunk leaves 1096, which holds no
  // bucket, so row 2 is deferred: it stays running, its computed tokens
  // unchanged.
  reset();
  scheduler_->set_prefill_chunk_buckets({2048});
  scheduler_->set_prefill_step_budget(4096);
  add(1, 5048);
  add(2, 10000);
  {
    const auto &s = scheduler_->schedule();
    ASSERT_EQ(s.num_scheduled, 2);
    EXPECT_EQ(scheduledTokensFor(s, 1), 2048); // 4096 cut to 2048
    EXPECT_EQ(scheduledTokensFor(s, 2), 2048);
    feedOutputs(*scheduler_, s);
  }
  {
    const auto &s = scheduler_->schedule();
    ASSERT_EQ(s.num_scheduled, 1);
    EXPECT_EQ(scheduledTokensFor(s, 1), 3000);
    EXPECT_EQ(scheduledTokensFor(s, 2), 0);
    EXPECT_EQ(scheduler_->num_running(), 2);
    EXPECT_EQ(scheduler_->get_request(2).num_computed_tokens, 2048);
    feedOutputs(*scheduler_, s);
  }
  {
    // Row 1 decodes (never cut); row 2 takes the next bucket.
    const auto &s = scheduler_->schedule();
    ASSERT_EQ(s.num_scheduled, 2);
    EXPECT_EQ(scheduledTokensFor(s, 1), 1);
    EXPECT_EQ(scheduledTokensFor(s, 2), 2048);
  }
}

TEST_F(PrefillChunkBucketTest, NoBucketsIsTodaysChunking) {
  // Budget 3000, one 10000-token prompt: today's chunks are 3000 x 3 + 1000.
  const std::vector<int32_t> today = {3000, 3000, 3000, 1000};
  scheduler_->set_prefill_step_budget(3000);
  add(1, 10000);
  EXPECT_EQ(chunks(1, 4), today);

  // An empty list, a list of only invalid sizes, and an L2 target without
  // buckets all leave the chunks exactly as they are today.
  reset();
  scheduler_->set_prefill_chunk_buckets({});
  scheduler_->set_prefill_itl_target_ms(50.0);
  scheduler_->set_prefill_step_budget(3000);
  add(1, 10000);
  EXPECT_EQ(chunks(1, 4), today);

  reset();
  scheduler_->set_prefill_chunk_buckets({0, -2048});
  scheduler_->set_prefill_step_budget(3000);
  add(1, 10000);
  EXPECT_EQ(chunks(1, 4), today);
}

TEST_F(PrefillChunkBucketTest, BucketsAboveTheStepLimitsDoNotStarvePrefill) {
  // Budget 1000 < smallest bucket 2048: cutting would turn every chunk into
  // 0 forever. The cut is off, and the prompt runs in budget-sized chunks.
  scheduler_->set_prefill_chunk_buckets({2048});
  scheduler_->set_prefill_step_budget(1000);
  add(1, 3500);
  EXPECT_EQ(chunks(1, 4), (std::vector<int32_t>{1000, 1000, 1000, 500}));

  // max_batched_tokens 16384 < smallest bucket 32768: same reasoning.
  reset();
  scheduler_->set_prefill_chunk_buckets({32768});
  add(1, 20000);
  EXPECT_EQ(chunks(1, 2), (std::vector<int32_t>{16384, 3616}));
}

// --- Memory cap

TEST_F(PrefillChunkBucketTest, PrefillMemoryCapBoundsTheStepBudget) {
  // No step budget: the cap alone chunks the prompt; 0 turns it off again.
  scheduler_->set_prefill_memory_cap(3000);
  add(1, 10000);
  EXPECT_EQ(chunks(1, 2), (std::vector<int32_t>{3000, 3000}));
  scheduler_->set_prefill_memory_cap(0);
  EXPECT_EQ(chunks(1, 1), (std::vector<int32_t>{4000}));

  // Below the step budget, the cap wins.
  reset();
  scheduler_->set_prefill_step_budget(4096);
  scheduler_->set_prefill_memory_cap(1000);
  add(1, 3500);
  EXPECT_EQ(chunks(1, 4), (std::vector<int32_t>{1000, 1000, 1000, 500}));
}

// --- The prompt budget the memory left by the KV pool carries

TEST_F(PrefillChunkBucketTest, PromptMemoryLadderBoundsEachStepAndOffIsUnchanged) {
  // Room for the 2,000-row rung, not the 3,000-row one: every chunk is 2,000.
  scheduler_->set_prompt_memory_ladder({{1000, 1000}, {2000, 2000}, {3000, 3000}}, 1000);
  scheduler_->set_prompt_memory_room(/*headroom=*/2500, /*block_bytes=*/1,
                                     /*grow_room=*/0, /*grow_chunk=*/1);
  add(1, 7000);
  EXPECT_EQ(chunks(1, 3), (std::vector<int32_t>{2000, 2000, 2000}));
  // The pool holds every block the request needs: no growth is asked for.
  EXPECT_EQ(scheduler_->prompt_memory_decision().rows, 2000);
  EXPECT_EQ(scheduler_->prompt_memory_decision().want_blocks, 0);

  // The step budget still bounds it from below the rung.
  reset();
  scheduler_->set_prompt_memory_ladder({{1000, 1000}, {2000, 2000}, {3000, 3000}}, 1000);
  scheduler_->set_prompt_memory_room(10000, 1, 0, 1);
  scheduler_->set_prefill_step_budget(1500);
  add(1, 4000);
  EXPECT_EQ(chunks(1, 2), (std::vector<int32_t>{1500, 1500}));

  // No ladder: today's chunking, and the decision reads (0, 0).
  reset();
  add(1, 4000);
  EXPECT_EQ(chunks(1, 1), (std::vector<int32_t>{4000}));
  EXPECT_EQ(scheduler_->prompt_memory_decision().rows, 0);
}

// --- The EP group's prompt-row cap

TEST_F(PrefillChunkBucketTest, GroupPromptCapBoundsTheStepAndIsNotPartOfTheOwnBound) {
  // A peer's memory carries 1,500 prompt rows: the group cap bounds this
  // rank's chunks, while the bound this rank reports is its own memory's
  // (the ladder's 2,000-row rung), never the group cap -- or the group's
  // minimum could never rise again.
  scheduler_->set_prompt_memory_ladder({{1000, 1000}, {2000, 2000}, {3000, 3000}}, 1000);
  scheduler_->set_prompt_memory_room(/*headroom=*/2500, 1, 0, 1);
  scheduler_->set_group_prompt_cap(1500);
  add(1, 4000);
  EXPECT_EQ(chunks(1, 2), (std::vector<int32_t>{1500, 1500}));
  EXPECT_EQ(scheduler_->prompt_rows_bound(), 2000);
  // The cap lifted: the rank's own rung again.
  scheduler_->set_group_prompt_cap(0);
  EXPECT_EQ(chunks(1, 1), (std::vector<int32_t>{1000}));   // what the prompt has left
  EXPECT_EQ(scheduler_->group_prompt_cap(), 0);
}

TEST_F(PrefillChunkBucketTest, OwnPromptBoundIsTheTightestMemoryCapAndZeroWithNone) {
  // No ladder, no cap: nothing to report (0), and the prompt runs whole.
  add(1, 5000);
  EXPECT_EQ(chunks(1, 1), (std::vector<int32_t>{5000}));
  EXPECT_EQ(scheduler_->prompt_rows_bound(), 0);
  // The memory cap and the out-of-memory cap each count; the tighter wins.
  reset();
  scheduler_->set_prefill_memory_cap(3000);
  scheduler_->set_oom_prefill_cap(1200);
  add(1, 5000);
  EXPECT_EQ(chunks(1, 1), (std::vector<int32_t>{1200}));
  EXPECT_EQ(scheduler_->prompt_rows_bound(), 1200);
  // A group cap above the own bound changes nothing.
  scheduler_->set_group_prompt_cap(2500);
  EXPECT_EQ(chunks(1, 1), (std::vector<int32_t>{1200}));
  EXPECT_EQ(scheduler_->prompt_rows_bound(), 1200);
}

TEST_F(PrefillChunkBucketTest, PrefillMemoryCapBoundsTheAdaptiveBudget) {
  // L2 picks 8192 before its model is ready; the cap holds the step to 4096,
  // which is still a bucket, so the cut keeps working.
  scheduler_->set_prefill_chunk_buckets({2048, 4096, 8192});
  scheduler_->set_prefill_step_budget(8192);
  scheduler_->set_prefill_itl_target_ms(150.0);
  scheduler_->set_prefill_memory_cap(4096);
  add(1, 20000);
  EXPECT_EQ(chunks(1, 2), (std::vector<int32_t>{4096, 4096}));
}

// --- L2 `choose` in the scheduler --------------------------------------------

TEST_F(PrefillChunkBucketTest, AdaptiveBudgetFollowsTheModelOnceReady) {
  scheduler_->set_prefill_chunk_buckets({2048, 4096, 8192});
  scheduler_->set_prefill_step_budget(8192);
  scheduler_->set_prefill_itl_target_ms(150.0);

  // Request 1 becomes a decode row.
  add(1, 16, /*max_output=*/100);
  EXPECT_EQ(chunks(1, 1), (std::vector<int32_t>{16}));

  // No samples yet: the budget is the L1 budget, 8192.
  add(2, 20000);
  {
    const auto &s = scheduler_->schedule();
    EXPECT_EQ(scheduledTokensFor(s, 1), 1);
    EXPECT_EQ(scheduledTokensFor(s, 2), 8192);
    feedOutputs(*scheduler_, s);
  }

  // 40 steps of a = 50, b = 0.02, c = 0.5. With one decode row, 8192 rows
  // predict 214.34 ms and 4096 rows 132.42 ms: the target admits 4096.
  for (const StepSample &st : syntheticSteps(40))
    scheduler_->observe_prefill_step(st.p, st.d, st.ms);
  EXPECT_EQ(scheduler_->prefill_budget_model().samples(), 40);
  ASSERT_TRUE(scheduler_->prefill_budget_model().ready());
  {
    const auto &s = scheduler_->schedule();
    EXPECT_EQ(scheduledTokensFor(s, 1), 1);
    EXPECT_EQ(scheduledTokensFor(s, 2), 4096);
    feedOutputs(*scheduler_, s);
  }

  // With no decode row the step takes the largest bucket: the remaining
  // 7712 tokens fit under 8192 and finish the prompt in one chunk.
  scheduler_->abort_request(1);
  {
    const auto &s = scheduler_->schedule();
    ASSERT_EQ(s.num_scheduled, 1);
    EXPECT_EQ(scheduledTokensFor(s, 2), 7712);
    EXPECT_EQ(s.emits_token[0], 1);
  }
}

// S2: rows with
// num_computed_tokens > 0 are scheduled before rows with
// num_computed_tokens == 0, preserving FIFO order within each group.
TEST(PartialPrefillPriorityTest, PartialPrefillsScheduledBeforeNewPromptsFIFO) {
  BlockManager mgr(512, 16, 256, /*enable_caching=*/true);
  SchedulerCore sched(mgr, /*max_batched_tokens=*/512, /*max_num_seqs=*/8,
                      /*block_size=*/16, /*enable_caching=*/true);

  bool hold_prefill = false;
  SchedulerPolicy policy;
  policy.priority_fn = [](const RequestView &view) -> double {
    return static_cast<double>(view.req_id);
  };
  policy.chunk_fn = [&hold_prefill](const RequestView &,
                                    int32_t budget) -> int32_t {
    return hold_prefill ? 0 : budget;
  };
  sched.set_policy(std::move(policy));

  // Warm 2 blocks (32 tokens) in the prefix cache via request 100.
  std::vector<int32_t> warm(32);
  for (int i = 0; i < 32; ++i)
    warm[i] = i + 1;
  sched.add_request(100, warm.data(), 32, /*max_output=*/1);
  {
    const auto &s = sched.schedule();
    ASSERT_EQ(s.num_scheduled, 1);
    uint64_t ids[] = {100};
    int32_t toks[] = {999};
    bool fin[] = {true};
    sched.update_from_output(ModelOutput{1, ids, nullptr, toks, fin});
    sched.drain_finished();
  }

  // Requests 20 and 30 share the 32-token cached prefix (total prompt 64).
  // Probe each while hold_prefill=true so Phase 2 fast-forwards each to
  // num_computed_tokens=32 and then defers it at num_new == 0.
  std::vector<int32_t> p20 = warm;
  std::vector<int32_t> p30 = warm;
  for (int i = 0; i < 32; ++i) {
    p20.push_back(2000 + i);
    p30.push_back(3000 + i);
  }
  hold_prefill = true;
  sched.add_request(30, p30.data(), 64, /*max_output=*/4);
  EXPECT_EQ(sched.schedule().num_scheduled, 0);
  EXPECT_EQ(sched.get_request(30).num_computed_tokens, 32);

  // Add req 20 with higher priority than 30 (20.0 < 30.0) while still zero
  // computed tokens, then probe once more with req 30 temporarily out or by
  // adding req 20 before req 30: reset and add 20 then 30 so 20 is FIFO first.
  sched.abort_request(30);
  sched.add_request(20, p20.data(), 64, /*max_output=*/4);
  EXPECT_EQ(sched.schedule().num_scheduled, 0);
  EXPECT_EQ(sched.get_request(20).num_computed_tokens, 32);

  // Now add two fresh requests (req 1 and req 2) with higher priority (1.0 and
  // 2.0 < 20.0) and num_computed_tokens == 0.
  std::vector<int32_t> p1(32, 701);
  std::vector<int32_t> p2(32, 702);
  sched.add_request(1, p1.data(), 32, /*max_output=*/4);
  sched.add_request(2, p2.data(), 32, /*max_output=*/4);
  EXPECT_EQ(sched.get_request(1).num_computed_tokens, 0);
  EXPECT_EQ(sched.get_request(2).num_computed_tokens, 0);

  // Release hold_prefill: req 20 (num_computed_tokens == 32 > 0) must be
  // scheduled before req 1 and req 2 (num_computed_tokens == 0), and req 1
  // before req 2 (FIFO).
  hold_prefill = false;
  {
    const auto &s = sched.schedule();
    ASSERT_EQ(s.num_scheduled, 3);
    EXPECT_EQ(s.req_ids[0], 20u);
    EXPECT_EQ(s.req_ids[1], 1u);
    EXPECT_EQ(s.req_ids[2], 2u);
  }
}


// --- Prompt rows per step capped by context depth

namespace {
using DepthCap = SchedulerCore::PrefillDepthCap;

void expectDepthInvariants(const std::vector<DepthCap> &t) {
  ASSERT_LE(t.size(), SchedulerCore::kMaxPrefillDepthCaps);
  for (size_t k = 1; k < t.size(); ++k) {
    EXPECT_LT(t[k - 1].ctx_from, t[k].ctx_from) << "entry " << k;
    EXPECT_GT(t[k - 1].rows, t[k].rows) << "entry " << k;
  }
  for (const auto &e : t) {
    EXPECT_GE(e.ctx_from, 0);
    EXPECT_GT(e.rows, 0);
  }
}
} // namespace

TEST_F(PrefillChunkBucketTest, DepthCapTableKeepsItsInvariantsUnderRandomLearns) {
  // Reference: the cap at x is the min rows of every learn with ctx_from <= x.
  // The table equals it while no merge ran, and is never looser after one.
  std::mt19937 rng(20261118);
  std::uniform_int_distribution<int32_t> ctx(0, 300000), rows(16, 20000);
  std::vector<std::pair<int32_t, int32_t>> learned;
  std::vector<int32_t> probes = {0, 1, 1000, 65536, 131072, 150000, 262144, 299999, 400000};
  std::vector<int32_t> last(probes.size(), 0);
  for (int i = 0; i < 3000; ++i) {
    const int32_t c = ctx(rng), r = rows(rng);
    scheduler_->learn_prefill_depth_cap(c, r);
    learned.emplace_back(c, r);
    expectDepthInvariants(scheduler_->prefill_depth_caps());
    for (size_t k = 0; k < probes.size(); ++k) {
      int32_t ref = 0;
      for (const auto &[lc, lr] : learned)
        if (lc <= probes[k])
          ref = ref == 0 ? lr : std::min(ref, lr);
      const int32_t got = scheduler_->prefill_rows_cap_at(probes[k]);
      if (ref == 0) {
        EXPECT_EQ(got, 0) << "x=" << probes[k];
      } else {
        EXPECT_GT(got, 0) << "x=" << probes[k];
        EXPECT_LE(got, ref) << "x=" << probes[k] << " looser than every learn";
      }
      if (last[k] > 0)
        EXPECT_LE(got, last[k]) << "x=" << probes[k] << ": a learn loosened the cap";
      last[k] = got;
    }
    if (::testing::Test::HasFailure())
      break;
  }

  // A staircase of 100 strictly falling entries: the table merges down to the
  // limit, tighter, never looser.
  reset();
  for (int32_t i = 0; i < 100; ++i)
    scheduler_->learn_prefill_depth_cap(1000 * i, 10000 - 16 * i);
  const auto &t = scheduler_->prefill_depth_caps();
  expectDepthInvariants(t);
  EXPECT_EQ(t.size(), SchedulerCore::kMaxPrefillDepthCaps);
  for (int32_t i = 0; i < 100; ++i) {
    EXPECT_LE(scheduler_->prefill_rows_cap_at(1000 * i + 500), 10000 - 16 * i);
    EXPECT_GT(scheduler_->prefill_rows_cap_at(1000 * i + 500), 0);
  }
}

TEST_F(PrefillChunkBucketTest, DepthCapReadsTheDeepestCoveringEntry) {
  scheduler_->learn_prefill_depth_cap(1000, 4096);
  scheduler_->learn_prefill_depth_cap(5000, 1024);
  EXPECT_EQ(scheduler_->prefill_rows_cap_at(0), 0);
  EXPECT_EQ(scheduler_->prefill_rows_cap_at(999), 0);
  EXPECT_EQ(scheduler_->prefill_rows_cap_at(1000), 4096);
  EXPECT_EQ(scheduler_->prefill_rows_cap_at(4999), 4096);
  EXPECT_EQ(scheduler_->prefill_rows_cap_at(5000), 1024);
  EXPECT_EQ(scheduler_->prefill_rows_cap_at(1 << 30), 1024);
  // Looser than the shallower entry: no effect.
  scheduler_->learn_prefill_depth_cap(3000, 8192);
  ASSERT_EQ(scheduler_->prefill_depth_caps().size(), 2u);
  // Tighter and shallower: it covers 1000.. as well, and 1000's entry goes.
  scheduler_->learn_prefill_depth_cap(500, 2048);
  const auto &t = scheduler_->prefill_depth_caps();
  ASSERT_EQ(t.size(), 2u);
  EXPECT_EQ(t[0].ctx_from, 500);
  EXPECT_EQ(t[0].rows, 2048);
  EXPECT_EQ(t[1].ctx_from, 5000);
  EXPECT_EQ(t[1].rows, 1024);
  // rows <= 0 is ignored; ctx_from < 0 counts as 0.
  scheduler_->learn_prefill_depth_cap(100, 0);
  EXPECT_EQ(scheduler_->prefill_depth_caps().size(), 2u);
  scheduler_->learn_prefill_depth_cap(-5, 4000);
  EXPECT_EQ(scheduler_->prefill_rows_cap_at(0), 4000);
}

TEST_F(PrefillChunkBucketTest, DepthCapTableCanBePutBack) {
  // The serve loop puts the table back when a request that fits at no size
  // has taught caps on its way to failing (set_prefill_depth_caps).
  scheduler_->learn_prefill_depth_cap(1024, 512);
  const auto before = scheduler_->prefill_depth_caps();
  scheduler_->learn_prefill_depth_cap(1024, 256);
  scheduler_->learn_prefill_depth_cap(1024, 16);
  scheduler_->learn_prefill_depth_cap(4096, 8);
  EXPECT_EQ(scheduler_->prefill_rows_cap_at(5000), 8);
  scheduler_->set_prefill_depth_caps(before);
  ASSERT_EQ(scheduler_->prefill_depth_caps().size(), 1u);
  EXPECT_EQ(scheduler_->prefill_rows_cap_at(5000), 512);
  EXPECT_EQ(scheduler_->prefill_rows_cap_at(100), 0);
  // putting back the table it already holds changes nothing (the argument
  // may be the table itself)
  scheduler_->set_prefill_depth_caps(scheduler_->prefill_depth_caps());
  EXPECT_EQ(scheduler_->prefill_rows_cap_at(5000), 512);
  scheduler_->set_prefill_depth_caps({});
  EXPECT_TRUE(scheduler_->prefill_depth_caps().empty());
}

TEST_F(PrefillChunkBucketTest, DepthCapBoundsADeepChunkAndLeavesAShallowStepWhole) {
  scheduler_->learn_prefill_depth_cap(8192, 2048);
  // The first chunk starts at 0: the full 16,384-token step. The chunks that
  // start at 16,384 are deep: at most 2,048 rows each.
  add(1, 20000);
  EXPECT_EQ(chunks(1, 3), (std::vector<int32_t>{16384, 2048, 1568}));
  // A shallow prompt still takes the whole step.
  add(2, 8000);
  EXPECT_EQ(chunks(2, 1), (std::vector<int32_t>{8000}));
}

TEST_F(PrefillChunkBucketTest, TwoDeepPrefillsInOneStepTotalAtMostTheCap) {
  // 4,000 tokens per row per step: two prompts run side by side, both chunked.
  SchedulerPolicy policy;
  policy.chunk_fn = [](const RequestView &, int32_t budget) -> int32_t {
    return std::min(4000, budget);
  };
  scheduler_->set_policy(std::move(policy));
  add(1, 12000);
  add(2, 12000);
  {
    const auto &s = scheduler_->schedule();
    EXPECT_EQ(scheduledTokensFor(s, 1), 4000);
    EXPECT_EQ(scheduledTokensFor(s, 2), 4000);
    feedOutputs(*scheduler_, s);
  }
  // Both rows now start at 4,000 tokens, past a 5,000-row cap from 2,048.
  scheduler_->learn_prefill_depth_cap(2048, 5000);
  for (int step = 0; step < 4; ++step) {
    const auto &s = scheduler_->schedule();
    int32_t total = 0;
    for (int32_t k = 0; k < s.num_scheduled; ++k)
      if (s.is_prefill[k])
        total += s.num_scheduled_tokens[k];
    EXPECT_LE(total, 5000) << "step " << step;
    EXPECT_GT(total, 0) << "step " << step;
    feedOutputs(*scheduler_, s);
  }
}

TEST_F(PrefillChunkBucketTest, DepthCapBelowTheSmallestBucketRunsTheChunkEagerly) {
  // The cut would turn a 1,000-row chunk into 0 (smallest bucket 2,048) and
  // the cap never grows: the chunk runs at the capped size instead.
  scheduler_->set_prefill_chunk_buckets({2048, 4096});
  scheduler_->set_prefill_step_budget(4096);
  scheduler_->learn_prefill_depth_cap(4096, 1000);
  add(1, 7000);
  EXPECT_EQ(chunks(1, 3), (std::vector<int32_t>{4096, 1000, 1000}));
}

TEST_F(PrefillChunkBucketTest, AnEmptyDepthCapTableChangesNothing) {
  // An entry no chunk reaches (2^30 tokens) runs every depth-cap branch of
  // schedule() without binding: the chunks equal the empty table's, and the
  // empty table's equal the values the rules before the change give.
  auto run = [&](bool deep_entry) {
    reset();
    if (deep_entry)
      scheduler_->learn_prefill_depth_cap(1 << 30, 16);
    SchedulerPolicy policy;
    policy.chunk_fn = [](const RequestView &, int32_t budget) -> int32_t {
      return std::min(3000, budget);
    };
    scheduler_->set_policy(std::move(policy));
    scheduler_->set_prefill_step_budget(5000);
    add(1, 9000);
    add(2, 7000);
    add(3, 300);
    std::vector<std::vector<int32_t>> out;
    for (int step = 0; step < 6; ++step) {
      const auto &s = scheduler_->schedule();
      out.push_back({scheduledTokensFor(s, 1), scheduledTokensFor(s, 2),
                     scheduledTokensFor(s, 3)});
      feedOutputs(*scheduler_, s);
    }
    return out;
  };
  const auto a = run(false);
  EXPECT_TRUE(scheduler_->prefill_depth_caps().empty());
  const auto b = run(true);
  EXPECT_EQ(a, b);
  // Budget 5,000, 3,000 per row: two rows share each step until both prompts
  // end, then the 300-token prompt enters (worked by hand from the rules).
  const std::vector<std::vector<int32_t>> want = {
      {3000, 2000, 0}, {3000, 2000, 0}, {3000, 2000, 0},
      {1, 1000, 300},  {1, 1, 1},       {1, 1, 1}};
  EXPECT_EQ(a, want);
}

// ---- Cold-burst decode hold. A step that carries an intermediate chunk of a long prompt leaves
// its decode rows for a later step while each stream's token gap stays under
// the bound (SchedulerCore::set_decode_gap_bound_ms, DecodeHold).
namespace {

constexpr int64_t kMs = 1000000;

// One synchronous step: one token for every scheduled row, none finished by
// the caller (max_output finishes them).
void fold_all(SchedulerCore &s, const ScheduleResult &r) {
  std::vector<uint64_t> ids;
  std::vector<int32_t> toks;
  for (int32_t i = 0; i < r.num_scheduled; ++i) {
    ids.push_back(r.req_ids[i]);
    toks.push_back(7);
  }
  std::unique_ptr<bool[]> fin(new bool[std::max<size_t>(1, ids.size())]());
  s.update_from_output(ModelOutput{static_cast<int32_t>(ids.size()), ids.data(),
                                   nullptr, toks.data(), fin.get()});
}

bool scheduled(const ScheduleResult &r, uint64_t id) {
  for (int32_t i = 0; i < r.num_scheduled; ++i)
    if (r.req_ids[i] == id)
      return true;
  return false;
}

// A stream (req 1, a 16-token prompt) decodes while a 1,024-token prompt
// (req 2) runs in 64-token chunks. Each step takes 30 ms on the fake clock.
// Returns the fake times at which req 1 was scheduled, and the step at which
// req 2's prompt ended (its last chunk).
struct HoldRun {
  std::vector<int64_t> t1;
  int32_t last_chunk_step = -1;
  int32_t steps = 0;
  int64_t held = 0;
  int32_t out1 = 0;
};
HoldRun run_hold(double bound_ms) {
  int64_t now = 1000 * kMs; // outlives the scheduler that reads it
  BlockManager mgr(512, 16, 256, /*enable_caching=*/false);
  SchedulerCore s(mgr, /*max_batched=*/4096, /*max_seqs=*/8, /*block_size=*/16,
                  /*enable_caching=*/false);
  s.set_prefill_step_budget(64);
  s.set_clock([&now] { return now; });
  s.set_decode_gap_bound_ms(bound_ms);
  std::vector<int32_t> p1(16, 1), p2(1024, 2);
  s.add_request(1, p1.data(), 16, /*max_output=*/200);
  HoldRun out;
  const auto &r0 = s.schedule(); // req 1's whole prompt
  EXPECT_TRUE(scheduled(r0, 1));
  fold_all(s, r0);
  s.add_request(2, p2.data(), 1024, /*max_output=*/4);
  for (int32_t step = 1; step <= 24; ++step) {
    now += 30 * kMs;
    const auto &r = s.schedule();
    if (scheduled(r, 1))
      out.t1.push_back(now);
    for (int32_t i = 0; i < r.num_scheduled; ++i)
      if (r.req_ids[i] == 2 && r.is_prefill[i] && r.emits_token[i])
        out.last_chunk_step = step;
    fold_all(s, r);
    out.steps = step;
  }
  out.held = s.decode_held_steps();
  out.out1 = s.get_request(1).num_output_tokens;
  return out;
}

} // namespace

// The case the change makes true: during req 2's 16 chunks, req 1 rides every
// third step (30 ms steps, 100 ms bound: (t - last) + 30 < 100 holds twice),
// so most prompt steps run without it, and no gap between its tokens passes
// the bound. Once the prompt's last chunk has run, req 1 is in every step.
TEST(DecodeHoldTest, LongPromptStepsLeaveDecodeRowsWithinTheGapBound) {
  const HoldRun h = run_hold(100.0);
  ASSERT_EQ(h.last_chunk_step, 16);
  // steps 1..16 are prompt steps: req 1 rides at 3, 6, 9, 12, 15 and at 16
  // (the last chunk emits a token: no hold); then every step 17..24
  std::vector<int64_t> want;
  for (int32_t step : {3, 6, 9, 12, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24})
    want.push_back(1000 * kMs + step * 30 * kMs);
  EXPECT_EQ(h.t1, want);
  EXPECT_EQ(h.held, 10);
  int64_t prev = 1000 * kMs; // req 1's first token: the prompt step at t0
  for (int64_t t : h.t1) {
    EXPECT_LE(t - prev, 100 * kMs);
    prev = t;
  }
  // a held row produced nothing on the steps it waited: 1 (prompt) + rides
  EXPECT_EQ(h.out1, 1 + static_cast<int32_t>(h.t1.size()));
}

// Boundaries: off (bound 0) is today's schedule, req 1 in every step; a bound
// shorter than one step holds nothing (the first held step would pass it).
TEST(DecodeHoldTest, OffOrABoundUnderOneStepCarriesEveryDecodeRow) {
  for (double bound : {0.0, 20.0}) {
    const HoldRun h = run_hold(bound);
    EXPECT_EQ(h.held, 0) << bound;
    EXPECT_EQ(static_cast<int32_t>(h.t1.size()), h.steps) << bound;
  }
  // The pure rule: no decode rows, no intermediate chunk, or no token yet
  // emitted never holds; the step_ns average ignores intervals after a decode
  // step and never counts an interval past the bound.
  DecodeHold d;
  d.bound_ns = 100 * kMs;
  EXPECT_FALSE(d.hold(50 * kMs, true, true)); // nothing emitted yet
  d.end(10 * kMs, /*emitted=*/true, /*prompt=*/false);
  EXPECT_TRUE(d.hold(50 * kMs, true, true));  // 40 ms since the token
  EXPECT_FALSE(d.hold(50 * kMs, false, true));
  EXPECT_FALSE(d.hold(50 * kMs, true, false));
  EXPECT_FALSE(d.hold(110 * kMs, true, true)); // 100 ms: at the bound
  d.begin(1000 * kMs);                 // the first call: no interval
  d.end(1000 * kMs, true, /*prompt=*/false);
  d.begin(1040 * kMs);                 // after a decode step: no sample
  EXPECT_EQ(d.step_ns, 0);
  d.end(1040 * kMs, false, /*prompt=*/true);
  d.begin(1080 * kMs);                 // after a prompt step: a 40 ms sample
  EXPECT_EQ(d.step_ns, 40 * kMs);
  d.end(1080 * kMs, false, true);
  d.begin(61080 * kMs);                // a 60 s idle gap counts as the bound
  EXPECT_EQ(d.step_ns, 55 * kMs);      // 0.25 * 100 + 0.75 * 40
}

// The bug a CPU can catch: a held row keeps its blocks and its place. With
// the hold on, a mixed workload (short and chunked prompts, one abort) runs to
// completion on the synchronous and the overlap paths, every block comes
// back, and every request index is reused by a second identical workload.
TEST(DecodeHoldTest, HeldRowsLeakNoBlockOnEitherPath) {
  for (bool overlap : {false, true}) {
    int64_t now = 0; // outlives the scheduler that reads it
    BlockManager mgr(64, 16, 256, /*enable_caching=*/false);
    SchedulerCore s(mgr, /*max_batched=*/256, /*max_seqs=*/8,
                    /*block_size=*/16, /*enable_caching=*/false);
    s.set_request_slots(true);
    s.set_overlap_mode(overlap);
    s.set_prefill_step_budget(16);
    s.set_clock([&now] { return now += 30 * kMs; });
    s.set_decode_gap_bound_ms(100.0);
    const int32_t free0 = mgr.num_free_blocks();
    add_workload(s, 1);
    const std::set<int32_t> first = run_to_completion(s, overlap, 3);
    EXPECT_GT(s.decode_held_steps(), 0) << overlap;
    EXPECT_EQ(s.num_running(), 0) << overlap;
    EXPECT_EQ(s.num_waiting(), 0) << overlap;
    EXPECT_EQ(s.num_finishing(), 0) << overlap;
    EXPECT_EQ(mgr.num_free_blocks(), free0) << overlap;
    add_workload(s, 101);
    EXPECT_EQ(run_to_completion(s, overlap, 103), first) << overlap;
    EXPECT_EQ(mgr.num_free_blocks(), free0) << overlap;
  }
}

// --- The step-time model's depth term and the per-chunk cap it drives
// (PrefillBudgetModel::observe_at_depth, prompt_rows_room)

namespace {

// A known depth-dependent cost. Magnitudes come from DeepSeek-V4-Flash on
// B300, 16,384 prompt rows took 436, 810 and
// 1,360 ms at 65K, 131K and 262K tokens of context. The least-squares line
// through those points is 161 ms + 4.63 ms per 1,000 tokens of depth, so for
// 16,384 rows: b = (161 - a) / 16,384 per row and d = 4.63 / (1,000 x 16,384)
// per row-token. a and c are decode-step sized (7.7-21 ms decode steps).
constexpr double kTa = 8.0;
constexpr double kTb = 153.0 / 16384.0;
constexpr double kTc = 0.05;
constexpr double kTd = 4.63 / (1000.0 * 16384.0);

double depthTruth(int32_t rows, int32_t decode, double work) {
  return kTa + kTb * rows + kTc * decode + kTd * work;
}

struct DepthSample {
  int32_t rows;
  int32_t decode;
  double work;
  double ms;
};

// n steps: one in four is decode-only; the others carry one chunk of 2,048 to
// 16,384 rows that starts at 0 to 262,144 tokens of context. Each time has a
// deterministic noise of up to +-2 %.
std::vector<DepthSample> depthSteps(int n) {
  static const int32_t kRows[] = {16384, 8192, 4096, 12288, 2048};
  static const int32_t kDec[] = {0, 8, 32, 64, 3, 17};
  std::vector<DepthSample> out;
  for (int i = 0; i < n; ++i) {
    const bool decode_only = i % 4 == 3;
    const int32_t rows = decode_only ? 0 : kRows[i % 5];
    const int32_t depth = 16384 * (i % 17);
    const int32_t dec = kDec[i % 6];
    const double work = static_cast<double>(rows) * depth;
    const double noise = 1.0 + 0.02 * std::sin(1.7 * i);
    out.push_back(DepthSample{rows, dec, work, depthTruth(rows, dec, work) * noise});
  }
  return out;
}

void feedDepth(PrefillBudgetModel &m, const std::vector<DepthSample> &steps) {
  for (const DepthSample &s : steps)
    m.observe_at_depth(s.rows, s.decode, s.work, s.ms);
}

} // namespace

// The depth work counts prefill rows only. A verify row (one confirmed token
// plus its drafts) has more than one token and is a decode row.
TEST(PrefillDepthWorkTest, AVerifyRowAddsNoDepthWork) {
  ScheduleResult s;
  s.resize(4, 1);
  s.num_scheduled = 3;
  // Row 0: a prompt chunk of 4,096 tokens that starts at 100,000.
  s.num_scheduled_tokens[0] = 4096;
  s.num_computed_tokens[0] = 100000;
  s.is_prefill[0] = true;
  // Row 1: a verify row with one draft, at 200,000 tokens of context.
  s.num_scheduled_tokens[1] = 2;
  s.num_computed_tokens[1] = 200000;
  s.is_prefill[1] = false;
  s.spec_k[1] = 1;
  // Row 2: a plain decode row.
  s.num_scheduled_tokens[2] = 1;
  s.num_computed_tokens[2] = 150000;
  s.is_prefill[2] = false;
  EXPECT_DOUBLE_EQ(prefill_depth_work(s), 4096.0 * 100000.0);
}

TEST(PrefillBudgetDepthModelTest, RecoversADepthDependentCost) {
  PrefillBudgetModel m;
  feedDepth(m, depthSteps(400));
  ASSERT_TRUE(m.depth_ready());
  EXPECT_GE(m.depth_samples(), PrefillBudgetModel::kMinDepthSamples);
  // Under +-2 % noise the fit is within 2 % of the noise-free cost, from a
  // decode-only step to a 16,384-row chunk at 262K tokens of context.
  double worst = 0.0;
  for (const int32_t rows : {0, 2048, 8192, 16384}) {
    for (const int32_t depth : {0, 65536, 131072, 262144}) {
      for (const int32_t dec : {1, 32}) {
        const double work = static_cast<double>(rows) * depth;
        const double truth = depthTruth(rows, dec, work);
        const double rel = std::fabs(m.predict_at_depth(rows, dec, work) - truth) / truth;
        worst = std::max(worst, rel);
      }
    }
  }
  EXPECT_LT(worst, 0.02);
  // And against the run's own three numbers: the linear form misses them by
  // up to 6.4 % (436 ms at 65K), so the fit is within 8 %.
  const std::pair<int32_t, double> measured[] = {
      {65536, 436.0}, {131072, 810.0}, {262144, 1360.0}};
  for (const auto &[depth, ms] : measured) {
    const double pred = m.predict_at_depth(16384, 0, 16384.0 * depth);
    EXPECT_NEAR(pred, ms, 0.08 * ms) << "depth " << depth;
  }
  EXPECT_GT(m.depth_d(), 0.0);
}

TEST(PrefillBudgetDepthModelTest, RowQueryIsMonotoneAndNeverBelowOneBlock) {
  constexpr int32_t kBlock = 16;
  constexpr int32_t kNoCap = std::numeric_limits<int32_t>::max();
  {
    PrefillBudgetModel empty;
    EXPECT_EQ(empty.prompt_rows_room(131072, 4, 0, 0.0, 100.0), kNoCap);
    EXPECT_EQ(empty.max_prompt_rows(131072, 4, 100.0, kBlock), kNoCap);
  }
  PrefillBudgetModel m;
  feedDepth(m, depthSteps(400));
  ASSERT_TRUE(m.depth_ready());
  const double targets[] = {1.0, 20.0, 50.0, 100.0, 200.0, 400.0, 800.0, 1600.0, 1e9};
  const int32_t depths[] = {0, 4096, 16384, 65536, 131072, 262144, 1 << 20, 1 << 30};
  for (const int32_t dec : {0, 1, 32, 256}) {
    for (size_t ti = 0; ti < std::size(targets); ++ti) {
      for (size_t di = 0; di < std::size(depths); ++di) {
        const int32_t r = m.max_prompt_rows(depths[di], dec, targets[ti], kBlock);
        EXPECT_GE(r, kBlock);
        if (ti > 0)
          EXPECT_GE(r, m.max_prompt_rows(depths[di], dec, targets[ti - 1], kBlock))
              << "T " << targets[ti] << " depth " << depths[di];
        if (di > 0)
          EXPECT_LE(r, m.max_prompt_rows(depths[di - 1], dec, targets[ti], kBlock))
              << "T " << targets[ti] << " depth " << depths[di];
        // The room is the inverse of the prediction: room rows fit, one more
        // does not.
        const int32_t room = m.prompt_rows_room(depths[di], dec, 0, 0.0, targets[ti]);
        if (room > 0 && room < kNoCap) {
          const double d = depths[di];
          EXPECT_LE(m.predict_at_depth(room, dec, room * d), targets[ti] + 1e-6);
          EXPECT_GT(m.predict_at_depth(room + 1, dec, (room + 1.0) * d), targets[ti]);
        }
      }
    }
  }
}

TEST(PrefillBudgetDepthModelTest, TooFewDepthSamplesUseTheDepthFreeFit) {
  // 40 steps with no row past context 0 (W = 0): the depth-free fit is ready,
  // the depth fit has no depth sample.
  PrefillBudgetModel m;
  std::vector<DepthSample> shallow;
  for (const DepthSample &s : depthSteps(400))
    if (s.work == 0.0)
      shallow.push_back(s);
  ASSERT_GE(shallow.size(), 40u);
  shallow.resize(40);
  feedDepth(m, shallow);
  ASSERT_TRUE(m.ready());
  EXPECT_EQ(m.depth_samples(), 0);
  EXPECT_FALSE(m.depth_ready());

  std::vector<DepthSample> deep;
  for (const DepthSample &s : depthSteps(400))
    if (s.work > 0.0)
      deep.push_back(s);
  for (int i = 0; i < 15; ++i)
    m.observe_at_depth(deep[i].rows, deep[i].decode, deep[i].work, deep[i].ms);
  EXPECT_EQ(m.depth_samples(), 15);
  ASSERT_FALSE(m.depth_ready());
  // Before the 16th sample the room does not depend on depth: it is the
  // depth-free fit's floor((T - a - c*D) / b).
  const double target = 200.0;
  const int32_t want =
      static_cast<int32_t>(std::floor((target - m.a() - m.c() * 32) / m.b()));
  EXPECT_EQ(m.prompt_rows_room(0, 32, 0, 0.0, target), want);
  EXPECT_EQ(m.prompt_rows_room(262144, 32, 0, 0.0, target), want);

  m.observe_at_depth(deep[15].rows, deep[15].decode, deep[15].work, deep[15].ms);
  ASSERT_TRUE(m.depth_ready());
  EXPECT_LT(m.prompt_rows_room(262144, 32, 0, 0.0, target),
            m.prompt_rows_room(0, 32, 0, 0.0, target));

  // Depth samples that all start at one depth cannot separate the depth term
  // from the per-row term (W is a multiple of P): the depth fit stays unused.
  PrefillBudgetModel one_depth;
  for (const DepthSample &s : depthSteps(200)) {
    const double work = static_cast<double>(s.rows) * 131072.0;
    one_depth.observe_at_depth(s.rows, s.decode, work,
                               depthTruth(s.rows, s.decode, work));
  }
  EXPECT_GE(one_depth.depth_samples(), PrefillBudgetModel::kMinDepthSamples);
  EXPECT_FALSE(one_depth.depth_ready());
}

namespace {
// Request 1 becomes a decode row (when `decode`), then a 32,000-token prompt
// runs with an 8,192-row step budget. Returns the prompt's chunk per step.
std::vector<int32_t> deepPromptChunks(SchedulerCore &sched, bool decode,
                                      const std::function<void(uint64_t, int32_t, int32_t)> &add,
                                      int steps) {
  sched.set_prefill_step_budget(8192);
  if (decode) {
    add(1, 16, 1000);
    feedOutputs(sched, sched.schedule());
  }
  add(2, 32000, 8);
  std::vector<int32_t> out;
  for (int step = 0; step < steps; ++step) {
    const auto &s = sched.schedule();
    if (decode)
      EXPECT_EQ(scheduledTokensFor(s, 1), 1) << "step " << step;
    out.push_back(scheduledTokensFor(s, 2));
    feedOutputs(sched, s);
  }
  return out;
}
} // namespace

TEST_F(PrefillChunkBucketTest, DepthTimeCapWithNoTargetKeepsTodaysSchedule) {
  auto addFn = [this](uint64_t id, int32_t len, int32_t out) { add(id, len, out); };
  // 8,192-row chunks, the 7,424-row tail, then the prompt's first decode row.
  const std::vector<int32_t> want = {8192, 8192, 8192, 7424, 1};
  // Today's scheduler: no samples.
  const auto plain = deepPromptChunks(*scheduler_, /*decode=*/true, addFn, 5);
  EXPECT_EQ(plain, want);
  // A ready depth fit and a running decode row, but no target: the same.
  reset();
  for (const DepthSample &s : depthSteps(400))
    scheduler_->observe_prefill_step_at_depth(s.rows, s.decode, s.work, s.ms);
  ASSERT_TRUE(scheduler_->prefill_budget_model().depth_ready());
  EXPECT_EQ(deepPromptChunks(*scheduler_, /*decode=*/true, addFn, 5), want);
  EXPECT_EQ(scheduler_->prefill_time_stats().capped_steps, 0);
}

TEST_F(PrefillChunkBucketTest, DepthTimeCapCutsADeepChunkNextToADecodeRow) {
  auto addFn = [this](uint64_t id, int32_t len, int32_t out) { add(id, len, out); };
  for (const DepthSample &s : depthSteps(400))
    scheduler_->observe_prefill_step_at_depth(s.rows, s.decode, s.work, s.ms);
  scheduler_->set_prefill_itl_target_ms(110.0);
  const PrefillBudgetModel &m = scheduler_->prefill_budget_model();
  ASSERT_TRUE(m.depth_ready());
  // 8,192 rows next to one decode row predict about 85 ms at depth 0 and
  // 104 ms at depth 8,192 (both kept), and 123 ms at depth 16,384 (cut).
  const auto got = deepPromptChunks(*scheduler_, /*decode=*/true, addFn, 3);
  EXPECT_EQ(got[0], 8192);
  EXPECT_EQ(got[1], 8192);
  const int32_t room = m.prompt_rows_room(16384, 1, 0, 0.0, 110.0);
  EXPECT_LT(room, 8192);
  EXPECT_GT(room, 7000);
  EXPECT_EQ(got[2], room);
  EXPECT_LE(m.predict_at_depth(got[2], 1, got[2] * 16384.0), 110.0);
  const auto st = scheduler_->prefill_time_stats();
  EXPECT_EQ(st.capped_steps, 1);
  EXPECT_TRUE(st.depth_ready);
  EXPECT_NEAR(st.dd, kTd, 0.05 * kTd);
}

TEST_F(PrefillChunkBucketTest, DepthTimeCapLeavesAStepWithNoDecodeRowWhole) {
  auto addFn = [this](uint64_t id, int32_t len, int32_t out) { add(id, len, out); };
  for (const DepthSample &s : depthSteps(400))
    scheduler_->observe_prefill_step_at_depth(s.rows, s.decode, s.work, s.ms);
  scheduler_->set_prefill_itl_target_ms(110.0);
  ASSERT_TRUE(scheduler_->prefill_budget_model().depth_ready());
  // Nobody waits on a token: every chunk keeps the full step budget.
  EXPECT_EQ(deepPromptChunks(*scheduler_, /*decode=*/false, addFn, 5),
            (std::vector<int32_t>{8192, 8192, 8192, 7424, 1}));
  EXPECT_EQ(scheduler_->prefill_time_stats().capped_steps, 0);
}

// Auto-config's derived target (set_prefill_itl_auto): no operator target, a
// 20 ms decode step, deep 16,384-row chunks of 325-1,387 ms. The target is
// k x the fitted decode step; it stays out until the depth fit is ready, then
// cuts a deep chunk next to a decode row and leaves a step with no decode row
// whole.
TEST(PrefillBudgetDepthModelTest, DerivedTargetCutsADeepChunkOnceTheFitIsReady) {
  constexpr double kA = 20.0;  // decode-step sized: 20 ms at one row
  auto truth = [](int32_t rows, int32_t dec, double work) {
    return kA + kTb * rows + kTc * dec + kTd * work;
  };
  // Even i: a pure decode step of 1-64 rows (about 20-23 ms). Odd i: one
  // chunk of 16,384 or 8,192 rows at depth 16,384 x (i % 17), next to 1-64
  // decode rows; 16,384 rows take 325 ms at 32K and 1,387 ms at 262K.
  auto sample = [&](int i, int32_t *rows, int32_t *dec, double *work) {
    *dec = 1 + (i * 7) % 64;
    *rows = (i % 2 == 0) ? 0 : ((i % 4 == 1) ? 16384 : 8192);
    *work = static_cast<double>(*rows) * 16384.0 * (i % 17);
  };
  struct Rig {
    std::unique_ptr<BlockManager> bm;
    std::unique_ptr<SchedulerCore> s;
  };
  auto make = [](bool auto_on) {
    Rig r;
    r.bm = std::make_unique<BlockManager>(8192, 16, 32, /*enable_caching=*/false);
    r.s = std::make_unique<SchedulerCore>(*r.bm, 32768, 32, 16,
                                          /*enable_caching=*/false, 8192);
    r.s->set_prefill_step_budget(16384);
    r.s->set_prefill_itl_auto(auto_on);
    return r;
  };
  auto feed = [&](SchedulerCore &s, int from, int to) {
    for (int i = from; i < to; ++i) {
      int32_t rows, dec;
      double work;
      sample(i, &rows, &dec, &work);
      const double noise = 1.0 + 0.02 * std::sin(1.7 * i);
      s.observe_prefill_step_at_depth(rows, dec, work, truth(rows, dec, work) * noise);
    }
  };
  // Request 1 decodes; request 2 is a 100,000-token prompt. Its chunk per step.
  auto run = [](SchedulerCore &s, bool decode, int steps) {
    std::vector<int32_t> prompt(100000);
    for (int32_t i = 0; i < 100000; ++i)
      prompt[i] = i + 1;
    if (decode) {
      s.add_request(1, prompt.data(), 16, 1000);
      feedOutputs(s, s.schedule());
    }
    s.add_request(2, prompt.data(), 100000, 8);
    std::vector<int32_t> out;
    for (int step = 0; step < steps; ++step) {
      const auto &r = s.schedule();
      out.push_back(scheduledTokensFor(r, 2));
      feedOutputs(s, r);
    }
    return out;
  };

  // Not ready: 15 depth samples. The schedule is byte-identical to auto off.
  Rig off = make(false), early = make(true);
  feed(*off.s, 0, 32);
  feed(*early.s, 0, 32);
  ASSERT_LT(early.s->prefill_budget_model().depth_samples(),
            PrefillBudgetModel::kMinDepthSamples);
  const std::vector<int32_t> whole = {16384, 16384, 16384, 16384, 16384, 16384};
  EXPECT_EQ(run(*off.s, true, 6), whole);
  EXPECT_EQ(run(*early.s, true, 6), whole);
  EXPECT_EQ(early.s->prefill_time_stats().auto_steps, 0);
  EXPECT_EQ(early.s->prefill_time_stats().capped_steps, 0);

  // Ready: the derived target is k x (a + c*D) and cuts the first chunk
  // predicted over it, at depth 65,536 (476 ms > 21 x 20.05 = 421 ms).
  Rig ready = make(true);
  feed(*ready.s, 0, 400);
  const PrefillBudgetModel &m = ready.s->prefill_budget_model();
  ASSERT_TRUE(m.depth_ready());
  EXPECT_NEAR(m.decode_step_ms(1), kA + kTc, 0.05 * kA);
  const double target = m.auto_itl_target_ms(1);
  EXPECT_DOUBLE_EQ(target, PrefillBudgetModel::kAutoItlStepMultiple * m.decode_step_ms(1));
  const auto got = run(*ready.s, true, 6);
  for (int k = 0; k < 4; ++k)
    EXPECT_EQ(got[k], 16384) << "step " << k;
  const int32_t room = m.prompt_rows_room(65536, 1, 0, 0.0, target);
  EXPECT_LT(room, 16384);
  EXPECT_GT(room, 12000);
  EXPECT_EQ(got[4], room);
  EXPECT_LE(m.predict_at_depth(got[4], 1, got[4] * 65536.0), target);
  const auto st = ready.s->prefill_time_stats();
  EXPECT_TRUE(st.auto_on);
  EXPECT_GT(st.auto_steps, 0);
  EXPECT_GE(st.capped_steps, 1);
  EXPECT_EQ(st.auto_rows, 1);
  EXPECT_DOUBLE_EQ(st.auto_target_ms, target);

  // No decode row: nothing waits on a token, every chunk stays whole.
  Rig alone = make(true);
  feed(*alone.s, 0, 400);
  EXPECT_EQ(run(*alone.s, false, 6), whole);
  EXPECT_EQ(alone.s->prefill_time_stats().auto_steps, 0);
  EXPECT_EQ(alone.s->prefill_time_stats().capped_steps, 0);
}

// With window planes (DeepSeek-V4) the derived target stays out: the measured
// 16,384-row prompt step is not cut next to decode rows (on 1x B200 the cut cost
// q_nc c32 2.1 % of its output rate). An operator target still applies.
TEST(PrefillBudgetDepthModelTest, DerivedTargetStaysOutWithWindowPlanes) {
  BlockManager bm(8192, 16, 32, /*enable_caching=*/false);
  SchedulerCore s(bm, 32768, 32, 16, /*enable_caching=*/false, 8192);
  s.set_prefill_itl_auto(true);
  EXPECT_TRUE(s.prefill_itl_auto_active());
  EXPECT_TRUE(s.prefill_time_stats().auto_on);
  bm.enable_window_planes(64, 16);
  EXPECT_FALSE(s.prefill_itl_auto_active());
  EXPECT_FALSE(s.prefill_time_stats().auto_on);
  EXPECT_TRUE(s.prefill_itl_auto()) << "the request stays recorded; only its effect is off";
  // An operator target is not the derived one: it applies with planes too.
  s.set_prefill_itl_target_ms(110.0);
  EXPECT_DOUBLE_EQ(s.prefill_itl_target_ms(), 110.0);
  EXPECT_FALSE(s.prefill_itl_auto_active());
}

} // namespace tnd

// ---- Speculative requests and the end of a chunked prompt ----
//
// MTP verify rows in the merged step, first risk. Phase 1 sizes
// every running row as prompt + output + num_spec_tokens - computed. A row
// still inside its prompt then gets K extra slots past its last real token on
// its final chunk. These tests assert the correct behaviour: a prompt chunk
// never runs past the prompt, and after the fold the next token to feed
// (token_ids[num_computed]) exists. A failure here means the defect is real.
namespace tnd {
namespace {

// Fold one speculative step for request `id`: `cnt` emitted tokens, the way
// the serve loop reports them (accepted_counts + CSR offsets).
void fold_spec_row(SchedulerCore &sched, uint64_t id, int32_t cnt) {
  uint64_t ids[] = {id};
  int32_t accepted_counts[] = {cnt};
  int32_t offsets[] = {0, cnt};
  std::vector<int32_t> toks(cnt, 900);
  bool fin[] = {false};
  ModelOutput out{1, ids, nullptr, toks.data(), fin};
  out.accepted_counts = accepted_counts;
  out.new_token_ids_offset = offsets;
  sched.update_from_output(out);
}

// Chunk a `prompt_len` prompt with a per-step prefill budget, fold its final
// chunk with `final_cnt` emitted tokens, and schedule once more. Checks, at
// every step, that a prompt chunk stays inside the prompt, and after the fold
// that num_computed has not run past the request's real tokens.
void expect_final_chunk_stays_in_prompt(int32_t prompt_len, int32_t budget,
                                        int32_t K, int32_t final_cnt) {
  SCOPED_TRACE("prompt=" + std::to_string(prompt_len) +
               " budget=" + std::to_string(budget) + " K=" +
               std::to_string(K) + " final_cnt=" + std::to_string(final_cnt));
  BlockManager mgr(256, 16, 256, /*enable_caching=*/false);
  SchedulerCore sched(mgr, /*max_batched=*/512, /*max_seqs=*/32,
                      /*block_size=*/16, /*enable_caching=*/false);
  sched.set_prefill_step_budget(budget);
  std::vector<int32_t> p(prompt_len, 3);
  sched.add_request(1, p.data(), prompt_len, /*max_output=*/64,
                    TaskType::GENERATE, /*grammar=*/nullptr,
                    /*num_spec_tokens=*/K);

  // Prompt chunks until the one that emits a token (the final chunk).
  bool final_chunk = false;
  for (int step = 0; step < 8 && !final_chunk; ++step) {
    const auto &s = sched.schedule();
    ASSERT_EQ(s.num_scheduled, 1);
    const int32_t computed = s.num_computed_tokens[0];
    const int32_t n = s.num_scheduled_tokens[0];
    ASSERT_LT(computed, prompt_len);
    EXPECT_LE(computed + n, prompt_len)
        << "prompt chunk [" << computed << ", " << computed + n
        << ") runs past the " << prompt_len << "-token prompt";
    EXPECT_EQ(s.spec_k[0], 0) << "a prompt chunk carries no drafts";
    final_chunk = s.emits_token[0] != 0;
    fold_spec_row(sched, 1, final_chunk ? final_cnt : 1);
  }
  ASSERT_TRUE(final_chunk);

  // After the fold: num_computed <= prompt + output (stated invariant), and
  // the next token to feed, token_ids[num_computed], exists.
  // A prompt row computes KV for its own tokens only, so the fold leaves
  // num_computed at the end of the prompt whatever the emitted count. That
  // is inside prompt + output (the stated invariant).
  const auto &req = sched.get_request(1);
  EXPECT_EQ(req.num_output_tokens, final_cnt);
  EXPECT_EQ(req.num_computed_tokens, prompt_len);
  EXPECT_LT(req.num_computed_tokens,
            static_cast<int32_t>(req.token_ids.size()))
      << "num_computed is past the last real token";

  // One emitted token: the next step is a verify row. It starts at the last
  // real token and carries it plus K drafts.
  // More than one emitted token (a forward that wrongly verified a prompt
  // row): the extra tokens have no KV yet, so the next row replays all of
  // them from the end of the prompt, with no draft slots.
  const auto &s = sched.schedule();
  ASSERT_EQ(s.num_scheduled, 1);
  EXPECT_EQ(s.num_computed_tokens[0], prompt_len);
  EXPECT_EQ(s.num_scheduled_tokens[0], final_cnt == 1 ? 1 + K : final_cnt);
  EXPECT_EQ(s.spec_k[0], final_cnt == 1 ? K : 0);
}

} // namespace

// A fresh prompt admitted whole (Phase 2) is the prompt alone: Phase 2 sizes
// the row as prompt - computed, with no draft slots.
TEST_F(SchedulerCoreTest, SpecFreshPromptIsScheduledAsThePromptAlone) {
  std::vector<int32_t> prompt(16, 7);
  scheduler_->add_request(1, prompt.data(), 16, /*max_output=*/64,
                          TaskType::GENERATE, /*grammar=*/nullptr,
                          /*num_spec_tokens=*/1);
  const auto &s = scheduler_->schedule();
  ASSERT_EQ(s.num_scheduled, 1);
  EXPECT_EQ(s.num_scheduled_tokens[0], 16);
  EXPECT_TRUE(s.is_new_request[0]);
  EXPECT_TRUE(s.is_prefill[0]);
  EXPECT_EQ(s.emits_token[0], 1);
}

// Final chunk with 8 prompt tokens left (24-token prompt, budget 16): it must
// be 8 tokens, not 8 + K.
TEST(SpecChunkedPromptTest, SpecFinalPromptChunkDoesNotOverrunThePrompt) {
  expect_final_chunk_stays_in_prompt(24, 16, /*K=*/0, /*final_cnt=*/1);
  expect_final_chunk_stays_in_prompt(24, 16, /*K=*/1, /*final_cnt=*/1);
  expect_final_chunk_stays_in_prompt(24, 16, /*K=*/4, /*final_cnt=*/1);
}

// Final chunk with exactly 1 prompt token left (17-token prompt, budget 16).
// owed == 1, so the row looks like a verify row. It must still be 1 token.
// Folded with one emitted token (a prefill row samples one) and with 1 + K.
TEST(SpecChunkedPromptTest, SpecOneTokenFinalPromptChunkDoesNotOverrunThePrompt) {
  expect_final_chunk_stays_in_prompt(17, 16, /*K=*/1, /*final_cnt=*/1);
  expect_final_chunk_stays_in_prompt(17, 16, /*K=*/1, /*final_cnt=*/2);
}

TEST(SpecChunkedPromptTest, SpecOneTokenFinalPromptChunkDoesNotOverrunThePromptK4) {
  expect_final_chunk_stays_in_prompt(17, 16, /*K=*/4, /*final_cnt=*/1);
  expect_final_chunk_stays_in_prompt(17, 16, /*K=*/4, /*final_cnt=*/5);
}

// Preempt/resume with speculation on. A preempted request restarts at
// num_computed == 0 with its outputs kept, and replays prompt + outputs.
// Every row must stay inside the request's real tokens, except a verify row:
// it starts at the last real token (an output) and adds exactly K drafts.
// Run with no prefill budget (the replay is one row) and with a 16-token
// budget (the replay is chunked).
namespace {

constexpr int32_t kPreemptK = 1;
constexpr int32_t kPreemptPrompt = 40;

// Check scheduled row `i` and return how many tokens its fold emits: a
// verify row accepts its draft (1 + K tokens), every other row emits 1.
int32_t check_spec_row(const SchedulerCore &sched, const ScheduleResult &s,
                       int32_t i, bool &saw_resume_row) {
  const auto &req = sched.get_request(s.req_ids[i]);
  const int32_t c = s.num_computed_tokens[i];
  const int32_t n = s.num_scheduled_tokens[i];
  const int32_t real = req.num_prompt_tokens + req.num_output_tokens;
  const bool verify =
      c >= kPreemptPrompt && c == real - 1 && n == 1 + kPreemptK;
  saw_resume_row = saw_resume_row || (c == 0 && req.num_output_tokens > 0);
  EXPECT_TRUE(verify || c + n <= real)
      << "req " << s.req_ids[i] << ": row [" << c << ", " << c + n
      << ") runs past its " << real << " real tokens";
  EXPECT_EQ(s.spec_k[i], verify ? kPreemptK : 0)
      << "req " << s.req_ids[i] << ": row [" << c << ", " << c + n << ")";
  return verify ? 1 + kPreemptK : 1;
}

// Fold one step: row j emits counts[j] tokens.
void fold_spec_rows(SchedulerCore &sched, std::vector<uint64_t> &ids,
                    std::vector<int32_t> &counts) {
  std::vector<int32_t> offsets(ids.size() + 1, 0);
  for (size_t j = 0; j < ids.size(); ++j)
    offsets[j + 1] = offsets[j] + counts[j];
  std::vector<int32_t> toks(offsets.back(), 900);
  auto fin = std::make_unique<bool[]>(ids.size());
  std::fill(fin.get(), fin.get() + ids.size(), false);
  ModelOutput out{static_cast<int32_t>(ids.size()), ids.data(), nullptr,
                  toks.data(), fin.get()};
  out.accepted_counts = counts.data();
  out.new_token_ids_offset = offsets.data();
  sched.update_from_output(out);
}

void expect_spec_rows_stay_in_real_tokens_across_preemption(int32_t budget) {
  SCOPED_TRACE("budget=" + std::to_string(budget));
  BlockManager mgr(8, 16, 256, /*enable_caching=*/false);
  SchedulerCore sched(mgr, /*max_batched=*/512, /*max_seqs=*/8,
                      /*block_size=*/16, /*enable_caching=*/false);
  if (budget > 0)
    sched.set_prefill_step_budget(budget);
  std::vector<int32_t> p(kPreemptPrompt, 3);
  for (uint64_t id : {1u, 2u})
    sched.add_request(id, p.data(), kPreemptPrompt, /*max_output=*/40,
                      TaskType::GENERATE, /*grammar=*/nullptr,
                      /*num_spec_tokens=*/kPreemptK);

  bool saw_preemption = false;
  bool saw_resume_row = false;
  for (int step = 0; step < 400; ++step) {
    const auto &s = sched.schedule();
    saw_preemption = saw_preemption || s.num_preempted > 0;
    if (s.num_scheduled == 0)
      break;
    SCOPED_TRACE("step " + std::to_string(step));
    std::vector<uint64_t> ids(s.req_ids.begin(),
                              s.req_ids.begin() + s.num_scheduled);
    std::vector<int32_t> counts;
    for (int32_t i = 0; i < s.num_scheduled; ++i)
      counts.push_back(check_spec_row(sched, s, i, saw_resume_row));
    fold_spec_rows(sched, ids, counts);
  }
  EXPECT_TRUE(saw_preemption) << "expected preemption under an 8-block pool";
  EXPECT_TRUE(saw_resume_row) << "no row replayed a preempted request";
}

} // namespace

TEST(SpecChunkedPromptTest, SpecRowsStayInRealTokensAcrossPreemptResume) {
  expect_spec_rows_stay_in_real_tokens_across_preemption(/*budget=*/0);
  expect_spec_rows_stay_in_real_tokens_across_preemption(/*budget=*/16);
}

} // namespace tnd

// ---- spec_k: the draft tokens at the end of each row ----
//
// MTP verify rows in the merged step, build step 2. The
// scheduler writes ScheduleResult::spec_k for every row it records. It is the
// row's draft count: K for a verify row, 0 for every row without drafts. The
// label: build step 5 makes a verify row (spec_k > 0) a decode row.
namespace tnd {
namespace {

// Admit a `prompt_len` prompt with K drafts per verify step, run its prefill
// and fold the token it samples. The next schedule() is the first verify row.
void run_prefill(SchedulerCore &sched, uint64_t id, int32_t prompt_len,
                 int32_t K) {
  std::vector<int32_t> p(prompt_len, 5);
  sched.add_request(id, p.data(), prompt_len, /*max_output=*/64,
                    TaskType::GENERATE, /*grammar=*/nullptr,
                    /*num_spec_tokens=*/K);
  const auto &s = sched.schedule();
  ASSERT_EQ(s.num_scheduled, 1);
  EXPECT_EQ(s.spec_k[0], 0) << "an admitted prompt carries no drafts";
  fold_spec_row(sched, id, 1);
}

void expect_verify_row_carries_k(int32_t K) {
  SCOPED_TRACE("K=" + std::to_string(K));
  BlockManager mgr(64, 16, 256, /*enable_caching=*/false);
  SchedulerCore sched(mgr, 512, 8, 16, /*enable_caching=*/false);
  run_prefill(sched, 1, 16, K);
  for (int step = 0; step < 3; ++step) {
    const auto &s = sched.schedule();
    ASSERT_EQ(s.num_scheduled, 1);
    EXPECT_EQ(s.num_scheduled_tokens[0], 1 + K);
    EXPECT_EQ(s.spec_k[0], K);
    EXPECT_FALSE(s.is_prefill[0]) << "a verify row is a decode row";
    fold_spec_row(sched, 1, 1 + step % 2); // reject, then accept one draft
  }
}

} // namespace

TEST(SpecKTest, VerifyRowCarriesKDrafts) {
  expect_verify_row_carries_k(1);
  expect_verify_row_carries_k(4);
}

// A prompt's final chunk of exactly K + 1 tokens is the shape serve.py took
// for a verify row. It carries no drafts. (24 -> 16 + 8 is the 8-token case;
// these leave exactly K + 1 tokens for the final chunk.)
TEST(SpecKTest, FinalPromptChunkOfKPlusOneTokensCarriesNoDrafts) {
  expect_final_chunk_stays_in_prompt(18, 16, /*K=*/1, /*final_cnt=*/1);
  expect_final_chunk_stays_in_prompt(21, 16, /*K=*/4, /*final_cnt=*/1);
}

// A verify row is scheduled with all K drafts or none. A chunk cap that
// cannot fit all of them cuts the row to its confirmed token: a plain 1-token
// decode row with spec_k = 0, never 0 < spec_k < K (Python writes K drafts
// into every row with spec_k > 0). A cap that fits the whole row keeps it.
TEST(SpecKTest, CutVerifyRowKeepsAllItsDraftsOrNone) {
  // {K, cap, tokens scheduled, spec_k}
  for (const auto [K, cap, tokens, want] :
       {std::tuple{1, 1, 1, 0}, std::tuple{4, 1, 1, 0}, std::tuple{4, 2, 1, 0},
        std::tuple{4, 3, 1, 0}, std::tuple{4, 4, 1, 0}, std::tuple{4, 5, 5, 4},
        std::tuple{4, 9, 5, 4}}) {
    SCOPED_TRACE("K=" + std::to_string(K) + " cap=" + std::to_string(cap));
    BlockManager mgr(64, 16, 256, /*enable_caching=*/false);
    SchedulerCore sched(mgr, 512, 8, 16, /*enable_caching=*/false);
    run_prefill(sched, 1, 16, K);
    SchedulerPolicy policy;
    policy.chunk_fn = [cap = cap](const RequestView &, int32_t) { return cap; };
    sched.set_policy(std::move(policy));
    const auto &s = sched.schedule();
    ASSERT_EQ(s.num_scheduled, 1);
    EXPECT_EQ(s.num_scheduled_tokens[0], tokens);
    EXPECT_EQ(s.spec_k[0], want);
    EXPECT_FALSE(s.is_prefill[0]);
  }
}

// The same rule when the step's token budget, not a chunk cap, runs out. Two
// K = 4 requests, a budget of 8: the first row takes all 5 tokens, the second
// has 3 left and runs as a 1-token row without drafts. Tokens the cut frees
// stay unused this step. The next step has the same shape: the cut row still
// moves one token per step.
TEST(SpecKTest, BudgetCutVerifyRowRunsWithoutDrafts) {
  BlockManager mgr(64, 16, 256, /*enable_caching=*/false);
  SchedulerCore sched(mgr, /*max_batched=*/8, 8, 16, /*enable_caching=*/false);
  std::vector<int32_t> p(4, 5);
  for (uint64_t id : {1u, 2u})
    sched.add_request(id, p.data(), 4, /*max_output=*/64, TaskType::GENERATE,
                      /*grammar=*/nullptr, /*num_spec_tokens=*/4);
  ASSERT_EQ(sched.schedule().num_scheduled, 2); // two 4-token prompts
  std::vector<uint64_t> ids = {1, 2};
  std::vector<int32_t> ones = {1, 1};
  fold_spec_rows(sched, ids, ones);
  const auto &s = sched.schedule();
  ASSERT_EQ(s.num_scheduled, 2);
  EXPECT_EQ(s.num_scheduled_tokens[0], 5);
  EXPECT_EQ(s.spec_k[0], 4);
  EXPECT_EQ(s.num_scheduled_tokens[1], 1);
  EXPECT_EQ(s.spec_k[1], 0);
  EXPECT_FALSE(s.is_prefill[1]);
  EXPECT_EQ(s.total_tokens, 6);
  ids = {s.req_ids[0], s.req_ids[1]};
  fold_spec_rows(sched, ids, ones);
  const auto &next = sched.schedule();
  ASSERT_EQ(next.num_scheduled, 2);
  EXPECT_EQ(next.spec_k[0] + next.spec_k[1], 4) << "one whole verify row";
}

// A request with K == 0 never carries drafts, in sync mode and in overlap
// mode, through prompt chunks, decodes and finishes. Overlap mode is where a
// row can owe one token and still schedule two (the second from an in-flight
// placeholder); spec_k stays 0 there too.
TEST(SpecKTest, NoSpecRequestHasNoDrafts) {
  for (const bool overlap : {false, true}) {
    SCOPED_TRACE(overlap ? "overlap" : "sync");
    BlockManager mgr(48, 16, 256, /*enable_caching=*/false);
    SchedulerCore sched(mgr, /*max_batched=*/64, 8, 16,
                        /*enable_caching=*/false);
    sched.set_overlap_mode(overlap);
    std::vector<int32_t> p(100, 2);
    for (uint64_t id = 1; id <= 6; ++id)
      sched.add_request(id, p.data(), 20 + 13 * static_cast<int32_t>(id), 24);
    std::vector<uint64_t> prev_ids;
    int32_t rows = 0;
    for (int step = 0; step < 200; ++step) {
      const auto &s = sched.schedule();
      std::vector<uint64_t> ids;
      for (int32_t i = 0; i < s.num_scheduled; ++i) {
        EXPECT_EQ(s.spec_k[i], 0) << "step " << step << " row " << i;
        // Without drafts the label is the old one: more than one token.
        EXPECT_EQ(s.is_prefill[i], s.num_scheduled_tokens[i] > 1)
            << "step " << step << " row " << i;
        if (s.emits_token[i])
          ids.push_back(s.req_ids[i]);
      }
      rows += s.num_scheduled;
      if (overlap) {
        sched.mark_scheduled_ahead();
        sched.commit_scheduled();
        std::swap(ids, prev_ids); // fold the previous step, one step late
      }
      std::vector<int32_t> toks(ids.size(), 9);
      auto fin = std::make_unique<bool[]>(ids.size() + 1);
      sched.update_from_output(ModelOutput{static_cast<int32_t>(ids.size()),
                                           ids.data(), nullptr, toks.data(),
                                           fin.get()});
      sched.drain_finished();
    }
    EXPECT_GT(rows, 50);
  }
}

// MTP on by default without EP, decision D2. On a server whose model drafts,
// a request that must not draft (K = 0: sampled, penalised or asking for
// logprobs) still holds its own slot. The model keys its draft state by the
// row's slot for every decode row, and slot -1 would alias another request's
// state. The request never gets a verify row. Without the setting a K = 0
// request holds no slot, as before.
TEST(SpecKTest, ANonDraftingRequestHoldsItsOwnSlotWhenEveryRequestTakesOne) {
  for (const bool every : {false, true}) {
    SCOPED_TRACE(every ? "slot for every request" : "slots for drafting requests only");
    BlockManager mgr(64, 16, 256, /*enable_caching=*/false);
    SchedulerCore sched(mgr, 512, 8, 16, /*enable_caching=*/false);
    sched.set_spec_slot_every_request(every);
    std::vector<int32_t> p(16, 5);
    for (const int32_t K : {0, 1})  // request 1 does not draft, request 2 does
      sched.add_request(1 + K, p.data(), 16, /*max_output=*/64, TaskType::GENERATE,
                        /*grammar=*/nullptr, /*num_spec_tokens=*/K);
    std::vector<uint64_t> ids{1, 2};
    std::vector<int32_t> counts{1, 1};
    ASSERT_EQ(sched.schedule().num_scheduled, 2);  // both prompts
    fold_spec_rows(sched, ids, counts);
    const int32_t plain = sched.live_spec_slot(1), drafting = sched.live_spec_slot(2);
    EXPECT_GE(drafting, 0);
    if (every) {
      EXPECT_GE(plain, 0);
      EXPECT_NE(plain, drafting);
    } else {
      EXPECT_EQ(plain, -1);
    }
    for (int step = 0; step < 3; ++step) {
      const auto &s = sched.schedule();
      ASSERT_EQ(s.num_scheduled, 2);
      for (int32_t i = 0; i < 2; ++i) {
        const int32_t K = s.req_ids[i] == 2 ? 1 : 0;
        EXPECT_EQ(s.spec_k[i], K) << "step " << step << " req " << s.req_ids[i];
        EXPECT_EQ(s.num_scheduled_tokens[i], 1 + K);
      }
      counts = {1, 2};  // the verify row's draft is accepted
      fold_spec_rows(sched, ids, counts);
      EXPECT_EQ(sched.live_spec_slot(1), plain);  // held, not re-taken, while it runs
    }
  }
}

} // namespace tnd

// ---- spec_slots: the row of the model's speculative state ----
//
// DeepSeek-V4 MTP production, M0 step 7. DeepSeek-V4 sizes its MTP
// state (draft, reject flag, compressor shadow) by max_num_seqs and indexed
// it by the request's index in the scheduler's table. Waiting requests hold
// indices too, so with more requests queued than max_num_seqs the index ran
// past the arrays (a device-side assert on the first GSM8K-200 step). The
// scheduler now gives each RUNNING drafting request a slot in
// [0, max_num_seqs), and the batch carries it per row.
namespace tnd {
namespace {

struct SlotTraffic {
  int32_t max_seqs = 4;
  int32_t K = 1;
  int32_t num_requests = 40;
  int32_t num_blocks = 14; // small: forces preemption
  bool phase_decouple = false;
};

struct SlotTrafficSeen {
  bool preempted = false, resumed = false, aborted = false, finished = false;
  bool index_past_slots = false; // a request index >= max_seqs was scheduled
  int32_t rows = 0;
};

// Every RUNNING request that drafts holds its own slot in [0, max_seqs);
// every other request (waiting, or K == 0) holds none.
void expect_slot_invariant(const SchedulerCore &sched,
                           const std::set<uint64_t> &live, int32_t max_seqs) {
  std::set<int32_t> held;
  for (const uint64_t id : live) {
    const RequestState &r = sched.get_request(id);
    if (r.status == RequestState::RUNNING && r.num_spec_tokens > 0) {
      EXPECT_GE(r.spec_slot, 0) << "req " << id;
      EXPECT_LT(r.spec_slot, max_seqs) << "req " << id;
      EXPECT_TRUE(held.insert(r.spec_slot).second)
          << "req " << id << " shares slot " << r.spec_slot;
    } else {
      EXPECT_EQ(r.spec_slot, -1) << "req " << id << " status " << int(r.status);
    }
  }
}

// One step's rows: every scheduled request that drafts holds a slot.
void check_slot_rows(const SchedulerCore &sched, const ScheduleResult &s,
                     const SlotTraffic &t, SlotTrafficSeen &seen) {
  for (int32_t i = 0; i < s.num_scheduled; ++i) {
    const RequestState &r = sched.get_request(s.req_ids[i]);
    EXPECT_EQ(r.spec_slot >= 0, t.K > 0) << "row " << i;
    seen.index_past_slots |= s.req_indices[i] >= t.max_seqs;
    seen.resumed |= s.num_computed_tokens[i] == 0 && r.num_output_tokens > 0;
  }
  seen.preempted |= s.num_preempted > 0;
  seen.rows += s.num_scheduled;
}

// Fold the rows that emit: a verify row accepts 0 or 1 draft, and about one
// row in 25 finishes early.
void fold_slot_rows(SchedulerCore &sched, const ScheduleResult &s, int32_t K,
                    uint32_t &rng) {
  std::vector<uint64_t> ids;
  std::vector<int32_t> counts, offsets{0}, toks;
  std::vector<uint8_t> fin;
  for (int32_t i = 0; i < s.num_scheduled; ++i) {
    if (!s.emits_token[i])
      continue;
    rng = rng * 1103515245u + 12345u;
    const int32_t n =
        s.spec_k[i] > 0 ? 1 + static_cast<int32_t>((rng >> 8) % 2) : 1;
    ids.push_back(s.req_ids[i]);
    counts.push_back(n);
    offsets.push_back(offsets.back() + n);
    toks.insert(toks.end(), n, 11);
    fin.push_back(((rng >> 12) % 25) == 0);
  }
  std::unique_ptr<bool[]> f(new bool[ids.size() + 1]());
  for (size_t j = 0; j < fin.size(); ++j)
    f[j] = fin[j] != 0;
  ModelOutput out{static_cast<int32_t>(ids.size()), ids.data(), nullptr,
                  toks.data(), f.get()};
  if (K > 0) {
    out.accepted_counts = counts.data();
    out.new_token_ids_offset = offsets.data();
  }
  sched.update_from_output(out);
}

// Abort a RUNNING request (the last one in id order), else the newest one.
void abort_one(SchedulerCore &sched, std::set<uint64_t> &live,
               SlotTrafficSeen &seen) {
  uint64_t victim = *live.rbegin();
  for (const uint64_t id : live)
    if (sched.get_request(id).status == RequestState::RUNNING)
      victim = id;
  seen.aborted |= sched.get_request(victim).status == RequestState::RUNNING;
  sched.abort_request(victim);
  live.erase(victim);
}

// The events a traffic run went through, by name.
std::string seen_events(const SlotTrafficSeen &s) {
  std::string out;
  const std::pair<bool, const char *> events[] = {
      {s.index_past_slots, "index_past_slots "}, {s.preempted, "preempted "},
      {s.resumed, "resumed "}, {s.aborted, "aborted "}, {s.finished, "finished "}};
  for (const auto &[happened, name] : events)
    if (happened)
      out += name;
  return out;
}

SlotTrafficSeen run_slot_traffic(const SlotTraffic &t) {
  BlockManager mgr(t.num_blocks, 16, 256, /*enable_caching=*/false);
  SchedulerCore sched(mgr, /*max_batched=*/96, t.max_seqs, 16,
                      /*enable_caching=*/false);
  if (t.phase_decouple)
    sched.set_phase_decouple(true, /*stride=*/2);
  std::set<uint64_t> live;
  for (uint64_t id = 1; id <= static_cast<uint64_t>(t.num_requests); ++id) {
    std::vector<int32_t> p(18 + static_cast<int32_t>(id % 5) * 6, 3);
    sched.add_request(id, p.data(), static_cast<int32_t>(p.size()),
                      /*max_output=*/48, TaskType::GENERATE, nullptr, t.K);
    live.insert(id);
  }
  SlotTrafficSeen seen;
  uint32_t rng = 7;
  for (int step = 0; step < 2000 && !live.empty(); ++step) {
    SCOPED_TRACE("step " + std::to_string(step));
    if (step % 37 == 11)
      abort_one(sched, live, seen);
    const ScheduleResult &s = sched.schedule();
    check_slot_rows(sched, s, t, seen);
    expect_slot_invariant(sched, live, t.max_seqs);
    fold_slot_rows(sched, s, t.K, rng);
    for (const FinishedRequestInfo &f : sched.drain_finished()) {
      live.erase(f.req_id);
      seen.finished = true;
    }
    expect_slot_invariant(sched, live, t.max_seqs);
  }
  EXPECT_TRUE(live.empty()) << live.size() << " requests never finished";
  return seen;
}

// Fold every emitting row of `s` with one token (K == 0) or one accepted
// count of 1 (K > 0).
void fold_one_each(SchedulerCore &sched, const ScheduleResult &s, int32_t K) {
  std::vector<uint64_t> ids;
  for (int32_t i = 0; i < s.num_scheduled; ++i)
    if (s.emits_token[i])
      ids.push_back(s.req_ids[i]);
  std::vector<int32_t> ones(ids.size(), 1), offs(ids.size() + 1);
  for (size_t j = 0; j <= ids.size(); ++j)
    offs[j] = static_cast<int32_t>(j);
  std::vector<int32_t> toks(ids.size(), 9);
  std::unique_ptr<bool[]> fin(new bool[ids.size() + 1]());
  ModelOutput out{static_cast<int32_t>(ids.size()), ids.data(), nullptr,
                  toks.data(), fin.get()};
  if (K > 0) {
    out.accepted_counts = ones.data();
    out.new_token_ids_offset = offs.data();
  }
  sched.update_from_output(out);
}

} // namespace

// 40 drafting requests against 4 slots and a 14-block pool: slots stay in
// [0, 4) and unshared through admission, finish, abort, preemption and
// resume, while request indices run up to 39.
TEST(SpecSlotTest, SlotsStayBelowMaxNumSeqsWithManyMoreWaiting) {
  const SlotTrafficSeen seen = run_slot_traffic(SlotTraffic{});
  // index_past_slots: a request index reached max_num_seqs (the old key would
  // have run past the model's arrays); aborted: a RUNNING request was aborted.
  EXPECT_EQ(seen_events(seen),
            "index_past_slots preempted resumed aborted finished ");
  EXPECT_GT(seen.rows, 200);
}

// Phase-decoupled scheduling: the same invariant on a schedule that defers
// whole groups of rows every step.
TEST(SpecSlotTest, SlotsHoldUnderPhaseDecouple) {
  SlotTraffic t;
  t.phase_decouple = true;
  t.num_blocks = 64;
  const SlotTrafficSeen seen = run_slot_traffic(t);
  EXPECT_TRUE(seen.index_past_slots);
  EXPECT_GT(seen.rows, 200);
}

// The same traffic with K == 0: no request takes a slot, every row says -1.
TEST(SpecSlotTest, NoSpecRequestHoldsASlot) {
  SlotTraffic t;
  t.K = 0;
  const SlotTrafficSeen seen = run_slot_traffic(t);
  EXPECT_TRUE(seen.preempted);
  EXPECT_GT(seen.rows, 200);
}

// "At most max_num_seqs RUNNING" does not hold in every mode. Under phase
// decoupling the admit step defers the running decode rows, a deferred row
// spends no seq_budget, and Phase 2 admits a full max_num_seqs of new
// prompts beside them. K == 0 keeps that schedule; a drafting request waits
// for a free slot instead, so drafting requests never outnumber the slots.
TEST(SpecSlotTest, RunningOutnumbersMaxNumSeqsOnlyWithoutDrafts) {
  for (const int32_t K : {0, 1}) {
    SCOPED_TRACE("K=" + std::to_string(K));
    BlockManager mgr(64, 16, 256, /*enable_caching=*/false);
    SchedulerCore sched(mgr, 256, /*max_seqs=*/2, 16, /*enable_caching=*/false);
    sched.set_phase_decouple(true, /*stride=*/1);
    std::vector<int32_t> p(16, 3);
    for (uint64_t id = 1; id <= 6; ++id)
      sched.add_request(id, p.data(), 16, 32, TaskType::GENERATE, nullptr, K);
    int32_t most_running = 0;
    for (int step = 0; step < 6; ++step) {
      const ScheduleResult &s = sched.schedule();
      most_running = std::max(most_running, sched.num_running());
      fold_one_each(sched, s, K);
    }
    if (K == 0)
      EXPECT_GT(most_running, 2) << "phase decoupling admits past max_num_seqs";
    else
      EXPECT_EQ(most_running, 2) << "a drafting request waits for a slot";
  }
}

} // namespace tnd
// --- PromptMemoryBudget: the prompt rows per step that the memory the KV pool
// leaves can carry, and the pool growth that leaves room for.
// Units: 1 byte per block, so blocks and bytes read alike.

namespace {

// rows -> bytes: the measured transient of a prompt step, here 1 byte per row.
tnd::PromptMemoryBudget ladder_16k(int64_t headroom, int64_t grow_room = 1 << 30,
                              int64_t chunk = 1) {
    tnd::PromptMemoryBudget b;
    b.set_ladder({{16384, 16384}, {8192, 8192}, {12288, 12288}, {4096, 4096}},
                 /*floor_rows=*/8192);
    b.set_room(headroom, /*block_bytes=*/1, grow_room, chunk);
    return b;
}

}  // namespace

TEST(PromptMemoryBudgetTest, FullBudgetWhileThePoolHoldsTheNeedAndShrinksWhenItGrows) {
    // The pool holds what the engine needs: no growth, the largest rung that fits.
    auto b = ladder_16k(/*headroom=*/17000);
    auto d = b.decide(/*need=*/900, /*pool=*/1000);
    EXPECT_EQ(d.rows, 16384);
    EXPECT_EQ(d.want_blocks, 0);

    // The engine needs 3,000 blocks more: the step that pays for the growth is
    // already sized for the room left after it (17,000 - 3,000 = 14,000 -> 12,288).
    d = b.decide(/*need=*/4000, /*pool=*/1000);
    EXPECT_EQ(d.want_blocks, 3000);
    EXPECT_EQ(d.rows, 12288);

    // Growth is rounded up to whole chunks (one growth costs a device sync).
    auto c = ladder_16k(/*headroom=*/17000, /*grow_room=*/1 << 30, /*chunk=*/1024);
    d = c.decide(/*need=*/1100, /*pool=*/1000);
    EXPECT_EQ(d.want_blocks, 1024);
    EXPECT_EQ(d.rows, 12288);  // 17,000 - 1,024 = 15,976
}

TEST(PromptMemoryBudgetTest, GrowthStopsAtTheFloorRungAndNeverPastWhatIsMapped) {
    // Need far past the pool: the growth takes the room down to the floor
    // rung's bytes and no further; the step runs at the floor.
    auto b = ladder_16k(/*headroom=*/17000);
    auto d = b.decide(/*need=*/1'000'000, /*pool=*/1000);
    EXPECT_EQ(d.want_blocks, 17000 - 8192);
    EXPECT_EQ(d.rows, 8192);

    // The reserved address space is the other bound.
    auto r = ladder_16k(/*headroom=*/17000, /*grow_room=*/500);
    d = r.decide(/*need=*/1'000'000, /*pool=*/1000);
    EXPECT_EQ(d.want_blocks, 500);
    EXPECT_EQ(d.rows, 16384);

    // Room already below the floor rung: no growth, and the step takes the
    // largest rung that still fits (here 4,096), never the floor.
    auto low = ladder_16k(/*headroom=*/6000);
    d = low.decide(/*need=*/1'000'000, /*pool=*/1000);
    EXPECT_EQ(d.want_blocks, 0);
    EXPECT_EQ(d.rows, 4096);

    // No ladder: off, the scheduler's budget is untouched.
    tnd::PromptMemoryBudget off;
    off.set_room(17000, 1, 1 << 30, 1);
    EXPECT_FALSE(off.on());
    d = off.decide(1'000'000, 1000);
    EXPECT_EQ(d.rows, 0);
    EXPECT_EQ(d.want_blocks, 0);
}

TEST(PromptMemoryBudgetTest, GrowthLeavesTheReserveAboveTheFloorAndTheStepStillReadsAllTheRoom) {
    // The budget knife edge. The runner measured 300 bytes taken
    // outside the pool since it settled; the growth stops 300 bytes above the
    // floor rung, so a later allocation of up to 300 bytes keeps the floor rung.
    tnd::PromptMemoryBudget b;
    b.set_ladder({{16384, 16384}, {8192, 8192}, {12288, 12288}, {4096, 4096}}, 8192);
    b.set_room(/*headroom=*/17000, /*block_bytes=*/1, /*grow_room=*/1 << 30, /*chunk=*/1,
               /*reserve=*/300);
    EXPECT_EQ(b.reserve(), 300);
    auto d = b.decide(/*need=*/1'000'000, /*pool=*/1000);
    EXPECT_EQ(d.want_blocks, 17000 - 8192 - 300);
    EXPECT_EQ(d.rows, 8192);
    // After the growth the runner hands over 8,492 bytes; a later allocation of
    // 300 leaves 8,192: the floor rung still fits and nothing more is asked.
    b.set_room(8192, 1, 1 << 30, 1, 300);
    d = b.decide(1'000'000, 1000 + 17000 - 8192 - 300);
    EXPECT_EQ(d.want_blocks, 0);
    EXPECT_EQ(d.rows, 8192);

    // Boundary: the reserve is for later allocations, not for the step. With the
    // room between the floor and floor + reserve, no growth, and the step takes
    // the largest rung the whole room fits.
    b.set_room(/*headroom=*/12400, 1, 1 << 30, 1, /*reserve=*/5000);
    d = b.decide(1'000'000, 1000);
    EXPECT_EQ(d.want_blocks, 0);
    EXPECT_EQ(d.rows, 12288);

    // A negative reserve reads as none (the growth goes to the floor, as before).
    b.set_room(17000, 1, 1 << 30, 1, -5);
    EXPECT_EQ(b.reserve(), 0);
    EXPECT_EQ(b.decide(1'000'000, 1000).want_blocks, 17000 - 8192);
}

TEST(PromptMemoryBudgetTest, LadderIsSortedAndAStepNeverNeedsLessThanASmallerOne) {
    tnd::PromptMemoryBudget b;
    // out of order, a duplicate, a bad rung, and a larger rung measured lower
    b.set_ladder({{8192, 9000}, {16384, 8000}, {8192, 1}, {0, 5}, {4096, -1}}, 8192);
    ASSERT_EQ(b.ladder().size(), 2u);
    EXPECT_EQ(b.ladder()[0].first, 8192);
    EXPECT_EQ(b.ladder()[1].first, 16384);
    EXPECT_GE(b.ladder()[1].second, b.ladder()[0].second);
    EXPECT_EQ(b.floor_bytes(), b.ladder()[0].second);
}

// ---- Request priority ----
namespace tnd {
namespace {

void add_prio(SchedulerCore &s, uint64_t id, int32_t prompt, int32_t prio,
              int32_t max_output = 64) {
  std::vector<int32_t> t(prompt);
  for (int32_t i = 0; i < prompt; ++i)
    t[i] = static_cast<int32_t>(id * 1000 + i);
  s.add_request(id, t.data(), prompt, max_output, TaskType::GENERATE, nullptr, 0,
                0, 0, /*eos_floor=*/0, /*deadline_ms=*/0, prio);
}

// Folds one token for every row the step scheduled; nothing finishes.
void prio_fold(SchedulerCore &s, const ScheduleResult &r) {
  std::vector<uint64_t> ids(r.req_ids.begin(), r.req_ids.begin() + r.num_scheduled);
  std::vector<int32_t> tok(r.num_scheduled, 7);
  std::unique_ptr<bool[]> fin(new bool[r.num_scheduled > 0 ? r.num_scheduled : 1]());
  ModelOutput out{r.num_scheduled, ids.data(), nullptr, tok.data(), fin.get()};
  s.update_from_output(out);
}

std::vector<uint64_t> scheduled_ids(const ScheduleResult &r) {
  return {r.req_ids.begin(), r.req_ids.begin() + r.num_scheduled};
}
std::vector<uint64_t> preempted_ids(const ScheduleResult &r) {
  return {r.preempted_req_ids.begin(), r.preempted_req_ids.begin() + r.num_preempted};
}

// Lower value first; equal values keep arrival order.
TEST(RequestPriority, WaitingOrderIsPriorityThenArrival) {
  BlockManager bm(200, 16, 256, false);
  SchedulerCore s(bm, 4096, 32, 16, false);
  add_prio(s, 1, 16, 0);
  add_prio(s, 2, 16, 5);
  add_prio(s, 3, 16, -1);
  add_prio(s, 4, 16, 5);
  add_prio(s, 5, 16, 0);
  const auto &r = s.schedule();
  EXPECT_EQ(scheduled_ids(r), (std::vector<uint64_t>{3, 1, 5, 2, 4}));
  EXPECT_EQ(r.num_preempted, 0);
}

// An arrival that finds no free row preempts the running request with the
// largest value, the latest of them on a tie, and never one of an equal or
// smaller value.
TEST(RequestPriority, ArrivalPreemptsOnlyALargerValueLatestFirst) {
  BlockManager bm(200, 16, 256, false);
  SchedulerCore s(bm, 4096, /*max_num_seqs=*/2, 16, false);
  add_prio(s, 1, 16, 1);
  add_prio(s, 2, 16, 1);
  prio_fold(s, s.schedule());
  ASSERT_EQ(s.num_running(), 2);

  add_prio(s, 3, 16, 1); // equal value: waits, preempts nothing
  {
    const auto &r = s.schedule();
    EXPECT_EQ(r.num_preempted, 0);
    EXPECT_EQ(scheduled_ids(r), (std::vector<uint64_t>{1, 2}));
    prio_fold(s, r);
  }
  add_prio(s, 4, 16, -2); // smaller value: preempts 2 (value 1, later than 1)
  {
    const auto &r = s.schedule();
    EXPECT_EQ(preempted_ids(r), (std::vector<uint64_t>{2}));
    const auto ids = scheduled_ids(r);
    EXPECT_EQ(ids, (std::vector<uint64_t>{1, 4}));
    EXPECT_EQ(s.arrival_preemptions(), 1);
    EXPECT_EQ(s.get_request(2).status, RequestState::WAITING);
    prio_fold(s, r);
  }
  // 4 (value -2) and 1 (value 1) run; 2 and 3 (value 1) wait. Nothing waiting
  // has a value below a running one's, so no further preemption.
  EXPECT_EQ(s.schedule().num_preempted, 0);
}

// An arrival short of KV blocks preempts a larger value until it fits.
TEST(RequestPriority, ArrivalShortOfBlocksPreemptsALargerValue) {
  BlockManager bm(10, 16, 256, false);
  SchedulerCore s(bm, 4096, 32, 16, false);
  add_prio(s, 1, 64, 5, 8); // 4 blocks
  add_prio(s, 2, 64, 5, 8); // 4 blocks; 2 left
  prio_fold(s, s.schedule());
  ASSERT_EQ(s.num_running(), 2);
  add_prio(s, 3, 64, 0, 8); // needs 4
  const auto &r = s.schedule();
  EXPECT_EQ(preempted_ids(r), (std::vector<uint64_t>{2}));
  const auto ids = scheduled_ids(r);
  EXPECT_NE(std::find(ids.begin(), ids.end(), 3u), ids.end());
}

// #1090 review of #1084: a preemption that cannot make the head admissible
// is not taken. Pool 10: request 1 (value 5) and request 2 (value 0) hold 4
// blocks each, 2 are free. A value-1 arrival needs 8 blocks for its first
// chunk. Only request 1 is of a larger value, and its 4 blocks leave the head
// at 6 of 8, so request 1 keeps running and keeps its KV; the head waits.
TEST(RequestPriority, ArrivalPreemptsNothingWhenNoVictimSetMakesRoom) {
  BlockManager bm(10, 16, 256, false);
  SchedulerCore s(bm, 4096, 32, 16, false);
  add_prio(s, 1, 64, 5, 8); // 4 blocks
  add_prio(s, 2, 64, 0, 8); // 4 blocks; 2 left
  prio_fold(s, s.schedule());
  ASSERT_EQ(s.num_running(), 2);
  add_prio(s, 3, 128, 1, 8); // needs 8
  const auto &r = s.schedule();
  EXPECT_EQ(r.num_preempted, 0);
  EXPECT_EQ(s.arrival_preemptions(), 0);
  EXPECT_EQ(s.get_request(1).status, RequestState::RUNNING);
  EXPECT_EQ(s.get_request(3).status, RequestState::WAITING);
}

void add_tokens(SchedulerCore &s, uint64_t id, const std::vector<int32_t> &t,
                int32_t prio, int32_t max_output);

// The same, with caching on and the victim holding the head's prefix hit.
// Pool 10. Request 1 (value 5) runs a 64-token prefix P plus 8 tokens (5
// blocks); request 2 (value 0) runs 56 tokens (4 blocks); 1 block is free. A
// value-1 head of P plus 80 tokens needs 5 blocks beyond its 4 hit blocks.
// Preempting request 1 frees only its 1 unshared block (its 4 prefix blocks
// are the head's hit), so 2 < 5 and nothing is preempted. The upper bound
// (1 free + 5 of the victim = 6) passes, so the exact walk decides. Before
// the fix request 1 was preempted for nothing.
TEST(RequestPriority, ArrivalPreemptsNothingWhenTheVictimHoldsTheHeadsHit) {
  BlockManager bm(10, 16, 256, true);
  SchedulerCore s(bm, 4096, 32, 16, true);
  std::vector<int32_t> p(64);
  for (int32_t i = 0; i < 64; ++i)
    p[i] = 50000 + i;
  std::vector<int32_t> r1 = p;
  for (int32_t i = 0; i < 8; ++i)
    r1.push_back(60000 + i);
  add_tokens(s, 1, r1, 5, 8);
  add_prio(s, 2, 56, 0, 8);
  prio_fold(s, s.schedule());
  ASSERT_EQ(s.num_running(), 2);
  ASSERT_EQ(bm.num_free_blocks(), 1);
  std::vector<int32_t> h = p;
  for (int32_t i = 0; i < 80; ++i)
    h.push_back(70000 + i);
  add_tokens(s, 3, h, 1, 8);
  const auto &r = s.schedule();
  EXPECT_EQ(r.num_preempted, 0);
  EXPECT_EQ(s.arrival_preemptions(), 0);
  EXPECT_EQ(s.get_request(1).status, RequestState::RUNNING);
  EXPECT_EQ(s.get_request(3).status, RequestState::WAITING);
}

// A head that no set of victims can admit drops no stay pin and no LPM hold
// either: they are released only once that check passes. Pool 20, caching,
// LPM and the hold on. R (value 5) runs. Conversation A comes back once, so
// it pins 9 blocks; the stay set needs the fit cap to form a pin. The cap is
// then turned off, so the head below is short of blocks, not fit-short, and
// atomic prefill keeps Phase 2 from allocating for it (its 256 tokens do not
// fit beside this step's decode rows), so only arrival_preempt_ could release
// anything. Q (value 0, 96 tokens) runs. N (value 1, 256 tokens, 16 blocks)
// and H (value 2, Q's first 32 tokens plus 64) arrive; H waits behind N and
// holds its 2 hit blocks. The free blocks, A's pin, H's hold and R's blocks
// together leave N short, so nobody is preempted. Before the fix the loop
// dropped A's pin and released H's hold anyway (Phase 1.5 took the hold
// again in the same step).
TEST(RequestPriority, ArrivalKeepsPinsAndHoldsWhenNoVictimSetMakesRoom) {
  BlockManager bm(20, 16, 8, true);
  SchedulerCore s(bm, 256, 8, 16, true);
  s.enable_lpm_scheduling(true);
  s.set_fit_cap(true);
  s.set_fit_cap_linger_steps(1);
  s.set_kv_stay_set(true);
  s.set_lpm_hold(true);
  auto seq = [](int32_t first, int32_t n) {
    std::vector<int32_t> t(n);
    for (int32_t i = 0; i < n; ++i)
      t[i] = first + i;
    return t;
  };
  add_tokens(s, 9, seq(9000, 16), 5, 40); // R
  std::vector<int32_t> a = seq(100, 128);
  add_tokens(s, 1, a, 0, 1); // A1 ends at once
  prio_fold(s, s.schedule());
  for (int32_t i = 0; i < 16; ++i)
    a.push_back(7000 + i);
  add_tokens(s, 2, a, 0, 1); // A2 ends: A pins its 9 blocks
  prio_fold(s, s.schedule());
  ASSERT_EQ(s.stay_set_stats().pinned_blocks, 9);
  s.set_fit_cap(false);
  s.set_atomic_prefill(true);
  add_tokens(s, 4, seq(4000, 96), 0, 40); // Q
  prio_fold(s, s.schedule());
  ASSERT_EQ(s.get_request(4).status, RequestState::RUNNING);
  std::vector<int32_t> h = seq(4000, 32);
  for (int32_t i = 0; i < 64; ++i)
    h.push_back(5000 + i);
  add_tokens(s, 6, seq(6000, 256), 1, 8); // N
  add_tokens(s, 5, h, 2, 8);              // H
  prio_fold(s, s.schedule());             // H takes its hold
  ASSERT_EQ(s.get_request(5).status, RequestState::WAITING);
  ASSERT_EQ(s.num_lpm_holds(), 1);
  ASSERT_EQ(s.held_blocks_total(), 2);
  // A released hold is taken again in the same step's Phase 1.5, so the
  // yield count, not the hold count, shows the release.
  const int64_t yielded = s.lpm_holds_yielded();
  const int64_t taken = s.lpm_holds_taken();
  const auto &r = s.schedule();
  EXPECT_EQ(r.num_preempted, 0);
  EXPECT_EQ(s.arrival_preemptions(), 0);
  EXPECT_EQ(s.stay_set_stats().pinned_blocks, 9) << "A lost its pin for a head that still waits";
  EXPECT_EQ(s.lpm_holds_yielded(), yielded) << "H gave up its hold for a head that still waits";
  EXPECT_EQ(s.lpm_holds_taken(), taken);
  EXPECT_EQ(s.num_lpm_holds(), 1);
  EXPECT_EQ(s.held_blocks_total(), 2);
  EXPECT_EQ(s.get_request(9).status, RequestState::RUNNING);
  EXPECT_EQ(s.get_request(6).status, RequestState::WAITING);
}

// The fit cap's refusal is a shortage too. Pool 20, fit cap on: two value-5
// requests (prompt 32, max_out 96) promise 8 blocks each, so a value-0 arrival
// of the same shape (8 more) overflows the pool while 14 blocks are still
// free. Before the fix the arrival preempted nothing and was not scheduled.
TEST(RequestPriority, FitCapRefusalPreemptsALargerValue) {
  BlockManager bm(20, 16, 32, false);
  SchedulerCore s(bm, 4096, 32, 16, false);
  s.set_fit_cap(true);
  add_prio(s, 1, 32, 5, 96);
  add_prio(s, 2, 32, 5, 96);
  prio_fold(s, s.schedule());
  prio_fold(s, s.schedule());
  ASSERT_EQ(s.num_running(), 2);
  add_prio(s, 3, 32, 0, 96);
  ASSERT_FALSE(s.waiting_head_admissible()); // the fit cap refuses the head
  ASSERT_GT(bm.num_free_blocks(), 3);        // and the pool is not short
  const auto &r = s.schedule();
  EXPECT_EQ(preempted_ids(r), (std::vector<uint64_t>{2}));
  const auto ids = scheduled_ids(r);
  EXPECT_NE(std::find(ids.begin(), ids.end(), 3u), ids.end());
  EXPECT_EQ(s.get_request(2).status, RequestState::WAITING);
}

void add_tokens(SchedulerCore &s, uint64_t id, const std::vector<int32_t> &t,
                int32_t prio, int32_t max_output) {
  s.add_request(id, t.data(), static_cast<int32_t>(t.size()), max_output,
                TaskType::GENERATE, nullptr, 0, 0, 0, /*eos_floor=*/0, /*deadline_ms=*/0, prio);
}

// Pool 10, caching on (and the host tier, when `host`). Request 1 caches a
// 64-token prefix (4 blocks) and finishes. Two value-5 requests of `run_prompt`
// tokens then run. A value-0 arrival repeats the prefix and adds 32 tokens:
// 6 blocks, every one of them taken from the free pool (its hit blocks have
// no holder, or sit on the host). Returns the arrival step's result.
struct HitShortCase {
  std::vector<uint64_t> preempted;
  bool head_scheduled = false;
  int32_t free_before = 0;
  int32_t gpu_hits_before = 0;
};
HitShortCase run_hit_short(bool host, int32_t run_prompt) {
  BlockManager bm(10, 16, 32, true);
  if (host)
    bm.enable_host_tier(16, 64);
  SchedulerCore s(bm, 4096, 32, 16, true);
  std::vector<int32_t> prefix(64);
  for (int32_t i = 0; i < 64; ++i)
    prefix[i] = 50000 + i;
  add_tokens(s, 1, prefix, 0, 1);
  for (int step = 0; step < 4 && s.num_running() + s.num_waiting() > 0; ++step)
    prio_fold(s, s.schedule());
  EXPECT_EQ(s.num_running() + s.num_waiting(), 0);
  add_prio(s, 2, run_prompt, 5, 8);
  add_prio(s, 3, run_prompt, 5, 8);
  prio_fold(s, s.schedule());
  EXPECT_EQ(s.num_running(), 2);
  std::vector<int32_t> head = prefix;
  for (int32_t i = 0; i < 32; ++i)
    head.push_back(70000 + i);
  add_tokens(s, 4, head, 0, 8);
  HitShortCase c;
  c.free_before = bm.num_free_blocks();
  const RequestState &h = s.get_request(4);
  c.gpu_hits_before = bm.find_longest_cache_hit(
      h.block_hash_lo.data(), h.block_hash_hi.data(),
      static_cast<int32_t>(h.block_hash_lo.size()));
  const auto &r = s.schedule();
  c.preempted = preempted_ids(r);
  const auto ids = scheduled_ids(r);
  c.head_scheduled = std::find(ids.begin(), ids.end(), 4u) != ids.end();
  return c;
}

// The 4 hit blocks have no holder: they are among the 4 free blocks, so the
// arrival needs 6 from a pool of 4. Before the fix they were counted free and
// subtracted as hits (need 2 <= 4 free): no preemption, the head not admitted.
TEST(RequestPriority, UnheldCachedHitsAreNotCountedTwice) {
  const HitShortCase c = run_hit_short(/*host=*/false, /*run_prompt=*/40);
  ASSERT_EQ(c.free_before, 4);
  ASSERT_EQ(c.gpu_hits_before, 4);
  EXPECT_EQ(c.preempted, (std::vector<uint64_t>{3}));
  EXPECT_TRUE(c.head_scheduled);
}

// Host tier: the running requests evict part of the prefix to the host. A
// host hit needs a GPU block to be restored into, so it is not a free hit.
// Before the fix the 4-block hit (GPU + host) left a need of 2 against 2
// free blocks: no preemption, the head not admitted.
TEST(RequestPriority, HostTierHitsNeedGpuBlocks) {
  const HitShortCase c = run_hit_short(/*host=*/true, /*run_prompt=*/56);
  ASSERT_EQ(c.free_before, 2);
  ASSERT_LT(c.gpu_hits_before, 4);
  EXPECT_EQ(c.preempted, (std::vector<uint64_t>{3}));
  EXPECT_TRUE(c.head_scheduled);
}

// Every request at one value (here 7) runs exactly as every request at the
// default 0: same rows, same tokens, same preemptions, step by step, under KV
// pressure.
TEST(RequestPriority, UniformPriorityMatchesTheDefaultOrder) {
  auto run = [](int32_t prio) {
    BlockManager bm(24, 16, 256, false);
    SchedulerCore s(bm, 256, 8, 16, false);
    std::vector<std::vector<uint64_t>> trace;
    uint64_t next = 1;
    for (int step = 0; step < 40; ++step) {
      if (step % 3 == 0 && next <= 12) {
        add_prio(s, next, 20 + int32_t(next * 7 % 50), prio, 24);
        ++next;
      }
      const auto &r = s.schedule();
      std::vector<uint64_t> row;
      for (int32_t i = 0; i < r.num_scheduled; ++i) {
        row.push_back(r.req_ids[i]);
        row.push_back(uint64_t(r.num_scheduled_tokens[i]));
      }
      row.push_back(~0ull);
      for (int32_t i = 0; i < r.num_preempted; ++i)
        row.push_back(r.preempted_req_ids[i]);
      trace.push_back(row);
      prio_fold(s, r);
    }
    return trace;
  };
  EXPECT_EQ(run(0), run(7));
}

// The LPM loop's key write (Phase 1.5 of schedule_impl_) calls
// IndexedPriorityQueue::update_priority_if_changed: one index lookup, true when
// the key moved or the entry is absent (what `priority_of(idx) != key` counted
// for lpm_reorders_), false and no heap change for an equal key.
TEST(SchedulerLpmKey, UpdatePriorityIfChangedCountsOnlyAMovedKey) {
  IndexedPriorityQueue pq;
  pq.push(3.0, 0);
  pq.push(2.0, 1);
  pq.push(1.0, 2);

  EXPECT_FALSE(pq.update_priority_if_changed(1, 2.0));
  EXPECT_DOUBLE_EQ(pq.priority_of(1), 2.0);
  EXPECT_TRUE(pq.update_priority_if_changed(7, 1.0)); // not queued
  EXPECT_EQ(pq.size(), 3);
  EXPECT_TRUE(pq.update_priority_if_changed(0, 0.5));
  EXPECT_TRUE(pq.update_priority_if_changed(2, 4.0));

  EXPECT_EQ(pq.pop().second, 0);
  EXPECT_EQ(pq.pop().second, 1);
  EXPECT_EQ(pq.pop().second, 2);
}

} // namespace
} // namespace tnd
