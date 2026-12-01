// WindowStats: the per-request token counters behind the autotune controller.
// GPU-free.
#include <gtest/gtest.h>

#include <atomic>
#include <thread>
#include <vector>

#include "csrc/server/window_stats.h"

using namespace tnd::server;

TEST(WindowStats, SuccessAddsInputCachedAndOutputTokens) {
  WindowStats w;
  w.record_success(200000, 190000, 300, 1);
  w.record_success(1000, 0, 50, 2);
  const auto s = w.snapshot();
  EXPECT_EQ(s.requests_ok, 2u);
  EXPECT_EQ(s.input_tokens, 201000u);
  EXPECT_EQ(s.cached_tokens, 190000u);
  EXPECT_EQ(s.output_tokens, 350u);
}

TEST(WindowStats, FailureCountsOneAndNoTokens) {
  WindowStats w;
  w.record_failure();
  w.record_failure();
  const auto s = w.snapshot();
  EXPECT_EQ(s.requests_failed, 2u);
  EXPECT_EQ(s.requests_ok, 0u);
  EXPECT_EQ(s.input_tokens + s.cached_tokens + s.output_tokens, 0u);
}

TEST(WindowStats, UnplacedRequestCountsZeroCachedAndCachedIsClampedToInput) {
  WindowStats w;
  w.record_success(100, -1, 5, 1);   // the scheduler never placed it
  w.record_success(100, 500, 5, 2);  // cannot serve more than the prompt held
  EXPECT_EQ(w.snapshot().cached_tokens, 100u);
}

TEST(WindowStats, TpmIsTheSumOfTheThreeCounters) {
  // The definition the client uses: (cached input + fresh input + output) / minutes.
  // `input_tokens` already holds cached plus fresh, so TPM tokens = input + output.
  WindowStats w;
  w.record_success(200000, 196000, 256, 1);
  const auto s = w.snapshot();
  EXPECT_EQ(s.input_tokens + s.output_tokens, 200256u);
  EXPECT_EQ(s.input_tokens - s.cached_tokens, 4000u); // the fresh part
}

TEST(WindowStats, ContextBinsHoldPromptsAtMostTheirUpperBound) {
  WindowStats w;
  w.record_success(128, 0, 1, 1);      // bin 0 (<= 128)
  w.record_success(129, 0, 1, 2);      // bin 1 (<= 256)
  w.record_success(200000, 0, 1, 3);   // <= 262,144 -> bin 11
  w.record_success(2000000, 0, 1, 4);  // overflow
  const auto s = w.snapshot();
  EXPECT_EQ(s.ctx_bins[0], 1u);
  EXPECT_EQ(s.ctx_bins[1], 1u);
  EXPECT_EQ(s.ctx_bins[11], 1u);
  EXPECT_EQ(s.ctx_bins[kCtxBins - 1], 1u);
  EXPECT_EQ(ctx_bin_upper(11), 262144u);
  EXPECT_EQ(ctx_bin_upper(kCtxBins - 1), 0u);
}

TEST(WindowStats, QuantileIsTheUpperBoundOfTheBinHoldingIt) {
  WindowStats w;
  for (int i = 0; i < 99; ++i)
    w.record_success(200000, 0, 1, static_cast<uint64_t>(i));
  w.record_success(900000, 0, 1, 1000);
  const auto s = w.snapshot();
  EXPECT_EQ(ctx_quantile_upper(s, 0.5), 262144u);
  EXPECT_EQ(ctx_quantile_upper(s, 0.99), 262144u);
  EXPECT_EQ(ctx_quantile_upper(s, 1.0), 1048576u);
  EXPECT_EQ(ctx_quantile_upper(WindowSnapshot{}, 0.5), 0u); // empty
}

TEST(WindowStats, DistinctFirstBlocksCountsOpeningsAndResetsPerEpoch) {
  const int32_t a[] = {1, 2, 3, 4};
  const int32_t b[] = {1, 2, 3, 5};
  WindowStats w;
  w.record_success(4, 0, 1, first_block_key(a, 4));
  w.record_success(4, 0, 1, first_block_key(a, 4)); // same opening
  w.record_success(4, 0, 1, first_block_key(b, 4));
  auto s = w.snapshot();
  EXPECT_EQ(s.distinct_first_blocks, 2u);
  EXPECT_EQ(s.epoch_requests, 3u);
  w.new_epoch();
  s = w.snapshot();
  EXPECT_EQ(s.distinct_first_blocks, 0u);
  EXPECT_EQ(s.epoch_requests, 0u);
  EXPECT_EQ(s.epoch_id, 1u);
  EXPECT_EQ(s.requests_ok, 3u); // cumulative counters survive the epoch
}

TEST(WindowStats, FirstBlockKeyReadsOnlyTheFirstBlock) {
  std::vector<int32_t> x(300, 7), y(300, 7);
  y[200] = 9; // differs after the first 128 tokens
  EXPECT_EQ(first_block_key(x.data(), x.size()), first_block_key(y.data(), y.size()));
  y[100] = 9; // differs inside it
  EXPECT_NE(first_block_key(x.data(), x.size()), first_block_key(y.data(), y.size()));
}

TEST(WindowStats, DistinctEstimateIsCloseAcrossScales) {
  // HyperLogLog with 1,024 registers: standard error about 3.3%, and near exact below a few hundred.
  const struct { uint64_t n; double tol; } cases[] = {{118, 0.06}, {1000, 0.10}, {50000, 0.12}};
  for (const auto &c : cases) {
    WindowStats w;
    for (uint64_t k = 0; k < c.n; ++k)
      w.record_success(1, 0, 1, k * 2654435761ull + 12345);
    const double est = static_cast<double>(w.snapshot().distinct_first_blocks);
    const double err = (est - static_cast<double>(c.n)) / static_cast<double>(c.n);
    EXPECT_TRUE(err < c.tol && err > -c.tol);
  }
}

TEST(WindowStats, RepeatedKeysDoNotRaiseTheEstimate) {
  WindowStats w;
  for (int round = 0; round < 50; ++round)
    for (uint64_t k = 0; k < 100; ++k)
      w.record_success(1, 0, 1, k * 7919 + 3);
  const uint64_t est = w.snapshot().distinct_first_blocks;
  EXPECT_TRUE(est >= 94 && est <= 106); // 100 distinct, within 6%
  EXPECT_EQ(w.snapshot().epoch_requests, 5000u);
}

TEST(WindowStats, NewEpochClearsTheEstimateWhileWritersRun) {
  WindowStats w;
  std::atomic<bool> stop{false};
  std::thread writer([&] {
    uint64_t k = 0;
    while (!stop.load()) w.record_success(10, 0, 1, k++);
  });
  for (int i = 0; i < 200; ++i) {
    w.new_epoch();
    (void)w.snapshot();
  }
  stop = true;
  writer.join();
  EXPECT_EQ(w.snapshot().epoch_id, 200u);
}

TEST(WindowStats, ConcurrentWritersAndReaderLoseNothing) {
  WindowStats w;
  constexpr int kThreads = 4, kEach = 5000;
  std::vector<std::thread> ts;
  for (int t = 0; t < kThreads; ++t)
    ts.emplace_back([&w, t] {
      for (int i = 0; i < kEach; ++i)
        w.record_success(10, 4, 2, static_cast<uint64_t>(t * kEach + i));
    });
  for (int i = 0; i < 200; ++i)
    (void)w.snapshot(); // a reader racing the writers
  for (auto &t : ts)
    t.join();
  const auto s = w.snapshot();
  EXPECT_EQ(s.requests_ok, static_cast<uint64_t>(kThreads * kEach));
  EXPECT_EQ(s.input_tokens, static_cast<uint64_t>(kThreads * kEach * 10));
  EXPECT_EQ(s.cached_tokens, static_cast<uint64_t>(kThreads * kEach * 4));
  EXPECT_EQ(s.output_tokens, static_cast<uint64_t>(kThreads * kEach * 2));
}
