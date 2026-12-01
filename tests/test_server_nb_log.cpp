// NonBlockingLog: the driver thread's log hand-off must never wait on a slow or stuck sink.
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "csrc/server/nb_log.h"

using namespace tnd::server;
using clk = std::chrono::steady_clock;

namespace {
double ms_since(clk::time_point t0) {
  return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}
} // namespace

TEST(NonBlockingLog, DeliversLinesInOrder) {
  std::mutex mu;
  std::vector<std::string> got;
  {
    NonBlockingLog log([&](const std::string &s) { std::lock_guard<std::mutex> lk(mu); got.push_back(s); }, 64, 5);
    for (int i = 0; i < 20; ++i)
      EXPECT_TRUE(log.push("line " + std::to_string(i)));
  } // the destructor drains
  std::lock_guard<std::mutex> lk(mu);
  ASSERT_FALSE(got.size() != 20u);
  for (int i = 0; i < 20; ++i)
    EXPECT_EQ(got[i], "line " + std::to_string(i));
}

TEST(NonBlockingLog, PushNeverWaitsOnAStuckSinkAndCountsWhatItDrops) {
  std::atomic<bool> release{false};
  std::atomic<int> delivered{0};
  NonBlockingLog log(
      [&](const std::string &) {
        while (!release.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        delivered.fetch_add(1);
      },
      8, 1);
  const auto t0 = clk::now();
  int accepted = 0;
  for (int i = 0; i < 100000; ++i)
    if (log.push("x")) ++accepted;
  const double took = ms_since(t0);
  EXPECT_TRUE(took < 200.0);                       // 100,000 pushes against a sink that never returns
  EXPECT_TRUE(accepted <= 9);                      // 8 slots plus the line the consumer already took
  EXPECT_EQ(log.dropped(), static_cast<uint64_t>(100000 - accepted));
  release = true;                                  // let the consumer finish before the destructor
}

TEST(NonBlockingLog, DestructorDoesNotHangOnAStuckSink) {
  // The detached consumer outlives this test, so it must own what it reads: a shared flag, not a stack
  // variable captured by reference.
  auto release = std::make_shared<std::atomic<bool>>(false);
  const auto t0 = clk::now();
  {
    NonBlockingLog log(
        [release](const std::string &) {
          while (!release->load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        },
        8, 1);
    log.push("stuck");
    std::this_thread::sleep_for(std::chrono::milliseconds(30)); // the consumer is now inside the sink
  }
  const double took = ms_since(t0);
  EXPECT_TRUE(took < 2500.0);                      // bounded by kShutdownWaitMs, then detached
  release->store(true);                            // free the detached thread
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
}

TEST(NonBlockingLog, ProducerAndConsumerLoseNothingBeyondTheDropCount) {
  std::atomic<uint64_t> delivered{0};
  uint64_t accepted = 0, dropped = 0;
  {
    NonBlockingLog log([&](const std::string &) { delivered.fetch_add(1); }, 16, 1);
    for (int i = 0; i < 50000; ++i) {
      if (log.push("y")) ++accepted;
      if ((i & 255) == 0) std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    dropped = log.dropped();
  }
  EXPECT_EQ(accepted + dropped, 50000u);
  EXPECT_EQ(delivered.load(), accepted);
}
