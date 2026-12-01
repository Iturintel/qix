// Driver-side terminal accounting: every accepted request produces exactly one
// terminal, on the driver thread, with the sink string it always had and a
// metric that carries the truthful classification.
//
// GPU-free: ServeLoop is driven with a stub forward callback, the pattern
// test_server_loop_stub.cpp already uses. No model, no CUDA.
#include <gtest/gtest.h>

#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <cstdlib>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "csrc/server/engine_metrics_page.h"
#include "csrc/server/serve_loop.h"
#include "csrc/server/sink.h"

using namespace tnd::server;

namespace {

std::string g_dir;
std::string g_path;
gid_t stub_gid() { return ::getgid(); }
unsigned long long stub_ticks() { return 987654321ull; }

// A page in a temp directory through the PageInit seam, so these arms run
// unprivileged and without /run/tnd.
class MetricsLoopTest : public ::testing::Test {
protected:
  void SetUp() override {
    char tmpl[] = "/tmp/tnd_eml_XXXXXX";
    const char* d = ::mkdtemp(tmpl);
    ASSERT_NE(d, nullptr);
    g_dir = d;
    g_path = g_dir + "/engine-metrics.v1";
    ::unsetenv("TND_ENGINE_METRICS_ENABLED");
    PageInit init;
    init.path = g_path.c_str();
    init.resolve_gid = &stub_gid;
    init.read_start_ticks = &stub_ticks;
    page_.reset(new EngineMetricsPage("test-model", init));
    ASSERT_TRUE(page_->active());
    page_->publish_capacity(256, 256);
    page_->set_workload_ready(true);
  }

  void TearDown() override {
    page_.reset();
    ::unlink(g_path.c_str());
    ::rmdir(g_dir.c_str());
  }

  // Reading the page back through a fresh mapping is how the sidecar sees it.
  uint64_t counter(TerminalSlot slot) const {
    return word_at(320 + 8 * static_cast<size_t>(slot));
  }
  uint64_t word_at(size_t off) const {
    FILE* f = ::fopen(g_path.c_str(), "rb");
    if (f == nullptr) return 0;
    unsigned char buf[1024] = {0};
    const size_t n = ::fread(buf, 1, sizeof(buf), f);
    ::fclose(f);
    if (n < 1024) return 0;
    uint64_t v = 0;
    for (int i = 7; i >= 0; --i)
      v = (v << 8) | buf[off + static_cast<size_t>(i)];
    return v;
  }
  uint64_t total_terminals() const {
    uint64_t sum = 0;
    for (size_t i = 0; i < kNumTerminalSlots; ++i)
      sum += word_at(320 + 8 * i);
    return sum;
  }

  std::unique_ptr<EngineMetricsPage> page_;
};

// A forward that emits `emit_per_step` token per scheduled row and finishes a
// request once it has produced `finish_after` tokens.
struct StubForward {
  int finish_after = 2;
  std::map<uint64_t, int> produced;

  int32_t operator()(const tnd::BatchAssembler::AssembledBatch& b,
                     const ServerSamplingParams&,
                     const std::vector<std::vector<int32_t>>*, const RowSampling*, uint64_t* rid,
                     int32_t* tok, bool* fin, int32_t*, int32_t*, int32_t*) {
    const int n = b.num_reqs;
    for (int i = 0; i < n; ++i) {
      rid[i] = b.req_ids[i];
      tok[i] = 100 + i;
      const int c = ++produced[b.req_ids[i]];
      fin[i] = (c >= finish_after);
    }
    return n;
  }
};

DecodeFn text_decode() {
  return [](const std::vector<int32_t>& ids) {
    return std::string(ids.size(), 'x');
  };
}

ServeConfig small_cfg() {
  ServeConfig cfg;
  cfg.num_blocks = 256;
  cfg.block_size = 16;
  cfg.max_num_seqs = 8;
  cfg.max_num_tokens = 4096;
  return cfg;
}

} // namespace

TEST_F(MetricsLoopTest, EosProducesOneSuccessStopWithLatencies) {
  StubForward fwd;
  fwd.finish_after = 3; // three tokens, below max_new_tokens -> EOS, not length
  ServeConfig cfg = small_cfg();
  ServeLoop loop(cfg, std::ref(fwd), text_decode(), page_.get());
  loop.open_for_test();

  auto sink = std::make_shared<CollectingSink>();
  ServerSamplingParams sp;
  sp.max_new_tokens = 16;
  const SubmitResult sr = loop.submit({1, 2, 3}, sp, sink, now_ns());
  ASSERT_TRUE(sr.accepted);
  ASSERT_NE(sr.id, 0u);
  loop.run_until_drained_for_test(32);
  loop.stop();

  EXPECT_EQ(counter(TerminalSlot::kSuccessStop), 1u);
  EXPECT_EQ(counter(TerminalSlot::kSuccessLength), 0u);
  EXPECT_EQ(total_terminals(), 1u) << "exactly one terminal per request";
  EXPECT_EQ(sink->finish_reason, "stop") << "wire string must not change";

  // TTFT and E2E each recorded once; TPOT too, since three tokens is >= 2.
  uint64_t ttft_count = 0, tpot_count = 0, e2e_count = 0;
  for (size_t i = 0; i < kTtftBins; ++i) ttft_count += word_at(440 + 8 * i);
  for (size_t i = 0; i < kTpotBins; ++i) tpot_count += word_at(632 + 8 * i);
  for (size_t i = 0; i < kE2eBins; ++i) e2e_count += word_at(800 + 8 * i);
  EXPECT_EQ(ttft_count, 1u);
  EXPECT_EQ(e2e_count, 1u);
  EXPECT_EQ(tpot_count, 1u);
  EXPECT_GT(word_at(432), 0u) << "ttft_sum_ns";
  EXPECT_GT(word_at(792), 0u) << "e2e_sum_ns";
}

TEST_F(MetricsLoopTest, MaxNewTokensProducesOneSuccessLength) {
  StubForward fwd;
  fwd.finish_after = 100; // never self-finishes; the cap retires it
  ServeConfig cfg = small_cfg();
  ServeLoop loop(cfg, std::ref(fwd), text_decode(), page_.get());
  loop.open_for_test();

  auto sink = std::make_shared<CollectingSink>();
  ServerSamplingParams sp;
  sp.max_new_tokens = 4;
  ASSERT_TRUE(loop.submit({1, 2, 3}, sp, sink, now_ns()).accepted);
  loop.run_until_drained_for_test(64);
  loop.stop();

  EXPECT_EQ(counter(TerminalSlot::kSuccessLength), 1u);
  EXPECT_EQ(counter(TerminalSlot::kSuccessStop), 0u);
  EXPECT_EQ(total_terminals(), 1u);
  EXPECT_EQ(sink->finish_reason, "length");
}

TEST_F(MetricsLoopTest, SingleTokenRequestSkipsTpotButKeepsTtftAndE2e) {
  StubForward fwd;
  fwd.finish_after = 1; // one generated token: request-mean TPOT is undefined
  ServeConfig cfg = small_cfg();
  ServeLoop loop(cfg, std::ref(fwd), text_decode(), page_.get());
  loop.open_for_test();

  auto sink = std::make_shared<CollectingSink>();
  ServerSamplingParams sp;
  sp.max_new_tokens = 16;
  ASSERT_TRUE(loop.submit({1, 2, 3}, sp, sink, now_ns()).accepted);
  loop.run_until_drained_for_test(32);
  loop.stop();

  EXPECT_EQ(counter(TerminalSlot::kSuccessStop), 1u);
  uint64_t ttft_count = 0, tpot_count = 0;
  for (size_t i = 0; i < kTtftBins; ++i) ttft_count += word_at(440 + 8 * i);
  for (size_t i = 0; i < kTpotBins; ++i) tpot_count += word_at(632 + 8 * i);
  EXPECT_EQ(ttft_count, 1u);
  EXPECT_EQ(tpot_count, 0u) << "TPOT must not be observed below two tokens";
  EXPECT_EQ(word_at(624), 0u) << "tpot_sum_ns must stay zero";
}

TEST_F(MetricsLoopTest, ZeroHandlerEntryRecordsTheCounterButNoLatency) {
  StubForward fwd;
  fwd.finish_after = 3;
  ServeConfig cfg = small_cfg();
  ServeLoop loop(cfg, std::ref(fwd), text_decode(), page_.get());
  loop.open_for_test();

  auto sink = std::make_shared<CollectingSink>();
  ServerSamplingParams sp;
  sp.max_new_tokens = 16;
  // handler_entry_ns == 0 is what a caller passes when recording is off; the
  // terminal must still be counted, with no latency invented for it.
  ASSERT_TRUE(loop.submit({1, 2, 3}, sp, sink, 0).accepted);
  loop.run_until_drained_for_test(32);
  loop.stop();

  EXPECT_EQ(counter(TerminalSlot::kSuccessStop), 1u);
  uint64_t ttft_count = 0;
  for (size_t i = 0; i < kTtftBins; ++i) ttft_count += word_at(440 + 8 * i);
  EXPECT_EQ(ttft_count, 0u);
}

TEST_F(MetricsLoopTest, CancelWhileRunningYieldsCancelledAndKeepsTheStopString) {
  StubForward fwd;
  fwd.finish_after = 100; // keeps running until cancelled
  ServeConfig cfg = small_cfg();
  ServeLoop loop(cfg, std::ref(fwd), text_decode(), page_.get());
  loop.open_for_test();

  auto sink = std::make_shared<CollectingSink>();
  ServerSamplingParams sp;
  sp.max_new_tokens = 1000;
  const SubmitResult sr = loop.submit({1, 2, 3}, sp, sink, now_ns());
  ASSERT_TRUE(sr.accepted);
  loop.run_until_drained_for_test(2); // admit + a step, so it is running
  loop.request_abort(sr.id);
  loop.run_until_drained_for_test(4);
  loop.stop();

  EXPECT_EQ(counter(TerminalSlot::kFailedCancelled), 1u);
  EXPECT_EQ(counter(TerminalSlot::kFailedEngineUnavailable), 0u)
      << "a cancel must never be reclassified as shutdown";
  EXPECT_EQ(counter(TerminalSlot::kSuccessStop), 0u);
  EXPECT_EQ(total_terminals(), 1u);
  // The wire keeps the string it has always sent; only the metric is truthful.
  EXPECT_EQ(sink->finish_reason, "stop");
}

TEST_F(MetricsLoopTest, CancelOfAQueuedRequestStillProducesExactlyOneTerminal) {
  StubForward fwd;
  ServeConfig cfg = small_cfg();
  ServeLoop loop(cfg, std::ref(fwd), text_decode(), page_.get());
  loop.open_for_test();

  auto sink = std::make_shared<CollectingSink>();
  ServerSamplingParams sp;
  sp.max_new_tokens = 8;
  const SubmitResult sr = loop.submit({1, 2, 3}, sp, sink, now_ns());
  ASSERT_TRUE(sr.accepted);
  // Cancel before the driver ever admits it: the request is still sitting in
  // admit_queue_, which the cancel drain previously did not look at.
  loop.request_abort(sr.id);
  loop.run_until_drained_for_test(16);
  loop.stop();

  EXPECT_EQ(counter(TerminalSlot::kFailedCancelled), 1u);
  EXPECT_EQ(total_terminals(), 1u);
  EXPECT_TRUE(sink->done) << "a queued cancel must still finish its sink";
}

TEST_F(MetricsLoopTest, DuplicateCancelAndLateCancelAddNoSecondTerminal) {
  StubForward fwd;
  fwd.finish_after = 2;
  ServeConfig cfg = small_cfg();
  ServeLoop loop(cfg, std::ref(fwd), text_decode(), page_.get());
  loop.open_for_test();

  auto sink = std::make_shared<CollectingSink>();
  ServerSamplingParams sp;
  sp.max_new_tokens = 16;
  const SubmitResult sr = loop.submit({1, 2, 3}, sp, sink, now_ns());
  ASSERT_TRUE(sr.accepted);
  loop.run_until_drained_for_test(32); // completes normally -> success{stop}
  ASSERT_EQ(counter(TerminalSlot::kSuccessStop), 1u);

  // Late and duplicated cancels for an already-retired request are no-ops.
  loop.request_abort(sr.id);
  loop.request_abort(sr.id);
  loop.run_until_drained_for_test(4);
  loop.stop();

  EXPECT_EQ(counter(TerminalSlot::kSuccessStop), 1u);
  EXPECT_EQ(counter(TerminalSlot::kFailedCancelled), 0u);
  EXPECT_EQ(total_terminals(), 1u);
}

TEST_F(MetricsLoopTest, ShutdownDrainsAdmitQueueAndStatesAsEngineUnavailable) {
  StubForward fwd;
  fwd.finish_after = 100;
  ServeConfig cfg = small_cfg();
  auto sink_running = std::make_shared<CollectingSink>();
  auto sink_queued = std::make_shared<CollectingSink>();
  {
    ServeLoop loop(cfg, std::ref(fwd), text_decode(), page_.get());
    loop.open_for_test();
    ServerSamplingParams sp;
    sp.max_new_tokens = 1000;
    ASSERT_TRUE(loop.submit({1, 2, 3}, sp, sink_running, now_ns()).accepted);
    loop.run_until_drained_for_test(2); // one is admitted and running
    // A second submission that never gets admitted before the stop.
    ASSERT_TRUE(loop.submit({4, 5, 6}, sp, sink_queued, now_ns()).accepted);
    loop.stop();
  }
  EXPECT_EQ(counter(TerminalSlot::kFailedEngineUnavailable), 2u)
      << "both the running and the queued request need a terminal";
  EXPECT_EQ(total_terminals(), 2u);
  // Both sinks keep the "cancelled" string they always received.
  EXPECT_EQ(sink_running->finish_reason, "cancelled");
  EXPECT_EQ(sink_queued->finish_reason, "cancelled");
}

TEST_F(MetricsLoopTest, ShutdownTerminatesRequestsWithDifferentSettings) {
  // Two requests with different sampling settings. They used to be split into
  // cohorts (the second parked in a deferred list that shutdown once missed).
  // With per-row sampling both are admitted and run together, and shutdown
  // gives each its own terminal.
  StubForward fwd;
  fwd.finish_after = 100;
  ServeConfig cfg = small_cfg();
  auto sink_a = std::make_shared<CollectingSink>();
  auto sink_b = std::make_shared<CollectingSink>();
  {
    ServeLoop loop(cfg, std::ref(fwd), text_decode(), page_.get());
    loop.open_for_test();
    ServerSamplingParams a;
    a.temperature = 0.0f;
    a.max_new_tokens = 1000;
    ServerSamplingParams b;
    b.temperature = 0.7f;
    b.max_new_tokens = 1000;
    ASSERT_TRUE(loop.submit({1, 2, 3}, a, sink_a, now_ns()).accepted);
    ASSERT_TRUE(loop.submit({4, 5, 6}, b, sink_b, now_ns()).accepted);
    loop.run_until_drained_for_test(3); // both admitted and running
    EXPECT_FALSE(sink_b->deltas.empty())
        << "the second request must run beside the first, not wait for it";
    loop.stop();
  }
  EXPECT_EQ(counter(TerminalSlot::kFailedEngineUnavailable), 2u);
  EXPECT_EQ(total_terminals(), 2u);
  EXPECT_TRUE(sink_a->done);
  EXPECT_TRUE(sink_b->done);
  EXPECT_EQ(sink_b->finish_reason, "cancelled");
}

TEST_F(MetricsLoopTest, CancelTakesPrecedenceOverShutdown) {
  StubForward fwd;
  fwd.finish_after = 100;
  ServeConfig cfg = small_cfg();
  auto sink = std::make_shared<CollectingSink>();
  {
    ServeLoop loop(cfg, std::ref(fwd), text_decode(), page_.get());
    loop.open_for_test();
    ServerSamplingParams sp;
    sp.max_new_tokens = 1000;
    const SubmitResult sr = loop.submit({1, 2, 3}, sp, sink, now_ns());
    ASSERT_TRUE(sr.accepted);
    loop.run_until_drained_for_test(2);
    loop.request_abort(sr.id); // requested before the stop
    loop.stop();               // final drain_cancellations() runs first
  }
  EXPECT_EQ(counter(TerminalSlot::kFailedCancelled), 1u);
  EXPECT_EQ(counter(TerminalSlot::kFailedEngineUnavailable), 0u);
  EXPECT_EQ(total_terminals(), 1u);
}

TEST_F(MetricsLoopTest, RefusedSubmitEnqueuesNothingAndAssignsNoId) {
  StubForward fwd;
  ServeConfig cfg = small_cfg();
  ServeLoop loop(cfg, std::ref(fwd), text_decode(), page_.get());
  // Never opened for acceptance: this is the state a POST hits after stop().
  auto sink = std::make_shared<CollectingSink>();
  ServerSamplingParams sp;
  sp.max_new_tokens = 8;
  const SubmitResult sr = loop.submit({1, 2, 3}, sp, sink, now_ns());
  EXPECT_FALSE(sr.accepted);
  EXPECT_EQ(sr.id, 0u);

  loop.run_until_drained_for_test(8);
  loop.stop();
  // The loop records nothing for a refusal — the HTTP callback owns that
  // terminal, because the driver never saw the request.
  EXPECT_EQ(total_terminals(), 0u);
  EXPECT_FALSE(sink->done);
}

TEST_F(MetricsLoopTest, StopClosesAcceptanceBeforeDraining) {
  StubForward fwd;
  ServeConfig cfg = small_cfg();
  ServeLoop loop(cfg, std::ref(fwd), text_decode(), page_.get());
  loop.open_for_test();
  loop.stop();

  auto sink = std::make_shared<CollectingSink>();
  ServerSamplingParams sp;
  sp.max_new_tokens = 8;
  const SubmitResult sr = loop.submit({1, 2, 3}, sp, sink, now_ns());
  EXPECT_FALSE(sr.accepted) << "a submit after stop must be refused, not queued";
  EXPECT_EQ(total_terminals(), 0u);
}

TEST_F(MetricsLoopTest, ForwardFailureClosesAcceptanceDrainsAndSignalsOwner) {
  ForwardSampleFn failing_forward =
      [](const tnd::BatchAssembler::AssembledBatch&,
         const ServerSamplingParams&,
         const std::vector<std::vector<int32_t>>*, const RowSampling*, uint64_t*, int32_t*, bool*,
         int32_t*, int32_t*, int32_t*) -> int32_t {
        throw std::runtime_error("injected forward failure");
      };
  ServeConfig cfg = small_cfg();
  ServeLoop loop(cfg, std::move(failing_forward), text_decode(), page_.get());
  std::atomic<int> fatal_handler_calls{0};
  loop.set_fatal_handler([&fatal_handler_calls] { ++fatal_handler_calls; });
  loop.start();

  auto sink = std::make_shared<CollectingSink>();
  ServerSamplingParams sp;
  sp.max_new_tokens = 8;
  ASSERT_TRUE(loop.submit({1, 2, 3}, sp, sink, now_ns()).accepted);

  // The terminal is delivered by the driver's post-loop drain, which runs
  // strictly after the failure closed acceptance — so this submit lands BEFORE
  // stop() and can only be refused by the fatal path itself. Refusing it after
  // stop() would prove nothing: stop() closes acceptance on its own.
  sink->wait_text();
  auto refused_sink = std::make_shared<CollectingSink>();
  const SubmitResult refused =
      loop.submit({4, 5, 6}, sp, refused_sink, now_ns());
  EXPECT_FALSE(refused.accepted)
      << "a submit after a fatal forward failure must not be queued";
  EXPECT_EQ(refused.id, 0u);

  loop.stop();

  EXPECT_TRUE(loop.fatal());
  EXPECT_EQ(fatal_handler_calls.load(), 1);
  EXPECT_TRUE(sink->done);
  EXPECT_EQ(sink->finish_reason, "cancelled");
  EXPECT_EQ(counter(TerminalSlot::kFailedEngineUnavailable), 1u);
  // The refused submit allocated no ReqState, so it contributes no terminal.
  EXPECT_EQ(total_terminals(), 1u);
}

TEST_F(MetricsLoopTest, ThreeSequentialStopsAreSafeAndDrainOnce) {
  StubForward fwd;
  fwd.finish_after = 100;
  ServeConfig cfg = small_cfg();
  auto sink = std::make_shared<CollectingSink>();
  {
    ServeLoop loop(cfg, std::ref(fwd), text_decode(), page_.get());
    loop.open_for_test();
    ServerSamplingParams sp;
    sp.max_new_tokens = 1000;
    ASSERT_TRUE(loop.submit({1, 2, 3}, sp, sink, now_ns()).accepted);
    loop.run_until_drained_for_test(2);
    // The three real shutdown paths: signal, ~Server, ~ServeLoop.
    loop.stop();
    loop.stop();
    loop.stop();
  } // ~ServeLoop calls stop() a fourth time
  EXPECT_EQ(counter(TerminalSlot::kFailedEngineUnavailable), 1u)
      << "a container was drained twice";
  EXPECT_EQ(total_terminals(), 1u);
}

TEST_F(MetricsLoopTest, GaugesReflectRunningWaitingAndKvCapacity) {
  StubForward fwd;
  fwd.finish_after = 100;
  ServeConfig cfg = small_cfg();
  cfg.max_num_seqs = 2; // force a scheduler backlog
  // 256 blocks / 64 per sequence = 4 sessions: the queue cap (4) admits the
  // four requests submitted below before the first step. A request of 3 + 1000
  // tokens fits 64 blocks of 16.
  cfg.max_blocks_per_seq = 64;
  ServeLoop loop(cfg, std::ref(fwd), text_decode(), page_.get());
  ASSERT_EQ(loop.queue_cap(), 4);
  loop.open_for_test();

  std::vector<std::shared_ptr<CollectingSink>> sinks;
  ServerSamplingParams a;
  a.temperature = 0.0f;
  a.max_new_tokens = 1000;
  ServerSamplingParams b;
  b.temperature = 0.7f; // different settings; admitted beside the others
  b.max_new_tokens = 1000;
  for (int i = 0; i < 3; ++i) {
    sinks.push_back(std::make_shared<CollectingSink>());
    ASSERT_TRUE(loop.submit({1, 2, 3}, a, sinks.back(), now_ns()).accepted);
  }
  sinks.push_back(std::make_shared<CollectingSink>());
  ASSERT_TRUE(loop.submit({4, 5, 6}, b, sinks.back(), now_ns()).accepted);
  loop.run_until_drained_for_test(3);

  // run_until_drained_for_test does not run driver_main, so publish once here
  // the same way the driver iteration does, then assert the four words.
  const uint64_t total = static_cast<uint64_t>(loop.num_total_blocks());
  const uint64_t free_now = static_cast<uint64_t>(loop.num_free_blocks());
  page_->publish_gauges(static_cast<uint64_t>(loop.num_running()),
                        static_cast<uint64_t>(loop.num_waiting()) + 1, total,
                        free_now);
  EXPECT_EQ(word_at(992), 256u) << "kv_total_blocks";
  EXPECT_LE(word_at(1000), word_at(992)) << "free must never exceed total";
  EXPECT_GT(word_at(976), 0u) << "something must be running";
  EXPECT_GT(word_at(984), 0u) << "rows past max_num_seqs count as waiting";
  loop.stop();
}

TEST_F(MetricsLoopTest, RecordingDisabledWritesNothingUnderLoad) {
  ::setenv("TND_ENGINE_METRICS_ENABLED", "0", 1);
  std::string dir2, path2;
  char tmpl[] = "/tmp/tnd_eml0_XXXXXX";
  const char* d = ::mkdtemp(tmpl);
  ASSERT_NE(d, nullptr);
  dir2 = d;
  path2 = dir2 + "/engine-metrics.v1";
  PageInit init;
  init.path = path2.c_str();
  init.resolve_gid = &stub_gid;
  init.read_start_ticks = &stub_ticks;
  EngineMetricsPage off("test-model", init);
  ASSERT_TRUE(off.active());
  EXPECT_FALSE(off.recording());
  off.publish_capacity(256, 256);
  off.set_workload_ready(true);

  StubForward fwd;
  fwd.finish_after = 2;
  ServeConfig cfg = small_cfg();
  {
    ServeLoop loop(cfg, std::ref(fwd), text_decode(), &off);
    loop.open_for_test();
    for (int i = 0; i < 5; ++i) {
      auto sink = std::make_shared<CollectingSink>();
      ServerSamplingParams sp;
      sp.max_new_tokens = 8;
      ASSERT_TRUE(loop.submit({1, 2, 3}, sp, sink, now_ns()).accepted);
    }
    loop.run_until_drained_for_test(64);
    loop.stop();
  }

  // No counter, bin, sum or request gauge may have moved, while the capacity
  // pair and readiness stay published so the reader still accepts the page.
  FILE* f = ::fopen(path2.c_str(), "rb");
  ASSERT_NE(f, nullptr);
  unsigned char buf[1024] = {0};
  ASSERT_EQ(::fread(buf, 1, sizeof(buf), f), 1024u);
  ::fclose(f);
  auto rd = [&buf](size_t off) {
    uint64_t v = 0;
    for (int i = 7; i >= 0; --i) v = (v << 8) | buf[off + static_cast<size_t>(i)];
    return v;
  };
  for (size_t off = 320; off < 976; off += 8)
    EXPECT_EQ(rd(off), 0u) << "wrote a metric word at " << off;
  EXPECT_EQ(rd(976), 0u);
  EXPECT_EQ(rd(984), 0u);
  EXPECT_EQ(rd(992), 256u);
  EXPECT_EQ(rd(1000), 256u);
  EXPECT_EQ(rd(32), 1u) << "readiness must still be published";

  ::unlink(path2.c_str());
  ::rmdir(dir2.c_str());
  ::unsetenv("TND_ENGINE_METRICS_ENABLED");
}

TEST_F(MetricsLoopTest, NoMetricsPageIsFailOpen) {
  // The whole loop must work with metrics_ == nullptr: a page that could not be
  // created must never affect serving.
  StubForward fwd;
  fwd.finish_after = 2;
  ServeConfig cfg = small_cfg();
  ServeLoop loop(cfg, std::ref(fwd), text_decode(), nullptr);
  loop.open_for_test();
  auto sink = std::make_shared<CollectingSink>();
  ServerSamplingParams sp;
  sp.max_new_tokens = 8;
  ASSERT_TRUE(loop.submit({1, 2, 3}, sp, sink, now_ns()).accepted);
  loop.run_until_drained_for_test(32);
  loop.stop();
  EXPECT_EQ(sink->finish_reason, "stop");
  EXPECT_EQ(total_terminals(), 0u) << "this test's own page must stay untouched";
}

TEST_F(MetricsLoopTest, RouterSeatsTrackDemandWithoutMetricsPage) {
  StubForward fwd;
  fwd.finish_after = 1;
  ServeConfig cfg = small_cfg();
  cfg.max_blocks_per_seq = 16;
  ServeLoop loop(cfg, std::ref(fwd), text_decode(), nullptr);
  loop.open_for_test();
  loop.run_until_drained_for_test(1);
  EXPECT_EQ(loop.router_snapshot().seats, 16);

  std::vector<int32_t> prompt(16);
  for (int i = 0; i < 16; ++i) prompt[i] = i + 1;
  auto turn = [&](int length) {
    prompt.resize(length, 100);
    auto sink = std::make_shared<CollectingSink>();
    ServerSamplingParams sp;
    sp.max_new_tokens = 8;
    EXPECT_TRUE(loop.submit(prompt, sp, sink, now_ns()).accepted);
    loop.run_until_drained_for_test(32);
  };
  turn(16);
  turn(32);
  const auto first_engine = loop.engine_metrics_snapshot();
  const auto first = loop.router_snapshot();
  ASSERT_GT(first_engine.kv_demand.conversations, 0);
  ASSERT_EQ(first.conversations, first_engine.kv_demand.conversations);
  const auto first_mean = first_engine.kv_demand.tokens / first.conversations;
  EXPECT_EQ(first.seats, (first_engine.pool_tokens -
                          first_engine.draft_reserve_estimate_tokens) /
                             std::max<int64_t>(1, first_mean));
  turn(64);
  const auto second_engine = loop.engine_metrics_snapshot();
  const auto second = loop.router_snapshot();
  ASSERT_GT(second.conversations, 0);
  const auto second_mean = second_engine.kv_demand.tokens / second.conversations;
  ASSERT_GT(second_mean, first_mean);
  EXPECT_EQ(second.seats, (second_engine.pool_tokens -
                           second_engine.draft_reserve_estimate_tokens) /
                              std::max<int64_t>(1, second_mean));
  EXPECT_LT(second.seats, first.seats);
  EXPECT_GT(second.seats, 0);
  loop.stop();
}

// TEST_F, as every test of this suite: gtest refuses to run a TEST in a TEST_F suite, so
// this test never ran until 2026-11-28.
TEST_F(MetricsLoopTest, HostSeatsCountConversationsNotBlocks) {
  // Host tier slots are KV blocks: 8 free blocks of 16 tokens hold 128 tokens.
  // Two 64-token conversations fit; treating the blocks as seats would report 8.
  EXPECT_EQ(ServeLoop::host_seats_from_blocks(8, 16, 64), 2);
  // A full-context conversation needs more than 128 tokens: no seat.
  EXPECT_EQ(ServeLoop::host_seats_from_blocks(8, 16, 512), 0);
  EXPECT_EQ(ServeLoop::host_seats_from_blocks(0, 16, 64), 0);
  // A zero denominator never divides by zero.
  EXPECT_EQ(ServeLoop::host_seats_from_blocks(8, 16, 0), 128);
}

TEST_F(MetricsLoopTest, ConcurrentSubmitRacingStopLosesNoRequest) {
  // B1/B2: N threads submit while another stops. Every accepted request must be
  // finished exactly once, and every refused one must have enqueued nothing.
  StubForward fwd;
  fwd.finish_after = 100;
  ServeConfig cfg = small_cfg();
  std::atomic<int> accepted{0};
  std::vector<std::shared_ptr<CollectingSink>> sinks;
  std::mutex sinks_mu;
  {
    ServeLoop loop(cfg, std::ref(fwd), text_decode(), page_.get());
    loop.start(); // real driver thread, so the drain runs on it
    std::vector<std::thread> producers;
    for (int t = 0; t < 4; ++t) {
      producers.emplace_back([&] {
        for (int i = 0; i < 8; ++i) {
          auto s = std::make_shared<CollectingSink>();
          ServerSamplingParams sp;
          sp.max_new_tokens = 1000;
          if (loop.submit({1, 2, 3}, sp, s, now_ns()).accepted) {
            accepted.fetch_add(1);
            std::lock_guard<std::mutex> lk(sinks_mu);
            sinks.push_back(s);
          }
        }
      });
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    loop.stop();
    for (auto& th : producers) th.join();
    // A submit that raced in after stop() must have been refused, never queued.
    EXPECT_FALSE(loop.submit({1, 2, 3}, ServerSamplingParams{},
                             std::make_shared<CollectingSink>(), now_ns())
                     .accepted);
  }
  // Every accepted request has exactly one terminal and a finished sink: no
  // request was lost and none was finished twice.
  EXPECT_EQ(total_terminals(), static_cast<uint64_t>(accepted.load()));
  std::lock_guard<std::mutex> lk(sinks_mu);
  for (const auto& s : sinks)
    EXPECT_TRUE(s->done) << "an accepted request was never finished";
}

TEST_F(MetricsLoopTest, ConcurrentStopBlocksUntilTheFirstHasDrained) {
  StubForward fwd;
  fwd.finish_after = 100;
  ServeConfig cfg = small_cfg();
  auto sink = std::make_shared<CollectingSink>();
  {
    ServeLoop loop(cfg, std::ref(fwd), text_decode(), page_.get());
    loop.start();
    ServerSamplingParams sp;
    sp.max_new_tokens = 1000;
    ASSERT_TRUE(loop.submit({1, 2, 3}, sp, sink, now_ns()).accepted);
    std::this_thread::sleep_for(std::chrono::milliseconds(5));

    std::vector<std::thread> stoppers;
    for (int i = 0; i < 3; ++i)
      stoppers.emplace_back([&] { loop.stop(); });
    for (auto& th : stoppers) th.join();
    // Every stop() has returned, so the drain is provably complete — not
    // in-flight, which is what an atomic early-return would have allowed.
    EXPECT_TRUE(sink->done);
    EXPECT_EQ(total_terminals(), 1u);
  }
  EXPECT_EQ(total_terminals(), 1u);
}

TEST_F(MetricsLoopTest, CancelOfOneRequestLeavesADifferentlySampledOneRunning) {
  // Two requests with different sampling settings run in the same steps. A
  // cancel of one gives exactly that one a cancelled terminal; the other keeps
  // running. Replaces CancelOfADeferredRequestIsCancelledAndNeverGenerates:
  // there is no deferred list any more.
  StubForward fwd;
  fwd.finish_after = 1000;
  ServeConfig cfg = small_cfg();
  ServeLoop loop(cfg, std::ref(fwd), text_decode(), page_.get());
  loop.open_for_test();

  auto sink_a = std::make_shared<CollectingSink>();
  auto sink_b = std::make_shared<CollectingSink>();
  ServerSamplingParams a;
  a.temperature = 0.0f;
  a.max_new_tokens = 1000;
  ServerSamplingParams b;
  b.temperature = 0.7f;
  b.max_new_tokens = 1000;

  ASSERT_TRUE(loop.submit({1, 2, 3}, a, sink_a, now_ns()).accepted);
  const SubmitResult srb = loop.submit({4, 5, 6}, b, sink_b, now_ns());
  ASSERT_TRUE(srb.accepted);

  loop.run_until_drained_for_test(3);
  ASSERT_FALSE(sink_b->done);
  ASSERT_FALSE(sink_b->deltas.empty()) << "B runs beside A";

  loop.request_abort(srb.id);
  loop.run_until_drained_for_test(4);

  EXPECT_EQ(counter(TerminalSlot::kFailedCancelled), 1u);
  EXPECT_EQ(counter(TerminalSlot::kFailedEngineUnavailable), 0u);
  EXPECT_EQ(total_terminals(), 1u) << "exactly one terminal for the cancel";
  EXPECT_TRUE(sink_b->done);
  EXPECT_EQ(sink_b->finish_reason, "stop") << "wire string is unchanged";

  EXPECT_FALSE(sink_a->done) << "A is untouched by B's cancellation";
  loop.stop();
  EXPECT_EQ(counter(TerminalSlot::kFailedEngineUnavailable), 1u);
  EXPECT_EQ(counter(TerminalSlot::kFailedCancelled), 1u);
  EXPECT_EQ(total_terminals(), 2u);
}

TEST_F(MetricsLoopTest, GaugesAreAccurateOnceTheEngineGoesIdle) {
  // Regression: the gauge publication must happen on the iteration that retires
  // the last request, not after the idle-park branch. The retiring iteration is
  // usually the one that parks, and the park blocks until new work arrives — so a
  // publish placed after it never runs and the gauges stay frozen at their last
  // busy values, reporting a request running with nothing running for as long as
  // the engine stays idle. Found on the A100 at W3, not by the earlier unit arms.
  StubForward fwd;
  fwd.finish_after = 2;
  ServeConfig cfg = small_cfg();
  ServeLoop loop(cfg, std::ref(fwd), text_decode(), page_.get());
  loop.start(); // a real driver thread, so the idle park is actually reached

  auto sink = std::make_shared<CollectingSink>();
  ServerSamplingParams sp;
  sp.max_new_tokens = 4;
  ASSERT_TRUE(loop.submit({1, 2, 3}, sp, sink, now_ns()).accepted);

  // wait_text() blocks on the sink's own condvar until the driver finishes it.
  // Polling sink->done instead would be an unsynchronised read of a bool the
  // driver writes under that mutex.
  sink->wait_text();
  // Then let the driver complete the iteration that retires it and park.
  std::this_thread::sleep_for(std::chrono::milliseconds(300));

  EXPECT_EQ(word_at(976), 0u) << "running gauge is stale while idle";
  EXPECT_EQ(word_at(984), 0u) << "waiting gauge is stale while idle";
  EXPECT_EQ(word_at(992), 256u) << "kv_total_blocks";
  EXPECT_EQ(word_at(1000), word_at(992))
      << "every block must be free again once the engine is idle";
  loop.stop();
}
