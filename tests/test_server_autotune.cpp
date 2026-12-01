// AutoTune: the window summary and the simulation log (window autotune,
// step 2). GPU-free; driven with synthetic windows and a fake clock.
#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "csrc/server/autotune.h"

using namespace tnd::server;

namespace {

bool has(const std::vector<std::string> &lines, const std::string &needle) {
  for (const auto &l : lines)
    if (l.find(needle) != std::string::npos)
      return true;
  return false;
}
size_t count(const std::vector<std::string> &lines, const std::string &needle) {
  size_t n = 0;
  for (const auto &l : lines)
    if (l.find(needle) != std::string::npos)
      ++n;
  return n;
}

// The number after "TND_V4_WINDOW_PLANES_CACHED 128 -> " in a simulate line, if it lies in [lo, hi].
bool proposed_cached_between(const std::vector<std::string> &lines, unsigned lo, unsigned hi) {
  const std::string key = "TND_V4_WINDOW_PLANES_CACHED 128 -> ";
  for (const auto &l : lines) {
    const auto at = l.find(key);
    if (at == std::string::npos) continue;
    const unsigned v = static_cast<unsigned>(std::stoul(l.substr(at + key.size())));
    return v >= lo && v <= hi;
  }
  return false;
}

AutoTuneConfig cfg(AutoTuneMode m = AutoTuneMode::kSimulate, int epoch_windows = 9) {
  AutoTuneConfig c;
  c.mode = m;
  c.window_s = 300.0;
  c.epoch_windows = epoch_windows;
  return c;
}

AutoTuneSettings settings() {
  AutoTuneSettings s;
  s.max_num_seqs = 64;
  s.block_size = 128;
  s.max_prefill_seqs = 16;
  s.planes_on = true;
  s.cached_planes = 128; // 2 x 64
  return s;
}

// A window of `n` successful ~200k-token requests, cached 98%, 256 output tokens each,
// from `sessions` distinct openings. Counters are cumulative, as WindowStats keeps them.
void feed(WindowStats &w, int n, int sessions, int first_key = 0) {
  for (int i = 0; i < n; ++i)
    w.record_success(200000, 196000, 256, static_cast<uint64_t>(first_key + (i % sessions)));
}

AutoTuneGauges gauges(uint64_t running = 96, uint64_t waiting = 22, uint64_t total = 56000,
                      uint64_t free_blocks = 20000) {
  return AutoTuneGauges{running, waiting, total, free_blocks};
}

} // namespace

TEST(AutoTuneModeParse, ParsesTheThreeValuesAndWarnsOnTheRest) {
  std::string note;
  EXPECT_EQ(parse_autotune_mode(nullptr, &note), AutoTuneMode::kOff); // opt-in until measured
  EXPECT_EQ(parse_autotune_mode("", &note), AutoTuneMode::kOff);
  EXPECT_TRUE(note.empty());
  EXPECT_EQ(parse_autotune_mode("off", &note), AutoTuneMode::kOff);
  EXPECT_EQ(parse_autotune_mode("0", &note), AutoTuneMode::kOff);
  EXPECT_EQ(parse_autotune_mode("simulate", &note), AutoTuneMode::kSimulate);
  EXPECT_EQ(parse_autotune_mode("apply", &note), AutoTuneMode::kApply);
  EXPECT_NE(note.find("not built"), std::string::npos);
  note.clear();
  EXPECT_EQ(parse_autotune_mode("banana", &note), AutoTuneMode::kOff);
  EXPECT_NE(note.find("banana"), std::string::npos);
}

TEST(AutoTune, OffNeverLogs) {
  AutoTune a(cfg(AutoTuneMode::kOff));
  WindowStats w;
  feed(w, 50, 10);
  EXPECT_TRUE(a.tick(0, w.snapshot(), gauges(), settings()).lines.empty());
  EXPECT_TRUE(a.tick(10000, w.snapshot(), gauges(), settings()).lines.empty());
}

TEST(AutoTune, SilentUntilAWindowCloses) {
  AutoTune a(cfg());
  WindowStats w;
  EXPECT_TRUE(a.tick(0, w.snapshot(), gauges(), settings()).lines.empty());   // starts the clock
  EXPECT_TRUE(a.tick(299, w.snapshot(), gauges(), settings()).lines.empty()); // not yet
  EXPECT_FALSE(a.tick(300, w.snapshot(), gauges(), settings()).lines.empty());
}

TEST(AutoTune, SummaryCarriesTheTokenArithmetic) {
  AutoTune a(cfg());
  WindowStats w;
  a.tick(0, w.snapshot(), gauges(), settings());
  feed(w, 41, 41);
  const auto r = a.tick(300, w.snapshot(), gauges(), settings());
  ASSERT_FALSE(r.lines.empty());
  const std::string &s = r.lines[0];
  EXPECT_NE(s.find("window 1 (300 s)"), std::string::npos);
  EXPECT_NE(s.find("41 req ok"), std::string::npos);
  EXPECT_NE(s.find("in 8.2M tok"), std::string::npos);        // 41 x 200,000
  EXPECT_NE(s.find("cached 8.0M"), std::string::npos);        // 41 x 196,000
  EXPECT_NE(s.find("hit 98.0%"), std::string::npos);
  EXPECT_NE(s.find("out 10k tok"), std::string::npos);        // 41 x 256 = 10,496
  EXPECT_NE(s.find("ctx p50<=262144"), std::string::npos);
  // TPM = (8,200,000 + 10,496) / 5 min = 1,642,099 -> 1.6M
  EXPECT_NE(s.find("TPM 1.6M"), std::string::npos);
  EXPECT_NE(s.find("running 96 waiting 22, kv free 36%"), std::string::npos); // 20,000 of 56,000
}

// The window-plane pool beside `kv free`: 4x B300 EP4 lg4 c512 read `kv free 98%` while 709
// of 768 planes were cached and 59 free. Planes off:
// no plane field.
TEST(AutoTune, SummaryShowsThePlanePoolBesideKvFree) {
  AutoTune a(cfg());
  WindowStats w;
  AutoTuneGauges g = gauges(127, 1, 143908, 140000);
  g.plane_total = 768;
  g.plane_free = 59;
  g.plane_cached = 709;
  a.tick(0, w.snapshot(), g, settings());
  feed(w, 4, 4);
  auto r = a.tick(300, w.snapshot(), g, settings());
  ASSERT_FALSE(r.lines.empty());
  EXPECT_NE(r.lines[0].find("running 127 waiting 1, kv free 97%, planes free 59 of 768 (709 cached)"),
            std::string::npos)
      << r.lines[0];
  feed(w, 4, 4);
  r = a.tick(600, w.snapshot(), gauges(), settings());
  ASSERT_FALSE(r.lines.empty());
  EXPECT_EQ(r.lines[0].find("planes free"), std::string::npos) << "planes off: no field";
}

TEST(AutoTune, SecondWindowCountsOnlyItsOwnTraffic) {
  AutoTune a(cfg());
  WindowStats w;
  a.tick(0, w.snapshot(), gauges(), settings());
  feed(w, 20, 20);
  a.tick(300, w.snapshot(), gauges(), settings());
  feed(w, 5, 5, 1000);
  const auto r = a.tick(600, w.snapshot(), gauges(), settings());
  EXPECT_NE(r.lines[0].find("window 2"), std::string::npos);
  EXPECT_NE(r.lines[0].find("5 req ok"), std::string::npos);
}

TEST(AutoTune, TooFewRequestsProposesNothing) {
  AutoTune a(cfg());
  WindowStats w;
  a.tick(0, w.snapshot(), gauges(), settings());
  feed(w, 5, 5);
  const auto r = a.tick(300, w.snapshot(), gauges(), settings());
  EXPECT_TRUE(has(r.lines, "insufficient data (n=5"));
  EXPECT_EQ(count(r.lines, "simulate (at start)"), 0u);
  EXPECT_EQ(count(r.lines, "max_prefill_seqs"), 0u);
}

TEST(AutoTune, ManySessionsProposeMoreCachedPlanes) {
  AutoTune a(cfg());
  WindowStats w;
  a.tick(0, w.snapshot(), gauges(), settings());
  feed(w, 200, 200);                           // 200 distinct openings > 128 cached planes
  const auto r = a.tick(300, w.snapshot(), gauges(), settings());
  EXPECT_TRUE(has(r.lines, "TND_V4_WINDOW_PLANES_CACHED 128 -> "));
  EXPECT_TRUE(proposed_cached_between(r.lines, 185, 215)); // ~200 sessions, HyperLogLog estimate
  EXPECT_TRUE(has(r.lines, "NOT APPLIED: mode=simulate"));
  EXPECT_TRUE(has(r.lines, "applies at the next start"));
  EXPECT_TRUE(has(r.lines, "unvalidated"));
}

TEST(AutoTune, FewSessionsOrNoPlanesProposeNoCachedChange) {
  {
    AutoTune a(cfg());
    WindowStats w;
    a.tick(0, w.snapshot(), gauges(), settings());
    feed(w, 100, 40);                          // 40 sessions <= 128
    EXPECT_EQ(count(a.tick(300, w.snapshot(), gauges(), settings()).lines, "CACHED"), 0u);
  }
  {
    AutoTune a(cfg());
    WindowStats w;
    AutoTuneSettings s = settings();
    s.planes_on = false;                       // the plane store is not in use
    a.tick(0, w.snapshot(), gauges(), s);
    feed(w, 200, 200);
    EXPECT_EQ(count(a.tick(300, w.snapshot(), gauges(), s).lines, "CACHED"), 0u);
  }
}

TEST(AutoTune, AnOperatorPinIsNamed) {
  AutoTune a(cfg());
  WindowStats w;
  AutoTuneSettings s = settings();
  s.pinned_cached_planes = true;
  a.tick(0, w.snapshot(), gauges(), s);
  feed(w, 200, 200);
  EXPECT_TRUE(has(a.tick(300, w.snapshot(), gauges(), s).lines, "OPERATOR-PINNED"));
}

TEST(AutoTune, DemandAbovePoolGivesAdviceAndNoSetting) {
  AutoTune a(cfg());
  WindowStats w;
  a.tick(0, w.snapshot(), gauges(), settings());
  feed(w, 120, 120);                           // 120 x 262,144 = 31.5M
  // pool: 56,000 blocks x 128 = 7.2M tokens
  const auto r = a.tick(300, w.snapshot(), gauges(), settings());
  EXPECT_TRUE(has(r.lines, "advice, no setting"));
  EXPECT_TRUE(has(r.lines, "pool of 7.2M tokens")); // 56,000 blocks x 128; the demand depends on the estimate
}

TEST(AutoTune, DemandInsideThePoolGivesNoAdvice) {
  AutoTune a(cfg());
  WindowStats w;
  a.tick(0, w.snapshot(), gauges(), settings());
  feed(w, 20, 20);                             // 20 x 262,144 = 5.2M < 7.2M
  EXPECT_EQ(count(a.tick(300, w.snapshot(), gauges(), settings()).lines, "advice"), 0u);
}

TEST(AutoTune, WaitingPromptsWithAFullPoolProposeAFewerPrefillCap) {
  AutoTune a(cfg());
  WindowStats w;
  a.tick(0, w.snapshot(), gauges(), settings());
  feed(w, 40, 40);
  // 22 waiting, 5% of KV blocks free
  const auto r = a.tick(300, w.snapshot(), gauges(96, 22, 56000, 2800), settings());
  EXPECT_TRUE(has(r.lines, "max_prefill_seqs 16 -> 12"));
  EXPECT_TRUE(has(r.lines, "22 prompts wait with 5% of KV blocks free"));
  EXPECT_TRUE(has(r.lines, "NOT APPLIED: mode=simulate"));
}

TEST(AutoTune, NoPrefillCapProposalWithRoomOrNoQueueOrCapOff) {
  for (int variant = 0; variant < 3; ++variant) {
    AutoTune a(cfg());
    WindowStats w;
    AutoTuneSettings s = settings();
    AutoTuneGauges g = gauges(96, 22, 56000, 2800);
    if (variant == 0) g.kv_free_blocks = 20000;  // 36% free
    if (variant == 1) g.waiting = 0;             // nothing waits
    if (variant == 2) s.max_prefill_seqs = 0;    // the cap is off
    a.tick(0, w.snapshot(), g, s);
    feed(w, 40, 40);
    EXPECT_EQ(count(a.tick(300, w.snapshot(), g, s).lines, "max_prefill_seqs"), 0u);
  }
}

TEST(AutoTune, ApplyModeSimulatesAndSaysItIsNotBuilt) {
  AutoTune a(cfg(AutoTuneMode::kApply));
  WindowStats w;
  a.tick(0, w.snapshot(), gauges(), settings());
  feed(w, 200, 200);
  const auto r = a.tick(300, w.snapshot(), gauges(), settings());
  EXPECT_TRUE(has(r.lines, "apply is not built"));
}

TEST(AutoTune, TheEpochLineAndTheEpochResetComeEveryNWindows) {
  AutoTune a(cfg(AutoTuneMode::kSimulate, 3));
  WindowStats w;
  a.tick(0, w.snapshot(), gauges(), settings());
  bool epoch_seen = false;
  for (int i = 1; i <= 3; ++i) {
    feed(w, 10, 10, i * 100);
    const auto r = a.tick(300.0 * i, w.snapshot(), gauges(), settings());
    if (i < 3) {
      EXPECT_FALSE(r.new_epoch);
      EXPECT_EQ(count(r.lines, "window-epoch"), 0u);
    } else {
      epoch_seen = r.new_epoch;
      EXPECT_TRUE(has(r.lines, "window-epoch 3 (900 s)"));
      EXPECT_TRUE(has(r.lines, "30 req ok"));       // the three windows summed
    }
  }
  EXPECT_TRUE(epoch_seen);
}

TEST(AutoTune, FmtTokens) {
  EXPECT_EQ(fmt_tokens(950), "950");
  EXPECT_EQ(fmt_tokens(31000), "31k");
  EXPECT_EQ(fmt_tokens(8200000), "8.2M");
}

// Rule 4: the row cap from observed prompt lengths.
// A pool of 65,536 blocks x 128 = 8,388,608 tokens divides evenly by every bin upper used below.
namespace {
void feed_len(WindowStats &w, int n, uint64_t prompt_tokens, int sessions) {
  for (int i = 0; i < n; ++i)
    w.record_success(prompt_tokens, prompt_tokens * 98 / 100, 256, static_cast<uint64_t>(i % sessions));
}
constexpr uint64_t kPool64k = 65536;
} // namespace

TEST(AutoTuneRule4, LongCodingPromptsProposeTheCapThePoolFeeds) {
  // The boot default (expected_seq_len 1,225) clips to 1,024 rows. At ~195k-token prompts p90 sits in
  // the bin with upper 262,144, and 8,388,608 / 262,144 = 32 rows.
  AutoTune a(cfg());
  WindowStats w;
  AutoTuneSettings s = settings();
  s.max_num_seqs = 1024;
  s.cached_planes = -1; // the default, 2 x max_num_seqs: rule 1 must reason from rule 4's cap
  a.tick(0, w.snapshot(), gauges(96, 22, kPool64k), s);
  feed_len(w, 200, 195000, 200);
  const auto r = a.tick(300, w.snapshot(), gauges(96, 22, kPool64k), s);
  EXPECT_TRUE(has(r.lines, "max_num_seqs 1024 -> 32 because ctx p90<=262k"));
  EXPECT_TRUE(has(r.lines, "applies at the next start"));
  EXPECT_FALSE(has(r.lines, "OPERATOR-PINNED"));
  // Rule 1 sees 2 x 32 = 64 cached planes against ~200 sessions, not 2 x 1,024 = 2,048.
  EXPECT_TRUE(has(r.lines, "TND_V4_WINDOW_PLANES_CACHED 64 -> "));
}

TEST(AutoTuneRule4, ACapInsideTheDeadBandProposesNothing) {
  // ~13.9k-token prompts: p90 bin upper 16,384, so the pool feeds 512 rows. A cap of 450 is 12% off,
  // inside the 25% dead band: a restart for that is not worth it.
  AutoTune a(cfg());
  WindowStats w;
  AutoTuneSettings s = settings();
  s.max_num_seqs = 450;
  a.tick(0, w.snapshot(), gauges(96, 22, kPool64k), s);
  feed_len(w, 40, 13900, 40);
  EXPECT_EQ(count(a.tick(300, w.snapshot(), gauges(96, 22, kPool64k), s).lines, "max_num_seqs"), 0u);
}

TEST(AutoTuneRule4, AnOperatorCapIsNamedAndRuleOneKeepsIt) {
  AutoTune a(cfg());
  WindowStats w;
  AutoTuneSettings s = settings();
  s.max_num_seqs = 1024;
  s.cached_planes = -1;
  s.pinned_max_num_seqs = true;
  a.tick(0, w.snapshot(), gauges(96, 22, kPool64k), s);
  feed_len(w, 200, 195000, 200);
  const auto r = a.tick(300, w.snapshot(), gauges(96, 22, kPool64k), s);
  EXPECT_TRUE(has(r.lines, "max_num_seqs 1024 -> 32"));
  EXPECT_TRUE(has(r.lines, "OPERATOR-PINNED: a real run would leave it"));
  // The operator's 1,024 stays, so rule 1 sees 2,048 cached planes against ~200 sessions: no line.
  EXPECT_EQ(count(r.lines, "CACHED"), 0u);
}

TEST(AutoTuneRule4, ShortPromptsAreCappedAtTheLargestCapturedBucket) {
  // 1k-token prompts: p90 bin upper 1,024, so the pool feeds 8,192 rows. The ceiling is the decode
  // bucket that captured (256), because a cap above it decodes eagerly.
  AutoTune a(cfg());
  WindowStats w;
  AutoTuneSettings s = settings();
  s.max_num_seqs = 64;
  s.captured_max = 256;
  a.tick(0, w.snapshot(), gauges(96, 22, kPool64k), s);
  feed_len(w, 40, 1000, 40);
  const auto r = a.tick(300, w.snapshot(), gauges(96, 22, kPool64k), s);
  EXPECT_TRUE(has(r.lines, "max_num_seqs 64 -> 256"));
  EXPECT_TRUE(has(r.lines, "capped at 256 (largest captured decode bucket)"));
}
