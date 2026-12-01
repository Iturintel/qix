// The lockstep route of a DeepSeek-V4 convoy step, priced on rank 0 and read by
// every rank (convoy wire v7, csrc/distributed/lockstep_route.h).
//
// Under expert parallelism every rank runs every step. A step on which some rank
// prefills runs either PER-KIND (one forward per multi-token row, plus one for the
// 1-token rows) or RAGGED (one forward over every row). Before wire v7 every rank
// picked by a token count: on 4x B300 (q_mt4) a step with 16 context rows at 4k
// tokens ran per-kind for 1.5-1.9 s. Now rank 0 prices both routes from its timed
// steps and sends one answer to every rank.

#include <gtest/gtest.h>

#include <cmath>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include "csrc/distributed/convoy_coordinator.h"
#include "csrc/distributed/lockstep_route.h"

namespace tnd {
namespace {

constexpr int32_t kStaticMax = 16384;  // B300: max(4,096, TND_MAX_PREFILL_TOKENS)

LockstepShape round_of(int32_t tokens, int32_t multi, int32_t context, bool single = true) {
  return convoy_lockstep_shape(tokens, multi, context, single, /*any_prefill=*/true);
}

// A step's ms on each route, as a cost model a GPU would show. T in 1k tokens.
struct Truth {
  double pk_fixed, ctx_fwd, other_fwd, single_fwd, extra_pad, token, rg_fixed;
  double ms(const LockstepShape &s, uint8_t route) const {
    const double T = s.tokens / 1024.0;
    if (route == kLockstepRouteRagged)
      return rg_fixed + token * T;
    const int32_t m = s.multi_rows, c = s.context_rows;
    return pk_fixed + ctx_fwd * c + other_fwd * (m - c) + (s.has_single ? single_fwd : 0.0) +
           extra_pad * (m - 1) * T + token * T;
  }
};

// The rounds rank 0 times while the token rule decides: narrow rounds per-kind
// with 0-4 context rows; rounds past 16,384 tokens ragged.
void feed(LockstepRoutePrice &p, const Truth &t) {
  for (int32_t c = 0; c <= 4; ++c)
    for (int32_t extra = 1; extra <= 2; ++extra)
      for (int32_t tok : {1024, 2560, 6144, 12288}) {
        const LockstepShape s = round_of(tok, c + extra, c, (tok / 1024) % 2 == 0);
        p.observe(s, kLockstepRoutePerKind, t.ms(s, kLockstepRoutePerKind));
      }
  for (int32_t tok : {16400, 16512, 18000, 24576, 32768, 40960}) {
    for (int32_t m : {2, 3}) {
      const LockstepShape s = round_of(tok, m, 1);
      p.observe(s, kLockstepRouteRagged, t.ms(s, kLockstepRouteRagged));
    }
  }
}

TEST(LockstepRoutePrice, SixteenContextRowsGoRaggedWhenTheirPriceIsLower) {
  // Truth A, the 4x B300 trace: an eager context-row forward costs ~110 ms of
  // host time; one ragged forward has more fixed cost than one eager row.
  const Truth a{30, 110, 40, 15, 4, 12, 170};
  LockstepRoutePrice p(kStaticMax);
  feed(p, a);
  ASSERT_TRUE(p.priced());
  const LockstepShape sixteen = round_of(4096, 16, 16);
  const LockstepShape one = round_of(4096, 1, 1);
  // the fit recovers the truth on the rounds that decide
  for (const LockstepShape &s : {sixteen, one}) {
    const LockstepPrice got = p.price(s);
    EXPECT_NEAR(got.per_kind_ms, a.ms(s, kLockstepRoutePerKind), 1.0) << s.context_rows;
    EXPECT_NEAR(got.ragged_ms, a.ms(s, kLockstepRouteRagged), 1.0) << s.context_rows;
  }
  // 16 rows x 4,096 tokens: per-kind 2,093 ms, ragged 218 ms; under the token
  // rule (4,096 <= 16,384) it ran per-kind
  EXPECT_EQ(lockstep_static_route(sixteen, kStaticMax), kLockstepRoutePerKind);
  EXPECT_EQ(p.choose(sixteen), kLockstepRouteRagged);
  // 1 row: per-kind 203 ms, ragged 218 ms -- the row and the decode forward stay
  EXPECT_EQ(p.choose(one), kLockstepRoutePerKind);
  EXPECT_EQ(p.counters().flipped_rounds, 1);

  // Truth B, same tokens and rows: a context row replays a chunk graph (6 ms).
  // Now 16 forwards cost 201 ms against one ragged forward's 218: per-kind. The
  // price decides, not the token count or the row count.
  const Truth b{30, 6, 6, 15, 0.2, 12, 170};
  LockstepRoutePrice q(kStaticMax);
  feed(q, b);
  ASSERT_TRUE(q.priced());
  EXPECT_EQ(q.choose(sixteen), kLockstepRoutePerKind);
  // The other direction: a wide round the token rule sends ragged (20,000 tokens)
  // costs 295 ms per-kind and 404 ms ragged under truth B, so it runs per-kind.
  const LockstepShape wide = round_of(20000, 2, 1);
  EXPECT_EQ(lockstep_static_route(wide, kStaticMax), kLockstepRouteRagged);
  EXPECT_LT(q.price(wide).per_kind_ms, q.price(wide).ragged_ms);
  EXPECT_EQ(q.choose(wide), kLockstepRoutePerKind);
  EXPECT_EQ(q.counters().flipped_rounds, 1);
}

TEST(LockstepRoutePrice, StaticRuleProbeAndClosedRounds) {
  LockstepRoutePrice p(kStaticMax);
  // closed rounds: nobody prefills, or the per-kind route is one forward already
  LockstepShape decode = round_of(64, 0, 0);
  decode.has_prefill = false;
  EXPECT_EQ(p.choose(decode), kLockstepRouteNone);
  EXPECT_EQ(p.choose(round_of(4096, 1, 1, /*single=*/false)), kLockstepRouteNone);
  // no price yet: the token rule
  EXPECT_EQ(p.choose(round_of(20000, 2, 1)), kLockstepRouteRagged);
  EXPECT_EQ(p.choose(round_of(4096, 2, 1)), kLockstepRoutePerKind);  // one context row: no probe
  // the probe: a narrow round with 2+ context forwards runs ragged, at most 8 times
  const LockstepShape narrow = round_of(4096, 9, 9);
  for (int64_t i = 0; i < LockstepRoutePrice::kMaxProbes; ++i)
    EXPECT_EQ(p.choose(narrow), kLockstepRouteRagged) << "probe " << i;
  EXPECT_EQ(p.choose(narrow), kLockstepRoutePerKind) << "the probes are spent";
  const LockstepRoutePrice::Counters c = p.counters();
  EXPECT_EQ(c.open_rounds, 3 + LockstepRoutePrice::kMaxProbes);
  EXPECT_EQ(c.probe_rounds, LockstepRoutePrice::kMaxProbes);
  EXPECT_EQ(c.priced_rounds, 0);
  // a closed round or a bad time is no sample
  EXPECT_FALSE(p.observe(decode, kLockstepRoutePerKind, 50.0));
  EXPECT_FALSE(p.observe(narrow, kLockstepRoutePerKind, NAN));
  EXPECT_FALSE(p.observe(narrow, kLockstepRouteNone, 50.0));
  EXPECT_EQ(p.counters().samples_per_kind, 0);
}

// ---------------------------------------------------------------------------
// q_mt4 turn 1 on 4x B300 (run b3t 2026-11-24 p2, rank 0).
// 128 sessions
// open with ~15k-token prompts, so nearly every turn-1 step is a prompt step of
// ~16.4k tokens with 3 prompt rows (2 of them context chunks) beside decode rows.
// The truth below is that run's own numbers: per-kind prompt steps of that shape
// took 450-700 ms of GPU time, ragged ones 336 ms (GPU p50). The first ragged
// step paid a 19 s Triton compile (_compressor_feed_kernel, step 1250, every
// rank): 23,131 ms, before the price had 8 samples of each route.
// ---------------------------------------------------------------------------
const Truth kB300Turn1{/*pk_fixed=*/0, /*ctx_fwd=*/23.1, /*other_fwd=*/0, /*single_fwd=*/0,
                       /*extra_pad=*/8, /*token=*/20, /*rg_fixed=*/10};

LockstepShape turn1_round() { return round_of(16400, 3, 2); }

// The open rounds rank 0 timed before the price decided: narrow per-kind rounds
// by the token rule, ragged rounds past 16,384 tokens; the first ragged round
// carries the compile.
void feed_b300_start(LockstepRoutePrice &p, double first_ragged_ms) {
  for (int32_t c = 0; c <= 2; ++c)
    for (int32_t extra = 1; extra <= 2; ++extra)
      for (int32_t tok : {1435, 4735, 9279, 14000}) {
        const LockstepShape s = round_of(tok, c + extra, c, (tok / 1024) % 2 == 0);
        p.observe(s, kLockstepRoutePerKind, kB300Turn1.ms(s, kLockstepRoutePerKind));
      }
  bool first = true;
  for (int32_t tok : {16511, 16386, 16388, 16398, 16385, 16389, 16390, 16387, 16392,
                      16404, 16409, 16393, 16511, 16386, 16388, 16398, 16400}) {
    const LockstepShape s = round_of(tok, 2 + tok % 2, 1 + tok % 2);
    p.observe(s, kLockstepRouteRagged,
              first ? first_ragged_ms : kB300Turn1.ms(s, kLockstepRouteRagged));
    first = false;
  }
}

TEST(LockstepRoutePrice, ACompileStalledFirstRaggedStepDoesNotPinTurnOneToPerKind) {
  LockstepRoutePrice p(kStaticMax);
  feed_b300_start(p, 23131.0);
  ASSERT_TRUE(p.priced());
  // the 23 s sample is left out of the fit, wherever it sits in the window
  EXPECT_EQ(p.counters().outliers, 1);
  const LockstepPrice got = p.price(turn1_round());
  EXPECT_NEAR(got.ragged_ms, kB300Turn1.ms(turn1_round(), kLockstepRouteRagged), 1.0);
  EXPECT_NEAR(got.per_kind_ms, kB300Turn1.ms(turn1_round(), kLockstepRoutePerKind), 1.0);
  // Turn 1: 30 prompt steps of the run's shape, timed as they run. Before the
  // fix the ragged fixed cost read ~1.27 s (the compile over 18 samples) and
  // every one of them ran per-kind: 623 ms against 330.
  int32_t ragged = 0;
  for (int i = 0; i < 30; ++i) {
    const LockstepShape s = turn1_round();
    const uint8_t r = p.choose(s);
    ragged += r == kLockstepRouteRagged ? 1 : 0;
    p.observe(s, r, kB300Turn1.ms(s, r));
  }
  EXPECT_EQ(ragged, 30);
}

TEST(LockstepRoutePrice, AStaleRouteIsMeasuredAgainAndTheChoiceFollowsIt) {
  // Every early ragged sample read 2.5x its truth (cold caches at start): no
  // outlier (under 4x), but enough to price ragged above per-kind for turn 1.
  LockstepRoutePrice p(kStaticMax);
  for (int32_t c = 0; c <= 2; ++c)
    for (int32_t extra = 1; extra <= 2; ++extra)
      for (int32_t tok : {1435, 4735, 9279, 14000}) {
        const LockstepShape s = round_of(tok, c + extra, c);
        p.observe(s, kLockstepRoutePerKind, kB300Turn1.ms(s, kLockstepRoutePerKind));
      }
  for (int32_t tok : {16511, 16386, 16388, 16398, 16385, 16389, 16390, 16387}) {
    const LockstepShape s = round_of(tok, 2, 1);
    p.observe(s, kLockstepRouteRagged, 2.5 * kB300Turn1.ms(s, kLockstepRouteRagged));
  }
  ASSERT_TRUE(p.priced());
  EXPECT_EQ(p.choose(turn1_round()), kLockstepRoutePerKind);
  // Serve turn-1 rounds at their true times. The price must not keep the stale
  // ragged samples forever: within one window it runs ragged again, and once
  // the new samples outweigh the old ones every round goes ragged.
  int64_t first_ragged = -1;
  int32_t ragged_last_window = 0;
  const int64_t n = 4 * LockstepRoutePrice::kWindow;
  for (int64_t i = 0; i < n; ++i) {
    const LockstepShape s = turn1_round();
    const uint8_t r = p.choose(s);
    if (r == kLockstepRouteRagged && first_ragged < 0)
      first_ragged = i;
    if (i >= n - LockstepRoutePrice::kWindow)
      ragged_last_window += r == kLockstepRouteRagged ? 1 : 0;
    p.observe(s, r, kB300Turn1.ms(s, r));
  }
  ASSERT_GE(first_ragged, 0) << "the stale route was never measured again";
  EXPECT_LE(first_ragged, LockstepRoutePrice::kWindow);
  EXPECT_GE(p.counters().reprobe_rounds, 1);
  // the last window: ragged except at most one re-probe of per-kind
  EXPECT_GE(ragged_last_window, LockstepRoutePrice::kWindow - 1);
}

// The EP convoy sets no prompt cap by default, for every world size. Node A/B on
// 4x B300 EP4 (2026-11-24): the cap derived from the step-time fit (a per-step
// group bound while some rank had decode rows) against no cap cost q_mt4 1,697
// against 2,058 out tok/s and lg4 c128 9,757 against 10,214, at the same ITL p50.
// An unset or empty TND_EP_CONVOY_PREFILL_CAP must therefore leave every step
// its full budget; the log line says why, so an operator reading the start-up
// log sees the measurement, not a hidden setting.
TEST(ConvoyPrefillCap, NoCapByDefaultForAnyEpWorld) {
  for (const char *env : {static_cast<const char *>(nullptr), ""}) {
    for (int32_t world : {2, 4, 8}) {
      const ConvoyPrefillCapChoice c = convoy_prefill_cap_choice(world, env);
      EXPECT_EQ(c.fixed, 0) << world;
      EXPECT_FALSE(c.overridden) << world;
      EXPECT_NE(c.log_line.find("prompt cap = off"), std::string::npos) << c.log_line;
      EXPECT_NE(c.log_line.find("-17.6 %"), std::string::npos) << c.log_line;
    }
  }
  // The override is the only way to a cap, and its line says it is an A/B.
  const ConvoyPrefillCapChoice ab = convoy_prefill_cap_choice(4, "6727");
  EXPECT_EQ(ab.fixed, 6727);
  EXPECT_TRUE(ab.overridden);
  EXPECT_NE(ab.log_line.find("A/B only"), std::string::npos) << ab.log_line;
}

// ---------------------------------------------------------------------------
// One answer for every rank: four ranks on loopback, rank 0 holds the price.
// ---------------------------------------------------------------------------
int32_t free_port() {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = 0;
  if (::bind(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) < 0) {
    ::close(fd);
    return -1;
  }
  socklen_t len = sizeof(addr);
  ::getsockname(fd, reinterpret_cast<sockaddr *>(&addr), &len);
  ::close(fd);
  return ntohs(addr.sin_port);
}

ConvoyConfig rank_cfg(int32_t rank, int32_t port) {
  ConvoyConfig c;
  c.world_size = 4;
  c.rank = rank;
  c.master_addr = "127.0.0.1";
  c.port = port;
  c.timeout_ms = 10000;
  return c;
}

TEST(ConvoyLockstepRoute, EveryRankReadsRankZerosRoute) {
  const int32_t port = free_port();
  ASSERT_GT(port, 0);
  std::vector<std::unique_ptr<ConvoyCoordinator>> c;
  for (int r = 0; r < 4; ++r)
    c.push_back(std::make_unique<ConvoyCoordinator>(rank_cfg(r, port)));
  ASSERT_TRUE(c[0]->enable_lockstep_route(kStaticMax));
  for (int r = 1; r < 4; ++r) {
    EXPECT_FALSE(c[r]->enable_lockstep_route(kStaticMax)) << "only rank 0 answers";
    EXPECT_EQ(c[r]->lockstep_price(), nullptr);
  }
  // rank 0 has timed enough steps (truth A of the test above)
  const Truth a{30, 110, 40, 15, 4, 12, 170};
  feed(*c[0]->lockstep_price(), a);
  ASSERT_TRUE(c[0]->lockstep_price()->priced());

  // per edge and rank: T_r, multi-token forwards, context forwards
  struct Rep { int32_t T, multi, context; };
  const Rep edges[3][4] = {
      // q_mt4 step 87: 14 / 15 / 12 / 12 context rows -> ragged
      {{2963, 14, 14}, {4063, 15, 15}, {3126, 12, 12}, {2554, 12, 12}},
      // one context row on rank 0, decode rows elsewhere -> per-kind
      {{4096, 1, 1}, {9, 0, 0}, {9, 0, 0}, {9, 0, 0}},
      // nobody prefills -> no answer
      {{9, 0, 0}, {9, 0, 0}, {9, 0, 0}, {9, 0, 0}},
  };
  std::vector<std::vector<ConvoyState>> seen(4);
  std::vector<std::string> fail(4);
  auto drive = [&](int r) {
    try {
      for (int e = 0; e < 3; ++e) {
        const Rep &x = edges[e][r];
        seen[r].push_back(c[r]->rendezvous(e, x.T, x.multi > 0 ? x.multi : 0, x.multi,
                                           /*has_single=*/true, false, false, false, 100, 0,
                                           x.context));
      }
    } catch (const std::exception &ex) {
      fail[r] = ex.what();
    }
  };
  std::vector<std::thread> th;
  for (int r = 0; r < 4; ++r)
    th.emplace_back(drive, r);
  for (auto &t : th)
    t.join();
  for (int r = 0; r < 4; ++r)
    ASSERT_TRUE(fail[r].empty()) << "rank " << r << ": " << fail[r];
  const uint8_t want[3] = {kLockstepRouteRagged, kLockstepRoutePerKind, kLockstepRouteNone};
  const int32_t want_ctx[3] = {15, 1, 0};
  for (int e = 0; e < 3; ++e)
    for (int r = 0; r < 4; ++r) {
      EXPECT_EQ(seen[r][e].lockstep_route, want[e]) << "edge " << e << " rank " << r;
      EXPECT_EQ(seen[r][e].group_context_rows, want_ctx[e]) << "edge " << e << " rank " << r;
      EXPECT_EQ(seen[r][e].group_multi_rows, seen[0][e].group_multi_rows);
    }
  EXPECT_EQ(seen[0][0].T_group, 4063);
  // a report with more context forwards than forwards is refused before it is sent
  EXPECT_THROW(c[1]->rendezvous(3, 4, 1, 1, false, false, false, false, 0, 0, 2),
               std::runtime_error);
}

}  // namespace
}  // namespace tnd
