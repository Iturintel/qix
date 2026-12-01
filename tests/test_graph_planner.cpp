// GraphPlanner (csrc/core/graph_planner.h), host-only.
// Tests 1-13 of the planner's design.

#include "csrc/core/graph_planner.h"
#ifndef TND_PLANNER_ONLY   // the TSan target builds the planner alone
#include "csrc/core/batch_assembler.h"
#include "csrc/core/block_manager.h"
#include "csrc/core/scheduler_core.h"
#endif

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <random>
#include <stdexcept>
#include <thread>

namespace tnd {
namespace graphs {

// Drives the private publish() for the seqlock test (test 11).
struct GraphPlannerPeer {
  static void set_plan_and_publish(GraphPlanner& p, int fam, const std::vector<PlanEntry>& plan) {
    std::lock_guard<std::mutex> lk(p.mu_);
    p.fams_[fam]->plan = plan;
    p.publish();
  }
};

namespace {

using detail::BuildInput;
using detail::kInf;

// Events on a host clock the test sets: record() stamps `now`.
struct FakeEvents : EventSource {
  std::vector<std::unique_ptr<double>> evs;
  double now = 0.0;
  int queries = 0;
  void* create() override {
    evs.push_back(std::make_unique<double>(0.0));
    return evs.back().get();
  }
  void record(void* ev, uint64_t) override { *static_cast<double*>(ev) = now; }
  int query(void*) override { ++queries; return 1; }
  float elapsed_ms(void* a, void* b) override {
    return static_cast<float>(*static_cast<double*>(b) - *static_cast<double*>(a));
  }
};

// A decode family with recordings `rows`, seeded as the V4 load seeds a lane
// width: per recording one all-pad replay (D_b = F + b p) and one all-real one
// (+ b rho); eager forwards at the smallest and the largest recording.
struct Rig {
  GraphPlanner p;
  FakeEvents* ev = nullptr;
  int fam = -1;
  std::vector<int> slot;
  Rig(std::vector<int32_t> rows, double F = 10.0, double pp = 0.15, double rho = 0.05,
      double E0 = 80.0, double a = 0.0, int32_t max_rows = 256, double cap_ms = 100.0,
      bool events = true, const std::function<void(GraphPlanner&)>& before_start = nullptr) {
    FamilySpec s;
    s.kind = Kind::Decode;
    s.ctx_limit = 16384;
    s.max_rows = max_rows;
    fam = p.add_family(s);
    for (int32_t r : rows) slot.push_back(p.add_recording(fam, r, cap_ms, 0.0, 1000));
    for (size_t i = 0; i < rows.size(); ++i) {
      p.seed(fam, {slot[i]}, 0, F + pp * rows[i]);
      p.seed(fam, {slot[i]}, rows[i], F + pp * rows[i] + rho * rows[i]);
    }
    if (E0 >= 0) {
      p.seed(fam, {}, rows.front(), E0 + a * rows.front());
      p.seed(fam, {}, rows.back(), E0 + a * rows.back());
    }
    if (events) {
      auto e = std::make_unique<FakeEvents>();
      ev = e.get();
      p.set_event_source(std::move(e));
    }
    if (before_start) before_start(p);
    p.start(false);
  }
  // One decode-only step of n rows at context ctx, measured `ms`.
  StepPlan step(int32_t n, double ms, bool clean = true, int32_t ctx = 9000) {
    std::vector<int32_t> qsl(n + 1), pos(n, ctx - 1);
    for (int i = 0; i <= n; ++i) qsl[i] = i;
    StepPlan sp;
    RowPlan rows[4];
    p.plan_step(n, n, ctx, qsl.data(), pos.data(), sp, rows, 4);
    if (ev) {
      ev->now = 0.0;
      p.begin(sp.decode_ring, 0);
      ev->now = ms;
      p.end(sp.decode_ring, 0, clean, -1);
    }
    p.tick();
    return sp;
  }
  std::vector<int32_t> cover_rows(const PlanEntry& e) {
    std::vector<int32_t> r;
    for (int i = 0; i < e.npieces; ++i) r.push_back(p.slot_rows(fam, e.rec[i]));
    return r;
  }
};

// ---- 1. the fit -------------------------------------------------------------

TEST(GraphPlannerFit, RecoversCostsExactlyFromNoiseFreeSamples) {
  detail::CostFit fit;
  const int32_t rows[] = {8, 16, 32, 64};
  auto D = [](int32_t b) { return 10.0 + 0.15 * b; };
  const double rho = 0.05;
  for (int s = 0; s < 4; ++s) {
    uint8_t sl = static_cast<uint8_t>(s);
    fit.add(&sl, 1, 0, D(rows[s]));
    fit.add(&sl, 1, rows[s], D(rows[s]) + rows[s] * rho);
  }
  const uint8_t cover[] = {3, 0};   // 64 + 8 for 70 real rows
  fit.add(cover, 2, 70, D(64) + D(8) + 70 * rho);
  bool live[kMaxSlots] = {true, true, true, true};
  ASSERT_TRUE(fit.solve(live));
  for (int s = 0; s < 4; ++s) EXPECT_NEAR(fit.D[s], D(rows[s]), 1e-4) << s;
  EXPECT_NEAR(fit.rho, rho, 1e-6);
}

// Ordinary least squares from the raw samples, Gaussian elimination: the
// incremental normal-equation sums must give the same answer.
TEST(GraphPlannerFit, IncrementalEqualsBatchLeastSquares) {
  std::mt19937 rng(7);
  std::uniform_real_distribution<double> noise(-0.5, 0.5);
  const int K = 5;
  const int32_t rows[K] = {4, 8, 16, 32, 64};
  detail::CostFit fit;
  std::vector<std::vector<double>> X;
  std::vector<double> Y;
  for (int i = 0; i < 400; ++i) {
    const int np = 1 + static_cast<int>(rng() % 3);
    uint8_t sl[3];
    std::vector<double> x(K + 1, 0.0);
    int32_t cap = 0;
    for (int j = 0; j < np; ++j) {
      sl[j] = static_cast<uint8_t>(rng() % K);
      x[sl[j]] += 1.0;
      cap += rows[sl[j]];
    }
    const int32_t n = static_cast<int32_t>(rng() % (cap + 1));
    x[K] = n;
    double ms = n * 0.05 + noise(rng);
    for (int j = 0; j < np; ++j) ms += 10.0 + 0.15 * rows[sl[j]];
    fit.add(sl, np, n, ms);
    X.push_back(x);
    Y.push_back(ms);
  }
  // batch: normal equations from the raw rows, solved by elimination
  const int k = K + 1;
  std::vector<std::vector<double>> A(k, std::vector<double>(k + 1, 0.0));
  for (size_t r = 0; r < X.size(); ++r)
    for (int i = 0; i < k; ++i) {
      for (int j = 0; j < k; ++j) A[i][j] += X[r][i] * X[r][j];
      A[i][k] += X[r][i] * Y[r];
    }
  for (int c = 0; c < k; ++c) {
    int piv = c;
    for (int i = c + 1; i < k; ++i) if (std::fabs(A[i][c]) > std::fabs(A[piv][c])) piv = i;
    std::swap(A[c], A[piv]);
    for (int i = 0; i < k; ++i) {
      if (i == c) continue;
      const double f = A[i][c] / A[c][c];
      for (int j = c; j <= k; ++j) A[i][j] -= f * A[c][j];
    }
  }
  bool live[kMaxSlots] = {true, true, true, true, true};
  ASSERT_TRUE(fit.solve(live));
  for (int s = 0; s < K; ++s) EXPECT_NEAR(fit.D[s], A[s][k] / A[s][s], 1e-4) << s;
  EXPECT_NEAR(fit.rho, A[K][k] / A[K][K], 1e-6);
}

TEST(GraphPlannerFit, DroppedSlotLeavesTheOthersExact) {
  detail::CostFit fit;
  auto D = [](int32_t b) { return 10.0 + 0.15 * b; };
  const int32_t rows[] = {8, 16, 32};
  for (int s = 0; s < 3; ++s) {
    uint8_t sl = static_cast<uint8_t>(s);
    fit.add(&sl, 1, 0, D(rows[s]));
    fit.add(&sl, 1, rows[s], D(rows[s]) + 0.05 * rows[s]);
  }
  const uint8_t cover[] = {2, 1};
  fit.add(cover, 2, 40, D(32) + D(16) + 2.0);
  bool live[kMaxSlots] = {true, true, true};
  ASSERT_TRUE(fit.solve(live));
  fit.drop(1);
  live[1] = false;
  ASSERT_TRUE(fit.solve(live));
  EXPECT_NEAR(fit.D[0], D(8), 1e-4);
  EXPECT_NEAR(fit.D[2], D(32), 1e-4);
  EXPECT_NEAR(fit.rho, 0.05, 1e-5);
}

// ---- 2. unclean samples never move the fit ------------------------------------

TEST(GraphPlanner, StepsBesideAPrefillStayOutOfTheFit) {
  // 2026-10-16 fin_contract: decode replays measured beside an eager prefill read
  // r - p at 1.0-9.97 ms/row (true ~0.05) and sent decode eager in 1,063 of 1,106 steps
  Rig r({1, 2, 4, 8});
  const auto c0 = r.p.costs(r.fam);
  for (int i = 0; i < 50; ++i) r.step(5, 500.0, /*clean=*/false);
  const auto c1 = r.p.costs(r.fam);
  EXPECT_EQ(c1.n_graph, c0.n_graph);
  EXPECT_FLOAT_EQ(c1.rho, c0.rho);
  EXPECT_EQ(r.p.plan(r.fam, 5).route, kCover);
  r.step(5, 11.45, true);
  EXPECT_EQ(r.p.costs(r.fam).n_graph, c0.n_graph + 1);
  const auto rep = r.p.report();
  EXPECT_EQ(rep.samples, 51u);
  EXPECT_EQ(rep.clean, 1u);
}

// ---- 3. the PLAN law against brute force ----------------------------------------

// Least sum of D over multisets of <= 8 pieces whose units sum to >= u.
std::vector<double> brute_best(const BuildInput& in) {
  const int R = in.units;
  std::vector<int32_t> ub;
  std::vector<double> D;
  for (size_t s = 0; s < in.rows.size(); ++s)
    if (in.rows[s] > 0) { ub.push_back((in.rows[s] + in.quantum - 1) / in.quantum); D.push_back(in.D[s]); }
  const int K = static_cast<int>(ub.size());
  const int maxsum = kMaxPieces * R + 1;
  std::vector<double> exact(maxsum + 1, 1e300);
  std::function<void(int, int, int, double)> rec = [&](int k, int left, int sum, double c) {
    if (sum > 0) exact[std::min(sum, maxsum)] = std::min(exact[std::min(sum, maxsum)], c);
    if (left == 0) return;
    for (int j = k; j < K; ++j) rec(j, left - 1, sum + ub[j], c + D[j]);
  };
  rec(0, in.split_ok ? kMaxPieces : 1, 0, 0.0);
  std::vector<double> best(R + 1, 1e300);
  for (int u = 1; u <= R; ++u)
    for (int s = u; s <= maxsum; ++s)
      if (in.pad_ok || s == u) best[u] = std::min(best[u], exact[s]);
  return best;
}

void check_plan_law(const BuildInput& in) {
  std::vector<PlanEntry> out;
  detail::build_entries(in, out);
  const auto best = brute_best(in);
  for (int u = 1; u <= in.units; ++u) {
    const PlanEntry& e = out[u];
    if (best[u] >= 1e299) {
      ASSERT_EQ(e.npieces, 0) << "u=" << u;
      ASSERT_EQ(e.route, kEager);
      continue;
    }
    ASSERT_GT(e.npieces, 0) << "u=" << u;
    ASSERT_LE(e.npieces, kMaxPieces);
    double sum = 0.0;
    int32_t units = 0;
    for (int i = 0; i < e.npieces; ++i) {
      sum += in.D[e.rec[i]];
      units += (in.rows[e.rec[i]] + in.quantum - 1) / in.quantum;
      if (i) ASSERT_GE(in.rows[e.rec[i - 1]], in.rows[e.rec[i]]) << "largest first";
    }
    ASSERT_GE(units, u);
    if (!in.pad_ok) ASSERT_EQ(units, u);
    ASSERT_NEAR(sum, best[u], 1e-3 * std::max(1.0, best[u])) << "u=" << u;
    ASSERT_NEAR(e.cover_ms, sum, 1e-3 * std::max(1.0, sum));
    const float n = static_cast<float>(u) * in.quantum;
    const float graph = e.cover_ms + n * in.rho;
    ASSERT_EQ(e.route, in.eager[u] < graph ? kEager : kCover) << "u=" << u;
  }
}

BuildInput random_input(std::mt19937& rng, int K, bool split_ok, bool pad_ok, int32_t q = 1,
                        int32_t R = 256) {
  BuildInput in;
  in.quantum = q;
  in.units = R;
  in.split_ok = split_ok;
  in.pad_ok = pad_ok;
  in.rows.assign(kMaxSlots, 0);
  in.D.assign(kMaxSlots, 0.f);
  std::uniform_int_distribution<int32_t> rows_d(1, R * q);
  std::uniform_real_distribution<float> F(0.5f, 20.f), p(0.0f, 0.3f), noise(0.f, 3.f);
  const float f0 = F(rng), p0 = p(rng);
  for (int k = 0; k < K; ++k) {
    const int s = static_cast<int>(rng() % kMaxSlots);
    if (in.rows[s]) { --k; continue; }
    in.rows[s] = rows_d(rng);
    in.D[s] = f0 + p0 * in.rows[s] / q + noise(rng);
  }
  in.rho = std::uniform_real_distribution<float>(0.f, 0.2f)(rng);
  in.eager.assign(R + 1, kInf);
  if (rng() % 3) {
    const float E0 = std::uniform_real_distribution<float>(5.f, 60.f)(rng);
    const float a = std::uniform_real_distribution<float>(0.f, 0.3f)(rng);
    for (int u = 1; u <= R; ++u) in.eager[u] = std::max(E0, E0 * 0.5f + a * u * q);
  }
  return in;
}

TEST(GraphPlannerPlanLaw, EveryEntryEqualsBruteForce) {
  std::mt19937 rng(20261017);
  for (int c = 0; c < 300; ++c) {
    SCOPED_TRACE(c);
    check_plan_law(random_input(rng, 1 + c % 8, true, true));
  }
  for (int c = 0; c < 20; ++c) {
    SCOPED_TRACE(c);
    check_plan_law(random_input(rng, 12, true, true));
  }
}

TEST(GraphPlannerPlanLaw, UnsplitAndUnpaddedFamilies) {
  std::mt19937 rng(3);
  for (int c = 0; c < 100; ++c) {
    SCOPED_TRACE(c);
    check_plan_law(random_input(rng, 1 + c % 8, false, true));
    check_plan_law(random_input(rng, 1 + c % 8, true, false, 128, 64));
  }
}

// ---- 4. parity with G2's Python plans --------------------------------------------

TEST(GraphPlannerParity, SameCoversAndRoutesAsG2) {
  std::ifstream f(std::string(TND_TEST_DATA_DIR) + "/g2_plans.json");
  ASSERT_TRUE(f.good()) << "tests/data/g2_plans.json";
  nlohmann::json j;
  f >> j;
  int checked = 0;
  for (const auto& c : j["cases"]) {
    BuildInput in;
    in.units = 256;
    in.rows.assign(kMaxSlots, 0);
    in.D.assign(kMaxSlots, 0.f);
    std::map<int32_t, float> known;
    const auto& b = c["buckets"];
    for (size_t i = 0; i < b.size(); ++i) {
      in.rows[i] = b[i].get<int32_t>();
      in.D[i] = c["D"][i].get<float>();
      known[in.rows[i]] = in.D[i];
    }
    in.rho = c["rho"].get<float>();
    const float E0 = c["E0"].get<float>(), a = c["a"].get<float>();
    in.eager.assign(257, kInf);
    for (int u = 1; u <= 256; ++u)
      in.eager[u] = std::max(E0 + a * u, detail::interp(known, u) + u * in.rho);
    std::vector<PlanEntry> out;
    detail::build_entries(in, out);
    for (int u = 1; u <= 256; ++u) {
      std::vector<int32_t> got;
      for (int i = 0; i < out[u].npieces; ++i) got.push_back(in.rows[out[u].rec[i]]);
      const auto want = c["covers"][u - 1].get<std::vector<int32_t>>();
      ASSERT_EQ(got, want) << "u=" << u;
      ASSERT_EQ(out[u].route, c["routes"][u - 1].get<int>() ? kCover : kEager) << "u=" << u;
      ++checked;
    }
  }
  EXPECT_EQ(checked, 12 * 256);
}

// ---- 5. publish only on change -------------------------------------------------

TEST(GraphPlanner, PublishesOnlyWhenAPlanOrAPublishedPriceChanges) {
  Rig r({4, 8}, 10.0, 0.15, 0.05, /*E0=*/-1.0, 0.0, 8);   // no eager line
  const uint32_t v1 = r.p.version();
  EXPECT_EQ(v1, 1u);
  // the launch floor: graphs stay cheaper, but the eager price the driver weighs
  // multi-row steps with goes from unknown to 80 ms, so the table is republished
  r.p.seed(r.fam, {}, 5, 80.0);
  r.p.tick();
  EXPECT_EQ(r.p.version(), v1 + 1);
  for (int u = 1; u <= 8; ++u) EXPECT_EQ(r.p.plan(r.fam, u).route, kCover) << u;
  // a sample the model already predicts: no plan and no price moves 5 %
  r.step(5, 11.45);
  r.step(5, 11.5);
  EXPECT_EQ(r.p.version(), v1 + 1);
  for (int u = 1; u <= 8; ++u) EXPECT_EQ(r.p.plan(r.fam, u).route, kCover) << u;
  // the eager launch floor falls below the padded replays: padded sizes go eager
  // (eager never prices under an exact recording, so 4 and 8 stay graphs)
  for (int i = 0; i < 9; ++i) r.p.seed(r.fam, {}, 5, 0.0);
  r.p.tick();
  EXPECT_EQ(r.p.version(), v1 + 2);
  EXPECT_EQ(r.p.plan(r.fam, 5).route, kEager);
  EXPECT_EQ(r.p.plan(r.fam, 3).route, kEager);
  EXPECT_EQ(r.p.plan(r.fam, 4).route, kCover);
  EXPECT_EQ(r.p.plan(r.fam, 8).route, kCover);
  r.p.tick();
  EXPECT_EQ(r.p.version(), v1 + 2);
}

// ---- 6. family_for ---------------------------------------------------------------

TEST(GraphPlanner, FamilyForTakesTheSmallestLimitThatHolds) {
  GraphPlanner p;
  FamilySpec s;
  s.max_rows = 8;
  s.ctx_limit = 16384;
  const int f16 = p.add_family(s);
  s.ctx_limit = 2051;
  const int f2 = p.add_family(s);
  s.ctx_limit = 65536;
  const int f64 = p.add_family(s);
  s.kind = Kind::Chunk;
  s.ctx_limit = 8192;
  const int c8 = p.add_family(s);
  p.start(false);
  EXPECT_EQ(p.family_for(Kind::Decode, 1), f2);
  EXPECT_EQ(p.family_for(Kind::Decode, 2051), f2);
  EXPECT_EQ(p.family_for(Kind::Decode, 2052), f16);
  EXPECT_EQ(p.family_for(Kind::Decode, 16385), f64);
  EXPECT_EQ(p.family_for(Kind::Decode, 65537), kNone);
  EXPECT_EQ(p.family_for(Kind::Chunk, 8000), c8);
  EXPECT_EQ(p.family_for(Kind::Verify, 1), kNone);
}

// ---- 7. NO LOCK-IN ---------------------------------------------------------------

TEST(GraphPlanner, AWrongEstimateCostsOneStepNotTheRun) {
  Rig r({1, 2, 4, 8}, 10.0, 0.15, 0.05, /*E0=*/12.0);
  StepPlan sp = r.step(5, 11.45);
  EXPECT_EQ(sp.decode_route, kCover);
  // graph priced 11.45 ms beat eager (12 ms); it measures 12.5 twice in a row:
  // eager runs once (one dearer step alone does not move it)
  sp = r.step(5, 12.5);
  EXPECT_FALSE(sp.flags & 2);
  r.step(5, 12.5);
  sp = r.step(5, 12.0);
  EXPECT_EQ(sp.decode_route, sp.decode.alt);
  EXPECT_EQ(sp.decode.route, kCover);
  EXPECT_EQ(sp.decode.alt, kEager);
  EXPECT_TRUE(sp.flags & 2);
  sp = r.step(5, 11.45);
  EXPECT_EQ(sp.decode_route, kCover);
  EXPECT_FALSE(sp.flags & 2);
  EXPECT_GE(r.p.report().explores, 1u);
}

// 1xB300 2026-10-17: clean decode replays priced 15-25 ms read 80-100 ms a few
// times per cell; each fired an explore and ran an 89-93 ms eager decode step.
TEST(GraphPlanner, OneSampleFarFromItsPriceMovesNothing) {
  Rig r({1, 2, 4, 8}, 10.0, 0.15, 0.05, /*E0=*/80.0);
  r.step(5, 11.45);
  const auto c0 = r.p.costs(r.fam);
  StepPlan sp = r.step(5, 90.0);                  // dearer than eager (80 ms), 7.9x its price
  EXPECT_EQ(r.p.costs(r.fam).n_graph, c0.n_graph);
  sp = r.step(5, 11.45);
  EXPECT_EQ(sp.decode_route, kCover);
  EXPECT_FALSE(sp.flags & 2);
  EXPECT_EQ(r.p.report().explores, 0u);
  EXPECT_EQ(r.p.report().outliers, 1u);
  // an eager step far from its price (942.7 ms against 84.6) stays out of the floor
  const auto n_floor = r.p.costs(r.fam).n_floor;
  const auto pl = r.p.plan(r.fam, 5);
  std::vector<int32_t> qsl = {0, 1, 2, 3, 4, 5}, pos(5, 8999);
  StepPlan e;
  RowPlan rows[4];
  r.p.plan_step(5, 5, 9000, qsl.data(), pos.data(), e, rows, 4);
  r.ev->now = 0.0;
  r.p.begin(e.decode_ring, 0);
  r.ev->now = 942.7;
  r.p.end(e.decode_ring, 0, true, kEager);
  r.p.tick();
  EXPECT_EQ(r.p.costs(r.fam).n_floor, n_floor);
  EXPECT_EQ(r.p.plan(r.fam, 5).route, pl.route);
  // eight in a row is the cost moving, not noise: the fit takes it
  const auto c1 = r.p.costs(r.fam);
  for (int i = 0; i < 8; ++i) r.step(5, 40.0);
  EXPECT_GE(r.p.costs(r.fam).n_graph, c1.n_graph + 1);
  EXPECT_EQ(r.p.report().explores, 0u);
}

TEST(GraphPlanner, ExploresOnlyWhenDearerThanTheAlternativeBeyondTheNoise) {
  // F = 1, p = 1: 12 rows replay 8 + 4 (14 ms) against one padded 16 (17 ms)
  Rig r({4, 8, 16}, 1.0, 1.0, 0.0, /*E0=*/-1.0);
  StepPlan sp = r.step(12, 14.0);
  ASSERT_EQ(sp.decode.npieces, 2);
  ASSERT_EQ(sp.decode.alt, kRecUp);
  // noise of +-0.5 ms around the price
  for (int i = 0; i < 32; ++i) r.step(12, i % 2 ? 14.5 : 13.5);
  // 17.4 ms is dearer than the padded 16 (17 ms) by less than 3x the noise
  r.step(12, 17.4);
  sp = r.step(12, 14.0);
  EXPECT_FALSE(sp.flags & 2);
  EXPECT_EQ(r.p.report().explores, 0u);
  // 25 ms is beyond it, once: a single step is not enough
  r.step(12, 25.0);
  sp = r.step(12, 14.0);
  EXPECT_FALSE(sp.flags & 2);
  // twice in a row: the padded 16 runs once -- on the next step that offers it.
  // A step of 4 rows (alternative: eager) does not take it.
  r.step(12, 25.0);
  r.step(12, 25.0);
  sp = r.step(4, 5.0);
  EXPECT_FALSE(sp.flags & 2);
  EXPECT_EQ(sp.decode_route, kCover);
  sp = r.step(12, 14.0);
  EXPECT_TRUE(sp.flags & 2);
  EXPECT_EQ(sp.decode_route, kRecUp);
  const auto rep = r.p.report();
  EXPECT_EQ(rep.explores, 1u);
  // the log keeps what the rule saw: 25 once (not fired), then 25, 25 (fired)
  ASSERT_GE(rep.dearer.size(), 2u);
  EXPECT_TRUE(rep.dearer.back().fired);
  EXPECT_FALSE(rep.dearer[rep.dearer.size() - 2].fired);
  EXPECT_EQ(rep.dearer.back().alt, kRecUp);
  EXPECT_FLOAT_EQ(rep.dearer.back().ms, 25.f);
}

TEST(GraphPlanner, HeldEventsAreNotQueried) {
  Rig r({1, 2, 4, 8});
  r.p.hold_events(true);
  const int q0 = r.ev->queries;
  r.step(5, 11.45);                                // marked; tick runs while held
  EXPECT_EQ(r.ev->queries, q0);
  EXPECT_EQ(r.p.report().samples, 0u);
  r.p.hold_events(false);
  r.p.tick();
  EXPECT_GT(r.ev->queries, q0);
  EXPECT_EQ(r.p.report().samples, 1u);
}

// ---- 8. adaptation ------------------------------------------------------------

BuildInput linear_family(const std::vector<int32_t>& rows, double F, double p, int32_t R,
                         std::map<int32_t, float>& known, int32_t q = 1) {
  BuildInput in;
  in.quantum = q;
  in.units = R;
  in.rows.assign(kMaxSlots, 0);
  in.D.assign(kMaxSlots, 0.f);
  for (size_t i = 0; i < rows.size(); ++i) {
    in.rows[i] = rows[i];
    in.D[i] = static_cast<float>(F + p * rows[i]);
    known[rows[i]] = in.D[i];
  }
  in.eager.assign(R + 1, kInf);
  return in;
}

TEST(GraphPlannerAdapt, CaseAEqualsBruteForce) {
  std::mt19937 rng(11);
  for (int c = 0; c < 200; ++c) {
    SCOPED_TRACE(c);
    // F 10 ms, p 0.15 ms/row: G = 66 rows; gaps of at most 64
    std::map<int32_t, float> known;
    auto in = linear_family({1, 2, 4, 8, 16, 32, 64, 128, 192, 256}, 10.0, 0.15, 256, known);
    in.rho = 0.05f;
    std::vector<uint32_t> counts(257, 0);
    for (int i = 0; i < 40; ++i) counts[1 + rng() % 255] += 1 + rng() % 5;
    std::vector<uint8_t> blocked(257, 0);
    const auto got = detail::choose_add(in, known, counts, blocked);
    ASSERT_FALSE(got.case_b);
    double best = 0.0;
    int32_t bx = 0;
    for (int32_t x = 1; x < 256; ++x) {
      if (!counts[x] || known.count(x)) continue;
      const double s = detail::add_saving_exact(in, known, counts, x);
      if (s > best + 1e-6) { best = s; bx = x; }
    }
    ASSERT_NEAR(got.saving, best, 1e-3 * std::max(1.0, best));
    if (bx) ASSERT_NEAR(detail::add_saving_exact(in, known, counts, got.units), best, 1e-3 * std::max(1.0, best));
  }
}

TEST(GraphPlannerAdapt, CaseBScoresExactly) {
  std::mt19937 rng(5);
  for (int c = 0; c < 100; ++c) {
    SCOPED_TRACE(c);
    // gap (128, 256] wider than G = 66 rows: a split can pay
    std::map<int32_t, float> known;
    auto in = linear_family({1, 2, 4, 8, 16, 32, 64, 128, 256}, 10.0, 0.15, 256, known);
    std::vector<uint32_t> counts(257, 0);
    for (int i = 0; i < 12; ++i) counts[1 + rng() % 255] += 1 + rng() % 9;   // <= 12 candidates
    const auto got = detail::choose_add(in, known, counts, std::vector<uint8_t>(257, 0));
    ASSERT_TRUE(got.case_b);
    double best = 0.0;
    for (int32_t x = 1; x < 256; ++x)
      if (counts[x] && !known.count(x)) best = std::max(best, detail::add_saving_exact(in, known, counts, x));
    ASSERT_NEAR(got.saving, best, 1e-3 * std::max(1.0, best));
    if (got.units) ASSERT_NEAR(detail::add_saving_exact(in, known, counts, got.units), got.saving, 1e-3 * std::max(1.0, best));
  }
}

TEST(GraphPlannerAdapt, AddsAnArrivedSizeOnlyAfterPaddingPaysOneCapture) {
  // batches of 20 rows over 1..32: padding to 32 pays 12 * 0.15 = 1.8 ms a step;
  // one capture is measured at 100 ms, so the 56th step decides
  Rig r({1, 2, 4, 8, 16, 32}, 10.0, 0.15, 0.05, 80.0, 0.0, 64, /*cap_ms=*/100.0);
  int steps = 0;
  StepPlan sp{};
  while (steps < 200) {
    sp = r.step(20, 10.0 + 0.15 * 32 + 20 * 0.05);
    ++steps;
    if (r.p.report().requests) break;
  }
  EXPECT_EQ(steps, 56);
  sp = r.step(20, 15.8);
  EXPECT_EQ(sp.pending, 1);
  auto work = r.p.take_work();
  ASSERT_EQ(work.size(), 1u);
  EXPECT_EQ(work[0].rows, 20);   // the size that arrived, no grid
  EXPECT_EQ(work[0].warm, 1);
  EXPECT_EQ(r.step(20, 15.8).pending, 0);
  const auto w = r.p.room(work[0].id, 1 << 30);
  ASSERT_EQ(w.type, GraphPlanner::Work::Capture);
  const uint32_t v = r.p.version();
  r.p.recording_ready(w.id, true, 100.0, 40.0, 1000, 10.0 + 0.15 * 20, 10.0 + 0.15 * 20 + 1.0);
  EXPECT_EQ(r.p.version(), v + 1);
  EXPECT_EQ(r.cover_rows(r.p.plan(r.fam, 20)), std::vector<int32_t>({20}));
  EXPECT_EQ(r.p.slot_rows(r.fam, w.slot), 20);
}

// ---- 9/10. retire only for room; lifetime ---------------------------------------

TEST(GraphPlannerAdapt, RetiresOnlyWhenACaptureDoesNotFitAndNeverTheTop) {
  Rig r({1, 2, 4, 8, 16, 32}, 10.0, 0.15, 0.05, 80.0, 0.0, 64, 100.0);
  for (int i = 0; i < 60 && !r.p.report().requests; ++i) r.step(20, 15.8);
  for (int i = 0; i < 3; ++i) r.step(4, 10.8);   // 4 is used this interval
  auto work = r.p.take_work();
  ASSERT_EQ(work.size(), 1u);
  // need 1000 bytes (the mean capture), room 500: one unused recording goes
  const auto w = r.p.room(work[0].id, 500);
  ASSERT_EQ(w.type, GraphPlanner::Work::DropThenCapture);
  ASSERT_EQ(w.drops.size(), 1u);
  const int dropped = w.drops[0].second;
  EXPECT_NE(r.p.slot_rows(r.fam, dropped), 32) << "never the largest";
  EXPECT_NE(r.p.slot_rows(r.fam, dropped), 4) << "unused first";
  EXPECT_EQ(w.after_version, r.p.version());
  // from after_version on, no entry names the dropped slot
  for (int u = 1; u <= 64; ++u) {
    const PlanEntry e = r.p.plan(r.fam, u);
    for (int i = 0; i < e.npieces; ++i) ASSERT_NE(e.rec[i], dropped) << u;
    ASSERT_NE(e.rec_up, dropped) << u;
  }
  EXPECT_NE(w.slot, dropped) << "a slot is reused only after recording_dropped";
  r.p.recording_dropped(r.fam, dropped);
  r.p.recording_ready(w.id, true, 100.0, 40.0, 1000, 13.0, 14.0);
  EXPECT_EQ(r.p.report().drops, 1u);
}

// A family that does not adapt cannot drop a recording (V4's verify graphs and
// the generic decode graphs raise in `drop`), so room() never names one, even
// when its recordings are the least used and the largest in bytes. Before the
// fix the drop list led with them, and the runner raised on every later step.
TEST(GraphPlannerAdapt, RoomNeverRetiresARecordingOfAFamilyThatDoesNotAdapt) {
  int vf = -1;
  Rig r({1, 2, 4, 8, 16, 32}, 10.0, 0.15, 0.05, 80.0, 0.0, 64, 100.0, true,
        [&vf](GraphPlanner& g) {
          FamilySpec s;
          s.kind = Kind::Verify;
          s.ctx_limit = 16384;
          s.max_rows = 64;
          s.split_ok = false;
          s.adapt = false;
          vf = g.add_family(s);
          for (int32_t b : {1, 2, 4, 8}) g.add_recording(vf, b, 100.0, 0.0, 5000);
        });
  for (int i = 0; i < 60 && !r.p.report().requests; ++i) r.step(20, 15.8);
  auto work = r.p.take_work();
  ASSERT_EQ(work.size(), 1u);
  ASSERT_EQ(work[0].fam, r.fam);
  // short by 2,500 bytes: the decode family's unused recordings must pay
  const auto w = r.p.room(work[0].id, -1500);
  ASSERT_EQ(w.type, GraphPlanner::Work::DropThenCapture);
  ASSERT_FALSE(w.drops.empty());
  for (const auto& d : w.drops) EXPECT_EQ(d.first, r.fam) << "slot " << int(d.second);
  for (int s = 0; s < 4; ++s) EXPECT_GT(r.p.slot_rows(vf, s), 0) << s;
}

// A family with adapt false (the generic decode graphs) records nothing while serving
// and its executor refuses a drop: the server stopped on that refusal (1x B200, j8
// after the quick set, 2026-11-22). Its recordings are never retire candidates, even
// unused and larger than every other candidate.
struct FixedRig {
  GraphPlanner p;
  int lane = -1, fixed = -1;
  std::vector<int> fixed_slots;
  FixedRig() {
    FamilySpec f;
    f.kind = Kind::Decode;
    f.ctx_limit = 16384;
    f.max_rows = 64;
    f.adapt = false;
    fixed = p.add_family(f);
    for (int32_t r : {1, 2, 4, 8, 64})
      fixed_slots.push_back(p.add_recording(fixed, r, 100.0, 0.0, 1 << 20));   // 1 MiB each
    FamilySpec s;
    s.kind = Kind::Decode;
    s.ctx_limit = 65536;   // the lane: the step's context passes the fixed family's limit
    s.max_rows = 64;
    lane = p.add_family(s);
    const int32_t rows[] = {1, 2, 4, 8, 16, 32};
    for (int32_t r : rows) {
      const int sl = p.add_recording(lane, r, 100.0, 0.0, 1000);
      p.seed(lane, {sl}, 0, 10.0 + 0.15 * r);
      p.seed(lane, {sl}, r, 10.0 + 0.15 * r + 0.05 * r);
    }
    p.seed(lane, {}, 1, 80.0);
    p.seed(lane, {}, 32, 80.0);
    for (int s = 0; s < 5; ++s) p.seed(fixed, {fixed_slots[s]}, 0, 10.0);
    auto e = std::make_unique<FakeEvents>();
    ev = e.get();
    p.set_event_source(std::move(e));
    p.start(false);
  }
  FakeEvents* ev = nullptr;
  void step(int32_t n, double ms, int32_t ctx) {
    std::vector<int32_t> qsl(n + 1), pos(n, ctx - 1);
    for (int i = 0; i <= n; ++i) qsl[i] = i;
    StepPlan sp;
    RowPlan rows[4];
    p.plan_step(n, n, ctx, qsl.data(), pos.data(), sp, rows, 4);
    ev->now = 0.0;
    p.begin(sp.decode_ring, 0);
    ev->now = ms;
    p.end(sp.decode_ring, 0, true, -1);
    p.tick();
  }
};

TEST(GraphPlannerAdapt, NeverRetiresAFamilyThatCannotRecordWhileServing) {
  FixedRig r;
  for (int i = 0; i < 200 && !r.p.report().requests; ++i) r.step(20, 15.8, 30000);
  auto work = r.p.take_work();
  ASSERT_EQ(work.size(), 1u);
  ASSERT_EQ(work[0].fam, r.lane);
  // need 1000 bytes, room 500: the fixed family's four unused 1 MiB recordings would
  // cover it first by the unused-first, largest-first order; only the lane's may go
  const auto w = r.p.room(work[0].id, 500);
  ASSERT_EQ(w.type, GraphPlanner::Work::DropThenCapture);
  ASSERT_FALSE(w.drops.empty());
  for (const auto& d : w.drops) EXPECT_EQ(d.first, r.lane) << "slot " << int(d.second);
}

TEST(GraphPlannerAdapt, RefusesWhenOnlyAFixedFamilyCouldMakeRoom) {
  FixedRig r;
  for (int i = 0; i < 200 && !r.p.report().requests; ++i) r.step(20, 15.8, 30000);
  auto work = r.p.take_work();
  ASSERT_EQ(work.size(), 1u);
  // the lane's droppable recordings hold 5 x 1000 B; the fixed family's 4 MiB do not count
  const auto w = r.p.room(work[0].id, -10000);
  EXPECT_EQ(w.type, GraphPlanner::Work::Refused);
  EXPECT_EQ(r.p.report().drops, 0u);
}

TEST(GraphPlannerAdapt, RefusesWhenEvenEveryDropIsShort) {
  Rig r({8, 16}, 10.0, 0.15, 0.05, 80.0, 0.0, 16, 100.0);
  for (int i = 0; i < 200 && !r.p.report().requests; ++i) r.step(10, 12.9);
  auto work = r.p.take_work();
  ASSERT_EQ(work.size(), 1u);
  const auto w = r.p.room(work[0].id, 0);   // need 1000; only slot 8 may go (1000 B)... room 0
  // dropping the 8 (1000 B) reaches the need, so it is a drop, not a refusal
  EXPECT_EQ(w.type, GraphPlanner::Work::DropThenCapture);
  Rig r2({8, 16}, 10.0, 0.15, 0.05, 80.0, 0.0, 16, 100.0);
  for (int i = 0; i < 200 && !r2.p.report().requests; ++i) r2.step(10, 12.9);
  work = r2.p.take_work();
  ASSERT_EQ(work.size(), 1u);
  const auto w2 = r2.p.room(work[0].id, -5000);
  EXPECT_EQ(w2.type, GraphPlanner::Work::Refused);
  EXPECT_EQ(r2.p.report().refused, 1u);
}

// ---- chunk rows ------------------------------------------------------------------

TEST(GraphPlanner, ChunkRowsTakeTheBucketThatHoldsThePaddedEnd) {
  GraphPlanner p;
  int fam[2];
  const int32_t C[2] = {8192, 16384};
  for (int i = 0; i < 2; ++i) {
    FamilySpec s;
    s.kind = Kind::Chunk;
    s.ctx_limit = C[i];
    s.quantum = 128;
    s.max_rows = 8192;
    s.min_start = 128;
    s.start_align = 128;
    fam[i] = p.add_family(s);
    for (int32_t rows : {2048, 4096}) {
      const int sl = p.add_recording(fam[i], rows, 100.0, 0.0, 1000);
      p.seed(fam[i], {sl}, 0, 27.0 + 0.01 * rows);
      p.seed(fam[i], {sl}, rows, 27.0 + 0.032 * rows);
    }
    p.seed(fam[i], {}, 2048, 100.0 + 0.025 * 2048);
    p.seed(fam[i], {}, 4096, 100.0 + 0.025 * 4096);
  }
  p.start(false);
  // rows: one decode, then chunks at (6016, 1920), (6144, 1920), a prompt (0, 300)
  const int32_t qsl[] = {0, 1, 1921, 3841, 4141};
  std::vector<int32_t> pos(4141, 0);
  pos[0] = 9000;
  pos[1] = 6016;
  pos[1921] = 6144;
  pos[3841] = 0;
  StepPlan sp;
  RowPlan rows[8];
  p.plan_step(1, 4, 9001, qsl, pos.data(), sp, rows, 8);
  ASSERT_EQ(sp.n_row_plans, 3);
  EXPECT_EQ(rows[0].fam, fam[0]);           // 6016 + 2048 = 8064 <= 8192
  EXPECT_EQ(rows[0].kind, 1);
  EXPECT_EQ(rows[1].fam, fam[0]);           // 6144 + 2048 = 8192: still inside 8192
  EXPECT_EQ(rows[2].kind, 0);               // a prompt: phase 2b
  EXPECT_EQ(sp.prefill_route, 0);           // a row is not on a graph
  // a start off the block runs eagerly
  const int32_t qsl2[] = {0, 1900};
  std::vector<int32_t> pos2(1900, 6100);
  p.plan_step(0, 1, 8000, qsl2, pos2.data(), sp, rows, 8);
  EXPECT_EQ(rows[0].kind, 0);
  // 6272 + 2048 = 8320 > 8192: the next bucket up
  std::vector<int32_t> pos3(1900, 6272);
  p.plan_step(0, 1, 8172, qsl2, pos3.data(), sp, rows, 8);
  EXPECT_EQ(rows[0].fam, fam[1]);
  EXPECT_EQ(sp.prefill_route, 1);           // 27 + 2048 * .01 + 1900 * .022 < 100 + 1900 * .025
  EXPECT_EQ(rows[0].route, kCover);
}

// ---- rows that carry drafts (MTP verify rows) beside a chunk -------------------------
//
// Prices as a 1xB200 server logged them on 2026-11-22 for its chunk family
// (a tiny DeepSeek-V4 stand-in, MTP on): D per recording {128: 1.124, 256:
// 1.265, 512: 1.445, 1024: 1.686, 2048: 2.175, 4096: 3.204}, rho 0, eager
// 14.680 ms flat. The step: one later chunk of 485 rows at position 3456 and
// V verify rows of 2 tokens each at mid-block positions.
namespace {
struct DraftRowsRig {
  GraphPlanner p;
  int fam = -1;
  DraftRowsRig() {
    FamilySpec s;
    s.kind = Kind::Chunk;
    s.ctx_limit = 8192;
    s.quantum = 128;
    s.max_rows = 4096;
    s.min_start = 128;
    s.start_align = 1;                         // the fused compressor feed: a chunk may start mid-block
    fam = p.add_family(s);
    const int32_t rows[] = {128, 256, 512, 1024, 2048, 4096};
    const double D[] = {1.124, 1.265, 1.445, 1.686, 2.175, 3.204};
    for (int i = 0; i < 6; ++i) {
      const int sl = p.add_recording(fam, rows[i], 100.0, 0.0, 1000);
      p.seed(fam, {sl}, 0, D[i]);
      p.seed(fam, {sl}, rows[i], D[i]);
    }
    p.seed(fam, {}, 512, 14.680);
    p.seed(fam, {}, 4096, 14.680);
    p.set_event_source(std::make_unique<FakeEvents>());   // a claim needs events
    p.start(false);
  }
  // rows in the assembler's order: V verify rows, then the chunk
  void plan(int V, int32_t num_draft_rows, StepPlan& sp, RowPlan* rows, int cap) {
    std::vector<int32_t> qsl{0};
    std::vector<int32_t> pos;
    for (int i = 0; i < V; ++i) {
      qsl.push_back(qsl.back() + 2);
      pos.push_back(3000 + 37 * i);
      pos.push_back(3001 + 37 * i);
    }
    qsl.push_back(qsl.back() + 485);
    pos.insert(pos.end(), 485, 3456);
    p.plan_step(0, 1 + V, 8192, qsl.data(), pos.data(), sp, rows, cap, num_draft_rows);
  }
};
}  // namespace

// The chunk's road is chosen on the chunk alone: 1.445 ms on its graph against
// 14.680 ms eager, with any number of verify rows in the step.
TEST(GraphPlanner, DraftRowsBesideAChunkLeaveItOnItsGraph) {
  DraftRowsRig r;
  for (int V = 0; V <= 16; ++V) {
    StepPlan sp;
    RowPlan rows[40];
    r.plan(V, /*num_draft_rows=*/V, sp, rows, 40);
    ASSERT_EQ(sp.n_row_plans, 1) << V;         // the chunk; no plan for a verify row
    EXPECT_EQ(rows[0].row, V) << V;
    EXPECT_EQ(rows[0].len, 485) << V;
    EXPECT_EQ(rows[0].kind, 1) << V;
    EXPECT_EQ(rows[0].route, kCover) << V;
    EXPECT_EQ(sp.prefill_route, 1) << V;
    EXPECT_NEAR(sp.prefill_pred_ms, 1.445f, 1e-3f) << V;
    // no sample is claimed for a step with draft rows (as before); alone it is
    EXPECT_EQ(sp.prefill_ring >= 0, V == 0) << V;
    if (sp.prefill_ring >= 0) r.p.discard(sp.prefill_ring);
  }
}

// What the count is for. Told nothing (0 draft rows), the planner takes each
// 2-token row for a chunk and adds one 128-row replay (1.124 ms) per row to the
// graph road: from 12 rows on, 1.445 + 12 x 1.124 = 14.933 ms is above the
// eager 14.680 ms and the real chunk goes eager. This is what served before
// the assembler passed the count. In that run eager chunks took 170.6 s of a
// 225.1 s pass; how much of the MTP-on tok/s gap the fix removes is unmeasured.
TEST(GraphPlanner, UncountedDraftRowsArePricedAsChunkReplays) {
  DraftRowsRig r;
  for (int V : {1, 11, 12, 15}) {
    StepPlan sp;
    RowPlan rows[40];
    r.plan(V, /*num_draft_rows=*/0, sp, rows, 40);
    EXPECT_EQ(sp.n_row_plans, 1 + V) << V;
    EXPECT_EQ(sp.prefill_route, V < 12 ? 1 : 0) << V;
    EXPECT_EQ(rows[V].route, V < 12 ? kCover : kEager) << V;   // the chunk, last
    if (V < 12) EXPECT_NEAR(sp.prefill_pred_ms, 1.445f + V * 1.124f, 1e-2f) << V;
  }
}

// A count past the rows left is cut to them; a negative one is 0.
TEST(GraphPlanner, DraftRowCountIsCutToTheRowsOfTheStep) {
  DraftRowsRig r;
  StepPlan sp;
  RowPlan rows[40];
  r.plan(3, /*num_draft_rows=*/99, sp, rows, 40);
  EXPECT_EQ(sp.n_row_plans, 0);                // every row past the decodes is skipped
  r.plan(3, /*num_draft_rows=*/-5, sp, rows, 40);
  EXPECT_EQ(sp.n_row_plans, 4);
}

// A draft row's position does not choose the step's eager price. The chunk
// (3456 + 485 = 3941) fits a 4,096-context family whose eager forward costs
// 14.680 ms; a verify row at position 6000 would reach a wider family, here
// one priced at 0.5 ms eager. Counted in the step's totals, that row would move
// the eager road to the wider family and send the chunk eager.
TEST(GraphPlanner, DraftRowsDoNotChooseTheEagerFamily) {
  GraphPlanner p;
  FamilySpec s;
  s.kind = Kind::Chunk;
  s.ctx_limit = 4096;
  s.quantum = 128;
  s.max_rows = 4096;
  s.min_start = 128;
  s.start_align = 1;
  const int narrow = p.add_family(s);
  const int sl = p.add_recording(narrow, 512, 100.0, 0.0, 1000);
  p.seed(narrow, {sl}, 0, 1.445);
  p.seed(narrow, {sl}, 512, 1.445);
  p.seed(narrow, {}, 512, 14.680);
  p.seed(narrow, {}, 4096, 14.680);
  s.ctx_limit = 8192;
  const int wide = p.add_family(s);
  p.seed(wide, {}, 512, 0.5);
  p.seed(wide, {}, 4096, 0.5);
  p.start(false);
  // a verify row (2 tokens at 6000), then the chunk
  std::vector<int32_t> qsl = {0, 2, 487};
  std::vector<int32_t> pos = {6000, 6001};
  pos.insert(pos.end(), 485, 3456);
  StepPlan sp;
  RowPlan rows[4];
  p.plan_step(0, 2, 6002, qsl.data(), pos.data(), sp, rows, 4, /*num_draft_rows=*/1);
  ASSERT_EQ(sp.n_row_plans, 1);
  EXPECT_EQ(rows[0].fam, narrow);
  EXPECT_EQ(sp.prefill_route, 1);
  EXPECT_NEAR(sp.prefill_pred_ms, 1.445f, 1e-3f);
  EXPECT_EQ(rows[0].route, kCover);
  EXPECT_NE(narrow, wide);
}

// ---- the verify part ------------------------------------------------------------------

namespace {
// A Verify family as `_VerifyGraphs.register` declares one: one unit per verify
// row, one recording per step, no new sizes while serving, and no eager seeds
// (a verify step never runs eager under a plan). Recordings seeded as the V4
// load seeds them: one all-dummy replay (D_b) and one real-looking (+ b rho).
struct VerifyRig {
  GraphPlanner p;
  FakeEvents* ev = nullptr;
  std::vector<int> fam;
  std::map<int, std::vector<int>> slot;
  explicit VerifyRig(std::vector<int32_t> limits = {16384},
                     std::vector<int32_t> rows = {1, 2, 4, 8, 16}, double F = 10.0,
                     double pp = 0.15, double rho = 0.05) {
    for (int32_t lim : limits) {
      const int f = add(p, lim);
      fam.push_back(f);
      for (int32_t r : rows) {
        const int sl = p.add_recording(f, r, 100.0, 0.0, 1000);
        slot[f].push_back(sl);
        p.seed(f, {sl}, 0, F + pp * r);
        p.seed(f, {sl}, r, F + pp * r + rho * r);
      }
    }
    auto e = std::make_unique<FakeEvents>();
    ev = e.get();
    p.set_event_source(std::move(e));
  }
  static int add(GraphPlanner& g, int32_t limit) {
    FamilySpec s;
    s.kind = Kind::Verify;
    s.ctx_limit = limit;
    s.max_rows = 64;
    s.split_ok = false;
    s.adapt = false;
    return g.add_family(s);
  }
  // A step of nv verify rows (2 tokens each) at context ctx, nothing else.
  StepPlan plan(int32_t nv, int32_t ctx = 9000) {
    std::vector<int32_t> qsl{0}, pos;
    for (int i = 0; i < nv; ++i) {
      qsl.push_back(qsl.back() + 2);
      pos.push_back(ctx - 2);
      pos.push_back(ctx - 1);
    }
    StepPlan sp;
    RowPlan rows[4];
    p.plan_step(0, nv, ctx, qsl.data(), pos.data(), sp, rows, 4, nv);
    return sp;
  }
  // The same step, its verify part timed at `ms`.
  StepPlan step(int32_t nv, double ms, bool clean = true) {
    StepPlan sp = plan(nv);
    ev->now = 0.0;
    p.begin(sp.verify_ring, 0);
    ev->now = ms;
    p.end(sp.verify_ring, 0, clean, -1);
    p.tick();
    return sp;
  }
};
}  // namespace

// V4 with MTP: up to 9 verify families beside 14 decode and chunk families.
// 64 fit, and every one is found by family_for; the 65th is refused.
TEST(GraphPlannerVerify, SixtyFourFamiliesFit) {
  GraphPlanner p;
  FamilySpec s;
  s.max_rows = 4;
  for (int i = 0; i < kMaxFamilies; ++i) {
    s.kind = i % 2 ? Kind::Verify : Kind::Decode;
    s.ctx_limit = 1000 + i;
    p.add_family(s);
  }
  EXPECT_THROW(p.add_family(s), std::length_error);
  p.start(false);
  EXPECT_EQ(kMaxFamilies, 64);
  EXPECT_EQ(p.family_for(Kind::Verify, 1000 + kMaxFamilies - 1), kMaxFamilies - 1);
  EXPECT_EQ(p.family_for(Kind::Decode, 1000 + kMaxFamilies - 2), kMaxFamilies - 2);
}

TEST(GraphPlannerVerify, ClearPlansNothing) {
  StepPlan sp;
  std::memset(&sp, 0x5A, sizeof sp);
  clear(sp);
  EXPECT_EQ(sp.version, 0u);
  EXPECT_EQ(sp.flags, 0);
  EXPECT_EQ(sp.decode_fam, kNone);
  EXPECT_EQ(sp.prefill_fam, kNone);
  EXPECT_EQ(sp.verify_fam, kNone);
  EXPECT_EQ(sp.decode_ring, -1);
  EXPECT_EQ(sp.prefill_ring, -1);
  EXPECT_EQ(sp.verify_ring, -1);
  EXPECT_EQ(sp.verify_n, 0);
  EXPECT_EQ(sp.verify_rec_up, kNone);
  for (uint8_t r : sp.verify_rec) EXPECT_EQ(r, kNone);
}

// The verify rows get their own family's entry: one replay of the smallest
// recording that holds them, priced D_8 + 5 rho, with a ring slot.
TEST(GraphPlannerVerify, VerifyRowsGetTheirFamilysRecordingAndASample) {
  VerifyRig r;
  r.p.start(false);
  const StepPlan sp = r.plan(5);
  EXPECT_EQ(sp.version, 1u);
  EXPECT_EQ(sp.verify_fam, r.fam[0]);
  EXPECT_EQ(sp.verify_n, 5);
  EXPECT_EQ(sp.verify_route, kCover);
  ASSERT_EQ(sp.verify_npieces, 1);
  EXPECT_EQ(r.p.slot_rows(r.fam[0], sp.verify_rec[0]), 8);
  EXPECT_NEAR(sp.verify_pred_ms, 10.0 + 0.15 * 8 + 0.05 * 5, 1e-3);
  EXPECT_GE(sp.verify_ring, 0);
  EXPECT_EQ(sp.decode_fam, kNone);
  EXPECT_EQ(sp.n_row_plans, 0);
  EXPECT_FALSE(sp.flags & 8);
  r.p.discard(sp.verify_ring);
}

TEST(GraphPlannerVerify, NoVerifyFamilyMeansNoVerifyPart) {
  VerifyRig r({}, {});
  FamilySpec s;
  s.ctx_limit = 16384;
  s.max_rows = 64;
  r.p.add_family(s);                         // a decode family only
  r.p.start(false);
  const StepPlan sp = r.plan(5);
  EXPECT_EQ(sp.version, 1u);
  EXPECT_EQ(sp.verify_fam, kNone);
  EXPECT_EQ(sp.verify_ring, -1);
}

// The narrowest Verify family that holds the step's context; none past all.
TEST(GraphPlannerVerify, TheFamilyFollowsTheContext) {
  VerifyRig r({2047, 8192});
  r.p.start(false);
  EXPECT_EQ(r.plan(3, 2000).verify_fam, r.fam[0]);
  EXPECT_EQ(r.plan(3, 3000).verify_fam, r.fam[1]);
  const StepPlan past = r.plan(3, 9000);
  EXPECT_EQ(past.verify_fam, kNone);
  EXPECT_EQ(past.verify_ring, -1);
  // more verify rows than the family's units: no part
  const StepPlan wide = r.plan(65, 3000);
  EXPECT_EQ(wide.verify_fam, kNone);
}

// split_ok false: every entry of the family is one replay.
TEST(GraphPlannerVerify, OneRecordingPerStep) {
  VerifyRig r;
  r.p.start(false);
  for (int32_t u = 1; u <= 16; ++u) {
    const PlanEntry e = r.p.plan(r.fam[0], u);
    EXPECT_EQ(e.npieces, 1) << u;
    EXPECT_EQ(e.route, kCover) << u;
  }
}

// With no eager price the entry is always a replay. Its `alt` is kEager, but an
// unpriced eager forward is never "cheaper", so no run of dear samples fires
// an explore and no verify step goes eager.
TEST(GraphPlannerVerify, NoEagerPriceMeansNoEagerVerifyStep) {
  VerifyRig r;
  r.p.start(false);
  const PlanEntry e = r.p.plan(r.fam[0], 5);
  EXPECT_EQ(e.route, kCover);
  EXPECT_EQ(e.alt, kEager);
  for (int i = 0; i < 24; ++i) {
    const StepPlan sp = r.step(5, 25.0);      // 2x its 11.45 ms price, inside the band
    EXPECT_EQ(sp.verify_route, kCover) << i;
    EXPECT_FALSE(sp.flags & 8) << i;
  }
  EXPECT_EQ(r.p.report().explores, 0u);
  EXPECT_TRUE(r.p.report().dearer.empty());
  EXPECT_EQ(r.p.costs(r.fam[0]).n_floor, 0);
  EXPECT_EQ(r.p.costs(r.fam[0]).n_line, 0);
}

// A timed verify part is a sample of its family; one the runner marks not
// clean (the two-stream split) goes to the route log only.
TEST(GraphPlannerVerify, ACleanVerifySampleEntersTheFitAndABesideOneDoesNot) {
  VerifyRig r;
  r.p.start(false);
  const int64_t n0 = r.p.costs(r.fam[0]).n_graph;
  r.step(5, 11.45, /*clean=*/false);
  EXPECT_EQ(r.p.costs(r.fam[0]).n_graph, n0);
  r.step(5, 11.45);
  EXPECT_EQ(r.p.costs(r.fam[0]).n_graph, n0 + 1);
  const auto rep = r.p.report();
  int seen = 0;
  for (const auto& rs : rep.routes)
    if (rs.fam == r.fam[0] && rs.route == kCover) seen += static_cast<int>(rs.n);
  EXPECT_EQ(seen, 2);
}

// The no-lock-in rule on a verify family, where the alternative is a graph: the
// seeds price the 16-row recording below the 8 (D 12 against 20), so 5 rows
// replay the 16 and the padded 8 is the alternative. Dearer twice in a row, the
// next step runs the 8 once and says so in bit3. The step also carries one
// 1-token decode row, whose part assigns `flags`: bit3 must survive it.
TEST(GraphPlannerVerify, AnExploreFlipsTheVerifyRouteAndSetsItsBit) {
  GraphPlanner p;
  FamilySpec ds;
  ds.ctx_limit = 16384;
  ds.max_rows = 8;
  const int df = p.add_family(ds);
  const int d1 = p.add_recording(df, 1, 100.0, 0.0, 1000);
  p.seed(df, {d1}, 0, 5.0);
  const int f = VerifyRig::add(p, 16384);
  const int s8 = p.add_recording(f, 8, 100.0, 0.0, 1000);
  const int s16 = p.add_recording(f, 16, 100.0, 0.0, 1000);
  p.seed(f, {s8}, 0, 20.0);
  p.seed(f, {s8}, 8, 20.4);
  p.seed(f, {s16}, 0, 12.0);
  p.seed(f, {s16}, 16, 12.8);
  auto ev = std::make_unique<FakeEvents>();
  FakeEvents* E = ev.get();
  p.set_event_source(std::move(ev));
  p.start(false);
  auto step = [&](double ms) {
    // one 1-token decode row, then 5 verify rows of 2 tokens
    std::vector<int32_t> qsl{0, 1, 3, 5, 7, 9, 11}, pos(11, 100);
    StepPlan sp;
    RowPlan rows[2];
    p.plan_step(1, 6, 102, qsl.data(), pos.data(), sp, rows, 2, 5);
    EXPECT_EQ(sp.decode_fam, df);
    p.discard(sp.decode_ring);
    E->now = 0.0;
    p.begin(sp.verify_ring, 0);
    E->now = ms;
    p.end(sp.verify_ring, 0, true, -1);
    p.tick();
    return sp;
  };
  StepPlan sp = step(12.0);
  ASSERT_EQ(p.slot_rows(f, sp.verify_rec[0]), 16);
  ASSERT_EQ(p.slot_rows(f, sp.verify_rec_up), 8);
  step(24.0);                                 // dearer than the padded 8 (~20.25 ms)
  step(24.0);
  sp = step(12.0);
  EXPECT_TRUE(sp.flags & 8);
  EXPECT_EQ(sp.verify_route, kRecUp);
  EXPECT_EQ(p.report().explores, 1u);
}

// Adding a verify family changes nothing about a chunk beside verify rows.
TEST(GraphPlannerVerify, AVerifyFamilyLeavesTheChunkPlanAlone) {
  StepPlan a, b;
  RowPlan ra[8], rb[8];
  DraftRowsRig plain;
  plain.plan(3, 3, a, ra, 8);
  // the same chunk family plus a Verify family, built the same way
  GraphPlanner p;
  FamilySpec s;
  s.kind = Kind::Chunk;
  s.ctx_limit = 8192;
  s.quantum = 128;
  s.max_rows = 4096;
  s.min_start = 128;
  s.start_align = 1;
  const int cf = p.add_family(s);
  const int32_t rows[] = {128, 256, 512, 1024, 2048, 4096};
  const double D[] = {1.124, 1.265, 1.445, 1.686, 2.175, 3.204};
  for (int i = 0; i < 6; ++i) {
    const int sl = p.add_recording(cf, rows[i], 100.0, 0.0, 1000);
    p.seed(cf, {sl}, 0, D[i]);
    p.seed(cf, {sl}, rows[i], D[i]);
  }
  p.seed(cf, {}, 512, 14.680);
  p.seed(cf, {}, 4096, 14.680);
  const int vf = VerifyRig::add(p, 8192);
  const int vs = p.add_recording(vf, 4, 100.0, 0.0, 1000);
  p.seed(vf, {vs}, 0, 5.0);
  p.set_event_source(std::make_unique<FakeEvents>());
  p.start(false);
  std::vector<int32_t> qsl{0, 2, 4, 6, 491};
  std::vector<int32_t> pos;
  for (int i = 0; i < 3; ++i) {
    pos.push_back(3000 + 37 * i);
    pos.push_back(3001 + 37 * i);
  }
  pos.insert(pos.end(), 485, 3456);
  p.plan_step(0, 4, 8192, qsl.data(), pos.data(), b, rb, 8, 3);
  EXPECT_EQ(b.verify_fam, vf);
  ASSERT_EQ(a.n_row_plans, b.n_row_plans);
  EXPECT_EQ(a.prefill_route, b.prefill_route);
  EXPECT_FLOAT_EQ(a.prefill_pred_ms, b.prefill_pred_ms);
  EXPECT_EQ(a.prefill_ring, b.prefill_ring);
  EXPECT_EQ(ra[0].row, rb[0].row);
  EXPECT_EQ(ra[0].route, rb[0].route);
  EXPECT_EQ(0, std::memcmp(&ra[0].e, &rb[0].e, sizeof ra[0].e));
}

TEST(GraphPlannerVerify, NotStartedAndConvoyPlansCarryNoVerifyPart) {
  VerifyRig r;
  StepPlan sp = r.plan(5);                    // not started
  EXPECT_EQ(sp.version, 0u);
  EXPECT_EQ(sp.verify_fam, kNone);
  EXPECT_EQ(sp.verify_ring, -1);
  r.p.start(false);
  std::memset(&sp, 0, sizeof sp);
  r.p.convoy_plan(9000, 8, ConvoyPieces{}, sp);
  EXPECT_EQ(sp.verify_fam, kNone);
  EXPECT_EQ(sp.verify_ring, -1);
}

// ---- 11. the seqlock under republish --------------------------------------------

TEST(GraphPlannerThreads, LookupsNeverSeeATornEntry) {
  GraphPlanner p;
  FamilySpec s;
  s.max_rows = 256;
  const int fam = p.add_family(s);
  std::vector<int32_t> rows = {1, 2, 4, 8, 16, 32, 64, 128, 256};
  for (int32_t r : rows) p.add_recording(fam, r, 100.0, 0.0, 1000);
  p.start(false);
  BuildInput in;
  in.units = 256;
  in.rows.assign(kMaxSlots, 0);
  in.D.assign(kMaxSlots, 0.f);
  for (size_t i = 0; i < rows.size(); ++i) {
    in.rows[i] = rows[i];
    in.D[i] = 1.f + 0.5f * rows[i];        // A: every row dear, tight covers
  }
  in.eager.assign(257, kInf);
  std::vector<PlanEntry> A, B;
  detail::build_entries(in, A);
  for (size_t i = 0; i < rows.size(); ++i) in.D[i] = 50.f + 0.001f * rows[i];   // B: one padded replay
  detail::build_entries(in, B);
  GraphPlannerPeer::set_plan_and_publish(p, fam, A);
  std::atomic<bool> stop{false};
  std::thread writer([&] {
    while (!stop.load()) {
      GraphPlannerPeer::set_plan_and_publish(p, fam, A);
      GraphPlannerPeer::set_plan_and_publish(p, fam, B);
    }
  });
  std::vector<int32_t> qsl(257), pos(256, 100);
  for (int i = 0; i <= 256; ++i) qsl[i] = i;
  StepPlan sp;
  RowPlan rp[1];
  int64_t reads = 0;
  for (int i = 0; i < 3000000; ++i) {
    const int32_t n = 1 + i % 256;
    p.plan_step(n, n, 100, qsl.data(), pos.data(), sp, rp, 1);
    ASSERT_TRUE(std::memcmp(&sp.decode, &A[n], 16) == 0 || std::memcmp(&sp.decode, &B[n], 16) == 0)
        << "torn entry at n=" << n;
    ++reads;
  }
  stop.store(true);
  writer.join();
  EXPECT_GT(p.version(), 2u);
  EXPECT_EQ(reads, 3000000);
}

// ---- 12. microbenchmarks (printed; loose bounds) ------------------------------

TEST(GraphPlannerBench, LookupAndRebuildCost) {
  Rig r({1, 2, 4, 8, 16, 32, 64, 128, 192, 256}, 10.0, 0.15, 0.05, 80.0, 0.0, 256, 100.0,
        /*events=*/false);
  std::vector<int32_t> qsl(257), pos(256, 9000);
  for (int i = 0; i <= 256; ++i) qsl[i] = i;
  StepPlan sp;
  RowPlan rp[40];
  const int N = 200000;
  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < N; ++i) r.p.plan_step(1 + i % 256, 1 + i % 256, 9000, qsl.data(), pos.data(), sp, rp, 40);
  const double decode_ns =
      std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / N;
  // 32 multi-token rows (no chunk family: every row eager) + 64 decodes
  std::vector<int32_t> q2(97), p2(64 + 32 * 100, 5000);
  for (int i = 0; i <= 64; ++i) q2[i] = i;
  for (int i = 65; i <= 96; ++i) q2[i] = q2[i - 1] + 100;
  t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < N; ++i) r.p.plan_step(64, 96, 9000, q2.data(), p2.data(), sp, rp, 40);
  const double multi_ns =
      std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / N;
  // a rebuild of the family (R = 256, 10 recordings) and a decision
  std::map<int32_t, float> known;
  auto in = linear_family({1, 2, 4, 8, 16, 32, 64, 128, 256}, 10.0, 0.15, 256, known);
  std::vector<PlanEntry> out;
  t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < 200; ++i) detail::build_entries(in, out);
  const double rebuild_us =
      std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 200;
  std::vector<uint32_t> counts(257, 0);
  for (int u = 1; u < 256; u += 3) counts[u] = 1 + u % 7;
  t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < 200; ++i) detail::choose_add(in, known, counts, std::vector<uint8_t>(257, 0));
  const double decide_us =
      std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 200;
  std::printf("[graph planner] decode plan_step %.0f ns; 64 decodes + 32 multi-token rows %.0f ns; "
              "rebuild R=256 K=9 %.1f us; decision (case B) %.1f us\n",
              decode_ns, multi_ns, rebuild_us, decide_us);
  EXPECT_LT(decode_ns, 2000.0);
  EXPECT_LT(multi_ns, 10000.0);
}

// ---- 13. the sample ring ------------------------------------------------------

TEST(GraphPlanner, AFullRingLeavesStepsUntimedAndNeverBlocks) {
  Rig r({1, 2, 4, 8});
  std::vector<int32_t> qsl = {0, 1, 2, 3, 4, 5}, pos(5, 100);
  StepPlan sp;
  RowPlan rp[1];
  std::vector<int> rings;
  for (int i = 0; i < kRing; ++i) {
    r.p.plan_step(5, 5, 9000, qsl.data(), pos.data(), sp, rp, 1);
    ASSERT_GE(sp.decode_ring, 0);
    rings.push_back(sp.decode_ring);
  }
  r.p.plan_step(5, 5, 9000, qsl.data(), pos.data(), sp, rp, 1);
  EXPECT_EQ(sp.decode_ring, -1);
  EXPECT_EQ(r.p.report().ring_full, 1u);
  // marked slots come back in order once the planner reads them
  for (int k : rings) {
    r.p.begin(k, 0);
    r.p.end(k, 0, true, -1);
  }
  r.p.tick();
  r.p.plan_step(5, 5, 9000, qsl.data(), pos.data(), sp, rp, 1);
  EXPECT_GE(sp.decode_ring, 0);
  r.p.discard(sp.decode_ring);
  EXPECT_EQ(r.p.report().samples, static_cast<uint64_t>(kRing));
}

#ifndef TND_PLANNER_ONLY
// The plan rides on every assembled batch (plan_step inside assemble).
TEST(GraphPlanner, TheAssemblerAttachesThePlanToTheBatch) {
  BlockManager bm(256, 16, 64, false);
  SchedulerCore sched(bm, 2048, 64, 16, false);
  BatchAssembler asm_(64, 128, 2048, 16);
  GraphPlanner p;
  FamilySpec s;
  s.max_rows = 64;
  s.ctx_limit = 100000;
  const int fam = p.add_family(s);
  for (int32_t r : {1, 2, 4, 8}) p.add_recording(fam, r, 100.0, 0.0, 1000);
  p.start(false);
  std::vector<int32_t> toks = {1, 2, 3, 4, 5};
  for (uint64_t id = 1; id <= 3; ++id) sched.add_request(id, toks.data(), 5, 8);
  // step 1 prefills (no plan for the prompts: phase 2b), step 2 decodes 3 rows
  auto b1 = asm_.assemble(sched.schedule(), bm, sched);
  ASSERT_NE(b1.plan, nullptr);
  EXPECT_EQ(b1.plan->version, 0u) << "no planner attached yet";
  EXPECT_EQ(b1.plan->verify_fam, kNone);
  EXPECT_EQ(b1.plan->verify_ring, -1);
  asm_.set_graph_planner(&p);
  const uint64_t ids[] = {b1.req_ids[0], b1.req_ids[1], b1.req_ids[2]};
  const int32_t out[] = {7, 7, 7};
  const bool fin[] = {false, false, false};
  sched.update_from_output(ModelOutput{3, ids, nullptr, out, fin});
  auto b2 = asm_.assemble(sched.schedule(), bm, sched);
  ASSERT_EQ(b2.num_decodes, 3);
  EXPECT_EQ(b2.plan->version, 1u);
  EXPECT_EQ(b2.plan->decode_fam, fam);
  EXPECT_EQ(b2.plan->decode_n, 3);
  EXPECT_EQ(b2.plan->decode.npieces, 1);
  EXPECT_EQ(p.slot_rows(fam, b2.plan->decode.rec[0]), 4);   // unpriced: one replay, least padding
  EXPECT_EQ(b2.plan->n_row_plans, 0);
}
#endif

TEST(GraphPlanner, NoPlannerStartedMeansVersionZero) {
  GraphPlanner p;
  FamilySpec s;
  p.add_family(s);
  StepPlan sp;
  RowPlan rp[1];
  const int32_t qsl[] = {0, 1};
  const int32_t pos[] = {3};
  p.plan_step(1, 1, 4, qsl, pos, sp, rp, 1);
  EXPECT_EQ(sp.version, 0u);
  EXPECT_EQ(sp.decode_fam, kNone);
}

// ---- load-time captures --------------------------------------------------------------

// A decode family declared at load with no recording; recordings come through
// want / load_next / recording_ready, priced as the Rig's: D_b = 10 + 0.15 b, rho 0.05.
struct LoadRig {
  GraphPlanner p;
  FakeEvents* ev = nullptr;
  int fam = -1;
  explicit LoadRig(int32_t max_rows = 8, double E0 = 80.0) {
    FamilySpec s;
    s.kind = Kind::Decode;
    s.ctx_limit = 16384;
    s.max_rows = max_rows;
    fam = p.add_family(s);
    if (E0 >= 0) {
      p.seed(fam, {}, 1, E0);
      p.seed(fam, {}, max_rows, E0);
    }
    auto e = std::make_unique<FakeEvents>();
    ev = e.get();
    p.set_event_source(std::move(e));
  }
  // The next load-time capture within `room` (type Refused with rows 0: none);
  // refusals appended to `refused`.
  GraphPlanner::Work next(int64_t room, std::vector<int32_t>* refused = nullptr) {
    GraphPlanner::Work cap;
    cap.type = GraphPlanner::Work::Refused;
    for (auto& w : p.load_next(fam, room)) {
      if (w.type == GraphPlanner::Work::Capture) cap = w;
      else if (refused) refused->push_back(w.rows);
    }
    return cap;
  }
  void ready(const GraphPlanner::Work& w, bool ok, int64_t bytes = 100) {
    const double D = 10.0 + 0.15 * w.rows;
    p.recording_ready(w.id, ok, 100.0, 40.0, bytes, ok ? D : 0.0, ok ? D + 0.05 * w.rows : 0.0);
  }
  StepPlan step(int32_t n, double ms) {
    std::vector<int32_t> qsl(n + 1), pos(n, 8999);
    for (int i = 0; i <= n; ++i) qsl[i] = i;
    StepPlan sp;
    RowPlan rows[4];
    p.plan_step(n, n, 9000, qsl.data(), pos.data(), sp, rows, 4);
    ev->now = 0.0;
    p.begin(sp.decode_ring, 0);
    ev->now = ms;
    p.end(sp.decode_ring, 0, true, -1);
    p.tick();
    return sp;
  }
  std::vector<int32_t> cover_rows(const PlanEntry& e) {
    std::vector<int32_t> r;
    for (int i = 0; i < e.npieces; ++i) r.push_back(p.slot_rows(fam, e.rec[i]));
    return r;
  }
};

TEST(GraphPlannerLoad, TheRoomBuysTheSizesThatSaveTheMostNotTheLargestFirst) {
  LoadRig r;
  r.p.want(r.fam, 8, 500);
  r.p.want(r.fam, 4, 100);
  r.p.want(r.fam, 2, 100);
  r.p.want(r.fam, 1, 100);
  std::vector<int32_t> refused;
  // 300 B of room: the 8 needs 500 and is refused without an attempt; of the
  // rest the 4 saves the most (it covers 1..8 alone: padded, or 4 + 4)
  auto w = r.next(300, &refused);
  ASSERT_EQ(w.type, GraphPlanner::Work::Capture);
  EXPECT_EQ(w.rows, 4);
  EXPECT_EQ(w.warm, 0);
  EXPECT_EQ(refused, std::vector<int32_t>({8}));
  EXPECT_TRUE(r.p.load_next(r.fam, 1 << 20).empty()) << "one request in flight per family";
  r.ready(w, true);
  w = r.next(200, &refused);
  ASSERT_EQ(w.type, GraphPlanner::Work::Capture);
  EXPECT_EQ(w.rows, 2);
  EXPECT_EQ(w.warm, 1);
  r.ready(w, true);
  w = r.next(50, &refused);                       // the 1 needs 100
  EXPECT_NE(w.type, GraphPlanner::Work::Capture);
  EXPECT_EQ(refused, std::vector<int32_t>({8, 1}));
  EXPECT_TRUE(r.p.load_next(r.fam, 1 << 20).empty()) << "every want answered";
  r.p.start(false);
  EXPECT_EQ(r.p.report().refused, 2u);
  // every row count replays: 8 as 4 + 4, 3 as one padded 4, 1 as one padded 2
  EXPECT_EQ(r.p.plan(r.fam, 8).route, kCover);
  EXPECT_EQ(r.cover_rows(r.p.plan(r.fam, 8)), std::vector<int32_t>({4, 4}));
  EXPECT_EQ(r.cover_rows(r.p.plan(r.fam, 3)), std::vector<int32_t>({4}));
  EXPECT_EQ(r.cover_rows(r.p.plan(r.fam, 1)), std::vector<int32_t>({2}));
}

TEST(GraphPlannerLoad, AFailedLoadCaptureBlocksOnlyItsSize) {
  LoadRig r;
  for (int32_t b : {4, 2, 1}) r.p.want(r.fam, b, 100);
  auto w = r.next(1 << 20);
  ASSERT_EQ(w.rows, 4);
  r.ready(w, true);
  w = r.next(1 << 20);
  ASSERT_EQ(w.rows, 2);
  r.ready(w, false);                              // the capture raised
  w = r.next(1 << 20);
  ASSERT_EQ(w.rows, 1);
  r.ready(w, true);
  r.p.start(false);
  // the failed size is served by the others, not eager
  const PlanEntry e2 = r.p.plan(r.fam, 2);
  EXPECT_EQ(e2.route, kCover);
  EXPECT_EQ(r.cover_rows(e2), std::vector<int32_t>({4}));
  // padding 2 rows to 4 pays 0.3 ms a step; a capture is 100 ms. Far more than
  // enough steps: the 2 is never asked for again
  const uint64_t loads = r.p.report().requests;
  for (int i = 0; i < 2000; ++i) r.step(2, 10.6 + 0.1);
  EXPECT_EQ(r.p.report().requests, loads);
  // ... while another size that arrives still is
  for (int i = 0; i < 4000 && r.p.report().requests == loads; ++i) r.step(3, 10.6 + 0.15);
  auto work = r.p.take_work();
  ASSERT_EQ(work.size(), 1u);
  EXPECT_EQ(work[0].rows, 3);
}

TEST(GraphPlannerLoad, ASizeRefusedForRoomIsAskedForAgainWhileServing) {
  LoadRig r;
  r.p.want(r.fam, 8, 1000);
  r.p.want(r.fam, 2, 10);
  std::vector<int32_t> refused;
  auto w = r.next(100, &refused);
  ASSERT_EQ(w.rows, 2);
  EXPECT_EQ(refused, std::vector<int32_t>({8}));
  r.ready(w, true, 10);
  r.p.start(false);
  // 8 rows replay as 2 + 2 + 2 + 2; the 8 is above the largest recording, so
  // choose_add alone never scores it. The refused want is.
  EXPECT_EQ(r.cover_rows(r.p.plan(r.fam, 8)), std::vector<int32_t>({2, 2, 2, 2}));
  ASSERT_EQ(r.p.report().requests, 1u);           // the load's capture of the 2
  for (int i = 0; i < 100 && r.p.report().requests == 1; ++i) r.step(8, 4 * 10.3 + 0.4);
  auto work = r.p.take_work();
  ASSERT_EQ(work.size(), 1u);
  EXPECT_EQ(work[0].rows, 8);
  EXPECT_EQ(work[0].need_bytes, 1000) << "the want's own bytes, not the family mean (10)";
  // room has appeared: the capture goes ahead through the serving protocol
  const auto c = r.p.room(work[0].id, 4096);
  ASSERT_EQ(c.type, GraphPlanner::Work::Capture);
  r.p.recording_ready(c.id, true, 100.0, 40.0, 1000, 11.2, 11.6);
  EXPECT_EQ(r.cover_rows(r.p.plan(r.fam, 8)), std::vector<int32_t>({8}));
}

TEST(GraphPlannerLoad, AnOutOfMemoryLoadCaptureIsARoomRefusalNotAFailedSize) {
  LoadRig r;
  r.p.want(r.fam, 8, 0);                          // need unknown: tried, and it runs out of memory
  r.p.want(r.fam, 2, 10);
  auto w = r.next(1 << 20);
  ASSERT_EQ(w.rows, 8);
  r.ready(w, false, -1);                          // bytes < 0: out of memory at capture
  w = r.next(1 << 20);
  ASSERT_EQ(w.rows, 2);
  r.ready(w, true, 10);
  EXPECT_EQ(r.next(1 << 20).rows, 0) << "the 8 is not tried twice at load";
  EXPECT_EQ(r.p.report().refused, 1u);
  r.p.start(false);
  EXPECT_EQ(r.cover_rows(r.p.plan(r.fam, 8)), std::vector<int32_t>({2, 2, 2, 2}));
  // unlike a size whose capture raised (AFailedLoadCaptureBlocksOnlyItsSize), the 8
  // is asked for again once traffic pays for it
  const uint64_t loads = r.p.report().requests;
  for (int i = 0; i < 100 && r.p.report().requests == loads; ++i) r.step(8, 4 * 10.3 + 0.4);
  auto work = r.p.take_work();
  ASSERT_EQ(work.size(), 1u);
  EXPECT_EQ(work[0].rows, 8);
}

TEST(GraphPlannerLoad, AFamilyWithNoRecordingAsksForItsRefusedWant) {
  LoadRig r(8, 80.0);
  // a second family that captured (the mean capture cost the ski rental reads)
  FamilySpec other;
  other.kind = Kind::Chunk;
  other.max_rows = 8;
  const int f2 = r.p.add_family(other);
  r.p.add_recording(f2, 8, 100.0, 0.0, 10);
  r.p.want(r.fam, 4, 1000);
  std::vector<int32_t> refused;
  EXPECT_NE(r.next(0, &refused).type, GraphPlanner::Work::Capture);
  EXPECT_EQ(refused, std::vector<int32_t>({4}));
  r.p.start(false);
  EXPECT_EQ(r.p.plan(r.fam, 4).route, kEager);    // truly no recording: eager
  for (int i = 0; i < 10 && !r.p.report().requests; ++i) r.step(4, 80.0);
  auto work = r.p.take_work();
  ASSERT_EQ(work.size(), 1u);
  EXPECT_EQ(work[0].fam, r.fam);
  EXPECT_EQ(work[0].rows, 4);
  EXPECT_EQ(work[0].warm, 0);
}


// ---- the worth rule ------------------------------------------------------------------

// Every want is weighed smallest first; one whose predicted replay is not cheaper
// than eager (or the cover of the smaller sizes) is not handed out at load.
TEST(GraphPlannerWorth, ASizeWhoseReplayIsNotCheaperThanEagerIsNotHandedOut) {
  LoadRig r(8, -1.0);
  r.p.seed(r.fam, {}, 1, 10.5);        // eager 10.5 ms at 1 row, 11.0 at 8
  r.p.seed(r.fam, {}, 8, 11.0);
  for (int32_t b : {8, 4, 2, 1}) r.p.want(r.fam, b, 1);
  r.p.set_kv_bytes(0);                 // bytes worth nothing: the saving alone decides
  std::vector<int32_t> got;
  std::vector<GraphPlanner::Work> open;
  for (int i = 0; i < 8; ++i) {
    GraphPlanner::Work cap;
    cap.type = GraphPlanner::Work::Refused;
    for (auto& w : r.p.load_next(r.fam, 1 << 20)) {
      if (w.type == GraphPlanner::Work::Capture) cap = w;
      else open.push_back(w);
    }
    if (cap.type != GraphPlanner::Work::Capture) break;
    got.push_back(cap.rows);
    r.ready(cap, true);
  }
  // D_b + b rho = 10 + 0.2 b: 1 and 2 beat eager; 4 (10.8 vs 10.79) and 8 (11.6 vs 11.0) do not
  EXPECT_EQ(got, std::vector<int32_t>({1, 2}));
  ASSERT_EQ(open.size(), 2u);
  for (auto& w : open) {
    EXPECT_EQ(w.why, GraphPlanner::kWhySavesNothing);
    EXPECT_TRUE(w.rows == 4 || w.rows == 8);
  }
  r.p.start(false);
  EXPECT_EQ(r.p.plan(r.fam, 8).route, kEager);
}

// A size the rule leaves out because its bytes are worth more is asked for while
// serving once its arrivals pay one capture (the ski rental of `decide`).
TEST(GraphPlannerWorth, ASizeLeftOpenIsAskedForWhileServingWhenItsArrivalsPay) {
  LoadRig r;                           // D_b = 10 + 0.15 b, rho 0.05, eager 80 ms
  for (int32_t b : {8, 4, 2, 1}) r.p.want(r.fam, b, b == 8 ? 1000 : 1);
  r.p.set_kv_bytes(1500);              // the 8's bytes: two thirds of the KV pool
  std::vector<int32_t> got, open;
  for (int i = 0; i < 8; ++i) {
    auto w = r.next(1 << 20, &open);
    if (w.type != GraphPlanner::Work::Capture) break;
    got.push_back(w.rows);
    r.ready(w, true, 1);
  }
  EXPECT_EQ(got, std::vector<int32_t>({1, 2, 4}));
  EXPECT_EQ(open, std::vector<int32_t>({8}));
  r.p.start(false);
  EXPECT_EQ(r.cover_rows(r.p.plan(r.fam, 8)), std::vector<int32_t>({4, 4}));
  const uint64_t loads = r.p.report().requests;
  // 8 rows as 4 + 4: 21.6 ms against 11.6 for an 8; ten steps pay a 100 ms capture
  for (int i = 0; i < 100 && r.p.report().requests == loads; ++i) r.step(8, 2 * 10.6 + 0.4);
  auto work = r.p.take_work();
  ASSERT_EQ(work.size(), 1u);
  EXPECT_EQ(work[0].rows, 8);
  EXPECT_EQ(work[0].need_bytes, 1000);
}

// Decode-like families: replay beats eager 4-8x (V4-Flash, decode lane width 65,536:
// D 8.7-16.2 ms against eager 67.4 ms) and a recording is a few MiB of a 12 GiB
// pool. The rule keeps every size; with no eager price (the runner's decode graphs)
// there is nothing to weigh, and every size records too.
TEST(GraphPlannerWorth, DecodeLikeFamiliesKeepEverySize) {
  const std::vector<std::pair<int32_t, double>> lane = {
      {1, 8.707}, {2, 8.952}, {4, 9.295}, {8, 9.739}, {16, 10.202}, {32, 11.27},
      {64, 13.725}, {128, 16.232}};
  for (double E0 : {67.449, -1.0}) {
    LoadRig r(128, E0);
    for (auto& b : lane) r.p.want(r.fam, b.first, 2 << 20);
    r.p.set_kv_bytes(int64_t(12) << 30);
    std::vector<int32_t> got, open;
    for (int i = 0; i < 16; ++i) {
      auto w = r.next(int64_t(1) << 40, &open);
      if (w.type != GraphPlanner::Work::Capture) break;
      got.push_back(w.rows);
      double D = 0;
      for (auto& b : lane) if (b.first == w.rows) D = b.second;
      r.p.recording_ready(w.id, true, 100.0, 40.0, 2 << 20, D, D);
    }
    // weighed smallest first with an eager price; with none, largest first as before
    if (E0 < 0) std::reverse(got.begin(), got.end());
    EXPECT_EQ(got, std::vector<int32_t>({1, 2, 4, 8, 16, 32, 64, 128})) << "E0 " << E0;
    EXPECT_TRUE(open.empty());
  }
}

// defer(): a family no request can reach yet records nothing at load. Its first
// chunk runs eager as a PLANNED row of that family (a timed sample), and the
// arrivals ask for a recording through the serving protocol.
TEST(GraphPlannerWorth, ADeferredFamilyRecordsWhenItsFirstChunksArrive) {
  GraphPlanner p;
  FamilySpec near;
  near.kind = Kind::Chunk;
  near.ctx_limit = 524288;
  near.quantum = 128;
  near.max_rows = 4096;
  const int f0 = p.add_family(near);
  p.add_recording(f0, 128, 2000.0, 0.0, 10);       // the mean capture cost: 2 s
  FamilySpec far = near;
  far.ctx_limit = 1048576;
  const int f1 = p.add_family(far);
  for (int32_t b : {4096, 128}) p.want(f1, b, 1);
  auto d = p.defer(f1);
  ASSERT_EQ(d.size(), 2u);
  EXPECT_EQ(d[0].why, GraphPlanner::kWhyUnreached);
  p.set_kv_bytes(0);
  EXPECT_TRUE(p.load_next(f1, 1 << 20).empty()) << "deferred: nothing at load";
  auto e = std::make_unique<FakeEvents>();
  FakeEvents* ev = e.get();
  p.set_event_source(std::move(e));
  p.start(false);
  // one 4,096-row chunk at position 600,000: only the far family holds it
  const int32_t L = 4096, start = 600000;
  std::vector<int32_t> qsl = {0, L}, pos(L);
  for (int32_t i = 0; i < L; ++i) pos[i] = start + i;
  for (int i = 0; i < 10 && !p.report().requests; ++i) {
    StepPlan sp;
    RowPlan rows[2];
    p.plan_step(0, 1, start + L, qsl.data(), pos.data(), sp, rows, 2);
    ASSERT_EQ(sp.n_row_plans, 1);
    EXPECT_EQ(rows[0].fam, f1);
    EXPECT_EQ(rows[0].kind, 1);
    EXPECT_EQ(rows[0].route, kEager);
    ASSERT_GE(sp.prefill_ring, 0) << "the eager chunk is a timed sample of its family";
    ev->now = 0.0;
    p.begin(sp.prefill_ring, 0);
    ev->now = 1478.5;                                // V4-Flash: eager 4,096 rows at 1M
    p.end(sp.prefill_ring, 0, true, -1);
    p.tick();
  }
  auto work = p.take_work();
  ASSERT_EQ(work.size(), 1u);
  EXPECT_EQ(work[0].fam, f1);
}

}  // namespace
}  // namespace graphs
}  // namespace tnd
