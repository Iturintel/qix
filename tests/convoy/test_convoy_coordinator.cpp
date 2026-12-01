// Host-only unit rig for the EP Phase 1 ConvoyCoordinator (the
// task T2 acceptance): 8 simulated drivers (threads, TCP loopback) must agree on
// an identical ConvoyState at every edge across 50 edges with mixed
// prefill/decode/group-idle phases and bucket-quantization oracle checks; a
// killed rank must trigger the loud timeout abort naming rank + step; world=1
// passthrough; per-edge cost measured + printed (target << 1ms on loopback).
//
// GPU-free by construction: the coordinator TU is torch-free/CUDA-free C++17
// (csrc/distributed/convoy_coordinator.{h,cpp}); this rig builds and runs on
// any POSIX host (clang++/g++, pthreads, plain sockets).

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <functional>
#include <mutex>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include "csrc/distributed/convoy_coordinator.h"

namespace {

using clk = std::chrono::steady_clock;

// Grab an ephemeral free port on loopback (bind 0 -> read -> close). Standard
// test practice; the tiny rebind race window is acceptable on loopback.
int32_t free_port() {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  EXPECT_GE(fd, 0);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = 0;
  EXPECT_EQ(::bind(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)), 0);
  socklen_t len = sizeof(addr);
  EXPECT_EQ(::getsockname(fd, reinterpret_cast<sockaddr *>(&addr), &len), 0);
  const int32_t port = ntohs(addr.sin_port);
  ::close(fd);
  return port;
}

tnd::ConvoyConfig make_cfg(int32_t world, int32_t rank, int32_t port,
                           int32_t timeout_ms = 30000) {
  tnd::ConvoyConfig cfg;
  cfg.world_size = world;
  cfg.rank = rank;
  cfg.master_addr = "127.0.0.1";
  cfg.port = port;
  cfg.timeout_ms = timeout_ms;
  cfg.idle_poll_ms = 5;
  cfg.graph_buckets = {1, 2, 4, 8, 16, 32, 64, 128};
  return cfg;
}

// Per-edge scripted report for one rank. Phases (plan §6.1 rules exercised):
//   [ 0,10) decode ramp                 -> bucket-quantized
//   [10,20) one rank prefills per edge  -> bucket-quantized max (lockstep-M
//                                          hole fix: prefill rounds quantize
//                                          too when a bucket covers t_max)
//   [20,30) skewed decode, max 60       -> bucket 64
//   [30,35) group idle                  -> T_group == 0, group_idle
//   [35,40) every rank prefills         -> raw max (no bucket covers 170)
//   [40,50) decode 5/9 alternating      -> bucket 16 (max 9)
struct EdgeReport {
  int32_t T;
  int32_t n_prefill;
};

EdgeReport edge_script(int rank, int64_t edge) {
  if (edge < 10) return {2 + rank + static_cast<int>(edge % 3), 0};
  if (edge < 20) {
    if (rank == static_cast<int>(edge % 8)) return {40 + rank, 1};
    return {3 + rank, 0};
  }
  if (edge < 30) return {rank == 7 ? 60 : 1 + rank, 0};
  if (edge < 35) return {0, 0};
  if (edge < 40) return {100 + 10 * rank, 2};
  return {edge % 2 ? 5 : 9, 0};
}

// Independent oracle for the coordinator's §6.1 rule, computed from the
// script over all ranks (NOT from the coordinator code path).
void oracle(int world, int64_t edge, const std::vector<int32_t> &buckets,
            int32_t *T_group, bool *has_prefill, bool *idle) {
  int32_t t_max = 0;
  bool any_prefill = false;
  for (int r = 0; r < world; ++r) {
    const EdgeReport rep = edge_script(r, edge);
    t_max = std::max(t_max, rep.T);
    any_prefill = any_prefill || (rep.n_prefill > 0);
  }
  *has_prefill = any_prefill;
  if (t_max <= 0) {
    *T_group = 0;
    *idle = true;
    return;
  }
  *idle = false;
  *T_group = t_max;
  // Bucket-quantize whenever a bucket covers t_max — on prefill rounds too
  // (the lockstep-M hole fix; see convoy_coordinator.cpp round completion).
  for (int32_t b : buckets) {
    if (b >= t_max) {
      *T_group = b;
      break;
    }
  }
}

struct CostStats {
  std::mutex mu;
  std::vector<double> us;  // per-rendezvous wall time, microseconds
  void add(double v) {
    std::lock_guard<std::mutex> lk(mu);
    us.push_back(v);
  }
  void print(const char *tag) const {
    std::vector<double> v = us;
    std::sort(v.begin(), v.end());
    const double mean = std::accumulate(v.begin(), v.end(), 0.0) /
                        static_cast<double>(v.size());
    const double p50 = v[v.size() / 2];
    const double p99 = v[static_cast<size_t>(
        std::min<double>(v.size() - 1, 0.99 * (v.size() - 1) + 0.5))];
    std::fprintf(stderr,
                 "[convoy-rig] %s: n=%zu mean=%.0fus p50=%.0fus p99=%.0fus "
                 "max=%.0fus (target << 1ms on loopback)\n",
                 tag, v.size(), mean, p50, p99, v.back());
    std::fflush(stderr);
  }
};

} // namespace

// T2 acceptance leg 1: 8 simulated drivers, 50 edges, identical ConvoyState
// at every edge + bucket-quantization oracle + per-edge cost.
TEST(ConvoyCoordinator, EightDriversAgreeAcrossFiftyEdges) {
  constexpr int kWorld = 8;
  constexpr int64_t kEdges = 50;
  const int32_t port = free_port();
  const std::vector<int32_t> buckets = {1, 2, 4, 8, 16, 32, 64, 128};

  // Rank 0 first (it owns the acceptor); the rest are client-only.
  std::vector<std::unique_ptr<tnd::ConvoyCoordinator>> coords;
  for (int r = 0; r < kWorld; ++r) {
    coords.push_back(std::make_unique<tnd::ConvoyCoordinator>(
        make_cfg(kWorld, r, port)));
  }

  std::vector<std::vector<tnd::ConvoyState>> seen(kWorld);
  std::vector<std::string> failures(kWorld);
  CostStats cost;
  std::atomic<bool> abort{false};

  auto driver = [&](int rank) {
    try {
      for (int64_t e = 0; e < kEdges && !abort.load(); ++e) {
        const EdgeReport rep = edge_script(rank, e);
        const auto t0 = clk::now();
        const tnd::ConvoyState st =
            coords[rank]->rendezvous(e, rep.T, rep.n_prefill);
        cost.add(std::chrono::duration_cast<std::chrono::nanoseconds>(
                     clk::now() - t0)
                     .count() /
                 1000.0);
        seen[rank].push_back(st);
      }
    } catch (const std::exception &ex) {
      failures[rank] = ex.what();
      abort.store(true);
    }
  };

  std::vector<std::thread> threads;
  for (int r = 0; r < kWorld; ++r) threads.emplace_back(driver, r);
  for (auto &t : threads) t.join();

  for (int r = 0; r < kWorld; ++r) {
    ASSERT_TRUE(failures[r].empty()) << "rank " << r << ": " << failures[r];
    ASSERT_EQ(seen[r].size(), static_cast<size_t>(kEdges));
  }

  // Identical ConvoyState on every rank at every edge + oracle agreement.
  for (int64_t e = 0; e < kEdges; ++e) {
    int32_t want_T;
    bool want_prefill, want_idle;
    oracle(kWorld, e, buckets, &want_T, &want_prefill, &want_idle);
    for (int r = 0; r < kWorld; ++r) {
      const tnd::ConvoyState &st = seen[r][e];
      ASSERT_EQ(st.step_id, e) << "edge " << e << " rank " << r;
      ASSERT_EQ(st.T_group, want_T) << "edge " << e << " rank " << r;
      ASSERT_EQ(st.group_has_prefill, want_prefill)
          << "edge " << e << " rank " << r;
      ASSERT_EQ(st.group_idle, want_idle) << "edge " << e << " rank " << r;
      if (r > 0) {
        ASSERT_EQ(st.T_group, seen[0][e].T_group);
        ASSERT_EQ(st.group_has_prefill, seen[0][e].group_has_prefill);
        ASSERT_EQ(st.group_idle, seen[0][e].group_idle);
      }
    }
  }
  cost.print("8-rank x 50-edge rendezvous");
}

// T2 acceptance leg 2: a killed rank triggers the loud abort naming the
// missing rank + step (composition rule 6). Since the heartbeat link
// a killed rank is one whose sockets
// close, as a process exit closes them: the abort comes from its closed link,
// well before the start-up budget, not from a 30 s clock.
TEST(ConvoyCoordinator, KilledRankTriggersTimeoutAbort) {
  constexpr int kWorld = 4;
  constexpr int32_t kTimeout = 3000;
  const int32_t port = free_port();

  std::vector<std::unique_ptr<tnd::ConvoyCoordinator>> coords;
  for (int r = 0; r < kWorld; ++r) {
    coords.push_back(std::make_unique<tnd::ConvoyCoordinator>(
        make_cfg(kWorld, r, port, kTimeout)));
  }

  std::vector<std::string> failures(kWorld);

  auto survivor = [&](int rank) {
    try {
      for (int64_t e = 0; e < 10; ++e) {
        coords[rank]->rendezvous(e, /*T_r=*/4, /*n_prefill=*/0);
      }
    } catch (const std::exception &ex) {
      failures[rank] = ex.what();
    }
  };
  auto victim = [&](int rank) {
    // Reports for edges 0..4, then dies: its sockets close, its heartbeat
    // link among them, and it never rendezvouses edge 5.
    for (int64_t e = 0; e < 5; ++e) {
      coords[rank]->rendezvous(e, /*T_r=*/4, /*n_prefill=*/0);
    }
    coords[rank].reset();
  };

  const auto t_start = clk::now();
  std::vector<std::thread> threads;
  for (int r = 0; r < kWorld - 1; ++r) threads.emplace_back(survivor, r);
  threads.emplace_back(victim, kWorld - 1);
  for (auto &t : threads) t.join();
  const double wall_ms =
      std::chrono::duration_cast<std::chrono::nanoseconds>(clk::now() -
                                                           t_start)
          .count() /
      1e6;

  for (int r = 0; r < kWorld - 1; ++r) {
    ASSERT_FALSE(failures[r].empty())
        << "rank " << r << " must abort loudly when rank 3 dies";
    EXPECT_NE(failures[r].find("rank 3"), std::string::npos)
        << "abort must NAME the missing rank: " << failures[r];
    EXPECT_NE(failures[r].find("step 5"), std::string::npos)
        << "abort must NAME the failed step: " << failures[r];
    EXPECT_NE(failures[r].find("closed"), std::string::npos)
        << "abort must say the rank's connection closed: " << failures[r];
  }
  EXPECT_LT(wall_ms, kTimeout / 2.0)
      << "a closed link must fail the round fast, not at the start-up budget";
  std::fprintf(stderr,
               "[convoy-rig] killed-rank abort: wall=%.0fms "
               "(start-up budget %dms)\n",
               wall_ms, kTimeout);
  std::fflush(stderr);
}

// Wire v3, the agreed stop. One autobench run on 4 ranks: SIGTERM reached all
// 4 ranks, rank 0 left its loop one edge before the others, the round its peers
// were parked in ended at the 30 s deadline, and ranks 1..3 died in
// std::terminate. A rank whose driver is stopping now reports `leaving`; the
// round completes as soon as every rank has reported, and EVERY rank gets
// group_stop on that same step -- in milliseconds, not at the deadline.
TEST(ConvoyCoordinator, LeavingRankStopsGroupOnOneEdge) {
  constexpr int kWorld = 4;
  constexpr int32_t kTimeout = 1500;
  constexpr int64_t kLeaveAt = 5;
  const int32_t port = free_port();

  std::vector<std::unique_ptr<tnd::ConvoyCoordinator>> coords;
  for (int r = 0; r < kWorld; ++r) {
    coords.push_back(std::make_unique<tnd::ConvoyCoordinator>(
        make_cfg(kWorld, r, port, kTimeout)));
  }
  std::vector<int64_t> stopped_at(kWorld, -1);
  std::vector<std::string> failures(kWorld);

  auto rank_main = [&](int rank) {
    try {
      for (int64_t e = 0; e < 20; ++e) {
        const bool leaving = (rank == 2 && e == kLeaveAt);
        const tnd::ConvoyState cs = coords[rank]->rendezvous(
            e, /*T_r=*/4, /*n_prefill=*/0, /*n_multi=*/0, /*has_single=*/true,
            leaving);
        if (cs.group_stop) {
          EXPECT_EQ(cs.T_group, 0) << "a group stop runs nothing";
          stopped_at[rank] = e;
          return;
        }
        EXPECT_GT(cs.T_group, 0);
      }
    } catch (const std::exception &ex) {
      failures[rank] = ex.what();
    }
  };

  const auto t_start = clk::now();
  std::vector<std::thread> threads;
  for (int r = 0; r < kWorld; ++r) threads.emplace_back(rank_main, r);
  for (auto &t : threads) t.join();
  const double wall_ms =
      std::chrono::duration_cast<std::chrono::nanoseconds>(clk::now() - t_start)
          .count() / 1e6;

  for (int r = 0; r < kWorld; ++r) {
    EXPECT_TRUE(failures[r].empty()) << "rank " << r << " threw: " << failures[r];
    EXPECT_EQ(stopped_at[r], kLeaveAt) << "rank " << r << " stopped off the agreed step";
  }
  EXPECT_LT(wall_ms, kTimeout / 2.0)
      << "the stop must not wait for the round deadline (" << kTimeout << " ms)";
}

// After the group stopped, a report for a later step gets the stop at once --
// never a round that can only end at the deadline.
TEST(ConvoyCoordinator, ReportAfterGroupStopGetsStopAtOnce) {
  constexpr int kWorld = 2;
  constexpr int32_t kTimeout = 1500;
  const int32_t port = free_port();
  tnd::ConvoyCoordinator r0(make_cfg(kWorld, 0, port, kTimeout));
  tnd::ConvoyCoordinator r1(make_cfg(kWorld, 1, port, kTimeout));

  bool stop0 = false, stop1 = false;
  std::thread t1([&] { stop1 = r1.rendezvous(0, 2, 0, 0, true, /*leaving_r=*/true).group_stop; });
  stop0 = r0.rendezvous(0, 2, 0, 0, true).group_stop;
  t1.join();
  ASSERT_TRUE(stop0 && stop1);

  const auto t_start = clk::now();
  const tnd::ConvoyState late = r0.rendezvous(1, 2, 0, 0, true);
  const double wall_ms =
      std::chrono::duration_cast<std::chrono::nanoseconds>(clk::now() - t_start)
          .count() / 1e6;
  EXPECT_TRUE(late.group_stop);
  EXPECT_EQ(late.T_group, 0);
  EXPECT_LT(wall_ms, kTimeout / 2.0);
}

// A one-rank group stops on its own `leaving` report.
TEST(ConvoyCoordinator, WorldOneLeavingStops) {
  const int32_t port = free_port();
  tnd::ConvoyCoordinator coord(make_cfg(/*world=*/1, /*rank=*/0, port));
  EXPECT_FALSE(coord.rendezvous(0, 3, 0).group_stop);
  const tnd::ConvoyState cs = coord.rendezvous(1, 3, 0, 0, false, /*leaving_r=*/true);
  EXPECT_TRUE(cs.group_stop);
  EXPECT_EQ(cs.T_group, 0);
}

// T2 acceptance leg 3: world=1 passthrough — same code path, loopback
// coordinator, rendezvous ~free. Quantization rules still apply.
TEST(ConvoyCoordinator, WorldOnePassthrough) {
  const int32_t port = free_port();
  tnd::ConvoyCoordinator coord(make_cfg(/*world=*/1, /*rank=*/0, port));

  struct Leg {
    int32_t T;
    int32_t n_prefill;
    int32_t want_T;
    bool want_prefill;
    bool want_idle;
  };
  const std::vector<Leg> legs = {
      {3, 0, 4, false, false},      // decode: round up to bucket 4
      {9, 0, 16, false, false},     // decode: round up to bucket 16
      {1, 0, 1, false, false},      // exact bucket
      {0, 0, 0, false, true},       // group idle
      {64, 0, 64, false, false},    // exact top bucket
      {65, 0, 128, false, false},   // rounds to 128
      {129, 0, 129, false, false},  // no bucket >= max: raw max stands
      {200, 1, 200, true, false},   // prefill > top bucket: raw max stands
      {13, 1, 16, true, false},     // prefill <= top bucket: quantize to 16
      {15, 1, 16, true, false},     //   (lockstep-M hole fix — see below)
      {16, 1, 16, true, false},     // prefill at exact bucket: unchanged
  };

  CostStats cost;
  for (size_t i = 0; i < legs.size(); ++i) {
    const auto t0 = clk::now();
    const tnd::ConvoyState st =
        coord.rendezvous(static_cast<int64_t>(i), legs[i].T, legs[i].n_prefill);
    cost.add(std::chrono::duration_cast<std::chrono::nanoseconds>(clk::now() -
                                                                  t0)
                 .count() /
             1000.0);
    ASSERT_EQ(st.T_group, legs[i].want_T) << "leg " << i;
    ASSERT_EQ(st.group_has_prefill, legs[i].want_prefill) << "leg " << i;
    ASSERT_EQ(st.group_idle, legs[i].want_idle) << "leg " << i;
  }
  cost.print("world=1 rendezvous");
}

// Regression for the r2-gate lockstep-M trap (2026-07-23): run-20260723-212419
// step 1343 saw rank 5 report T_r=13 with ZERO prefill rows while rank 7
// prefilled (t_max=13, group_prefill) and the raw-max T_group=13 gave rank 5 a
// zero pad deficit -> its batch carried num_prefills == 0 -> the runner's
// use_graph gate replayed capture bucket 16 -> dispatch M=96 vs the eager
// ranks' 78 (route_plan.cu M-agreement __trap). Same shape at
// run-20260723-205250 step 231529 (rank 6, T_r == T_group == 15 -> 16).
// Prefill rounds must now quantize T_group into the capture bucket whenever
// one covers t_max, so a decode-only boundary rank either replays its graph
// AT T_group or pads with prefill-shaped rows and runs eager at T_group.
TEST(ConvoyCoordinator, PrefillRoundQuantizesIntoGraphBucket) {
  const int32_t port = free_port();
  struct Leg {
    int32_t T_boundary;   // decode-only rank AT the group max (the hole rank)
    int32_t T_prefill;    // prefilling rank's T
    int32_t want_T;
  };
  const std::vector<Leg> legs = {
      {13, 13, 16},   // exact r2 step-1343 shape (bucket 16)
      {15, 13, 16},   // exact r2 step-231529 shape
      {16, 13, 16},   // boundary: max already a bucket
      {8, 5, 8},      // max is a small exact bucket
      {64, 200, 200}, // t_max > top bucket (128): raw max — hole impossible
                      // (a decode-only rank's T_r is its row count <=
                      // max_num_seqs, so no decode-only rank sits at 200)
  };
  tnd::ConvoyCoordinator coord0(make_cfg(/*world=*/2, /*rank=*/0, port));
  tnd::ConvoyCoordinator coord1(make_cfg(/*world=*/2, /*rank=*/1, port));
  for (size_t i = 0; i < legs.size(); ++i) {
    tnd::ConvoyState st0, st1;
    // Rank 1 (prefilling) reports from a thread so rank 0's blocking
    // rendezvous can complete; then compare the group-identical state.
    std::thread t([&] {
      st1 = coord1.rendezvous(static_cast<int64_t>(i), legs[i].T_prefill,
                              /*n_prefill_rows_r=*/1);
    });
    st0 = coord0.rendezvous(static_cast<int64_t>(i), legs[i].T_boundary,
                            /*n_prefill_rows_r=*/0);
    t.join();
    EXPECT_EQ(st0.T_group, legs[i].want_T) << "leg " << i;
    EXPECT_EQ(st1.T_group, legs[i].want_T) << "leg " << i;
    EXPECT_TRUE(st0.group_has_prefill) << "leg " << i;
    EXPECT_TRUE(st1.group_has_prefill) << "leg " << i;
    EXPECT_FALSE(st0.group_idle) << "leg " << i;
  }
}

// Row-shape agreement (DeepSeek-V4 EP lockstep, python/tnd/_ep_runner.py):
// every rank must learn the group max of multi-token rows and whether ANY rank
// has a 1-token row, so each runs the same number of forwards. 2026-09-24
// V4-Flash EP8: rank 0 dispatched a 2048-token context chunk (M=12288) while
// rank 5 dispatched 69 tokens (M=414) and the group trapped.
TEST(ConvoyCoordinator, RowShapeAgreesMaxMultiAndAnySingle) {
  const int32_t port = free_port();
  constexpr int kWorld = 3;
  struct Report {
    int32_t T, n_prefill, n_multi;
    bool single;
  };
  struct Leg {
    Report r[kWorld];
    int32_t want_multi;
    bool want_single;
  };
  const std::vector<Leg> legs = {
      // one rank chunks a prompt, one decodes, one is idle
      {{{2048, 1, 1, false}, {69, 0, 0, true}, {0, 0, 0, false}}, 1, true},
      // prompts on every rank, no 1-token row anywhere
      {{{300, 3, 3, false}, {120, 1, 1, false}, {700, 5, 5, false}}, 5, false},
      // decode-only group
      {{{7, 0, 0, true}, {9, 0, 0, true}, {1, 0, 0, true}}, 0, true},
      // group idle: nothing to agree on
      {{{0, 0, 0, false}, {0, 0, 0, false}, {0, 0, 0, false}}, 0, false},
  };
  std::vector<std::unique_ptr<tnd::ConvoyCoordinator>> coords;
  for (int r = 0; r < kWorld; ++r)
    coords.push_back(std::make_unique<tnd::ConvoyCoordinator>(
        make_cfg(kWorld, r, port)));
  for (size_t i = 0; i < legs.size(); ++i) {
    std::vector<tnd::ConvoyState> st(kWorld);
    std::vector<std::thread> ts;
    for (int r = 0; r < kWorld; ++r) {
      ts.emplace_back([&, r] {
        const Report &rep = legs[i].r[r];
        st[r] = coords[r]->rendezvous(static_cast<int64_t>(i), rep.T,
                                      rep.n_prefill, rep.n_multi, rep.single);
      });
    }
    for (auto &t : ts) t.join();
    for (int r = 0; r < kWorld; ++r) {
      EXPECT_EQ(st[r].group_multi_rows, legs[i].want_multi)
          << "leg " << i << " rank " << r;
      EXPECT_EQ(st[r].group_has_single, legs[i].want_single)
          << "leg " << i << " rank " << r;
      EXPECT_EQ(st[r].T_group, st[0].T_group) << "leg " << i << " rank " << r;
    }
  }
}

// A world of 1 has no peer: the convoy stays off unless TND_EP_WORLD1=1 asks for it (D4 of
// review-2026-11-10-autoconfig-optimality: 279.4 vs 290.7 out tok/s at c64 on one B200).
TEST(ConvoyCoordinator, AWorldOfOneAttachesOnlyOnRequest) {
  ::unsetenv("TND_EP_WORLD1");
  ::setenv("TND_EP_WORLD_SIZE", "1", 1);
  EXPECT_FALSE(tnd::convoy_env_present());
  ::setenv("TND_EP_WORLD1", "1", 1);
  EXPECT_TRUE(tnd::convoy_env_present());
  ::setenv("TND_EP_WORLD1", "0", 1);
  EXPECT_FALSE(tnd::convoy_env_present());
  ::unsetenv("TND_EP_WORLD1");
  ::setenv("TND_EP_WORLD_SIZE", "2", 1);
  EXPECT_TRUE(tnd::convoy_env_present());
  ::setenv("TND_EP_WORLD_SIZE", "", 1);
  EXPECT_FALSE(tnd::convoy_env_present());
  ::unsetenv("TND_EP_WORLD_SIZE");
}

// Aligned admission: the release rule, as a table.
TEST(ConvoyCoordinator, AlignReleaseRule) {
  int32_t age = 0;
  // Off: always release, age stays 0.
  EXPECT_TRUE(tnd::convoy_align_release(0, 4, 1, false, 10, age));
  EXPECT_EQ(age, 0);
  // Nothing waits, group busy: gate stays closed, age resets.
  age = 3;
  EXPECT_FALSE(tnd::convoy_align_release(4, 4, 0, false, 10, age));
  EXPECT_EQ(age, 0);
  // Nothing waits, group idle: gate opens.
  EXPECT_TRUE(tnd::convoy_align_release(4, 4, 0, false, 0, age));
  EXPECT_EQ(age, 0);
  // One rank waits while the others decode: held for N-1 rounds, released
  // on round N.
  for (int i = 1; i < 4; ++i) {
    EXPECT_FALSE(tnd::convoy_align_release(4, 4, 1, false, 10, age)) << i;
    EXPECT_EQ(age, i);
  }
  EXPECT_TRUE(tnd::convoy_align_release(4, 4, 2, false, 10, age));
  EXPECT_EQ(age, 0);
  // Every rank waits: release at once.
  EXPECT_TRUE(tnd::convoy_align_release(8, 4, 4, false, 10, age));
  EXPECT_EQ(age, 0);
  // A rank reads next step anyway: release at once.
  EXPECT_TRUE(tnd::convoy_align_release(8, 4, 1, true, 10, age));
  // The group is idle: release at once.
  EXPECT_TRUE(tnd::convoy_align_release(8, 4, 1, false, 0, age));
  // N = 1: a waiting turn is released on the round it is first reported.
  EXPECT_TRUE(tnd::convoy_align_release(1, 4, 1, false, 10, age));
}

// Aligned admission over TCP: every rank gets the same admit_release, the
// coordinator keeps the hold age across rounds, and a v4 report's new bits
// do not leak into group_multi_rows.
TEST(ConvoyCoordinator, AlignReleaseAgreesOnEveryRank) {
  const int32_t port = free_port();
  constexpr int kWorld = 4;
  struct Report {
    int32_t T;
    bool wants, cont;
  };
  struct Leg {
    Report r[kWorld];
    bool want_release;
  };
  const Report dec{8, false, false};
  const std::vector<Leg> legs = {
      {{dec, dec, dec, dec}, false},                    // nothing waits
      {{{8, true, false}, dec, dec, dec}, false},       // held, age 1
      {{{8, true, false}, dec, dec, dec}, false},       // held, age 2
      {{{8, true, false}, {8, true, false}, dec, dec}, true},  // age 3 = N
      {{{8, true, false}, dec, dec, dec}, false},       // new hold, age 1
      {{{8, true, false}, {300, false, true}, dec, dec}, true},  // continues
      {{{8, true, false}, {8, true, false}, {8, true, false},
        {8, true, false}}, true},                       // every rank waits
      {{{0, true, false}, {0, false, false}, {0, false, false},
        {0, false, false}}, true},                      // idle + held turn
      {{{0, false, false}, {0, false, false}, {0, false, false},
        {0, false, false}}, true},                      // idle: gate opens
  };
  std::vector<std::unique_ptr<tnd::ConvoyCoordinator>> coords;
  for (int r = 0; r < kWorld; ++r) {
    tnd::ConvoyConfig cfg = make_cfg(kWorld, r, port);
    cfg.align_hold_max = 3;
    coords.push_back(std::make_unique<tnd::ConvoyCoordinator>(cfg));
  }
  for (size_t i = 0; i < legs.size(); ++i) {
    std::vector<tnd::ConvoyState> st(kWorld);
    std::vector<std::thread> ts;
    for (int r = 0; r < kWorld; ++r) {
      ts.emplace_back([&, r] {
        const Report &rep = legs[i].r[r];
        st[r] = coords[r]->rendezvous(static_cast<int64_t>(i), rep.T,
                                      rep.cont ? 1 : 0, rep.cont ? 1 : 0,
                                      !rep.cont && rep.T > 0,
                                      /*leaving_r=*/false, rep.wants,
                                      rep.cont);
      });
    }
    for (auto &t : ts) t.join();
    for (int r = 0; r < kWorld; ++r) {
      EXPECT_EQ(st[r].admit_release, legs[i].want_release)
          << "leg " << i << " rank " << r;
      EXPECT_LE(st[r].group_multi_rows, 1) << "leg " << i << " rank " << r;
      // A held turn keeps a zero-row group awake (it is released this round).
      const bool any_wants = std::any_of(
          std::begin(legs[i].r), std::end(legs[i].r),
          [](const Report &x) { return x.wants; });
      const bool all_zero = std::all_of(
          std::begin(legs[i].r), std::end(legs[i].r),
          [](const Report &x) { return x.T == 0; });
      EXPECT_EQ(st[r].group_idle, all_zero && !any_wants)
          << "leg " << i << " rank " << r;
    }
  }
}

// Hold off (a ConvoyConfig built by hand, or the override =0): every round
// releases, so no rank ever holds.
TEST(ConvoyCoordinator, AlignOffAlwaysReleases) {
  const int32_t port = free_port();
  tnd::ConvoyCoordinator c0(make_cfg(2, 0, port));
  tnd::ConvoyCoordinator c1(make_cfg(2, 1, port));
  for (int64_t e = 0; e < 3; ++e) {
    tnd::ConvoyState s1;
    std::thread t([&] {
      s1 = c1.rendezvous(e, 4, 0, 0, true, false, /*wants=*/true, false);
    });
    const tnd::ConvoyState s0 = c0.rendezvous(e, 4, 0, 0, true);
    t.join();
    EXPECT_TRUE(s0.admit_release);
    EXPECT_TRUE(s1.admit_release);
  }
  // Every rank reports wants_admit now; with the hold off a zero-row round is
  // still group idle (nothing is held, so nothing must keep the group awake).
  tnd::ConvoyState s1;
  std::thread t([&] {
    s1 = c1.rendezvous(3, 0, 0, 0, false, false, /*wants=*/true, false);
  });
  const tnd::ConvoyState s0 = c0.rendezvous(3, 0, 0);
  t.join();
  EXPECT_TRUE(s0.group_idle);
  EXPECT_TRUE(s1.group_idle);
  EXPECT_TRUE(s1.admit_release);
}

// Env bridge. Since auto-config decides aligned admission, a world-4 convoy on
// one host with no variable runs it with the measured bound (8); before, the
// default was off. The variable stays an override: 0 = off, N = N.
TEST(ConvoyCoordinator, EnvBridgeAlignHold) {
  ::setenv("TND_EP_WORLD_SIZE", "4", 1);
  ::unsetenv("TND_EP_RANK");
  ::unsetenv("MASTER_ADDR");
  ::unsetenv("TND_TP_WORLD_SIZE");
  ::unsetenv("TND_EP_CONVOY_ALIGN_PREFILL");
  {
    const tnd::ConvoyConfig cfg = tnd::convoy_config_from_env(64);
    EXPECT_EQ(cfg.align_hold_max, tnd::kConvoyAlignHoldMeasured);
    EXPECT_EQ(cfg.align_log.rfind(
                  "auto-config: aligned admission = on, hold <= 8 rounds -- ", 0),
              0u)
        << cfg.align_log;
  }
  ::setenv("TND_EP_CONVOY_ALIGN_PREFILL", "0", 1);
  {
    const tnd::ConvoyConfig cfg = tnd::convoy_config_from_env(64);
    EXPECT_EQ(cfg.align_hold_max, 0);
    EXPECT_NE(cfg.align_log.find("aligned admission = off -- override "
                                 "TND_EP_CONVOY_ALIGN_PREFILL=0"),
              std::string::npos)
        << cfg.align_log;
  }
  ::setenv("TND_EP_CONVOY_ALIGN_PREFILL", "16", 1);
  EXPECT_EQ(tnd::convoy_config_from_env(64).align_hold_max, 16);
  ::setenv("TND_EP_CONVOY_ALIGN_PREFILL", "-1", 1);
  EXPECT_THROW(tnd::convoy_config_from_env(64), std::runtime_error);
  ::setenv("TND_EP_CONVOY_ALIGN_PREFILL", "8x", 1);
  EXPECT_THROW(tnd::convoy_config_from_env(64), std::runtime_error);
  ::unsetenv("TND_EP_CONVOY_ALIGN_PREFILL");
  // A world of 1 (attached only with TND_EP_WORLD1=1) has no peer: off.
  ::setenv("TND_EP_WORLD_SIZE", "1", 1);
  EXPECT_EQ(tnd::convoy_config_from_env(64).align_hold_max, 0);
  ::unsetenv("TND_EP_WORLD_SIZE");
}

// The auto-config rule by layout. Only EP4 on one host is measured; other
// world sizes on one host take its value and say UNMEASURED; a world of 1,
// the EP+TP hybrid and a group across hosts stay off.
TEST(ConvoyCoordinator, AlignChoiceFollowsTheLayout) {
  const tnd::ConvoyAlignChoice ep4 = tnd::convoy_align_choice(4, "127.0.0.1", 1, nullptr);
  EXPECT_EQ(ep4.hold_max, 8);
  EXPECT_FALSE(ep4.overridden);
  EXPECT_NE(ep4.reason.find("§7.2"), std::string::npos) << ep4.reason;
  EXPECT_NE(ep4.reason.find("one run, shortened prompts"), std::string::npos);
  EXPECT_EQ(ep4.reason.find("UNMEASURED"), std::string::npos) << ep4.reason;

  const tnd::ConvoyAlignChoice ep2 = tnd::convoy_align_choice(2, "", 1, nullptr);
  EXPECT_EQ(ep2.hold_max, 8);
  EXPECT_NE(ep2.reason.find("UNMEASURED"), std::string::npos) << ep2.reason;

  EXPECT_EQ(tnd::convoy_align_choice(1, "", 1, nullptr).hold_max, 0);
  const tnd::ConvoyAlignChoice hybrid = tnd::convoy_align_choice(4, "", 4, nullptr);
  EXPECT_EQ(hybrid.hold_max, 0);
  EXPECT_NE(hybrid.reason.find("UNMEASURED"), std::string::npos);
  const tnd::ConvoyAlignChoice hosts = tnd::convoy_align_choice(8, "10.1.2.3", 1, nullptr);
  EXPECT_EQ(hosts.hold_max, 0);
  EXPECT_NE(hosts.reason.find("UNMEASURED"), std::string::npos);
  EXPECT_EQ(hosts.log_line.rfind("auto-config: aligned admission = off -- ", 0), 0u);

  // The override wins either way and the auto value stays on record.
  const tnd::ConvoyAlignChoice off = tnd::convoy_align_choice(4, "localhost", 1, "0");
  EXPECT_EQ(off.hold_max, 0);
  EXPECT_EQ(off.auto_hold_max, 8);
  EXPECT_TRUE(off.overridden);
  EXPECT_EQ(tnd::convoy_align_choice(1, "", 1, "4").hold_max, 4);
}

// The convoy prompt cap is off unless an operator sets it: the cap
// derived from the step-time fit cost q_mt4 -17.6 % and lg4 c128 -4.5 % on 4x
// B300 EP4 (node A/B 2026-11-24). The env var
// remains an A/B override: N tokens per prompt row, "0" off, anything else throws.
TEST(ConvoyCoordinator, PrefillCapIsOffUnlessAnOperatorSetsIt) {
  for (int32_t world : {1, 2, 4, 8}) {
    const tnd::ConvoyPrefillCapChoice c = tnd::convoy_prefill_cap_choice(world, nullptr);
    EXPECT_EQ(c.fixed, 0) << world;
    EXPECT_FALSE(c.overridden) << world;
    EXPECT_NE(c.log_line.find("prompt cap = off"), std::string::npos) << c.log_line;
  }
  const tnd::ConvoyPrefillCapChoice fixed = tnd::convoy_prefill_cap_choice(4, "4096");
  EXPECT_EQ(fixed.fixed, 4096);
  EXPECT_TRUE(fixed.overridden);
  EXPECT_NE(fixed.log_line.find("A/B only"), std::string::npos) << fixed.log_line;
  const tnd::ConvoyPrefillCapChoice off = tnd::convoy_prefill_cap_choice(4, "0");
  EXPECT_EQ(off.fixed, 0);
  EXPECT_TRUE(off.overridden);
  EXPECT_THROW(tnd::convoy_prefill_cap_choice(4, "lots"), std::runtime_error);
}

// Env bridge: the default list is kConvoyGraphBuckets (the runner's convoy
// ladder, cuda_graph.py _CONVOY_BUCKETS), capped at max_num_seqs with the cap
// itself always present.
TEST(ConvoyCoordinator, EnvBridgeCapsBuckets) {
  ::setenv("TND_EP_WORLD_SIZE", "8", 1);
  ::setenv("TND_EP_RANK", "2", 1);
  ::unsetenv("TND_EP_CONVOY_BUCKETS");
  ::unsetenv("TND_EP_CONVOY_TIMEOUT_MS");
  ASSERT_TRUE(tnd::convoy_env_present());
  {
    const tnd::ConvoyConfig cfg = tnd::convoy_config_from_env(64);
    EXPECT_EQ(cfg.world_size, 8);
    EXPECT_EQ(cfg.rank, 2);
    EXPECT_EQ(cfg.timeout_ms, 30000);
    EXPECT_EQ(cfg.graph_buckets,
              (std::vector<int32_t>{1, 2, 4, 8, 12, 16, 24, 32, 40, 48, 56, 64}));
  }
  {
    // Cap not itself a bucket: appended (cuda_graph.py:131-134 discipline).
    const tnd::ConvoyConfig cfg = tnd::convoy_config_from_env(100);
    EXPECT_EQ(cfg.graph_buckets,
              (std::vector<int32_t>{1, 2, 4, 8, 12, 16, 24, 32, 40, 48, 56, 64, 72,
                                    80, 88, 96, 100}));
  }
  ::unsetenv("TND_EP_WORLD_SIZE");
  ::unsetenv("TND_EP_RANK");
  EXPECT_FALSE(tnd::convoy_env_present());
}

// ---------------------------------------------------------------------------
// Liveness. Autobench run
// 20261123123343 (4x B300, DeepSeek-V4-Flash, EP4): rank 1 compiled a Triton
// kernel for 51 s inside its first served step, the round deadline (first
// report + 30 s) fired, and the group served 0 requests.
// ---------------------------------------------------------------------------

namespace {

// Wait until every rank's heartbeat link is up (it connects in the ctor).
void wait_links(const std::vector<std::unique_ptr<tnd::ConvoyCoordinator>> &coords) {
  const auto t0 = clk::now();
  for (const auto &c : coords) {
    while (c && !c->beat_link_up() && clk::now() - t0 < std::chrono::seconds(5))
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    ASSERT_TRUE(c == nullptr || c->beat_link_up()) << "a heartbeat link never came up";
  }
  // One more beat, so rank 0 holds every rank's seed.
  std::this_thread::sleep_for(std::chrono::milliseconds(3 * tnd::kConvoyBeatMs));
}

}  // namespace

// The rule at the failing runs' scale, without waiting for them.
TEST(ConvoyLiveness, VerdictOrder) {
  using tnd::ConvoyWait;
  // Autobench run 20261124082801, step 3194, rank 1 as rank 0 saw it: busy
  // 21,940 ms in the step after 3193, 4 ms of it its own compiles, no progress
  // of its own (blocked in the MoE exchange) while rank 0, still in the step,
  // compiled. Warm seed 9,785 ms, slowest step 635 ms.
  tnd::ConvoyWaitFacts f;
  f.round_step = 3194;
  f.round_age_ms = 300;
  f.link_known = true;
  f.silent_ms = 20;
  f.silence_window_ms = 100;
  f.rank_step = 3193;
  f.busy_ms = 21940;
  f.compile_ms = 4;
  f.idle_ms = 21900;
  f.group_idle_ms = 40;
  f.startup_budget_ms = 30000;
  f.bound_ms = tnd::convoy_stall_bound_ms(9785, 635, 30000);
  f.cap_ms = tnd::convoy_busy_cap_ms(tnd::kConvoyBusyCapMs, f.bound_ms);
  // The first rule's bound was 2 x 9,785 = 19,570 ms and it aborted here. The
  // stall bound never falls below the 30 s start-up budget.
  EXPECT_EQ(f.bound_ms, 30000);
  EXPECT_EQ(f.cap_ms, 600000);
  EXPECT_EQ(tnd::convoy_wait_verdict(f), ConvoyWait::kWait);
  // The same rank alone, no peer moving for longer than the bound: a wedge.
  f.group_idle_ms = 30001;
  EXPECT_EQ(tnd::convoy_wait_verdict(f), ConvoyWait::kStalled);
  f.group_idle_ms = 30000;
  EXPECT_EQ(tnd::convoy_wait_verdict(f), ConvoyWait::kWait) << "the bound itself waits";
  // Progressing (a DeepGEMM compile storm, say) but busy past the cap: fail.
  f.group_idle_ms = 0;
  f.busy_ms = 600001;
  EXPECT_EQ(tnd::convoy_wait_verdict(f), ConvoyWait::kBusyPastBound);
  f.busy_ms = 21940;
  // A late beat (sent before the rank completed rounds 3189-3193 in one beat
  // period): alive.
  f.rank_step = 3188;
  EXPECT_EQ(tnd::convoy_wait_verdict(f), ConvoyWait::kWait);
  // A beat naming this round or a later one: desync (composition rule 6).
  f.rank_step = 3194;
  EXPECT_EQ(tnd::convoy_wait_verdict(f), ConvoyWait::kDesync);
  f.rank_step = 3199;
  EXPECT_EQ(tnd::convoy_wait_verdict(f), ConvoyWait::kDesync);
  f.rank_step = 3193;
  // No beat for longer than the window: silent, before the progress rules.
  f.silent_ms = 150;
  f.group_idle_ms = 40000;
  EXPECT_EQ(tnd::convoy_wait_verdict(f), ConvoyWait::kSilent);
  // A closed link wins over everything.
  f.link_closed = true;
  EXPECT_EQ(tnd::convoy_wait_verdict(f), ConvoyWait::kClosed);
  // Never connected: the start-up budget, then fail.
  tnd::ConvoyWaitFacts g;
  g.round_step = 0;
  g.startup_budget_ms = 30000;
  g.round_age_ms = 29000;
  EXPECT_EQ(tnd::convoy_wait_verdict(g), ConvoyWait::kWait);
  g.round_age_ms = 31000;
  EXPECT_EQ(tnd::convoy_wait_verdict(g), ConvoyWait::kNoLink);
  // Before its first rendezvous a rank's busy time is the round's age.
  tnd::ConvoyWaitFacts h = f;
  h.link_closed = false;
  h.silent_ms = 20;
  h.group_idle_ms = 0;
  h.rank_step = -1;
  h.busy_ms = 0;
  h.round_age_ms = 600001;
  EXPECT_EQ(tnd::convoy_wait_verdict(h), ConvoyWait::kBusyPastBound);
  // The bounds from measurements; the budget stands in for a missing seed, and
  // neither bound falls below the start-up budget (the old 30 s deadline).
  EXPECT_EQ(tnd::convoy_stall_bound_ms(60000, 800, 30000), 120000);
  EXPECT_EQ(tnd::convoy_stall_bound_ms(0, 0, 30000), 60000);
  EXPECT_EQ(tnd::convoy_stall_bound_ms(0, 45000, 30000), 90000);
  EXPECT_EQ(tnd::convoy_stall_bound_ms(1000, 200, 30000), 30000);
  EXPECT_EQ(tnd::convoy_busy_cap_ms(600000, 30000), 600000);
  EXPECT_EQ(tnd::convoy_busy_cap_ms(1000, 30000), 30000);
  EXPECT_EQ(tnd::convoy_silence_window_ms(tnd::kConvoyBeatMs, 0), 100);
  EXPECT_EQ(tnd::convoy_silence_window_ms(tnd::kConvoyBeatMs, 180), 360);
}

// A rank busy for 4x the start-up budget, beating all along, is waited for;
// every rank completes every edge. Scaled down: the budget plays the 30 s.
TEST(ConvoyLiveness, ABusyRankThatBeatsIsNotAborted) {
  constexpr int kWorld = 4;
  constexpr int32_t kBudget = 300;
  constexpr int kBusyMs = 4 * kBudget;
  const int32_t port = free_port();
  std::vector<std::unique_ptr<tnd::ConvoyCoordinator>> coords;
  for (int r = 0; r < kWorld; ++r) {
    coords.push_back(std::make_unique<tnd::ConvoyCoordinator>(
        make_cfg(kWorld, r, port, kBudget)));
    coords.back()->set_busy_seed_ms(2000);  // the start-up warm, measured
  }
  wait_links(coords);

  std::vector<std::string> failures(kWorld);
  std::vector<int64_t> done(kWorld, 0);
  auto rank_main = [&](int rank) {
    try {
      for (int64_t e = 0; e < 8; ++e) {
        if (rank == 2 && e == 4)
          std::this_thread::sleep_for(std::chrono::milliseconds(kBusyMs));
        coords[rank]->rendezvous(e, /*T_r=*/4, /*n_prefill=*/0);
        ++done[rank];
      }
    } catch (const std::exception &ex) {
      failures[rank] = ex.what();
    }
  };
  std::vector<std::thread> threads;
  for (int r = 0; r < kWorld; ++r) threads.emplace_back(rank_main, r);
  for (auto &t : threads) t.join();
  for (int r = 0; r < kWorld; ++r) {
    EXPECT_TRUE(failures[r].empty()) << "rank " << r << " aborted: " << failures[r];
    EXPECT_EQ(done[r], 8) << "rank " << r;
  }
  const tnd::ConvoyLivenessStats st = coords[0]->liveness_stats();
  EXPECT_EQ(st.seed_ms, 2000);
  EXPECT_EQ(st.rounds_waited, 1) << "the wait on rank 2 printed its line once";
  EXPECT_EQ(st.longest_wait_rank, 2);
  EXPECT_GE(st.longest_wait_ms, kBusyMs - 100);
  EXPECT_EQ(st.links_open, kWorld);
}

// A rank that is alive but never reports again (a rank stuck in a collective)
// and makes no progress still fails the round loudly, at the stall bound,
// naming rank, step and why.
TEST(ConvoyLiveness, AStuckRankFailsAtTheStallBound) {
  constexpr int kWorld = 3;
  constexpr int32_t kBudget = 200;  // no seed: bound = max(200, 2 x 200) ms
  const int32_t port = free_port();
  std::vector<std::unique_ptr<tnd::ConvoyCoordinator>> coords;
  for (int r = 0; r < kWorld; ++r)
    coords.push_back(std::make_unique<tnd::ConvoyCoordinator>(
        make_cfg(kWorld, r, port, kBudget)));
  wait_links(coords);

  std::vector<std::string> failures(kWorld);
  auto rank_main = [&](int rank) {
    try {
      const int64_t edges = rank == 1 ? 3 : 4;  // rank 1 stops after edge 2
      for (int64_t e = 0; e < edges; ++e)
        coords[rank]->rendezvous(e, /*T_r=*/2, /*n_prefill=*/0);
    } catch (const std::exception &ex) {
      failures[rank] = ex.what();
    }
  };
  const auto t0 = clk::now();
  std::vector<std::thread> threads;
  for (int r = 0; r < kWorld; ++r) threads.emplace_back(rank_main, r);
  for (auto &t : threads) t.join();
  const double wall_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(clk::now() - t0).count();
  for (int r : {0, 2}) {
    ASSERT_FALSE(failures[r].empty()) << "rank " << r << " must abort";
    EXPECT_NE(failures[r].find("rank 1"), std::string::npos) << failures[r];
    EXPECT_NE(failures[r].find("step 3"), std::string::npos) << failures[r];
    EXPECT_NE(failures[r].find("stall bound of 400 ms"), std::string::npos) << failures[r];
    EXPECT_NE(failures[r].find("did not move"), std::string::npos) << failures[r];
  }
  EXPECT_GE(wall_ms, 400) << "not before the bound";
}

namespace {

// Per-rank progress counts for in-process ranks: the process-wide count
// (tnd::convoy_progress) is shared by every rank of one test process.
struct RankProgress {
  std::atomic<uint64_t> n[8];
  RankProgress() {
    for (auto &x : n) x.store(0);
  }
  std::function<uint64_t()> source(int r) {
    return [this, r] { return n[r].load(); };
  }
  // Tick rank r every 10 ms for `ms` (a compile in flight moves the count by
  // one per millisecond; a launch loop, by one per tick).
  void work(int r, int ms) {
    const auto until = clk::now() + std::chrono::milliseconds(ms);
    while (clk::now() < until) {
      n[r].fetch_add(1);
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
  }
};

std::vector<std::unique_ptr<tnd::ConvoyCoordinator>> make_group(
    int world, int32_t port, int32_t budget_ms, int64_t seed_ms, RankProgress &p,
    int32_t cap_ms = tnd::kConvoyBusyCapMs) {
  std::vector<std::unique_ptr<tnd::ConvoyCoordinator>> coords;
  for (int r = 0; r < world; ++r) {
    tnd::ConvoyConfig cfg = make_cfg(world, r, port, budget_ms);
    cfg.progress = p.source(r);
    cfg.busy_cap_ms = cap_ms;
    coords.push_back(std::make_unique<tnd::ConvoyCoordinator>(cfg));
    coords.back()->set_busy_seed_ms(seed_ms);
  }
  wait_links(coords);
  return coords;
}

}  // namespace

// Autobench run 20261124082801, scaled 1:70 (the 21.9 s wait is 1.2 s here,
// the 19.6 s first-rule bound 0.3 s). Ranks 2 and 3 report at once. Rank 0
// compiles (its progress moves) for 4x the stall bound, then reports. Rank 1
// is blocked on rank 0 in the MoE exchange: no progress of its own, and it
// reports 50 ms after rank 0. Every rank completes every edge. The first rule
// failed this round on rank 1 ("busy outside compiles past the busy bound").
TEST(ConvoyLiveness, ARankBlockedOnACompilingPeerIsWaitedFor) {
  constexpr int kWorld = 4;
  constexpr int32_t kBudget = 300;  // seed 150: bound = max(300, 2 x 150) ms
  constexpr int kCompileMs = 1200;
  const int32_t port = free_port();
  RankProgress prog;
  auto coords = make_group(kWorld, port, kBudget, 150, prog);
  std::vector<std::string> failures(kWorld);
  std::vector<int64_t> done(kWorld, 0);
  std::atomic<bool> rank0_reported{false};
  auto rank_main = [&](int rank) {
    try {
      for (int64_t e = 0; e < 4; ++e) {
        if (e == 2 && rank == 0) {
          prog.work(0, kCompileMs);
          rank0_reported.store(true);
        }
        if (e == 2 && rank == 1) {
          while (!rank0_reported.load())
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
          std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        coords[rank]->rendezvous(e, /*T_r=*/4, /*n_prefill=*/1);
        ++done[rank];
      }
    } catch (const std::exception &ex) {
      failures[rank] = ex.what();
    }
  };
  std::vector<std::thread> threads;
  for (int r = 0; r < kWorld; ++r) threads.emplace_back(rank_main, r);
  for (auto &t : threads) t.join();
  for (int r = 0; r < kWorld; ++r) {
    EXPECT_TRUE(failures[r].empty()) << "rank " << r << " aborted: " << failures[r];
    EXPECT_EQ(done[r], 4) << "rank " << r;
  }
  const tnd::ConvoyLivenessStats st = coords[0]->liveness_stats();
  EXPECT_GE(st.longest_wait_ms, kCompileMs) << "the round waited the whole compile";
  EXPECT_GE(st.slowest_step_ms, kCompileMs) << "the compile step is now the slowest";
}

// "A rank busy 22 s with progress is waited for", scaled: rank 2 works for 5x
// the stall bound (its count moving all along) and reports last; the round
// waits. The first rule failed it at 2 x the warm seed.
TEST(ConvoyLiveness, ABusyRankThatProgressesIsWaitedPastTheStallBound) {
  constexpr int kWorld = 3;
  constexpr int32_t kBudget = 200;  // seed 100: bound = max(200, 2 x 100) ms
  const int32_t port = free_port();
  RankProgress prog;
  auto coords = make_group(kWorld, port, kBudget, 100, prog);
  std::vector<std::string> failures(kWorld);
  std::vector<int64_t> done(kWorld, 0);
  auto rank_main = [&](int rank) {
    try {
      for (int64_t e = 0; e < 3; ++e) {
        if (e == 1 && rank == 2) prog.work(2, 5 * kBudget);
        coords[rank]->rendezvous(e, /*T_r=*/2, /*n_prefill=*/0);
        ++done[rank];
      }
    } catch (const std::exception &ex) {
      failures[rank] = ex.what();
    }
  };
  std::vector<std::thread> threads;
  for (int r = 0; r < kWorld; ++r) threads.emplace_back(rank_main, r);
  for (auto &t : threads) t.join();
  for (int r = 0; r < kWorld; ++r) {
    EXPECT_TRUE(failures[r].empty()) << "rank " << r << " aborted: " << failures[r];
    EXPECT_EQ(done[r], 3) << "rank " << r;
  }
}

// A wedge with a peer that moved first: ranks 2 and 3 report; rank 0 makes
// progress for 200 ms and then none; rank 1 makes none at all. The round fails
// one stall bound after rank 0's last progress, naming rank 1 (the longest
// without progress).
TEST(ConvoyLiveness, NoProgressByAnyMissingRankFailsAtTheStallBound) {
  constexpr int kWorld = 4;
  constexpr int32_t kBudget = 300;  // no seed: bound = max(300, 2 x 300) ms
  const int32_t port = free_port();
  RankProgress prog;
  auto coords = make_group(kWorld, port, kBudget, 0, prog);
  std::vector<std::string> failures(kWorld);
  std::atomic<int> parked_failed{0};
  auto rank_main = [&](int rank) {
    try {
      coords[rank]->rendezvous(0, /*T_r=*/2, /*n_prefill=*/0);
      if (rank == 0) prog.work(0, 200);
      if (rank <= 1) {
        // stuck until the parked ranks have failed, then reports late
        while (parked_failed.load() < 2)
          std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }
      coords[rank]->rendezvous(1, /*T_r=*/2, /*n_prefill=*/0);
    } catch (const std::exception &ex) {
      failures[rank] = ex.what();
      if (rank >= 2) parked_failed.fetch_add(1);
    }
  };
  const auto t0 = clk::now();
  std::vector<std::thread> threads;
  for (int r = 0; r < kWorld; ++r) threads.emplace_back(rank_main, r);
  for (auto &t : threads) t.join();
  const double wall_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(clk::now() - t0).count();
  for (int r : {2, 3}) {
    ASSERT_FALSE(failures[r].empty()) << "rank " << r << " must abort";
    EXPECT_NE(failures[r].find("rank 1 "), std::string::npos) << failures[r];
    EXPECT_NE(failures[r].find("step 1"), std::string::npos) << failures[r];
    EXPECT_NE(failures[r].find("stall bound of 600 ms"), std::string::npos) << failures[r];
  }
  for (int r : {0, 1}) EXPECT_FALSE(failures[r].empty()) << "rank " << r << " reported into a dead round";
  // Rank 0 sees a rank's progress at its beats, every 50 ms.
  EXPECT_GE(wall_ms, 200 + 600 - 2 * tnd::kConvoyBeatMs)
      << "not before one bound after rank 0's last progress";
}

// Boundary: a rank that makes progress forever but never reports fails at the
// busy cap, not before (the cap is shortened here; it is 10 min in service).
TEST(ConvoyLiveness, AProgressingRankFailsAtTheBusyCap) {
  constexpr int kWorld = 2;
  constexpr int32_t kBudget = 200;  // bound = max(200, 2 x 200) = 400 ms
  constexpr int32_t kCap = 900;
  const int32_t port = free_port();
  RankProgress prog;
  auto coords = make_group(kWorld, port, kBudget, 0, prog, kCap);
  std::vector<std::string> failures(kWorld);
  std::atomic<bool> stop{false};
  std::thread ticker([&] {
    while (!stop.load()) prog.work(1, 20);
  });
  const auto t0 = clk::now();
  std::thread r0([&] {
    try {
      coords[0]->rendezvous(0, /*T_r=*/1, /*n_prefill=*/0);
    } catch (const std::exception &ex) {
      failures[0] = ex.what();
    }
  });
  r0.join();
  const double wall_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(clk::now() - t0).count();
  stop.store(true);
  ticker.join();
  ASSERT_FALSE(failures[0].empty());
  EXPECT_NE(failures[0].find("rank 1 "), std::string::npos) << failures[0];
  EXPECT_NE(failures[0].find("busy cap of 900 ms"), std::string::npos) << failures[0];
  EXPECT_GE(wall_ms, kCap - 2 * tnd::kConvoyBeatMs) << "not before the cap";
}

// The progress count a beat carries: compiles move it (begin, end, and every
// millisecond in flight); explicit ticks move it.
TEST(ConvoyLiveness, ProgressCountsCompilesAndTicks) {
  const uint64_t p0 = tnd::convoy_progress();
  tnd::convoy_progress_tick();
  EXPECT_EQ(tnd::convoy_progress(), p0 + 1);
  tnd::convoy_compile_begin();
  const uint64_t p1 = tnd::convoy_progress();
  EXPECT_GE(p1, p0 + 2) << "a compile begin is progress";
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  EXPECT_GE(tnd::convoy_progress(), p1 + 19) << "a compile in flight is progress";
  tnd::convoy_compile_end();
  const uint64_t p2 = tnd::convoy_progress();
  std::this_thread::sleep_for(std::chrono::milliseconds(10));
  EXPECT_EQ(tnd::convoy_progress(), p2) << "nothing in flight: the count holds";
}

// The process-wide compile clock the beat reports: time with a compile in
// flight counts, nested compiles count once, an unmatched end changes nothing.
TEST(ConvoyLiveness, CompileClockCountsTimeInFlight) {
  int32_t n = -1;
  const int64_t t0 = tnd::convoy_compile_ns(&n);
  EXPECT_EQ(n, 0);
  tnd::convoy_compile_begin();
  tnd::convoy_compile_begin();  // a second compile on another thread
  std::this_thread::sleep_for(std::chrono::milliseconds(30));
  EXPECT_GE(tnd::convoy_compile_ns(&n) - t0, 30 * 1000000LL);
  EXPECT_EQ(n, 2);
  tnd::convoy_compile_end();
  tnd::convoy_compile_end();
  const int64_t t1 = tnd::convoy_compile_ns(&n);
  EXPECT_EQ(n, 0);
  EXPECT_LT(t1 - t0, 1000 * 1000000LL) << "the two overlapping compiles count once";
  tnd::convoy_compile_end();  // unmatched
  std::this_thread::sleep_for(std::chrono::milliseconds(5));
  EXPECT_EQ(tnd::convoy_compile_ns(&n), t1);
  EXPECT_EQ(n, 0);
}

// ---------------------------------------------------------------------------
// The parked rank's silence check (wait_answer_, convoy_unanswered_ms). The
// first version computed the newest send minus the newest ack. After a stop of
// the whole process (a SIGSTOP, a host stall such as the mmap_lock stall, a
// CPU-quota throttle) both threads wake late; if the beat thread sent first,
// the driver paired that new send with an ack from before the stop and aborted
// a live group. The traces below replay that order on a fake clock.
// ---------------------------------------------------------------------------

namespace {

constexpr int64_t kMs = 1000000;  // ns per ms

// The times the beat thread publishes, written as beat_main_ writes them.
struct FakeLink {
  int64_t last_sent = 0;
  int64_t last_ack = 0;
  int64_t unacked_since = 0;
  void send(int64_t t) {
    if (unacked_since == 0) unacked_since = t;
    last_sent = t;
  }
  void ack(int64_t t) {
    last_ack = t;
    unacked_since = 0;
  }
  // What the first version measured.
  int64_t old_rule_ms() const { return (last_sent - last_ack) / kMs; }
};

// The driver's wait: the watch and its window (no stall measured on the link).
struct FakeDriver {
  tnd::ConvoyAckWatch w;
  const int64_t window = tnd::convoy_silence_window_ms(tnd::kConvoyBeatMs, 50);
  explicit FakeDriver(int64_t start) { w.last_wake_ns = start; }
  int64_t wake(int64_t t, const FakeLink &l) {
    return tnd::convoy_unanswered_ms(w, t, l.unacked_since, l.last_sent,
                                     int64_t{tnd::kConvoyBeatMs} * kMs);
  }
};

// A healthy link: a beat every 50 ms from t0, each acked 0.2 ms later.
FakeLink healthy_link(int64_t t0, int64_t until) {
  FakeLink l;
  l.last_sent = l.last_ack = t0;
  for (int64_t t = t0; t <= until; t += 50 * kMs) {
    l.send(t);
    l.ack(t + kMs / 5);
  }
  return l;
}

}  // namespace

// Both threads wake after a 200 ms stop of the whole process. Whichever runs
// first, the driver does not read the coordinator as stopped.
TEST(ConvoyLiveness, AStopOfThisProcessIsNotASilentCoordinator) {
  const int64_t T = 1000 * kMs;
  {
    // The beat thread runs first: it sends the beat that came due during the
    // stop, and the driver looks before the ack comes back.
    FakeLink l = healthy_link(T, T + 200 * kMs);  // last beat at T+200, acked
    FakeDriver d(T + 160 * kMs);
    EXPECT_EQ(d.wake(T + 210 * kMs, l), 0);
    // Stopped from T+215 to T+415.
    l.send(T + 415 * kMs);
    EXPECT_GT(l.old_rule_ms(), d.window) << "the first version aborted here";
    EXPECT_LE(d.wake(T + 415 * kMs + kMs / 100, l), d.window);
    l.ack(T + 415 * kMs + kMs / 3);
    EXPECT_EQ(d.wake(T + 465 * kMs, l), 0);
  }
  {
    // A beat is in flight when the stop starts. After it the beat thread
    // sends again before it reads the ack waiting in its socket; the driver
    // looks in between.
    FakeLink l = healthy_link(T, T + 200 * kMs);
    FakeDriver d(T + 160 * kMs);
    EXPECT_EQ(d.wake(T + 210 * kMs, l), 0);
    l.send(T + 250 * kMs);  // stopped from T+250.1 to T+450.1
    l.send(T + 450 * kMs + kMs / 10);
    EXPECT_GT(l.old_rule_ms(), d.window) << "the first version aborted here";
    EXPECT_LE(d.wake(T + 450 * kMs + kMs / 5, l), d.window);
    // The driver wakes first instead: the beat thread has not run yet.
    FakeLink l2 = healthy_link(T, T + 200 * kMs);
    FakeDriver d2(T + 160 * kMs);
    EXPECT_EQ(d2.wake(T + 210 * kMs, l2), 0);
    l2.send(T + 250 * kMs);
    EXPECT_LE(d2.wake(T + 450 * kMs + kMs / 5, l2), d2.window);
    // The beat thread then reads the ack and the count starts over.
    l2.ack(T + 450 * kMs + kMs / 2);
    EXPECT_EQ(d2.wake(T + 500 * kMs, l2), 0);
  }
  {
    // Boundary: the beat thread alone stalls after a send (it reads the
    // acks) while the driver wakes on time. No later beat went out, so the
    // coordinator is not called silent.
    FakeLink l = healthy_link(T, T + 200 * kMs);
    FakeDriver d(T + 160 * kMs);
    l.send(T + 250 * kMs);
    for (int64_t t = T + 260 * kMs; t < T + 2000 * kMs; t += 50 * kMs)
      EXPECT_LE(d.wake(t, l), d.window) << "at +" << (t - T) / kMs << " ms";
  }
}

// A coordinator that stops answering is still seen, within 2x the window of
// its last ack, for every phase of the driver's wakes against the beats.
TEST(ConvoyLiveness, ASilentCoordinatorIsSeenWithinTwiceTheWindow) {
  const int64_t T = 1000 * kMs;
  for (int64_t phase = 1; phase < 50; phase += 7) {
    FakeLink l = healthy_link(T, T + 200 * kMs);  // the last ack: T+200.2
    FakeDriver d(T + 100 * kMs + phase * kMs);
    int64_t next_beat = T + 250 * kMs;
    int64_t seen_at = 0;
    for (int64_t t = T + 150 * kMs + phase * kMs; t < T + 1000 * kMs;
         t += 50 * kMs + kMs / 10) {  // the driver wakes 0.1 ms late each time
      while (next_beat <= t) {
        l.send(next_beat);  // never acked
        next_beat += 50 * kMs;
      }
      if (d.wake(t, l) > d.window) {
        seen_at = t;
        break;
      }
    }
    ASSERT_GT(seen_at, 0) << "phase " << phase << ": never seen";
    EXPECT_LE(seen_at - l.last_ack, 2 * d.window * kMs) << "phase " << phase;
  }
}

// The same through the real threads: a fake coordinator acks every beat, then
// stops (alive, never answering). The parked rank aborts, naming the silence,
// soon after the window.
TEST(ConvoyLiveness, AParkedRankAbortsWhenTheCoordinatorStopsAcking) {
  const int32_t port = free_port();
  const int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
  ASSERT_GE(lfd, 0);
  int one = 1;
  ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = htons(static_cast<uint16_t>(port));
  ASSERT_EQ(::bind(lfd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)), 0);
  ASSERT_EQ(::listen(lfd, 8), 0);

  auto rank1 = std::make_unique<tnd::ConvoyCoordinator>(make_cfg(2, 1, port, 3000));
  const int link = ::accept(lfd, nullptr, nullptr);  // the beat link connects first
  ASSERT_GE(link, 0);
  std::atomic<bool> acking{true};
  std::atomic<int64_t> last_ack_ns{0};
  std::thread coordinator([&] {
    char beat[40];
    for (;;) {
      size_t got = 0;
      while (got < sizeof(beat)) {
        const ssize_t r = ::recv(link, beat + got, sizeof(beat) - got, 0);
        if (r <= 0) return;
        got += static_cast<size_t>(r);
      }
      if (!acking.load()) continue;  // alive, reading, never answering
      struct { uint32_t magic, version; int64_t step; } ack{0x544E4842u, 7u, -1};
      ASSERT_EQ(::send(link, &ack, sizeof(ack), 0), static_cast<ssize_t>(sizeof(ack)));
      last_ack_ns.store(clk::now().time_since_epoch().count());
    }
  });
  std::thread stopper([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(400));
    acking.store(false);
  });
  std::string err;
  try {
    rank1->rendezvous(0, /*T_r=*/1, /*n_prefill=*/0);  // parked: no answer comes
  } catch (const std::exception &ex) {
    err = ex.what();
  }
  const int64_t thrown = clk::now().time_since_epoch().count();
  stopper.join();
  EXPECT_NE(err.find("answered no heartbeat"), std::string::npos) << err;
  const int64_t after_ms = (thrown - last_ack_ns.load()) / kMs;
  // The window is 100-200 ms here (2 x the beat, or 2 x a measured ack gap);
  // the bound adds scheduling slack for a loaded CI host.
  EXPECT_LE(after_ms, 2 * 200 + 150) << err;
  std::fprintf(stderr, "[convoy-rig] silent coordinator seen %lld ms after its last ack\n",
               static_cast<long long>(after_ms));
  rank1.reset();  // closes the link: the fake coordinator's reader returns
  coordinator.join();
  ::close(link);
  ::close(lfd);
}

// A rank stopped between its connect and its report must not stop rank 0's
// coordinator. The first version read a new connection's frame inline, with a
// receive timeout of up to 5 s: for as long as that peer stayed stopped, the
// loop acked no beat, so every parked rank (rank 0's own driver first) read
// rank 0 as stopped and aborted the group.
TEST(ConvoyLiveness, APeerStoppedBeforeItsReportDoesNotStopTheCoordinator) {
  constexpr int kWorld = 3;
  const int32_t port = free_port();
  std::vector<std::unique_ptr<tnd::ConvoyCoordinator>> coords;
  for (int r = 0; r < 2; ++r) {  // rank 2 is a raw socket, below
    coords.push_back(std::make_unique<tnd::ConvoyCoordinator>(
        make_cfg(kWorld, r, port, 3000)));
    coords.back()->set_busy_seed_ms(2000);
  }
  wait_links(coords);

  std::vector<std::string> failures(2);
  auto rank_main = [&](int rank, int delay_ms) {
    try {
      std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
      coords[rank]->rendezvous(0, /*T_r=*/1, /*n_prefill=*/0);
    } catch (const std::exception &ex) {
      failures[rank] = ex.what();
    }
  };
  std::thread r0(rank_main, 0, 0);    // parked from the start
  std::thread r1(rank_main, 1, 900);  // busy, beating, reports last

  // Rank 2 connects, is stopped for 500 ms, then sends its report.
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  ASSERT_GE(fd, 0);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = htons(static_cast<uint16_t>(port));
  ASSERT_EQ(::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)), 0);
  std::this_thread::sleep_for(std::chrono::milliseconds(500));
  struct {
    uint32_t magic, version;
    int64_t step;
    int32_t rank, T_r, n_prefill;
    uint32_t shape;
    int32_t max_ctx, prompt_rows;
  } report{0x544E4331u, 7u, 0, 2, 1, 0, 0u, 0, 0};
  static_assert(sizeof(report) == 40, "the v7 report frame");
  ASSERT_EQ(::send(fd, &report, sizeof(report), 0), static_cast<ssize_t>(sizeof(report)));
  timeval tv{3, 0};
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  unsigned char resp[56] = {};
  size_t got = 0;
  while (got < sizeof(resp)) {
    const ssize_t n = ::recv(fd, resp + got, sizeof(resp) - got, 0);
    if (n <= 0) break;
    got += static_cast<size_t>(n);
  }
  r0.join();
  r1.join();
  ::close(fd);
  for (int r = 0; r < 2; ++r)
    EXPECT_TRUE(failures[r].empty()) << "rank " << r << " aborted: " << failures[r];
  ASSERT_EQ(got, sizeof(resp)) << "rank 2 got no answer";
  uint32_t flags = 0;
  std::memcpy(&flags, resp + 20, sizeof(flags));
  EXPECT_EQ(flags & (1u << 31), 0u) << "the round failed";
}
