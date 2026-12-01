// The graph planner's answer on the EP convoy: convoy wire v5
// ( §10.11
// §3.3). Host-only: the coordinator runs over TCP loopback, the planners run
// without a thread (start(false)).
//
// What is pinned here:
//   * a round with rank 0's table gives every rank the same pieces;
//   * a round with no table gives version 0 and one piece of T_group rows;
//   * a v4 report is refused;
//   * a rank whose recordings lack a piece size gets that size back;
//   * the boundaries: the largest bucket, 6 pieces, T_group == 0, a group stop,
//     a prefill round.

#include <gtest/gtest.h>

#include <atomic>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cstdlib>
#include <map>
#include <mutex>

#include "csrc/core/batch_assembler.h"
#include "csrc/core/block_manager.h"
#include "csrc/core/graph_planner.h"
#include "csrc/core/scheduler_core.h"
#include "csrc/distributed/convoy_coordinator.h"
#include "csrc/server/serve_loop.h"

namespace {

using tnd::graphs::ConvoyPieces;
using tnd::graphs::FamilySpec;
using tnd::graphs::GraphPlanner;
using tnd::graphs::Kind;
using tnd::graphs::StepPlan;
using tnd::graphs::kCover;
using tnd::graphs::kEager;
using tnd::graphs::kNone;
using tnd::graphs::kRecUp;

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
                           int32_t max_pieces = 1) {
  tnd::ConvoyConfig cfg;
  cfg.world_size = world;
  cfg.rank = rank;
  cfg.master_addr = "127.0.0.1";
  cfg.port = port;
  cfg.timeout_ms = 5000;
  cfg.graph_buckets = {1, 2, 4, 8, 16, 32, 64, 128};
  cfg.plan_max_pieces = max_pieces;
  return cfg;
}

// A planner with one decode family serving contexts up to ctx_limit, one
// recording per size in `rows`, priced D_b = F + p b (one all-pad replay per
// recording), no eager price. Not threaded.
std::unique_ptr<GraphPlanner> make_planner(const std::vector<int32_t> &rows,
                                           double F = 10.0, double p = 0.15,
                                           int32_t ctx_limit = 1 << 20,
                                           int32_t max_rows = 256) {
  auto gp = std::make_unique<GraphPlanner>();
  FamilySpec s;
  s.kind = Kind::Decode;
  s.ctx_limit = ctx_limit;
  s.max_rows = max_rows;
  s.adapt = false;
  const int fam = gp->add_family(s);
  for (int32_t r : rows) {
    const int slot = gp->add_recording(fam, r, 100.0, 0.0, 1000);
    gp->seed(fam, {slot}, 0, F + p * r);
  }
  gp->start(false);
  return gp;
}

const std::vector<int32_t> kBuckets = {1, 2, 4, 8, 16, 32, 64, 128};

// --- the coordinator-side rule (pure) ---------------------------------------

TEST(ConvoyPlan, NoTableIsOnePieceOfTGroup) {
  const ConvoyPieces p = tnd::convoy_round_plan(nullptr, 64, false, 0, 9000, 1);
  EXPECT_EQ(p.version, 0u);
  EXPECT_EQ(p.npieces, 1);
  EXPECT_EQ(p.rows[0], 64);
}

TEST(ConvoyPlan, OnePieceAnswerIsTheTGroupBucket) {
  // The regression anchor: with T_group a recorded bucket the planner's answer
  // is one replay of exactly T_group rows, so every rank exchanges the bytes it
  // exchanges today.
  auto gp = make_planner(kBuckets);
  for (int32_t T : kBuckets) {
    const ConvoyPieces p = tnd::convoy_round_plan(gp.get(), T, false, 0, 9000, 1);
    EXPECT_EQ(p.version, gp->version()) << T;
    EXPECT_NE(p.version, 0u);
    EXPECT_EQ(p.npieces, 1) << T;
    EXPECT_EQ(p.rows[0], T) << T;
    EXPECT_NE(p.route, kEager) << T;
  }
}

TEST(ConvoyPlan, LargestBucketAndPastIt) {
  auto gp = make_planner(kBuckets);
  const ConvoyPieces at = tnd::convoy_round_plan(gp.get(), 128, false, 0, 9000, 1);
  EXPECT_EQ(at.npieces, 1);
  EXPECT_EQ(at.rows[0], 128);
  // 129 rows: no single recording holds exactly 129, one piece is the cap, so
  // the answer is one eager forward of the padded batch (what a missing bucket
  // gives today).
  const ConvoyPieces past = tnd::convoy_round_plan(gp.get(), 129, false, 0, 9000, 1);
  EXPECT_NE(past.version, 0u);
  EXPECT_EQ(past.route, kEager);
  EXPECT_EQ(past.npieces, 0);
}

TEST(ConvoyPlan, SixPiecesWhenAllowedElseEager) {
  // D_b ~ b: the exact cover 32+16+8+4+2+1 (63.06 ms) beats 32+32 (64.02 ms).
  auto gp = make_planner({1, 2, 4, 8, 16, 32}, 0.01, 1.0);
  const ConvoyPieces six = tnd::convoy_round_plan(gp.get(), 63, false, 0, 9000, 6);
  ASSERT_EQ(six.route, kCover);
  ASSERT_EQ(six.npieces, 6);
  const int32_t want[6] = {32, 16, 8, 4, 2, 1};
  for (int j = 0; j < 6; ++j) EXPECT_EQ(six.rows[j], want[j]) << j;
  const ConvoyPieces one = tnd::convoy_round_plan(gp.get(), 63, false, 0, 9000, 1);
  EXPECT_EQ(one.route, kEager);
  EXPECT_EQ(one.npieces, 0);
}

TEST(ConvoyPlan, IdleAndPrefillAndMultiRowRoundsCarryNoPlan) {
  auto gp = make_planner(kBuckets);
  const ConvoyPieces idle = tnd::convoy_round_plan(gp.get(), 0, false, 0, 0, 1);
  EXPECT_EQ(idle.version, 0u);
  EXPECT_EQ(idle.npieces, 0);
  const ConvoyPieces pf = tnd::convoy_round_plan(gp.get(), 64, true, 0, 9000, 1);
  EXPECT_EQ(pf.version, 0u);
  const ConvoyPieces multi = tnd::convoy_round_plan(gp.get(), 64, false, 1, 9000, 1);
  EXPECT_EQ(multi.version, 0u);
}

TEST(ConvoyPlan, NoFamilyHoldsTheGroupContext) {
  auto gp = make_planner(kBuckets, 10.0, 0.15, /*ctx_limit=*/4096);
  const ConvoyPieces p = tnd::convoy_round_plan(gp.get(), 64, false, 0, 9000, 1);
  EXPECT_EQ(p.version, 0u);
  EXPECT_EQ(p.rows[0], 64);
}

// --- the rank side: piece rows -> this rank's slots --------------------------

TEST(ConvoyPlan, RankMapsPieceRowsToItsOwnSlots) {
  auto r0 = make_planner(kBuckets);
  // Same sizes registered in another order: other slot ids, same rows.
  auto r1 = make_planner({128, 64, 32, 16, 8, 4, 2, 1});
  const ConvoyPieces a = tnd::convoy_round_plan(r0.get(), 32, false, 0, 9000, 1);
  StepPlan sp0, sp1;
  ASSERT_EQ(r0->convoy_plan(9000, 32, a, sp0), 0);
  ASSERT_EQ(r1->convoy_plan(500, 32, a, sp1), 0);
  for (const auto *sp : {&sp0, &sp1}) {
    EXPECT_EQ(sp->version, a.version);
    EXPECT_EQ(sp->decode_n, 32);
    EXPECT_EQ(sp->decode_ring, -1);     // untimed: no fit moves under the convoy
    EXPECT_EQ(sp->prefill_ring, -1);
    EXPECT_EQ(sp->pending, 0);
    EXPECT_EQ(sp->n_row_plans, 0);
  }
  auto slot_of = [](const GraphPlanner &gp, const StepPlan &sp) {
    const uint8_t s = sp.decode_route == kRecUp ? sp.decode.rec_up : sp.decode.rec[0];
    return gp.slot_rows(sp.decode_fam, s);
  };
  EXPECT_EQ(slot_of(*r0, sp0), 32);
  EXPECT_EQ(slot_of(*r1, sp1), 32);
}

TEST(ConvoyPlan, OnePieceMissIsNoPlanNotAnError) {
  // A rank without the T_group recording runs T_group rows eagerly: the same
  // MoE exchange as the replay its peers make, as before wire v5.
  auto r0 = make_planner(kBuckets);
  auto r1 = make_planner({1, 2, 4, 8, 16, 64, 128});   // no 32
  const ConvoyPieces a = tnd::convoy_round_plan(r0.get(), 32, false, 0, 9000, 1);
  ASSERT_EQ(a.npieces, 1);
  StepPlan sp;
  EXPECT_EQ(r1->convoy_plan(9000, 32, a, sp), 0);
  EXPECT_EQ(sp.version, 0u);
  EXPECT_EQ(sp.decode_fam, kNone);
}

TEST(ConvoyPlan, SplitCoverMissReturnsTheMissingSize) {
  auto r0 = make_planner({1, 2, 4, 8, 16, 32}, 0.01, 1.0);
  auto r1 = make_planner({1, 2, 4, 8, 32}, 0.01, 1.0);   // no 16
  const ConvoyPieces split = tnd::convoy_round_plan(r0.get(), 63, false, 0, 9000, 6);
  ASSERT_EQ(split.npieces, 6);
  StepPlan sp;
  EXPECT_EQ(r1->convoy_plan(9000, 63, split, sp), 16);
  EXPECT_EQ(sp.version, 0u);   // no plan on a failed map
}

TEST(ConvoyPlan, NoFamilyOnThisRankRunsItsOwnRuleForOneForward) {
  auto r0 = make_planner(kBuckets);
  auto r1 = make_planner(kBuckets, 10.0, 0.15, /*ctx_limit=*/4096);
  const ConvoyPieces one = tnd::convoy_round_plan(r0.get(), 16, false, 0, 9000, 1);
  StepPlan sp;
  EXPECT_EQ(r1->convoy_plan(9000, 16, one, sp), 0);
  EXPECT_EQ(sp.version, 0u);
  auto six = make_planner({1, 2, 4, 8, 16, 32}, 0.01, 1.0);
  const ConvoyPieces split = tnd::convoy_round_plan(six.get(), 63, false, 0, 9000, 6);
  ASSERT_EQ(split.npieces, 6);
  EXPECT_EQ(r1->convoy_plan(9000, 63, split, sp), -1);
}

// --- the wire ------------------------------------------------------------------

TEST(ConvoyPlan, PublishedTableGivesEveryRankTheSamePieces) {
  constexpr int kWorld = 3;
  const int32_t port = free_port();
  auto planner = make_planner(kBuckets);
  std::vector<std::unique_ptr<tnd::ConvoyCoordinator>> coords;
  for (int r = 0; r < kWorld; ++r)
    coords.push_back(std::make_unique<tnd::ConvoyCoordinator>(make_cfg(kWorld, r, port)));
  coords[0]->set_graph_planner(planner.get());

  // Per edge: rank r reports T = rows[e][r], a decode-only schedule, and a
  // context; edge 3 has a prefilling rank, edge 4 is idle.
  const int32_t T[6][kWorld] = {{3, 7, 1}, {40, 2, 9}, {128, 1, 0},
                                {5, 9, 2}, {0, 0, 0}, {16, 16, 16}};
  const int32_t ctx[6][kWorld] = {{100, 9000, 5}, {1, 2, 3}, {7, 7, 7},
                                  {10, 10, 10}, {0, 0, 0}, {50, 60, 70}};
  std::vector<std::vector<tnd::ConvoyState>> seen(kWorld);
  std::vector<std::string> fail(kWorld);
  auto drive = [&](int r) {
    try {
      for (int e = 0; e < 6; ++e) {
        const int32_t pf = (e == 3 && r == 1) ? 1 : 0;
        seen[r].push_back(coords[r]->rendezvous(e, T[e][r], pf, 0, T[e][r] > 0,
                                                false, false, false, ctx[e][r]));
      }
    } catch (const std::exception &ex) {
      fail[r] = ex.what();
    }
  };
  std::vector<std::thread> th;
  for (int r = 0; r < kWorld; ++r) th.emplace_back(drive, r);
  for (auto &t : th) t.join();
  for (int r = 0; r < kWorld; ++r) ASSERT_TRUE(fail[r].empty()) << fail[r];

  const int32_t want_T[6] = {8, 64, 128, 16, 0, 16};
  for (int e = 0; e < 6; ++e) {
    const tnd::ConvoyState &s0 = seen[0][e];
    EXPECT_EQ(s0.T_group, want_T[e]) << e;
    for (int r = 1; r < kWorld; ++r) {
      const tnd::ConvoyState &s = seen[r][e];
      EXPECT_EQ(s.plan.version, s0.plan.version) << e;
      EXPECT_EQ(s.plan.route, s0.plan.route) << e;
      ASSERT_EQ(s.plan.npieces, s0.plan.npieces) << e;
      EXPECT_EQ(std::memcmp(s.plan.rows, s0.plan.rows, sizeof s.plan.rows), 0) << e;
    }
    if (e == 3 || e == 4) {
      EXPECT_EQ(s0.plan.version, 0u) << e;   // a prefill round, an idle round
    } else {
      EXPECT_EQ(s0.plan.version, planner->version()) << e;
      EXPECT_EQ(s0.plan.npieces, 1) << e;
      EXPECT_EQ(s0.plan.rows[0], want_T[e]) << e;
    }
  }
}

TEST(ConvoyPlan, NoTableOnTheWireIsOnePieceOfTGroup) {
  const int32_t port = free_port();
  tnd::ConvoyCoordinator c0(make_cfg(2, 0, port)), c1(make_cfg(2, 1, port));
  tnd::ConvoyState s0, s1;
  std::thread t([&] { s1 = c1.rendezvous(0, 20, 0, 0, true, false, false, false, 300); });
  s0 = c0.rendezvous(0, 3, 0, 0, true, false, false, false, 100);
  t.join();
  for (const auto *s : {&s0, &s1}) {
    EXPECT_EQ(s->T_group, 32);
    EXPECT_EQ(s->plan.version, 0u);
    EXPECT_EQ(s->plan.npieces, 1);
    EXPECT_EQ(s->plan.rows[0], 32);
  }
}

TEST(ConvoyPlan, GroupStopCarriesNoPlan) {
  const int32_t port = free_port();
  auto planner = make_planner(kBuckets);
  tnd::ConvoyCoordinator c0(make_cfg(2, 0, port)), c1(make_cfg(2, 1, port));
  c0.set_graph_planner(planner.get());
  tnd::ConvoyState s0, s1;
  std::thread t([&] {
    s1 = c1.rendezvous(0, 4, 0, 0, true, /*leaving_r=*/true, false, false, 10);
  });
  s0 = c0.rendezvous(0, 4, 0, 0, true, false, false, false, 10);
  t.join();
  for (const auto *s : {&s0, &s1}) {
    EXPECT_TRUE(s->group_stop);
    EXPECT_EQ(s->T_group, 0);
    EXPECT_EQ(s->plan.version, 0u);
    EXPECT_EQ(s->plan.npieces, 0);
  }
}

TEST(ConvoyPlan, VersionFourReportIsRefused) {
  // A rank still on wire v4 sends a 32-byte frame with version 4. The
  // coordinator drops the peer without an answer; the round never counts it.
  const int32_t port = free_port();
  tnd::ConvoyCoordinator c0(make_cfg(2, 0, port));
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  ASSERT_GE(fd, 0);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = htons(static_cast<uint16_t>(port));
  ASSERT_EQ(::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)), 0);
  struct V4Report {
    uint32_t magic, version;
    int64_t step_id;
    int32_t rank, T_r, n_prefill_rows;
    uint32_t shape;
  } v4{0x544E4331u, 4u, 0, 1, 4, 0, 0u};
  static_assert(sizeof(V4Report) == 32, "v4 frame");
  // Pad to the v5 length, so the coordinator reads a whole frame and refuses
  // it on its version field, not on a short read.
  char buf[40] = {};
  std::memcpy(buf, &v4, sizeof v4);
  ASSERT_EQ(::send(fd, buf, sizeof buf, 0), static_cast<ssize_t>(sizeof buf));
  timeval tv{2, 0};
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
  char resp[56];
  const ssize_t got = ::recv(fd, resp, sizeof resp, 0);
  ::close(fd);
  EXPECT_EQ(got, 0) << "the coordinator answered a v4 report";
}

TEST(ConvoyPlan, EnvBridgeKeepsOnePiece) {
  ::setenv("TND_EP_WORLD_SIZE", "2", 1);
  EXPECT_EQ(tnd::convoy_config_from_env(128).plan_max_pieces, 1);
  ::unsetenv("TND_EP_WORLD_SIZE");
}

// --- the batch assembler attaches the convoy plan -------------------------------

TEST(ConvoyPlan, AssemblerAttachesTheConvoyPlanToADecodePaddedBatch) {
  tnd::BlockManager bm(256, 16, 64, false);
  tnd::SchedulerCore sched(bm, 2048, 64, 16, false);
  tnd::BatchAssembler asm_(64, 128, 2048, 16);
  auto gp = make_planner(kBuckets);
  asm_.set_graph_planner(gp.get());
  std::vector<int32_t> toks = {1, 2, 3, 4, 5};
  for (uint64_t id = 1; id <= 3; ++id) sched.add_request(id, toks.data(), 5, 8);
  auto b1 = asm_.assemble(sched.schedule(), bm, sched);
  const uint64_t ids[] = {b1.req_ids[0], b1.req_ids[1], b1.req_ids[2]};
  const int32_t out[] = {7, 7, 7};
  const bool fin[] = {false, false, false};
  sched.update_from_output(tnd::ModelOutput{3, ids, nullptr, out, fin});
  const tnd::ScheduleResult &s2 = sched.schedule();
  ASSERT_EQ(s2.total_tokens, 3);

  // The serve loop's max_ctx (num_computed + num_scheduled) is the context
  // the assembler reports as max_seq_len.
  int32_t max_ctx = 0;
  for (int32_t k = 0; k < s2.num_scheduled; ++k)
    max_ctx = std::max(max_ctx, s2.num_computed_tokens[k] + s2.num_scheduled_tokens[k]);

  const ConvoyPieces a = tnd::convoy_round_plan(gp.get(), 4, false, 0, max_ctx, 1);
  StepPlan sp;
  ASSERT_EQ(gp->convoy_plan(max_ctx, 4, a, sp), 0);
  asm_.set_convoy_plan(sp);
  auto b2 = asm_.assemble(s2, bm, sched, /*pad_to_tokens=*/4, /*pad_as_prefill=*/false);
  EXPECT_EQ(b2.max_seq_len, max_ctx);
  ASSERT_EQ(b2.num_decodes, 4);
  EXPECT_EQ(b2.plan->version, gp->version());
  EXPECT_EQ(b2.plan->decode_n, 4);
  EXPECT_EQ(b2.plan->decode_ring, -1);
  const uint8_t slot =
      b2.plan->decode_route == kRecUp ? b2.plan->decode.rec_up : b2.plan->decode.rec[0];
  EXPECT_EQ(gp->slot_rows(b2.plan->decode_fam, slot), 4);

  // Used once: the next padded assemble without a new answer carries no plan,
  // and it never reads this rank's own table.
  auto b3 = asm_.assemble(s2, bm, sched, /*pad_to_tokens=*/4, /*pad_as_prefill=*/false);
  EXPECT_EQ(b3.plan->version, 0u);
  // A prefill-padded batch never takes a decode plan.
  asm_.set_convoy_plan(sp);
  auto b4 = asm_.assemble(s2, bm, sched, /*pad_to_tokens=*/8, /*pad_as_prefill=*/true);
  EXPECT_EQ(b4.plan->version, 0u);
  // Rows that do not match the answer (a force-pad probe: 8 rows, plan for 4).
  asm_.set_convoy_plan(sp);
  auto b5 = asm_.assemble(s2, bm, sched, /*pad_to_tokens=*/8, /*pad_as_prefill=*/false);
  EXPECT_EQ(b5.plan->version, 0u);
}

// --- the serve loop, world 1 (sync and async) and world 2 (a missing size) ---------

struct PlanSeen {
  int32_t num_reqs = 0, num_prefills = 0;
  uint32_t version = 0;
  int32_t decode_n = 0, piece_rows = 0;
};

PlanSeen see(const tnd::BatchAssembler::AssembledBatch &b, const GraphPlanner &gp) {
  PlanSeen s;
  s.num_reqs = b.num_reqs;
  s.num_prefills = b.num_prefills;
  if (b.plan != nullptr) {
    s.version = b.plan->version;
    s.decode_n = b.plan->decode_n;
    if (s.version != 0) {
      const uint8_t slot = b.plan->decode_route == kRecUp ? b.plan->decode.rec_up
                                                          : b.plan->decode.rec[0];
      s.piece_rows = slot == kNone ? 0 : gp.slot_rows(b.plan->decode_fam, slot);
    }
  }
  return s;
}

void set_world(const char *world, int32_t port) {
  ::setenv("TND_EP_WORLD_SIZE", world, 1);
  ::setenv("TND_EP_WORLD1", "1", 1);
  ::setenv("TND_EP_RANK", "0", 1);
  const std::string p = std::to_string(port);
  ::setenv("TND_EP_CONVOY_PORT", p.c_str(), 1);
}

void clear_world() {
  for (const char *k : {"TND_EP_WORLD_SIZE", "TND_EP_WORLD1", "TND_EP_RANK",
                        "TND_EP_CONVOY_PORT", "TND_EP_CONVOY_TIMEOUT_MS"})
    ::unsetenv(k);
}

void expect_decode_steps_planned(const std::vector<PlanSeen> &seen, const GraphPlanner &gp) {
  int decode_steps = 0;
  for (const PlanSeen &s : seen) {
    if (s.num_prefills > 0) {
      EXPECT_EQ(s.version, 0u) << "a prefill step carries no convoy plan";
      continue;
    }
    ++decode_steps;
    // The regression anchor: one replay of exactly the padded rows, the bucket
    // the one-bucket rule replays today.
    EXPECT_EQ(s.version, gp.version());
    EXPECT_EQ(s.decode_n, s.num_reqs);
    EXPECT_EQ(s.piece_rows, s.num_reqs);
  }
  EXPECT_GT(decode_steps, 0);
}

TEST(ConvoyPlan, SyncServeLoopStepsCarryRankZeroPlan) {
  const int32_t port = free_port();
  set_world("1", port);
  auto gp = make_planner({1, 2, 4, 8});
  std::mutex mu;
  std::vector<PlanSeen> seen;
  tnd::server::ForwardSampleFn stub =
      [&](const tnd::BatchAssembler::AssembledBatch &b, const tnd::server::ServerSamplingParams &,
          const std::vector<std::vector<int32_t>> *, const tnd::server::RowSampling *,
          uint64_t *rid, int32_t *tok, bool *fin, int32_t *, int32_t *, int32_t *) -> int32_t {
    {
      std::lock_guard<std::mutex> lk(mu);
      seen.push_back(see(b, *gp));
    }
    for (int32_t i = 0; i < b.num_reqs; ++i) {
      rid[i] = b.req_ids[i];
      tok[i] = 5;
      fin[i] = false;
    }
    return b.num_reqs;
  };
  {
    tnd::server::ServeConfig cfg;
    cfg.num_blocks = 256;
    cfg.max_num_seqs = 8;
    cfg.max_num_tokens = 4096;
    tnd::server::ServeLoop loop(cfg, stub,
                                [](const std::vector<int32_t> &ids) { return std::string(ids.size(), 'x'); });
    loop.set_graph_planner(gp.get());
    loop.open_for_test();
    for (int i = 0; i < 3; ++i) {
      tnd::server::ServerSamplingParams sp;
      sp.max_new_tokens = 4;
      ASSERT_TRUE(loop.submit({1, 2, 3}, sp, std::make_shared<tnd::server::CollectingSink>())
                      .accepted);
    }
    loop.run_until_drained_for_test(40);
    EXPECT_FALSE(loop.fatal());
  }
  clear_world();
  expect_decode_steps_planned(seen, *gp);
}

TEST(ConvoyPlan, AsyncServeLoopStepsCarryRankZeroPlan) {
  const int32_t port = free_port();
  set_world("1", port);
  auto gp = make_planner({1, 2, 4, 8});
  std::mutex mu;
  std::vector<PlanSeen> seen;
  std::map<int32_t, std::vector<uint64_t>> pending;
  tnd::server::AsyncForwardFns fns;
  fns.launch = [&](const tnd::BatchAssembler::AssembledBatch &b,
                   const tnd::server::ServerSamplingParams &, const tnd::server::RowSampling *,
                   int32_t slot) {
    std::lock_guard<std::mutex> lk(mu);
    seen.push_back(see(b, *gp));
    pending[slot] = std::vector<uint64_t>(b.req_ids, b.req_ids + b.num_reqs);
  };
  fns.collect = [&](int32_t slot, uint64_t *rid, int32_t *tok, bool *fin) -> int32_t {
    std::vector<uint64_t> rows;
    {
      std::lock_guard<std::mutex> lk(mu);
      rows = std::move(pending.at(slot));
      pending.erase(slot);
    }
    for (size_t i = 0; i < rows.size(); ++i) {
      rid[i] = rows[i];
      tok[i] = 5;
      fin[i] = false;
    }
    return static_cast<int32_t>(rows.size());
  };
  tnd::server::ForwardSampleFn no_sync =
      [](const tnd::BatchAssembler::AssembledBatch &, const tnd::server::ServerSamplingParams &,
         const std::vector<std::vector<int32_t>> *, const tnd::server::RowSampling *, uint64_t *,
         int32_t *, bool *, int32_t *, int32_t *, int32_t *) -> int32_t {
    ADD_FAILURE() << "the synchronous forward ran in async mode";
    return 0;
  };
  {
    tnd::server::ServeConfig cfg;
    cfg.num_blocks = 256;
    cfg.max_num_seqs = 8;
    cfg.max_num_tokens = 4096;
    tnd::server::ServeLoop loop(cfg, no_sync,
                                [](const std::vector<int32_t> &ids) { return std::string(ids.size(), 'x'); });
    loop.set_graph_planner(gp.get());
    loop.open_for_test();
    ASSERT_TRUE(loop.set_async_forward(fns));
    for (int i = 0; i < 3; ++i) {
      tnd::server::ServerSamplingParams sp;
      sp.max_new_tokens = 6;
      ASSERT_TRUE(loop.submit({1, 2, 3}, sp, std::make_shared<tnd::server::CollectingSink>())
                      .accepted);
    }
    loop.run_until_drained_for_test(80);
    EXPECT_FALSE(loop.fatal());
  }
  clear_world();
  expect_decode_steps_planned(seen, *gp);
}

TEST(ConvoyPlan, ARankMissingTheOnePieceKeepsServingWithItsOwnRule) {
  // Rank 0 records 4 rows, rank 1 does not. Each decode round agrees on
  // T_group = 4 and rank 0's plan is one 4-row replay. Rank 1 gets no plan and
  // runs its 4 rows by its own rule (eager here), the same MoE exchange: the
  // group keeps serving and every request finishes.
  const int32_t port = free_port();
  set_world("2", port);
  ::setenv("TND_EP_CONVOY_TIMEOUT_MS", "5000", 1);
  auto gp0 = make_planner({1, 2, 4, 8});
  auto gp1 = make_planner({1, 2, 8});
  std::mutex mu;
  std::vector<PlanSeen> seen[2];
  auto stub = [&](int rank) {
    return tnd::server::ForwardSampleFn(
        [&, rank](const tnd::BatchAssembler::AssembledBatch &b,
                  const tnd::server::ServerSamplingParams &,
                  const std::vector<std::vector<int32_t>> *, const tnd::server::RowSampling *,
                  uint64_t *rid, int32_t *tok, bool *fin, int32_t *, int32_t *,
                  int32_t *) -> int32_t {
          {
            std::lock_guard<std::mutex> lk(mu);
            seen[rank].push_back(see(b, rank == 0 ? *gp0 : *gp1));
          }
          for (int32_t i = 0; i < b.num_reqs; ++i) {
            rid[i] = b.req_ids[i];
            tok[i] = 5;
            fin[i] = false;
          }
          return b.num_reqs;
        });
  };
  auto decode = [](const std::vector<int32_t> &ids) { return std::string(ids.size(), 'x'); };
  tnd::server::ServeConfig cfg;
  cfg.num_blocks = 256;
  cfg.max_num_seqs = 8;
  cfg.max_num_tokens = 4096;
  ::setenv("TND_EP_RANK", "0", 1);
  tnd::server::ServeLoop loop0(cfg, stub(0), decode);
  ::setenv("TND_EP_RANK", "1", 1);
  tnd::server::ServeLoop loop1(cfg, stub(1), decode);
  loop0.set_graph_planner(gp0.get());
  loop1.set_graph_planner(gp1.get());
  loop0.open_for_test();
  loop1.open_for_test();
  std::vector<std::shared_ptr<tnd::server::CollectingSink>> sinks;
  for (auto *loop : {&loop0, &loop1}) {
    for (int i = 0; i < 3; ++i) {
      tnd::server::ServerSamplingParams sp;
      sp.max_new_tokens = 4;
      auto s = std::make_shared<tnd::server::CollectingSink>();
      ASSERT_TRUE(loop->submit({1, 2, 3}, sp, s).accepted);
      sinks.push_back(s);
    }
  }
  std::thread t0([&] { loop0.run_until_drained_for_test(400); });
  std::thread t1([&] { loop1.run_until_drained_for_test(400); });
  t0.join();
  t1.join();
  clear_world();
  EXPECT_FALSE(loop0.fatal());
  EXPECT_FALSE(loop1.fatal()) << "a one-piece miss stopped the rank";
  for (auto &s : sinks) {
    EXPECT_TRUE(s->done);
    EXPECT_EQ(s->deltas.size(), 4u);
  }
  int decode1 = 0;
  for (const PlanSeen &s : seen[1]) {
    if (s.num_prefills > 0) continue;
    ++decode1;
    EXPECT_EQ(s.version, 0u) << "rank 1 carried a plan it holds no recording for";
    EXPECT_EQ(s.num_reqs, 4) << "rank 1 runs T_group rows";
  }
  EXPECT_GT(decode1, 0);
  EXPECT_GT(loop1.convoy_plan_misses(), 0);
  EXPECT_EQ(loop0.convoy_plan_misses(), 0);
  expect_decode_steps_planned(seen[0], *gp0);
}

}  // namespace
