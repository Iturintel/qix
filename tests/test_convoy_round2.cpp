// KV-cache round 2 through the EP convoy step path
// (round 2 under EP, row B).
//
// Expert parallelism (EP): each rank is one process with its own requests,
// scheduler and KV pool; the ranks step together through the convoy
// (csrc/distributed/convoy_coordinator.h). Under the convoy the serve loop
// splits a step into a schedule (step_schedule_raw / schedule_ahead_raw), a
// rendezvous, and an assemble padded to the group's T_group
// (assemble_padded_raw / assemble_ahead_padded_raw). These tests run two real
// ServeLoops in one process over a real TCP coordinator and check that the
// round-2 scheduler features act there as they do on step_raw:
//
//   * the stay set keeps a finished conversation's blocks for its next turn
//     (synchronous and async loop);
//   * with aligned admission on, a request the stay set keeps waiting does not
//     hold the group: every request finishes, a new turn on the other rank
//     still runs within the hold, and both ranks run the same steps;
//   * the host-RAM tier's copy lists ride the rank's own padded batch, on a
//     rank whose peer has no tier.

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include "csrc/server/serve_loop.h"

namespace tnd {
namespace {

using server::CollectingSink;
using server::ServeConfig;
using server::ServeLoop;
using server::ServerSamplingParams;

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
  const int32_t port = ntohs(addr.sin_port);
  ::close(fd);
  return port;
}

// Sets environment names for one test and unsets every one of them after.
struct Env {
  std::vector<std::string> names;
  void set(const char *k, const std::string &v) {
    ::setenv(k, v.c_str(), 1);
    names.emplace_back(k);
  }
  void unset(const char *k) { ::unsetenv(k); }
  ~Env() {
    for (const auto &k : names)
      ::unsetenv(k.c_str());
  }
};

// A sink whose finish can be polled from another thread.
class DoneSink : public CollectingSink {
public:
  std::atomic<bool> finished{false};
  void on_finish(uint64_t id, const std::string &fr) override {
    CollectingSink::on_finish(id, fr);
    finished.store(true, std::memory_order_release);
  }
};

std::vector<int32_t> tokens(int32_t base, int32_t n) {
  std::vector<int32_t> t(n);
  for (int32_t i = 0; i < n; ++i)
    t[i] = base + i;
  return t;
}

std::vector<int32_t> concat(std::vector<int32_t> a, const std::vector<int32_t> &b) {
  a.insert(a.end(), b.begin(), b.end());
  return a;
}

// What one rank's forward saw at one step.
struct Seen {
  int32_t real_rows = 0, real_prefills = 0, tokens = 0, spills = 0, restores = 0;
  int32_t prompt_tokens = 0;  // real multi-token rows' tokens
};

// One rank's echo forward: every row (pads included) gets token 5, as the
// Python runner returns them. Records each step; sleeps `sleep_us` so a
// submission from the test thread lands between steps.
struct Rank {
  int32_t max_num_seqs;
  int32_t sleep_us;
  // The sync forward also sleeps this long per real prompt token, so a timed
  // step looks like a GPU's: a fixed part plus a part per prompt token.
  int32_t us_per_prompt_token = 0;
  std::mutex mu;
  std::vector<Seen> seen;
  std::map<int32_t, std::vector<uint64_t>> pending;  // async: slot -> rows

  Rank(int32_t mns, int32_t us) : max_num_seqs(mns), sleep_us(us) {}

  int32_t steps() {
    std::lock_guard<std::mutex> lk(mu);
    return static_cast<int32_t>(seen.size());
  }

  Seen record(const tnd::BatchAssembler::AssembledBatch &b) {
    Seen s;
    s.tokens = b.num_tokens;
    for (int32_t i = 0; i < b.num_reqs; ++i) {
      if (tnd::BatchAssembler::is_pad_req_id(b.req_ids[i], max_num_seqs))
        continue;
      ++s.real_rows;
      const int32_t q = b.query_start_loc[i + 1] - b.query_start_loc[i];
      if (q > 1) {
        ++s.real_prefills;
        s.prompt_tokens += q;
      }
    }
    if (b.host_copies != nullptr) {
      s.spills = static_cast<int32_t>(b.host_copies->spill_blocks.size());
      s.restores = static_cast<int32_t>(b.host_copies->restore_slots.size());
    }
    std::lock_guard<std::mutex> lk(mu);
    seen.push_back(s);
    return s;
  }

  server::ForwardSampleFn sync_fn() {
    return [this](const tnd::BatchAssembler::AssembledBatch &b,
                  const ServerSamplingParams &,
                  const std::vector<std::vector<int32_t>> *,
                  const tnd::server::RowSampling *, uint64_t *rid, int32_t *tok,
                  bool *fin, int32_t *, int32_t *, int32_t *) -> int32_t {
      const Seen st = record(b);
      for (int32_t i = 0; i < b.num_reqs; ++i) {
        rid[i] = b.req_ids[i];
        tok[i] = 5;
        fin[i] = false;
      }
      const int64_t us = sleep_us + int64_t{us_per_prompt_token} * st.prompt_tokens;
      if (us > 0)
        std::this_thread::sleep_for(std::chrono::microseconds(us));
      return b.num_reqs;
    };
  }

  server::AsyncForwardFns async_fns() {
    server::AsyncForwardFns f;
    f.launch = [this](const tnd::BatchAssembler::AssembledBatch &b,
                      const ServerSamplingParams &, const tnd::server::RowSampling *,
                      int32_t slot) {
      record(b);
      std::vector<uint64_t> rows(b.req_ids, b.req_ids + b.num_reqs);
      std::lock_guard<std::mutex> lk(mu);
      pending[slot] = std::move(rows);
    };
    f.collect = [this](int32_t slot, uint64_t *rid, int32_t *tok, bool *fin) -> int32_t {
      if (sleep_us > 0)
        std::this_thread::sleep_for(std::chrono::microseconds(sleep_us));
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
    return f;
  }
};

server::ForwardSampleFn no_sync_forward() {
  return [](const tnd::BatchAssembler::AssembledBatch &, const ServerSamplingParams &,
            const std::vector<std::vector<int32_t>> *, const tnd::server::RowSampling *,
            uint64_t *, int32_t *, bool *, int32_t *, int32_t *, int32_t *) -> int32_t {
    ADD_FAILURE() << "the synchronous forward ran in async mode";
    return 0;
  };
}

server::DecodeFn x_decode() {
  return [](const std::vector<int32_t> &ids) { return std::string(ids.size(), 'x'); };
}

// Two ranks of one convoy group. Rank-specific environment (a host tier on
// rank 0 only) goes in `rank0_env`, set while rank 0's loop is built.
struct Group {
  Env env;
  ServeConfig cfg;
  Rank r0, r1;
  std::unique_ptr<ServeLoop> loop0, loop1;

  Group(ServeConfig c, bool async, int32_t sleep_us,
        const std::vector<std::pair<const char *, std::string>> &rank0_env = {})
      : cfg(c), r0(c.max_num_seqs, sleep_us), r1(c.max_num_seqs, sleep_us) {
    const int32_t port = free_port();
    EXPECT_GT(port, 0);
    env.set("TND_EP_WORLD_SIZE", "2");
    env.set("TND_EP_CONVOY_PORT", std::to_string(port));
    env.set("TND_EP_CONVOY_TIMEOUT_MS", "10000");
    env.set("TND_EP_RANK", "0");
    for (const auto &kv : rank0_env)
      env.set(kv.first, kv.second);
    loop0 = std::make_unique<ServeLoop>(cfg, async ? no_sync_forward() : r0.sync_fn(),
                                        x_decode());
    for (const auto &kv : rank0_env)
      env.unset(kv.first);
    env.set("TND_EP_RANK", "1");
    loop1 = std::make_unique<ServeLoop>(cfg, async ? no_sync_forward() : r1.sync_fn(),
                                        x_decode());
    loop0->open_for_test();
    loop1->open_for_test();
    if (async) {
      EXPECT_TRUE(loop0->set_async_forward(r0.async_fns()));
      EXPECT_TRUE(loop1->set_async_forward(r1.async_fns()));
    }
  }

  // Both drivers until the group drains (a group-idle round on both ranks).
  void drain(int max_steps = 4000) {
    std::thread t0([&] { loop0->run_until_drained_for_test(max_steps); });
    std::thread t1([&] { loop1->run_until_drained_for_test(max_steps); });
    t0.join();
    t1.join();
  }
};

std::shared_ptr<DoneSink> submit(ServeLoop &loop, const std::vector<int32_t> &prompt,
                                 int32_t max_new) {
  auto s = std::make_shared<DoneSink>();
  ServerSamplingParams sp;
  sp.max_new_tokens = max_new;
  EXPECT_TRUE(loop.submit(prompt, sp, s).accepted);
  return s;
}

bool wait_for(const std::function<bool()> &pred, int ms = 10000) {
  const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
  while (std::chrono::steady_clock::now() < end) {
    if (pred())
      return true;
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
  return false;
}

// ---------------------------------------------------------------------------
// Stay set under the convoy.
//
// The scenario of tests/test_kv_admission.cpp StaySet.AMissNeverTakesPartOfA
// PinnedConversation, on rank 0 of a two-rank group. Pool 20 blocks of 16
// tokens. R (16 tokens + 40 output, need 4 blocks) runs throughout.
// Conversation A comes back once (A1 -> A2): A2's finish pins its 9 blocks.
// N (160 + 16, need 11) arrives: with the stay set the fit cap counts the pins
// (4 + 9 + 11 > 20) and N waits; without it N's allocation takes A's deepest
// blocks. A3 then hits all 144 tokens with the stay set, fewer without.
// ---------------------------------------------------------------------------
struct StayRun {
  int64_t a3_cached = -1;
  bool all_done = false;
  bool lockstep = false;
  bool fatal = false;
  int32_t rank1_prompt_after = -1;  // rank-1 steps from its late turn to its prompt
  int64_t samples0 = 0;             // step-time samples rank 0 fed (async loop only)
};

StayRun run_stay(bool stay, bool async, const char *align_hold) {
  StayRun out;
  ServeConfig cfg;
  cfg.num_blocks = 20;
  cfg.block_size = 16;
  cfg.max_num_seqs = 8;
  cfg.max_num_tokens = 512;
  std::vector<std::pair<const char *, std::string>> none;
  Env admission;
  admission.set("TND_LPM_SCHEDULING", "1");
  admission.set("TND_KV_FIT_CAP", "1");
  admission.set("TND_KV_FIT_CAP_LINGER", "1");
  admission.set("TND_KV_STAY_SET", stay ? "1" : "0");
  if (align_hold != nullptr)
    admission.set("TND_EP_CONVOY_ALIGN_PREFILL", align_hold);
  Group g(cfg, async, /*sleep_us=*/2000, none);
  EXPECT_EQ(g.loop0->kv_stay_set(), stay) << "the stay set must turn on under the convoy";

  std::vector<std::shared_ptr<DoneSink>> sinks;
  auto r = submit(*g.loop0, tokens(9000, 16), 40);
  const auto a1 = tokens(100, 128);
  auto s1 = submit(*g.loop0, a1, 1);
  auto q = submit(*g.loop1, tokens(20000, 32), 3);
  sinks = {r, s1, q};

  std::thread t0([&] { g.loop0->run_until_drained_for_test(4000); });
  std::thread t1([&] { g.loop1->run_until_drained_for_test(4000); });

  EXPECT_TRUE(wait_for([&] { return s1->finished.load(); })) << "A1 never finished";
  const auto a2 = concat(a1, tokens(7000, 16));
  auto s2 = submit(*g.loop0, a2, 1);
  EXPECT_TRUE(wait_for([&] { return s2->finished.load(); })) << "A2 never finished";
  auto n = submit(*g.loop0, tokens(5000, 160), 16);
  const int32_t at = g.r0.steps();
  EXPECT_TRUE(wait_for([&] { return g.r0.steps() >= at + 3; }));
  auto s3 = submit(*g.loop0, concat(a2, tokens(8000, 16)), 1);
  // A new turn on rank 1 while rank 0's N may be held by the pins.
  const int32_t late_at = g.r1.steps();
  auto late = submit(*g.loop1, tokens(30000, 48), 2);
  sinks.insert(sinks.end(), {s2, n, s3, late});

  t0.join();
  t1.join();

  out.a3_cached = s3->cached_tokens;
  out.all_done = true;
  for (auto &s : sinks)
    out.all_done = out.all_done && s->finished.load();
  out.lockstep = g.r0.steps() == g.r1.steps();
  out.fatal = g.loop0->fatal() || g.loop1->fatal();
  out.samples0 = g.loop0->prefill_step_samples();
  {
    std::lock_guard<std::mutex> lk(g.r1.mu);
    for (size_t i = static_cast<size_t>(late_at); i < g.r1.seen.size(); ++i)
      if (g.r1.seen[i].real_prefills > 0) {
        out.rank1_prompt_after = static_cast<int32_t>(i) - late_at;
        break;
      }
  }
  return out;
}

TEST(ConvoyRound2StaySet, APinnedConversationKeepsItsBlocksOnTheSynchronousConvoyPath) {
  // Aligned admission off in both arms ("0"): the scenario submits A3 three
  // steps after N, so the control arm needs N admitted within those steps.
  // Under auto-config's default hold (8 rounds) N is still held when A3
  // arrives, LPM puts A3's hit first, and A3 keeps all 144 tokens without the
  // stay set too, so the arms would not differ by the stay set alone.
  const StayRun on = run_stay(true, /*async=*/false, "0");
  const StayRun off = run_stay(false, /*async=*/false, "0");
  for (const StayRun *r : {&on, &off}) {
    EXPECT_FALSE(r->fatal);
    EXPECT_TRUE(r->all_done);
    EXPECT_TRUE(r->lockstep) << "the ranks ran a different number of steps";
  }
  EXPECT_EQ(on.a3_cached, 144) << "the stay set kept every block of A2's prompt";
  EXPECT_LT(off.a3_cached, 144) << "without the stay set N takes part of A";
}

TEST(ConvoyRound2StaySet, APinnedConversationKeepsItsBlocksOnTheAsyncConvoyPath) {
  const StayRun on = run_stay(true, /*async=*/true, nullptr);
  EXPECT_FALSE(on.fatal);
  EXPECT_TRUE(on.all_done);
  EXPECT_TRUE(on.lockstep);
  EXPECT_EQ(on.a3_cached, 144);
  // F4.2: a convoy rank feeds the depth-free step-time fit (host-tier spill
  // gate's R). No ITL target is set here, so before F4.2 nothing was sampled.
  EXPECT_GT(on.samples0, 0) << "the convoy fed the step-time model no sample";
}

// Aligned admission (TND_EP_CONVOY_ALIGN_PREFILL) beside the stay set: the hold
// must release (convoy_align_release: hold age, or an idle group) and the group
// must drain while the pins keep N waiting, so no request is stranded, no round
// times out, and the late turn on rank 1 runs within the hold. The other tests
// here pass no variable and run auto-config's default (on, 8 rounds, for this
// world-2 convoy).
//
// This is a DRAIN check, not the F3.3 unit: it passes before and after pins are
// counted, because the hold releases either way. F3.3 itself is pinned by
// `StaySet.TheWakeUpProbeCountsPinsItCannotUseButNeverStrandsAnIdleGroup`
// (tests/test_kv_admission.cpp), which fails when the pin term is dropped.
TEST(ConvoyRound2StaySet, AWaitHeldByThePinsNeitherStrandsTheHoldNorKeepsTheGroupAwake) {
  const StayRun r = run_stay(true, /*async=*/false, "4");
  EXPECT_FALSE(r.fatal) << "a convoy round failed (a rank stopped meeting the group)";
  EXPECT_TRUE(r.all_done) << "a request never finished under the hold";
  EXPECT_TRUE(r.lockstep);
  EXPECT_EQ(r.a3_cached, 144);
  ASSERT_GE(r.rank1_prompt_after, 0) << "rank 1's late turn never ran";
  EXPECT_LE(r.rank1_prompt_after, 4 + 2) << "the hold did not release within its bound";
}

// F3.4: BOTH ranks refuse a head in the same round. Each rank runs the same
// shape as the stay-set scenario above (R runs, A pins 9 blocks, N needs 11 and
// is refused), so in every round each rank's fit cap says no while the group
// still has to step. One arm adds the LPM hold (TND_LPM_HOLD=1), which is the
// setting that keeps such a head's cache alive across the wait.
struct BothRun {
  int32_t a3_cached0 = -1, a3_cached1 = -1;
  int64_t refusals0 = 0, refusals1 = 0;  // fit-cap refusals per rank (the cap arm)
  int32_t waiting0 = 0, waiting1 = 0;    // heads waiting per rank (both arms)
  int32_t holders0 = 0, holders1 = 0;    // LPM holds taken, per rank
  bool heads_out = false;                // both heads still waiting at the sample
  bool all_done = false, lockstep = false, fatal = false;
  int32_t pad_run0 = 0, pad_run1 = 0;  // longest run of rounds with no real row
};

int32_t longest_pad_run(const Rank &r) {
  std::lock_guard<std::mutex> lk(const_cast<std::mutex &>(r.mu));
  int32_t best = 0, run = 0;
  for (const Seen &st : r.seen) {
    run = st.real_rows == 0 ? run + 1 : 0;
    best = std::max(best, run);
  }
  return best;
}

BothRun run_both_refuse(bool hold) {
  BothRun out;
  ServeConfig cfg;
  cfg.num_blocks = 20;
  cfg.block_size = 16;
  cfg.max_num_seqs = 8;
  cfg.max_num_tokens = 512;
  Env admission;
  admission.set("TND_LPM_SCHEDULING", "1");
  admission.set("TND_KV_FIT_CAP", "1");
  admission.set("TND_KV_FIT_CAP_LINGER", "1");
  admission.set("TND_KV_STAY_SET", "1");
  // Aligned admission OFF in both arms: with it on, the rank sets hold_admission_
  // and Phase 1.5/2 never run (`scheduler_core.cpp:2633`), so neither the LPM hold
  // nor the fit cap would ever see the head. The arms differ only by the hold.
  admission.set("TND_EP_CONVOY_ALIGN_PREFILL", "0");
  if (hold)
    admission.set("TND_LPM_HOLD", "1");
  Group g(cfg, /*async=*/false, /*sleep_us=*/2000);
  // The arm must actually be the arm it claims: the hold flag reaches both loops.
  EXPECT_EQ(g.loop0->lpm_hold(), hold) << "the LPM hold arm did not take effect";
  EXPECT_EQ(g.loop1->lpm_hold(), hold) << "the LPM hold arm did not take effect";

  std::vector<std::shared_ptr<DoneSink>> sinks;
  const auto a1 = tokens(100, 128);
  auto r0 = submit(*g.loop0, tokens(9000, 16), 40);
  auto r1 = submit(*g.loop1, tokens(9100, 16), 40);
  auto a1_0 = submit(*g.loop0, a1, 1);
  auto a1_1 = submit(*g.loop1, a1, 1);
  sinks.insert(sinks.end(), {r0, r1, a1_0, a1_1});
  std::thread t0([&] { g.loop0->run_until_drained_for_test(4000); });
  std::thread t1([&] { g.loop1->run_until_drained_for_test(4000); });
  EXPECT_TRUE(wait_for([&] { return a1_0->finished.load() && a1_1->finished.load(); }))
      << "the first turns never finished";

  const auto a2 = concat(a1, tokens(7000, 16));
  auto a2_0 = submit(*g.loop0, a2, 1);
  auto a2_1 = submit(*g.loop1, a2, 1);
  sinks.insert(sinks.end(), {a2_0, a2_1});
  EXPECT_TRUE(wait_for([&] { return a2_0->finished.load() && a2_1->finished.load(); }))
      << "the pinned second turns never finished";

  // Both ranks now hold 9 pinned blocks beside R, so each refuses its own head.
  // Need 11 blocks (160 + 16 tokens): it FITS beside R (4 + 11 <= 20), so only the
  // 9 pinned blocks can refuse it. It does NOT extend A2's prefix on purpose: a
  // request that shares a cached conversation's prefix IS that conversation to the
  // stay set, so Phase 2 would charge its own pins nothing and admit it (measured:
  // pins 9 -> 0 within three rounds, zero refusals).
  auto n0 = submit(*g.loop0, tokens(5000, 160), 16);
  auto n1 = submit(*g.loop1, tokens(5100, 160), 16);
  const int32_t at = std::min(g.r0.steps(), g.r1.steps());
  EXPECT_TRUE(wait_for([&] { return std::min(g.r0.steps(), g.r1.steps()) >= at + 3; }));
  // Both ranks must actually have refused a head: without this the case would
  // pass on a scenario that never reaches the fit cap.
  out.refusals0 = g.loop0->engine_metrics_snapshot().fit_cap_refusals;
  out.refusals1 = g.loop1->engine_metrics_snapshot().fit_cap_refusals;
  out.waiting0 = g.loop0->engine_metrics_snapshot().num_waiting;
  out.waiting1 = g.loop1->engine_metrics_snapshot().num_waiting;
  // Sampled BEFORE the drain ends: both heads are still out, so each rank is
  // refusing a head in the round the other rank refuses its own.
  out.heads_out = !n0->finished.load() && !n1->finished.load();
  out.holders0 = g.loop0->engine_metrics_snapshot().lpm_holders;
  out.holders1 = g.loop1->engine_metrics_snapshot().lpm_holders;
  auto a3_0 = submit(*g.loop0, concat(a2, tokens(8000, 16)), 1);
  auto a3_1 = submit(*g.loop1, concat(a2, tokens(8100, 16)), 1);
  sinks.insert(sinks.end(), {n0, n1, a3_0, a3_1});

  t0.join();
  t1.join();
  out.a3_cached0 = a3_0->cached_tokens;
  out.a3_cached1 = a3_1->cached_tokens;
  out.all_done = true;
  for (auto &s : sinks)
    out.all_done = out.all_done && s->finished.load();
  out.lockstep = g.r0.steps() == g.r1.steps();
  out.fatal = g.loop0->fatal() || g.loop1->fatal();
  out.pad_run0 = longest_pad_run(g.r0);
  out.pad_run1 = longest_pad_run(g.r1);
  return out;
}

TEST(ConvoyRound2StaySet, BothRanksRefuseAHeadInTheSameRoundAndTheGroupStillDrains) {
  for (bool hold : {false, true}) {
    const BothRun r = run_both_refuse(hold);
    EXPECT_FALSE(r.fatal) << "hold " << hold << ": a rank stopped meeting the group";
    EXPECT_TRUE(r.all_done) << "hold " << hold << ": a request never finished";
    EXPECT_TRUE(r.lockstep) << "hold " << hold << ": the ranks ran different step counts";
    EXPECT_EQ(r.a3_cached0, 144) << "hold " << hold << ": rank 0 lost its pinned blocks";
    EXPECT_EQ(r.a3_cached1, 144) << "hold " << hold << ": rank 1 lost its pinned blocks";
    // Both ranks have a head that cannot be admitted. Without the hold that is
    // the fit cap refusing it; with the hold the head waits before the cap sees
    // it, which is the behaviour the hold exists for.
    EXPECT_TRUE(r.heads_out) << "hold " << hold << ": a head was admitted before the sample";
    EXPECT_GE(r.waiting0, 1) << "hold " << hold << ": rank 0 had no refused head";
    EXPECT_GE(r.waiting1, 1) << "hold " << hold << ": rank 1 had no refused head";
    EXPECT_GT(r.refusals0, 0) << "hold " << hold << ": rank 0 never refused a head";
    EXPECT_GT(r.refusals1, 0) << "hold " << hold << ": rank 1 never refused a head";
    // The head has NO cache hit, so the LPM hold cannot take anything for it
    // (`hold_prefix` needs num_cached > 0). The hold arm's claim is therefore only
    // that the switch reaches both ranks and that the refusal path and the drain
    // are unchanged; a hold on THIS head would need a hit, and a hit makes it the
    // pinned conversation's own request, which the fit cap does not refuse.
    EXPECT_EQ(r.holders0, 0) << "hold " << hold << ": an unhit head cannot be held";
    EXPECT_EQ(r.holders1, 0) << "hold " << hold << ": an unhit head cannot be held";
    // A stall shows as a long run of rounds with no real row on a rank.
    EXPECT_LE(r.pad_run0, 3) << "hold " << hold << ": rank 0 stalled on pads";
    EXPECT_LE(r.pad_run1, 3) << "hold " << hold << ": rank 1 stalled on pads";
  }
}

// ---------------------------------------------------------------------------
// Host-RAM tier under the convoy, on rank 0 only (its peer has none: the tier
// is rank-local). Pool 12 blocks. A (64 tokens) finishes; B (160 tokens, 11
// blocks) evicts A's cached blocks, which spill to the host; A again hits them
// on the host and they are restored. The spill list and the restore list reach
// rank 0's forward inside its padded convoy batch; rank 1 sees no copy.
// ---------------------------------------------------------------------------
struct TierRun {
  int64_t again_cached = -1;
  int32_t spills = 0, restores = 0, peer_copies = 0;
  bool lockstep = false, fatal = false;
};

TierRun run_tier(bool tier, bool async) {
  TierRun out;
  ServeConfig cfg;
  cfg.num_blocks = 12;
  cfg.block_size = 16;
  cfg.max_num_seqs = 8;
  cfg.max_num_tokens = 512;
  std::vector<std::pair<const char *, std::string>> e0;
  if (tier)
    e0 = {{"TND_KV_HOST_SLOTS", "64"}, {"TND_KV_HOST_ARM", "start"}};
  Env off;
  for (const char *k : {"TND_KV_STAY_SET", "TND_KV_FIT_CAP", "TND_LPM_SCHEDULING",
                        "TND_EP_CONVOY_ALIGN_PREFILL", "TND_KV_HOST_SLOTS"})
    off.unset(k);
  Group g(cfg, async, /*sleep_us=*/0, e0);
  const auto a = tokens(100, 64);
  auto s1 = submit(*g.loop0, a, 1);
  g.drain();
  auto s2 = submit(*g.loop0, tokens(5000, 160), 1);
  g.drain();
  auto s3 = submit(*g.loop0, a, 1);
  g.drain();
  EXPECT_TRUE(s1->finished && s2->finished && s3->finished);
  out.again_cached = s3->cached_tokens;
  for (const Seen &s : g.r0.seen) {
    out.spills += s.spills;
    out.restores += s.restores;
  }
  for (const Seen &s : g.r1.seen)
    out.peer_copies += s.spills + s.restores;
  out.lockstep = g.r0.seen.size() == g.r1.seen.size();
  out.fatal = g.loop0->fatal() || g.loop1->fatal();
  return out;
}

TEST(ConvoyRound2HostTier, CopyListsRideTheRanksOwnPaddedBatch) {
  for (bool async : {false, true}) {
    const TierRun on = run_tier(true, async);
    const TierRun off = run_tier(false, async);
    SCOPED_TRACE(async ? "async loop" : "synchronous loop");
    EXPECT_FALSE(on.fatal);
    EXPECT_TRUE(on.lockstep);
    EXPECT_GT(on.spills, 0) << "A's evicted blocks never reached the forward as spills";
    EXPECT_GT(on.restores, 0) << "A's host hit never reached the forward as restores";
    EXPECT_EQ(on.peer_copies, 0) << "the peer has no tier and must see no copy";
    EXPECT_EQ(off.spills + off.restores, 0);
    EXPECT_GT(on.again_cached, off.again_cached)
        << "the tier must serve more of A's second turn than the GPU alone";
  }
}

// ---------------------------------------------------------------------------
// The group's prompt-row cap (convoy wire v6).
// Every rank pads its step to the group's widest rank, so a rank whose
// memory carries fewer prompt rows than a peer's must bound the peer too. Each
// rank reports its own bound (SchedulerCore::prompt_rows_bound); the answer is
// the smallest, and every rank's next schedule takes it.
// ---------------------------------------------------------------------------
// One rank of a three-rank group on loopback.
ConvoyConfig rank_cfg(int32_t rank, int32_t port) {
  ConvoyConfig c;
  c.world_size = 3;
  c.rank = rank;
  c.master_addr = "127.0.0.1";
  c.port = port;
  c.timeout_ms = 10000;
  return c;
}

TEST(ConvoyPromptRows, TheSmallestReportedBoundReachesEveryRank) {
  // Three ranks: bounds 8,192 / none / 4,096, then none anywhere, then one.
  const int32_t port = free_port();
  std::vector<std::unique_ptr<ConvoyCoordinator>> c;
  for (int r = 0; r < 3; ++r)
    c.push_back(std::make_unique<ConvoyCoordinator>(rank_cfg(r, port)));
  const int32_t rows[3][3] = {{8192, 0, 4096}, {0, 0, 0}, {0, 16384, 0}};
  std::vector<std::vector<ConvoyState>> seen(3);
  std::vector<std::string> fail(3);
  auto drive = [&](int r) {
    try {
      for (int e = 0; e < 3; ++e)
        seen[r].push_back(c[r]->rendezvous(e, 4, e == 0 ? 1 : 0, e == 0 ? 1 : 0, true,
                                           false, false, false, 100, rows[e][r]));
    } catch (const std::exception &ex) {
      fail[r] = ex.what();
    }
  };
  std::vector<std::thread> th;
  for (int r = 0; r < 3; ++r)
    th.emplace_back(drive, r);
  for (auto &t : th)
    t.join();
  for (int r = 0; r < 3; ++r)
    ASSERT_TRUE(fail[r].empty()) << fail[r];
  const int32_t want[3] = {4096, 0, 16384};
  for (int e = 0; e < 3; ++e)
    for (int r = 0; r < 3; ++r)
      EXPECT_EQ(seen[r][e].group_prompt_rows, want[e]) << "edge " << e << " rank " << r;
  // The fold itself: a 0 (no bound) never wins, the first bound starts it.
  EXPECT_EQ(convoy_prompt_min(0, 0), 0);
  EXPECT_EQ(convoy_prompt_min(0, 2048), 2048);
  EXPECT_EQ(convoy_prompt_min(2048, 0), 2048);
  EXPECT_EQ(convoy_prompt_min(2048, 1024), 1024);
}

TEST(ConvoyPromptRows, AVersionFiveReportIsRefused) {
  // Boundary: a v5 peer would send 0 in the prompt-rows word and never read the
  // answer, so the coordinator drops it without an answer.
  const int32_t port = free_port();
  ConvoyCoordinator c0(rank_cfg(0, port));
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  ASSERT_GE(fd, 0);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = htons(static_cast<uint16_t>(port));
  ASSERT_EQ(::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)), 0);
  struct V5Report {
    uint32_t magic, version;
    int64_t step_id;
    int32_t rank, T_r, n_prefill_rows;
    uint32_t shape;
    int32_t max_ctx;
    uint32_t reserved;
  } v5{0x544E4331u, 5u, 0, 1, 4, 0, 0u, 10, 0u};
  static_assert(sizeof(V5Report) == 40, "v5 frame");
  ASSERT_EQ(::send(fd, &v5, sizeof v5, 0), static_cast<ssize_t>(sizeof v5));
  timeval tv{2, 0};
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
  char resp[56];
  const ssize_t got = ::recv(fd, resp, sizeof resp, 0);
  ::close(fd);
  EXPECT_EQ(got, 0) << "the coordinator answered a v5 report";
}

struct CapRun {
  std::vector<int32_t> r0_prompt;  // rank 0's real prompt tokens per step
  int32_t cap0 = -1, cap1 = -1;    // the group cap each loop last applied
  bool all_done = false, lockstep = false, fatal = false;
};

// Rank 1's memory carries 32 prompt rows (its memory cap); rank 0 has none and
// a 400-token prompt with a 128-token step. Every rank pads to the widest, so
// rank 0's chunks must fall to 32 once the group has met once.
CapRun run_group_cap(bool async) {
  CapRun out;
  ServeConfig cfg;
  cfg.num_blocks = 64;
  cfg.block_size = 16;
  cfg.max_num_seqs = 8;
  cfg.max_num_tokens = 128;
  Env off;
  for (const char *k : {"TND_KV_STAY_SET", "TND_KV_FIT_CAP", "TND_LPM_SCHEDULING",
                        "TND_EP_CONVOY_ALIGN_PREFILL", "TND_KV_HOST_SLOTS",
                        "TND_MAX_PREFILL_TOKENS"})
    off.unset(k);
  Group g(cfg, async, /*sleep_us=*/0);
  g.loop1->set_prefill_memory_cap(32);
  auto a = submit(*g.loop0, tokens(100, 400), 1);
  auto b = submit(*g.loop1, tokens(9000, 16), 4);
  g.drain();
  out.all_done = a->finished.load() && b->finished.load();
  for (const Seen &s : g.r0.seen)
    if (s.prompt_tokens > 0)
      out.r0_prompt.push_back(s.prompt_tokens);
  out.cap0 = g.loop0->convoy_group_prompt_cap();
  out.cap1 = g.loop1->convoy_group_prompt_cap();
  out.lockstep = g.r0.seen.size() == g.r1.seen.size();
  out.fatal = g.loop0->fatal() || g.loop1->fatal();
  return out;
}

TEST(ConvoyPromptRows, APeersMemoryCapBoundsThisRanksPromptChunks) {
  for (bool async : {false, true}) {
    SCOPED_TRACE(async ? "async loop" : "synchronous loop");
    const CapRun r = run_group_cap(async);
    EXPECT_FALSE(r.fatal);
    EXPECT_TRUE(r.all_done);
    EXPECT_TRUE(r.lockstep);
    EXPECT_EQ(r.cap0, 32) << "rank 0 never took rank 1's bound";
    EXPECT_EQ(r.cap1, 32);
    ASSERT_GE(r.r0_prompt.size(), 2u);
    int32_t sum = 0;
    for (size_t i = 0; i < r.r0_prompt.size(); ++i) {
      sum += r.r0_prompt[i];
      // the first step was formed before the group had met (the answer lags
      // one step); every later one carries at most the peer's bound
      if (i > 0)
        EXPECT_LE(r.r0_prompt[i], 32) << "step " << i;
    }
    EXPECT_EQ(sum, 400);
  }
}

// ---------------------------------------------------------------------------
// No prompt cap by default under the EP convoy.
// On 4x B300 EP4 (node A/B 2026-11-24) the cap derived from the step-time
// fit -- a per-step group bound reported by every rank with decode rows -- cost
// q_mt4 -17.6 % and lg4 c128 -4.5 % against no cap. This is the q_mt4 shape at
// unit scale: rank 0 decodes two long streams while both ranks take prompts of
// 64-1,024 tokens, each step timed like a GPU's (300 us + 10 us per prompt
// token), so the old loop's step-time fit becomes ready and its bound binds
// (~20 x 0.3 ms / 0.01 ms = ~600 tokens). Then rank 1 gets a 4,000-token prompt
// beside rank 0's decode rows. The default loop must run it as one 4,000-token
// step; the old one cut it to the bound.
// ---------------------------------------------------------------------------
TEST(ConvoyPromptCap, ADefaultLoopNeverCutsAPromptStepBesideDecodeRows) {
  ServeConfig cfg;
  cfg.num_blocks = 2048;
  cfg.block_size = 16;
  cfg.max_num_seqs = 8;
  cfg.max_num_tokens = 4096;
  Env off;
  for (const char *k : {"TND_KV_STAY_SET", "TND_KV_FIT_CAP", "TND_LPM_SCHEDULING",
                        "TND_EP_CONVOY_ALIGN_PREFILL", "TND_KV_HOST_SLOTS",
                        "TND_MAX_PREFILL_TOKENS", "TND_PREFILL_ITL_TARGET_MS",
                        "TND_EP_CONVOY_PREFILL_CAP", "TND_PREFILL_CHUNK_BUCKETS"})
    off.unset(k);
  Group g(cfg, /*async=*/false, /*sleep_us=*/300);
  g.r0.us_per_prompt_token = 10;
  g.r1.us_per_prompt_token = 10;
  std::vector<std::shared_ptr<DoneSink>> sinks;
  // two decode streams on rank 0 that outlive the test's prompts; submitted
  // before the drivers start, which run until the group drains
  sinks.push_back(submit(*g.loop0, tokens(100, 16), 3000));
  sinks.push_back(submit(*g.loop0, tokens(200, 16), 3000));
  std::thread t0([&] { g.loop0->run_until_drained_for_test(20000); });
  std::thread t1([&] { g.loop1->run_until_drained_for_test(20000); });
  // prompts of every size on both ranks, one at a time, so the steps the loop
  // times span 64-1,024 prompt tokens next to 0-2 decode rows
  int32_t base = 1000;
  for (int32_t n : {64, 1024, 256, 768, 128, 512, 896, 384, 640, 192, 960, 320,
                    576, 704, 448, 832, 160, 992, 288, 672}) {
    for (ServeLoop *l : {g.loop0.get(), g.loop1.get()}) {
      auto s = submit(*l, tokens(base, n), 1);
      base += 2000;
      EXPECT_TRUE(wait_for([&] { return s->finished.load(); })) << n;
      sinks.push_back(s);
    }
  }
  // well past the 64 observations after which a loop refreshes its fit
  EXPECT_TRUE(wait_for([&] { return g.r0.steps() >= 300; }));
  auto big = submit(*g.loop1, tokens(90000, 4000), 1);
  EXPECT_TRUE(wait_for([&] { return big->finished.load(); }, 30000));
  sinks.push_back(big);
  // rank 0 still decodes here, so a loop that bounds prompt steps beside decode
  // rows holds a bound now
  EXPECT_FALSE(sinks[0]->finished.load()) << "the decode streams ended before the probe";
  const int32_t cap_seen = std::max(g.loop0->convoy_group_prompt_cap(),
                                    g.loop1->convoy_group_prompt_cap());
  t0.join();
  t1.join();

  bool all_done = true;
  for (auto &s : sinks)
    all_done = all_done && s->finished.load();
  EXPECT_TRUE(all_done);
  EXPECT_FALSE(g.loop0->fatal() || g.loop1->fatal());
  EXPECT_EQ(cap_seen, 0) << "a prompt bound reached the group while decode rows waited";
  int32_t widest = 0;
  {
    std::lock_guard<std::mutex> lk(g.r1.mu);
    for (const Seen &s : g.r1.seen)
      widest = std::max(widest, s.prompt_tokens);
  }
  EXPECT_EQ(widest, 4000) << "the 4,000-token prompt was cut into steps of at most "
                          << widest << " tokens";
}

// EP stay-set audit fix: B300 EP auto-config sets TND_KV_FIT_CAP=1,
// TND_KV_STAY_SET=1, and TND_LPM_SCHEDULING=0. Both ranks must activate the
// stay set under the convoy (previously ignored because LPM was off) and keep
// lockstep while pinning a returning conversation.
TEST(ConvoyRound2StaySet, StaySetEngagesUnderEpConvoyWithoutLpm) {
  ServeConfig cfg;
  cfg.num_blocks = 20;
  cfg.block_size = 16;
  cfg.max_num_seqs = 8;
  cfg.max_num_tokens = 512;
  Env admission;
  admission.set("TND_LPM_SCHEDULING", "0");
  admission.set("TND_KV_FIT_CAP", "1");
  admission.set("TND_KV_FIT_CAP_LINGER", "0");
  admission.set("TND_KV_STAY_SET", "1");
  admission.set("TND_KV_STAY_ROUNDS", "2");
  admission.set("TND_EP_CONVOY_ALIGN_PREFILL", "0");
  Group g(cfg, /*async=*/false, /*sleep_us=*/1000);
  EXPECT_FALSE(g.loop0->lpm_scheduling());
  EXPECT_TRUE(g.loop0->kv_fit_cap());
  EXPECT_TRUE(g.loop0->kv_stay_set()) << "stay set must engage under EP with LPM=0";
  EXPECT_TRUE(g.loop1->kv_stay_set()) << "stay set must engage on every EP rank";

  const auto a1 = tokens(100, 128);
  auto r = submit(*g.loop0, tokens(9000, 16), 30);
  auto s1 = submit(*g.loop0, a1, 1);
  auto q = submit(*g.loop1, tokens(20000, 32), 3);
  std::thread t0([&] { g.loop0->run_until_drained_for_test(4000); });
  std::thread t1([&] { g.loop1->run_until_drained_for_test(4000); });
  EXPECT_TRUE(wait_for([&] { return s1->finished.load(); }));
  const auto a2 = concat(a1, tokens(7000, 16));
  auto s2 = submit(*g.loop0, a2, 1);
  EXPECT_TRUE(wait_for([&] { return s2->finished.load(); }));
  auto n = submit(*g.loop0, tokens(5000, 160), 8);
  const int32_t at = g.r0.steps();
  EXPECT_TRUE(wait_for([&] { return g.r0.steps() >= at + 2; }));
  auto s3 = submit(*g.loop0, concat(a2, tokens(8000, 16)), 1);
  t0.join();
  t1.join();

  EXPECT_FALSE(g.loop0->fatal() || g.loop1->fatal());
  EXPECT_EQ(g.r0.steps(), g.r1.steps());
  EXPECT_TRUE(r->finished.load() && s2->finished.load() && n->finished.load() &&
              s3->finished.load());
  EXPECT_EQ(s3->cached_tokens, 144)
      << "stay set must protect A2's pinned prefix under EP even without LPM";
}

}  // namespace
}  // namespace tnd
