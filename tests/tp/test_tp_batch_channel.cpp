// Host-only unit rig for the TP Phase 0 TpBatchChannel (plan-tp-phase0-dense
// T4 acceptance): frame round-trip across 3 ranks (CSR values + admission +
// finish events survive the wire byte-for-byte), a missing rank triggers the
// bounded-timeout loud abort NAMING that rank + step on every surviving rank,
// the local-vs-broadcast assert-equal path (drift measured, and loud under
// TND_TP_ASSERT_EQUAL), world=1 passthrough, and the capture barrier holding
// until every rank arrives.
//
// The publish/follow legs cover TP serving: every forward input survives the
// wire, an idle follower waits past the exchange budget, a dead rank 0 ends
// the wait at once, a missing follower is named, the per-call deadline, and
// the followers' reports.
//
// GPU-free by construction: the channel TU is torch-free/CUDA-free C++17
// (csrc/distributed/tp_batch_channel.{h,cpp}); this rig builds and runs on any
// POSIX host — the same shape as tests/convoy/test_convoy_coordinator.cpp.

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include "csrc/distributed/tp_batch_channel.h"

namespace {

// Ephemeral free port on loopback (bind 0 -> read -> close) — the convoy rig's
// helper; the tiny rebind race window is acceptable on loopback.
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

tnd::TpBatchChannelConfig make_cfg(int32_t world, int32_t rank, int32_t port,
                                   int32_t timeout_ms = 30000,
                                   bool assert_equal = false) {
  tnd::TpBatchChannelConfig cfg;
  cfg.world_size = world;
  cfg.rank = rank;
  cfg.master_addr = "127.0.0.1";
  cfg.port = port;
  cfg.timeout_ms = timeout_ms;
  cfg.assert_equal = assert_equal;
  return cfg;
}

// A step's worth of AssembledBatch CSR values (batch_assembler.h:97-132) plus
// admission/finish events — mixed decode + chunked-prefill shape so every
// array is non-trivial and every serialized field is exercised.
tnd::TpBatchFrame make_frame(int64_t step) {
  const int32_t s = static_cast<int32_t>(step);
  tnd::TpBatchFrame f;
  f.num_reqs = 3;
  f.num_tokens = 6;
  f.num_decodes = 2;
  f.num_prefills = 1;
  f.max_seq_len = 128 + s;
  f.token_ids = {11 + s, 22 + s, 33, 44, 55, 66};
  f.positions = {127 + s, 63 + s, 0, 1, 2, 3};
  f.slot_mapping = {900 + s, 901 + s, -1, 17, 18, 19};
  f.block_table = {1, 2, 3, 4, 5, 6, 7, 8, 9};  // num_reqs * blocks_per_seq
  f.seq_lens = {128 + s, 64 + s, 4};
  f.query_start_loc = {0, 1, 2, 6};
  f.sample_indices = {0, 1, 5};

  tnd::TpAdmission a;
  a.req_id = 0xFEEDF00D00000000ULL + static_cast<uint64_t>(step);
  a.prompt_tokens = {5, 6, 7, 8};
  a.max_output = 32 + s;
  a.task = 1;
  a.num_spec_tokens = 2;
  a.extra_key_lo = 0x0123456789ABCDEFULL;
  a.extra_key_hi = 0xFEDCBA9876543210ULL;
  a.params = {0xDE, 0xAD, 0xBE, 0xEF, static_cast<uint8_t>(s)};
  f.admissions.push_back(a);
  // Second admission with empty vectors: the zero-length legs of the codec.
  tnd::TpAdmission empty;
  empty.req_id = 7;
  f.admissions.push_back(empty);

  f.finished = {100 + static_cast<uint64_t>(step), 200};
  return f;
}

void expect_frames_equal(const tnd::TpBatchFrame &got,
                         const tnd::TpBatchFrame &want, const char *tag) {
  // tp_frame_mismatch covers the CSR values + admission/finish ids; the deep
  // per-admission payload is checked here so the codec itself is under test.
  EXPECT_EQ(tnd::tp_frame_mismatch(got, want), std::string()) << tag;
  ASSERT_EQ(got.admissions.size(), want.admissions.size()) << tag;
  for (size_t i = 0; i < want.admissions.size(); ++i) {
    const auto &g = got.admissions[i];
    const auto &w = want.admissions[i];
    EXPECT_EQ(g.prompt_tokens, w.prompt_tokens) << tag << " adm " << i;
    EXPECT_EQ(g.max_output, w.max_output) << tag << " adm " << i;
    EXPECT_EQ(g.task, w.task) << tag << " adm " << i;
    EXPECT_EQ(g.num_spec_tokens, w.num_spec_tokens) << tag << " adm " << i;
    EXPECT_EQ(g.extra_key_lo, w.extra_key_lo) << tag << " adm " << i;
    EXPECT_EQ(g.extra_key_hi, w.extra_key_hi) << tag << " adm " << i;
    EXPECT_EQ(g.params, w.params) << tag << " adm " << i;
  }
}

} // namespace

// T4 leg 1: 3 ranks, 4 steps — every non-0 rank receives rank 0's frame
// byte-for-byte through the wire codec.
TEST(TpBatchChannel, FrameRoundTripThreeRanks) {
  constexpr int kWorld = 3;
  constexpr int64_t kSteps = 4;
  const int32_t port = free_port();

  std::vector<std::unique_ptr<tnd::TpBatchChannel>> ch;
  for (int r = 0; r < kWorld; ++r) {  // rank 0 first: it owns the listener
    ch.push_back(std::make_unique<tnd::TpBatchChannel>(
        make_cfg(kWorld, r, port)));
  }

  std::vector<std::vector<tnd::TpBatchFrame>> got(kWorld);
  std::vector<std::string> failures(kWorld);

  auto peer = [&](int rank) {
    try {
      for (int64_t s = 0; s < kSteps; ++s) {
        // Locally assembled frame is identical here (the determinism case);
        // the drift case is its own test.
        got[rank].push_back(ch[rank]->broadcast(s, make_frame(s)));
      }
    } catch (const std::exception &ex) {
      failures[rank] = ex.what();
    }
  };

  std::vector<std::thread> threads;
  for (int r = 1; r < kWorld; ++r) threads.emplace_back(peer, r);
  for (int64_t s = 0; s < kSteps; ++s) {
    got[0].push_back(ch[0]->broadcast(s, make_frame(s)));
  }
  for (auto &t : threads) t.join();

  for (int r = 0; r < kWorld; ++r) {
    ASSERT_TRUE(failures[r].empty()) << "rank " << r << ": " << failures[r];
    ASSERT_EQ(got[r].size(), static_cast<size_t>(kSteps));
    for (int64_t s = 0; s < kSteps; ++s) {
      expect_frames_equal(got[r][static_cast<size_t>(s)], make_frame(s),
                          "round trip");
    }
    EXPECT_EQ(ch[r]->mismatch_count(), 0) << "rank " << r;
  }
  // Every non-0 rank compared its local assembly against the broadcast.
  EXPECT_EQ(ch[1]->compare_count(), kSteps);
  EXPECT_EQ(ch[2]->compare_count(), kSteps);
  EXPECT_EQ(ch[0]->compare_count(), 0);  // rank 0 IS the authority
}

// T4 leg 2: a rank that never fetches fails the round loudly, and the abort
// NAMES it — on rank 0 and on every parked peer (plan composition rule 5).
TEST(TpBatchChannel, MissingRankAbortsLoudlyAndNamesIt) {
  constexpr int kWorld = 3;
  constexpr int32_t kTimeout = 1500;
  const int32_t port = free_port();

  tnd::TpBatchChannel rank0(make_cfg(kWorld, 0, port, kTimeout));
  tnd::TpBatchChannel rank1(make_cfg(kWorld, 1, port, kTimeout));
  // Rank 2 is never constructed — the dead-rank case.

  std::string err1;
  std::thread t([&] {
    try {
      rank1.broadcast(0, make_frame(0));
    } catch (const std::exception &ex) {
      err1 = ex.what();
    }
  });

  std::string err0;
  try {
    rank0.broadcast(0, make_frame(0));
  } catch (const std::exception &ex) {
    err0 = ex.what();
  }
  t.join();

  ASSERT_FALSE(err0.empty()) << "rank 0 must abort when rank 2 never fetches";
  EXPECT_NE(err0.find("rank 2"), std::string::npos)
      << "abort must NAME the missing rank: " << err0;
  EXPECT_NE(err0.find("step 0"), std::string::npos)
      << "abort must NAME the failed step: " << err0;

  ASSERT_FALSE(err1.empty()) << "the parked peer must abort too, not hang";
  EXPECT_NE(err1.find("rank 2"), std::string::npos)
      << "the pushed error frame must NAME the missing rank: " << err1;
}

// T4 leg 3: the assert-equal path. Rank 1 assembles something different from
// rank 0; rank 0 stays authoritative, the drift is MEASURED (counter + first
// difference), and TND_TP_ASSERT_EQUAL turns it into a loud throw.
TEST(TpBatchChannel, LocalDriftIsMeasuredThenLoudUnderAssertEqual) {
  {
    const int32_t port = free_port();
    tnd::TpBatchChannel rank0(make_cfg(2, 0, port));
    tnd::TpBatchChannel rank1(make_cfg(2, 1, port));

    tnd::TpBatchFrame drifted = make_frame(0);
    drifted.slot_mapping[3] = 999;  // rank 1's local assembly disagrees

    tnd::TpBatchFrame got1;
    std::string err1;
    std::thread t([&] {
      try {
        got1 = rank1.broadcast(0, drifted);
      } catch (const std::exception &ex) {
        err1 = ex.what();
      }
    });
    rank0.broadcast(0, make_frame(0));
    t.join();

    ASSERT_TRUE(err1.empty()) << err1;  // default: authoritative, not fatal
    expect_frames_equal(got1, make_frame(0), "drift overwritten by rank 0");
    EXPECT_EQ(rank1.compare_count(), 1);
    EXPECT_EQ(rank1.mismatch_count(), 1);
    EXPECT_EQ(rank1.last_mismatch(), "slot_mapping[3] local=999 rank0=17");

    // Second step, agreeing: no new mismatch — the counter is a real measure.
    std::thread t2([&] { got1 = rank1.broadcast(1, make_frame(1)); });
    rank0.broadcast(1, make_frame(1));
    t2.join();
    EXPECT_EQ(rank1.compare_count(), 2);
    EXPECT_EQ(rank1.mismatch_count(), 1);
  }
  {
    // assert_equal: the same drift is a loud abort instead of a counter.
    const int32_t port = free_port();
    tnd::TpBatchChannel rank0(make_cfg(2, 0, port));
    tnd::TpBatchChannel rank1(make_cfg(2, 1, port, 30000, /*assert_equal=*/true));

    tnd::TpBatchFrame drifted = make_frame(0);
    drifted.num_decodes = 7;

    std::string err1;
    std::thread t([&] {
      try {
        rank1.broadcast(0, drifted);
      } catch (const std::exception &ex) {
        err1 = ex.what();
      }
    });
    rank0.broadcast(0, make_frame(0));
    t.join();
    ASSERT_FALSE(err1.empty()) << "assert_equal must make drift fatal";
    EXPECT_NE(err1.find("num_decodes local=7 rank0=2"), std::string::npos)
        << err1;
  }
}

// T4 leg 4: world=1 degenerate — same code path, rank 0 publishes to nobody
// and gets its own frame back; the barrier is a no-op.
TEST(TpBatchChannel, WorldOnePassthrough) {
  const int32_t port = free_port();
  tnd::TpBatchChannel ch(make_cfg(/*world=*/1, /*rank=*/0, port));
  for (int64_t s = 0; s < 3; ++s) {
    expect_frames_equal(ch.broadcast(s, make_frame(s)), make_frame(s),
                        "world=1");
    ch.barrier(s);
  }
  EXPECT_EQ(ch.compare_count(), 0);
  EXPECT_EQ(ch.mismatch_count(), 0);
}

// Env bridge + the TP port family: TND_TP_BATCH_PORT wins, else MASTER_PORT+4,
// else 29504 — clear of the EP NCCL bootstrap (+1), the EP convoy (+2) and the
// TP NCCL bootstrap (+3). Checked on rank 1, which is client-only and binds
// nothing.
TEST(TpBatchChannel, EnvBridgeResolvesThePortFamily) {
  ::setenv("TND_TP_WORLD_SIZE", "2", 1);
  ::setenv("TND_TP_RANK", "1", 1);
  ::unsetenv("TND_TP_BATCH_TIMEOUT_MS");
  ::unsetenv("TND_TP_ASSERT_EQUAL");
  ASSERT_TRUE(tnd::tp_batch_env_present());
  {
    tnd::TpBatchChannelConfig cfg = tnd::tp_batch_config_from_env();
    EXPECT_EQ(cfg.world_size, 2);
    EXPECT_EQ(cfg.rank, 1);
    EXPECT_EQ(cfg.timeout_ms, 30000);
    EXPECT_FALSE(cfg.assert_equal);
  }
  ::setenv("TND_TP_ASSERT_EQUAL", "1", 1);
  ::setenv("TND_TP_BATCH_TIMEOUT_MS", "4321", 1);
  {
    const tnd::TpBatchChannelConfig cfg = tnd::tp_batch_config_from_env();
    EXPECT_TRUE(cfg.assert_equal);
    EXPECT_EQ(cfg.timeout_ms, 4321);
  }
  ::unsetenv("TND_TP_BATCH_PORT");
  ::setenv("MASTER_PORT", "29500", 1);
  {
    tnd::TpBatchChannel ch(tnd::tp_batch_config_from_env());
    EXPECT_EQ(ch.port(), 29504) << "MASTER_PORT+4 (EP owns +1/+2, TP NCCL +3)";
  }
  ::unsetenv("MASTER_PORT");
  {
    tnd::TpBatchChannel ch(tnd::tp_batch_config_from_env());
    EXPECT_EQ(ch.port(), 29504) << "no MASTER_PORT: the 29504 default";
  }
  ::setenv("TND_TP_BATCH_PORT", "31337", 1);
  {
    tnd::TpBatchChannel ch(tnd::tp_batch_config_from_env());
    EXPECT_EQ(ch.port(), 31337) << "TND_TP_BATCH_PORT wins";
  }
  // Partial group: loud, never a silent world=1 fallback.
  ::setenv("TND_TP_RANK", "2", 1);
  EXPECT_THROW(tnd::tp_batch_config_from_env(), std::runtime_error);

  ::unsetenv("TND_TP_BATCH_PORT");
  ::unsetenv("TND_TP_BATCH_TIMEOUT_MS");
  ::unsetenv("TND_TP_ASSERT_EQUAL");
  ::unsetenv("TND_TP_WORLD_SIZE");
  ::unsetenv("TND_TP_RANK");
  EXPECT_FALSE(tnd::tp_batch_env_present());
}

// Capture coordination (plan §"Capture coordination"): barrier() must not
// release ANY rank until every rank has arrived — otherwise a fast rank enters
// the next bucket's warmup collectives while a slow rank is still capturing.
TEST(TpBatchChannel, BarrierHoldsUntilAllRanksArrive) {
  constexpr int kWorld = 3;
  const int32_t port = free_port();

  std::vector<std::unique_ptr<tnd::TpBatchChannel>> ch;
  for (int r = 0; r < kWorld; ++r) {
    ch.push_back(std::make_unique<tnd::TpBatchChannel>(
        make_cfg(kWorld, r, port)));
  }

  std::atomic<int> arrived{0};
  std::vector<int> seen_after(kWorld, -1);
  std::vector<std::string> failures(kWorld);

  auto at_barrier = [&](int rank, int delay_ms) {
    try {
      std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
      arrived.fetch_add(1);
      ch[rank]->barrier(/*tag=*/42);
      seen_after[rank] = arrived.load();
    } catch (const std::exception &ex) {
      failures[rank] = ex.what();
    }
  };

  std::vector<std::thread> threads;
  threads.emplace_back(at_barrier, 1, 0);    // fast rank
  threads.emplace_back(at_barrier, 2, 250);  // slow rank (still "capturing")
  at_barrier(0, 0);
  for (auto &t : threads) t.join();

  for (int r = 0; r < kWorld; ++r) {
    ASSERT_TRUE(failures[r].empty()) << "rank " << r << ": " << failures[r];
    EXPECT_EQ(seen_after[r], kWorld)
        << "rank " << r << " left barrier(42) before all ranks arrived";
  }
}

// The startup meeting before graph capture.
// On 8xH200 GLM-5.2-FP8 (2026-09-28) the ranks finished loading 2.5-3.3 minutes
// apart and rank 0 came last: a follower's capture barrier retried the connect
// for timeout_ms (30 s), gave up, and every rank's graph warmup failed. Here the
// round timeout is 200 ms and rank 0 opens its listener 600 ms late.
namespace {

struct LateRankZeroResult {
  std::vector<std::string> failures;
};

LateRankZeroResult barrier_with_late_rank_zero(int32_t deadline_ms) {
  constexpr int kWorld = 3;
  constexpr int32_t kTimeout = 200;
  constexpr int kRankZeroLateMs = 600;
  const int32_t port = free_port();
  LateRankZeroResult out;
  out.failures.assign(kWorld, "");

  auto follower = [&](int rank) {
    try {
      tnd::TpBatchChannel ch(make_cfg(kWorld, rank, port, kTimeout));
      ch.barrier(/*tag=*/-5, deadline_ms);
    } catch (const std::exception &ex) {
      out.failures[rank] = ex.what();
    }
  };
  std::vector<std::thread> threads;
  threads.emplace_back(follower, 1);
  threads.emplace_back(follower, 2);
  try {
    std::this_thread::sleep_for(std::chrono::milliseconds(kRankZeroLateMs));
    tnd::TpBatchChannel rank0(make_cfg(kWorld, 0, port, kTimeout));
    rank0.barrier(/*tag=*/-5, deadline_ms);
  } catch (const std::exception &ex) {
    out.failures[0] = ex.what();
  }
  for (auto &t : threads) t.join();
  return out;
}

}  // namespace

TEST(TpBatchChannel, DefaultBarrierGivesUpOnALateRankZero) {
  const LateRankZeroResult r = barrier_with_late_rank_zero(/*deadline_ms=*/0);
  EXPECT_NE(r.failures[1].find("could not reach rank 0"), std::string::npos)
      << "rank 1: '" << r.failures[1] << "'";
  EXPECT_NE(r.failures[1].find("within 200ms"), std::string::npos)
      << "rank 1: '" << r.failures[1] << "'";
}

TEST(TpBatchChannel, StartupDeadlineWaitsForALateRankZero) {
  const LateRankZeroResult r = barrier_with_late_rank_zero(/*deadline_ms=*/5000);
  for (int rank = 0; rank < 3; ++rank) {
    EXPECT_TRUE(r.failures[rank].empty())
        << "rank " << rank << ": " << r.failures[rank];
  }
}

TEST(TpBatchChannel, NegativeBarrierDeadlineIsRefused) {
  tnd::TpBatchChannel ch(make_cfg(2, 1, free_port(), 200));
  EXPECT_THROW(ch.barrier(/*tag=*/1, /*deadline_ms=*/-1), std::runtime_error);
}

namespace {

// One serving step as rank 0 publishes it: make_frame's CSR values plus the
// fields the forward reads that broadcast() never carried. Odd steps carry
// seeds, a bitmask and the request slots, even steps carry none of them, so
// both presence states of each optional field cross the wire.
tnd::TpBatchFrame make_step_frame(int64_t step) {
  tnd::TpBatchFrame f = make_frame(step);
  const int32_t s = static_cast<int32_t>(step);
  f.admissions.clear();
  f.finished.clear();
  f.control = tnd::kTpControlStep;
  f.block_table_cols = 3;
  f.req_ids = {0xFFFFFFFFFFFFFFF0ULL + static_cast<uint64_t>(step), 2, 3};
  f.req_indices = {2, 0, 1};
  const bool odd = (step % 2) != 0;
  if (odd) f.req_slot = {1, s % 3, 0};
  f.has_seeds = odd;
  if (odd) f.seeds = {-1, 1234567890123LL + step, 0};
  f.has_row_sampling = odd;
  if (odd) {
    f.sampling_uniform = false;
    f.temperature = {0.0f, 0.7f + 0.01f * static_cast<float>(step), 1.0f};
    f.top_p = {1.0f, 0.9f, 0.5f};
    f.top_k = {-1, 40, 1};
    f.min_p = {0.0f, 0.05f, 0.0f};
    f.ignore_eos = {0, 1, 0};
  }
  f.has_bitmask = odd;
  f.bitmask_words = odd ? 4752 : 0;
  f.params = {'{', '"', 't', '"', ':', static_cast<uint8_t>('0' + step % 10),
              '}'};
  return f;
}

void expect_step_frames_equal(const tnd::TpBatchFrame &got,
                              const tnd::TpBatchFrame &want, const char *tag) {
  EXPECT_EQ(tnd::tp_frame_mismatch(got, want), std::string()) << tag;
  EXPECT_EQ(got.control, want.control) << tag;
  EXPECT_EQ(got.block_table_cols, want.block_table_cols) << tag;
  EXPECT_EQ(got.req_ids, want.req_ids) << tag;
  EXPECT_EQ(got.req_indices, want.req_indices) << tag;
  EXPECT_EQ(got.req_slot, want.req_slot) << tag;
  EXPECT_EQ(got.has_seeds, want.has_seeds) << tag;
  EXPECT_EQ(got.seeds, want.seeds) << tag;
  EXPECT_EQ(got.has_row_sampling, want.has_row_sampling) << tag;
  EXPECT_EQ(got.sampling_uniform, want.sampling_uniform) << tag;
  EXPECT_EQ(got.temperature, want.temperature) << tag;
  EXPECT_EQ(got.top_p, want.top_p) << tag;
  EXPECT_EQ(got.top_k, want.top_k) << tag;
  EXPECT_EQ(got.min_p, want.min_p) << tag;
  EXPECT_EQ(got.ignore_eos, want.ignore_eos) << tag;
  EXPECT_EQ(got.has_bitmask, want.has_bitmask) << tag;
  EXPECT_EQ(got.bitmask_words, want.bitmask_words) << tag;
  EXPECT_EQ(got.params, want.params) << tag;
}

int64_t ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::steady_clock::now() - t0)
      .count();
}

} // namespace

// Every forward input, and both presence states of seeds and the bitmask,
// reach both followers unchanged across 4 steps.
TEST(TpBatchChannelPublish, EveryForwardInputRoundTripsThreeRanks) {
  constexpr int kWorld = 3;
  constexpr int64_t kSteps = 4;
  const int32_t port = free_port();

  std::vector<std::unique_ptr<tnd::TpBatchChannel>> ch;
  for (int r = 0; r < kWorld; ++r) {
    ch.push_back(std::make_unique<tnd::TpBatchChannel>(make_cfg(kWorld, r, port)));
  }

  std::vector<std::vector<tnd::TpBatchFrame>> got(kWorld);
  std::vector<std::string> failures(kWorld);
  auto follower = [&](int rank) {
    try {
      for (int64_t s = 1; s <= kSteps; ++s) got[rank].push_back(ch[rank]->follow(s));
    } catch (const std::exception &ex) {
      failures[rank] = ex.what();
    }
  };

  std::vector<std::thread> threads;
  for (int r = 1; r < kWorld; ++r) threads.emplace_back(follower, r);
  try {
    for (int64_t s = 1; s <= kSteps; ++s) ch[0]->publish(s, make_step_frame(s));
  } catch (const std::exception &ex) {
    failures[0] = ex.what();
  }
  for (auto &t : threads) t.join();

  for (int r = 0; r < kWorld; ++r) {
    ASSERT_TRUE(failures[r].empty()) << "rank " << r << ": " << failures[r];
  }
  for (int r = 1; r < kWorld; ++r) {
    ASSERT_EQ(got[r].size(), static_cast<size_t>(kSteps)) << "rank " << r;
    for (int64_t s = 1; s <= kSteps; ++s) {
      expect_step_frames_equal(got[r][static_cast<size_t>(s - 1)],
                               make_step_frame(s), "publish round trip");
    }
    // Followers replay; nothing is compared.
    EXPECT_EQ(ch[r]->compare_count(), 0) << "rank " << r;
  }
}

// An idle server: the follower is already waiting when rank 0 publishes
// much later than 2x timeout_ms, the receive budget broadcast() uses.
TEST(TpBatchChannelPublish, FollowerWaitsPastTheExchangeBudget) {
  constexpr int32_t kTimeout = 200;
  const int32_t port = free_port();
  tnd::TpBatchChannel rank0(make_cfg(2, 0, port, kTimeout));
  tnd::TpBatchChannel rank1(make_cfg(2, 1, port, kTimeout));

  tnd::TpBatchFrame got;
  std::string err1;
  std::thread t([&] {
    try {
      got = rank1.follow(1);
    } catch (const std::exception &ex) {
      err1 = ex.what();
    }
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(4 * kTimeout + 200));
  std::string err0;
  try {
    rank0.publish(1, make_step_frame(1));
  } catch (const std::exception &ex) {
    err0 = ex.what();
  }
  t.join();

  ASSERT_TRUE(err1.empty()) << "an idle follower must keep waiting: " << err1;
  ASSERT_TRUE(err0.empty()) << err0;
  expect_step_frames_equal(got, make_step_frame(1), "late publish");
}

// A dead rank 0 ends a follower's unbounded wait at once: closing rank 0's
// listener resets the follower's pending connection.
TEST(TpBatchChannelPublish, ClosingRankZeroFailsAWaitingFollowerFast) {
  const int32_t port = free_port();
  auto rank0 = std::make_unique<tnd::TpBatchChannel>(make_cfg(2, 0, port));
  tnd::TpBatchChannel rank1(make_cfg(2, 1, port));

  std::string err1;
  std::atomic<int64_t> failed_at_ms{-1};
  const auto t0 = std::chrono::steady_clock::now();
  std::thread t([&] {
    try {
      rank1.follow(1);
    } catch (const std::exception &ex) {
      err1 = ex.what();
      failed_at_ms = ms_since(t0);
    }
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  const int64_t closed_at_ms = ms_since(t0);
  rank0.reset();
  t.join();

  ASSERT_FALSE(err1.empty()) << "the follower must fail, not wait forever";
  EXPECT_NE(err1.find("rank 1"), std::string::npos) << err1;
  EXPECT_GE(failed_at_ms.load(), closed_at_ms) << "failed before rank 0 closed";
  EXPECT_LT(failed_at_ms.load() - closed_at_ms, 1000)
      << "the follower must see the reset within 1 s";
}

// A follower that never arrives fails the publish loudly, naming the rank and
// the step, and the waiting follower receives the same named error.
TEST(TpBatchChannelPublish, MissingFollowerIsNamedOnEveryRank) {
  constexpr int kWorld = 3;
  const int32_t port = free_port();
  tnd::TpBatchChannel rank0(make_cfg(kWorld, 0, port));
  tnd::TpBatchChannel rank1(make_cfg(kWorld, 1, port));
  // Rank 2 is never constructed.

  std::string err1;
  std::thread t([&] {
    try {
      rank1.follow(5);
    } catch (const std::exception &ex) {
      err1 = ex.what();
    }
  });
  std::string err0;
  try {
    rank0.publish(5, make_step_frame(5), /*deadline_ms=*/500);
  } catch (const std::exception &ex) {
    err0 = ex.what();
  }
  t.join();

  ASSERT_FALSE(err0.empty()) << "rank 0 must abort when rank 2 never follows";
  EXPECT_NE(err0.find("rank 2"), std::string::npos) << err0;
  EXPECT_NE(err0.find("step 5"), std::string::npos) << err0;
  EXPECT_NE(err0.find("500ms"), std::string::npos)
      << "the abort must state the deadline it used: " << err0;
  ASSERT_FALSE(err1.empty()) << "the waiting follower must abort too";
  EXPECT_NE(err1.find("rank 2"), std::string::npos) << err1;
}

// The per-call deadline replaces timeout_ms for that round: a follower that
// arrives well after timeout_ms still completes it.
TEST(TpBatchChannelPublish, PerCallDeadlineOutlivesTheRoundTimeout) {
  constexpr int32_t kTimeout = 200;
  const int32_t port = free_port();
  tnd::TpBatchChannel rank0(make_cfg(2, 0, port, kTimeout));
  tnd::TpBatchChannel rank1(make_cfg(2, 1, port, kTimeout));

  std::string err1;
  std::thread t([&] {
    try {
      std::this_thread::sleep_for(std::chrono::milliseconds(4 * kTimeout));
      rank1.follow(1);
    } catch (const std::exception &ex) {
      err1 = ex.what();
    }
  });
  std::string err0;
  try {
    rank0.publish(1, make_step_frame(1), /*deadline_ms=*/5000);
  } catch (const std::exception &ex) {
    err0 = ex.what();
  }
  t.join();
  EXPECT_TRUE(err0.empty()) << err0;
  EXPECT_TRUE(err1.empty()) << err1;
}

// Each follower's report reaches rank 0, indexed by rank.
TEST(TpBatchChannelPublish, PublishReturnsEachFollowersReport) {
  constexpr int kWorld = 3;
  const int32_t port = free_port();
  std::vector<std::unique_ptr<tnd::TpBatchChannel>> ch;
  for (int r = 0; r < kWorld; ++r) {
    ch.push_back(std::make_unique<tnd::TpBatchChannel>(make_cfg(kWorld, r, port)));
  }
  tnd::TpBatchFrame blocks;
  blocks.control = tnd::kTpControlBlocks;

  std::vector<tnd::TpBatchFrame> got(kWorld);
  std::vector<std::string> failures(kWorld);
  const int32_t report[kWorld] = {0, 51234, 49876};
  std::vector<std::thread> threads;
  for (int r = 1; r < kWorld; ++r) {
    threads.emplace_back([&, r] {
      try {
        got[r] = ch[r]->follow(-1, report[r]);
      } catch (const std::exception &ex) {
        failures[r] = ex.what();
      }
    });
  }
  std::vector<int32_t> reports;
  try {
    reports = ch[0]->publish(-1, blocks);
  } catch (const std::exception &ex) {
    failures[0] = ex.what();
  }
  for (auto &t : threads) t.join();

  for (int r = 0; r < kWorld; ++r) {
    ASSERT_TRUE(failures[r].empty()) << "rank " << r << ": " << failures[r];
  }
  EXPECT_EQ(reports, (std::vector<int32_t>{0, 51234, 49876}));
  EXPECT_EQ(got[1].control, tnd::kTpControlBlocks);
  EXPECT_EQ(got[2].control, tnd::kTpControlBlocks);
}

// The roles are fixed: only rank 0 publishes, only ranks > 0 follow.
TEST(TpBatchChannelPublish, WrongRoleThrows) {
  const int32_t port = free_port();
  tnd::TpBatchChannel rank0(make_cfg(2, 0, port));
  tnd::TpBatchChannel rank1(make_cfg(2, 1, port));
  EXPECT_THROW(rank0.follow(1), std::runtime_error);
  EXPECT_THROW(rank1.publish(1, make_step_frame(1)), std::runtime_error);
}

// The follower wait comes from TND_TP_FOLLOW_WAIT_MS; unset means no deadline.
TEST(TpBatchChannelPublish, EnvBridgeReadsTheFollowWait) {
  ::setenv("TND_TP_WORLD_SIZE", "2", 1);
  ::setenv("TND_TP_RANK", "1", 1);
  ::unsetenv("TND_TP_FOLLOW_WAIT_MS");
  EXPECT_EQ(tnd::tp_batch_config_from_env().follow_wait_ms, 0);
  ::setenv("TND_TP_FOLLOW_WAIT_MS", "7000", 1);
  EXPECT_EQ(tnd::tp_batch_config_from_env().follow_wait_ms, 7000);
  ::setenv("TND_TP_FOLLOW_WAIT_MS", "-5", 1);
  EXPECT_THROW(tnd::tp_batch_config_from_env(), std::runtime_error);
  ::unsetenv("TND_TP_FOLLOW_WAIT_MS");
  ::unsetenv("TND_TP_WORLD_SIZE");
  ::unsetenv("TND_TP_RANK");
}
