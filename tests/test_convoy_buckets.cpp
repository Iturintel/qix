// The EP convoy's decode buckets (cause 1).
//
// On a decode-only round the convoy rounds T_group up to the smallest bucket
// that holds the widest rank's rows. Until 2026-11-25 the buckets were the
// powers of two: on 4x B300 EP4 (DeepSeek-V4-Flash, lg4 c128, arm H) one rank
// held 33 rows for a whole wave, every rank ran 64 rows, and the step took
// 12.43 ms against 11.10 ms in the other waves. The default is now the ladder
// the runner captures under the convoy (python/tnd/cuda_graph.py
// _CONVOY_BUCKETS): 1, 2, 4, 8, 12, then every 8 rows from 16 to 128.
//
// Host-only: four coordinators over TCP loopback, no GPU.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdlib>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include "csrc/distributed/convoy_coordinator.h"

namespace {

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

// The bucket list convoy_config_from_env builds for a rank of an EP4 group,
// with the given TND_EP_CONVOY_BUCKETS (nullptr: unset).
std::vector<int32_t> env_buckets(int32_t max_num_seqs, const char *list,
                                 int32_t max_num_tokens = 0, int32_t num_spec_tokens = 0) {
  ::setenv("TND_EP_WORLD_SIZE", "4", 1);
  ::setenv("TND_EP_RANK", "0", 1);
  if (list == nullptr)
    ::unsetenv("TND_EP_CONVOY_BUCKETS");
  else
    ::setenv("TND_EP_CONVOY_BUCKETS", list, 1);
  const std::vector<int32_t> b =
      tnd::convoy_config_from_env(max_num_seqs, max_num_tokens, num_spec_tokens).graph_buckets;
  ::unsetenv("TND_EP_CONVOY_BUCKETS");
  ::unsetenv("TND_EP_WORLD_SIZE");
  ::unsetenv("TND_EP_RANK");
  return b;
}

// One decode-only round of four in-process ranks reporting rows[r]; every
// rank's T_group, in rank order.
std::vector<int32_t> decode_round(const std::vector<int32_t> &buckets,
                                  const std::vector<int32_t> &rows) {
  const int32_t world = static_cast<int32_t>(rows.size());
  const int32_t port = free_port();
  std::vector<std::unique_ptr<tnd::ConvoyCoordinator>> coords;
  for (int32_t r = 0; r < world; ++r) {
    tnd::ConvoyConfig cfg;
    cfg.world_size = world;
    cfg.rank = r;
    cfg.master_addr = "127.0.0.1";
    cfg.port = port;
    cfg.timeout_ms = 5000;
    cfg.graph_buckets = buckets;
    coords.push_back(std::make_unique<tnd::ConvoyCoordinator>(cfg));
  }
  std::vector<int32_t> got(world, -1);
  std::vector<std::thread> threads;
  for (int32_t r = 0; r < world; ++r) {
    threads.emplace_back([&, r] {
      // decode-only: no prefill row, no multi-token row, one-token rows present
      got[r] = coords[r]->rendezvous(1, rows[r], 0, 0, rows[r] > 0).T_group;
    });
  }
  for (auto &t : threads) t.join();
  return got;
}

}  // namespace

// The case the change makes true: T_r 32/33/32/31 (arm H's wave 2) no longer
// sends every rank to 64 rows.
TEST(ConvoyBuckets, ThirtyThreeRowsOnOneRankRoundToForty) {
  const std::vector<int32_t> buckets = env_buckets(128, nullptr);
  const std::vector<int32_t> got = decode_round(buckets, {32, 33, 32, 31});
  for (size_t r = 0; r < got.size(); ++r) {
    EXPECT_LE(got[r], 40) << "rank " << r << ": 33 rows on one rank padded every rank to "
                          << got[r];
    EXPECT_EQ(got[r], 40) << "rank " << r;
  }
  // a round already on a bucket stays there
  EXPECT_EQ(decode_round(buckets, {32, 32, 30, 31}), (std::vector<int32_t>{32, 32, 32, 32}));
}

// The boundaries: the default is the runner's convoy ladder, capped at
// max_num_seqs with the cap present; the top and a row count above it.
TEST(ConvoyBuckets, DefaultIsTheRunnersLadderCappedAtMaxNumSeqs) {
  const std::vector<int32_t> ladder = {1,  2,  4,  8,  12, 16,  24,  32,  40,  48,
                                       56, 64, 72, 80, 88, 96, 104, 112, 120, 128};
  EXPECT_EQ(tnd::kConvoyGraphBuckets, ladder);
  EXPECT_EQ(env_buckets(128, nullptr), ladder);
  // a cap between rungs is appended, the rungs above it dropped
  const std::vector<int32_t> b100 = env_buckets(100, nullptr);
  ASSERT_FALSE(b100.empty());
  EXPECT_EQ(b100.back(), 100);
  EXPECT_EQ(b100[b100.size() - 2], 96);
  // the largest bucket, and a step past every bucket (T_group stays the raw max)
  EXPECT_EQ(decode_round(ladder, {121, 0, 5, 128}), (std::vector<int32_t>{128, 128, 128, 128}));
  EXPECT_EQ(decode_round(ladder, {129, 0, 0, 1}), (std::vector<int32_t>{129, 129, 129, 129}));
}

// tnd-serve's export (or the operator's A/B list) still decides: the powers of
// two put 33 rows back on 64.
TEST(ConvoyBuckets, ExportedListWins) {
  const std::vector<int32_t> pow2 = env_buckets(128, "1,2,4,8,16,32,64,128");
  EXPECT_EQ(pow2, (std::vector<int32_t>{1, 2, 4, 8, 16, 32, 64, 128}));
  EXPECT_EQ(decode_round(pow2, {32, 33, 32, 31}), (std::vector<int32_t>{64, 64, 64, 64}));
}

// E4 of under DeepSeek-V4 MTP (K = 1) every decode
// row is a pair of two tokens, so a rank of 128 pairs reports T_r = 256, and
// tnd-serve exports the verify graphs' token widths 2 x Bb. The cap is
// min(2 x max_num_seqs, max_num_tokens), never below max_num_seqs, and
// max_num_seqs stays in the list. Without speculation nothing changes.
TEST(ConvoyBuckets, UnderMtpTheCapIsTwiceMaxNumSeqsWithinTheTokenBudget) {
  EXPECT_EQ(tnd::convoy_bucket_cap(128, 8192, 0), 128);
  EXPECT_EQ(tnd::convoy_bucket_cap(128, 8192, 1), 256);
  EXPECT_EQ(tnd::convoy_bucket_cap(128, 200, 1), 200);   // the token budget binds
  EXPECT_EQ(tnd::convoy_bucket_cap(128, 64, 1), 128);     // never below max_num_seqs
  EXPECT_EQ(tnd::convoy_bucket_cap(128, 0, 1), 256);      // no budget given
  const char *pairs = "2,4,8,16,24,32,48,64,96,128,160,192,256";
  // no speculation: the exported widths past max_num_seqs are dropped, as before
  EXPECT_EQ(env_buckets(128, pairs, 8192, 0),
            (std::vector<int32_t>{2, 4, 8, 16, 24, 32, 48, 64, 96, 128}));
  // K = 1: every width up to 2 x 128 stays
  const std::vector<int32_t> mtp = env_buckets(128, pairs, 8192, 1);
  EXPECT_EQ(mtp, (std::vector<int32_t>{2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 160, 192, 256}));
  // K = 1 with a 200-token budget: 256 dropped, 128 (max_num_seqs) kept
  EXPECT_EQ(env_buckets(128, pairs, 200, 1).back(), 192);
  // max_num_seqs 100 under MTP: widths up to 200 kept, 100 appended
  const std::vector<int32_t> b100 = env_buckets(100, pairs, 8192, 1);
  EXPECT_EQ(b100.back(), 192);
  EXPECT_TRUE(std::find(b100.begin(), b100.end(), 100) != b100.end());
  // a full rank of 128 pairs beside smaller ranks: every rank rounds to 256
  EXPECT_EQ(decode_round(mtp, {256, 6, 0, 130}), (std::vector<int32_t>{256, 256, 256, 256}));
  EXPECT_EQ(decode_round(mtp, {50, 6, 0, 2}), (std::vector<int32_t>{64, 64, 64, 64}));
}
