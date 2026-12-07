// Serve-loop-level convoy test (tasks T2+T3): the EP
// step-edge hook in ServeLoop, end to end on the host. World=1 (coordinator
// loopback) keeps it single-process; the stub forward mirrors the Python
// runner's contract (one echoed output per batch row, pads included).
//
// Verifies, through the real ServeLoop driver path:
//   * the coordinator attaches iff TND_EP_WORLD_SIZE is set (zero Python);
//   * decode-only steps pad num_reqs UP to the graph bucket (3 real -> 4);
//   * pad rows reach the forward with sentinel req_ids and num_prefills == 0;
//   * pad outputs are dropped before fan-out AND before the scheduler fold
//     (sinks see exactly their own request's tokens; no stale frames);
//   * the group-idle re-edge lets the loop drain and terminate cleanly.

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include "csrc/core/block_manager.h"
#include "csrc/core/scheduler_core.h"
#include "csrc/distributed/convoy_coordinator.h"
#include "csrc/server/ep_row_shape.h"
#include "csrc/server/ragged_check.h"
#include "csrc/server/serve_loop.h"

namespace tnd {
namespace {

int32_t free_port() {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = 0;
  if (::bind(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) < 0) {
    return -1;
  }
  socklen_t len = sizeof(addr);
  ::getsockname(fd, reinterpret_cast<sockaddr *>(&addr), &len);
  const int32_t port = ntohs(addr.sin_port);
  ::close(fd);
  return port;
}

TEST(ConvoyServeLoop, WorldOnePadsDecodeStepsToBucket) {
  const int32_t port = free_port();
  ASSERT_GT(port, 0);
  ::setenv("TND_EP_WORLD_SIZE", "1", 1);
  ::setenv("TND_EP_WORLD1", "1", 1);  // a world of 1 attaches the convoy only on request
  ::setenv("TND_EP_RANK", "0", 1);
  const std::string port_str = std::to_string(port);
  ::setenv("TND_EP_CONVOY_PORT", port_str.c_str(), 1);

  std::atomic<int> max_decode_rows{0};      // max num_reqs over decode-only steps
  std::atomic<int> pad_rows_seen{0};        // sentinel rows reaching the forward
  std::atomic<int> prefill_rows_on_padded_steps{0};
  std::atomic<int> forwards{0};
  std::atomic<int> steps_without_array{0};   // a non-empty step must carry one
  std::atomic<int> pads_carrying_a_seed{0};  // a pad row must read -1
  std::atomic<int> real_rows_missing_their_seed{0};  // a real row must read 4242

  server::ForwardSampleFn stub =
      [&](const tnd::BatchAssembler::AssembledBatch &b,
          const server::ServerSamplingParams &,
          const std::vector<std::vector<int32_t>> *, const tnd::server::RowSampling* rs,
          uint64_t *rid, int32_t *tok, bool *fin,
          int32_t *, int32_t *, int32_t *) -> int32_t {
    ++forwards;
    // A pad row has no request and therefore no seed. Giving it the cohort's
    // seed would make every pad row read as seeded on the Python side, and a
    // batch whose rows are ALL seeded loses the mask that keeps genuinely
    // unseeded rows on their own noise stream. This is the only test that
    // reaches the pad branch of the fill through real pad rows.
    if (b.num_reqs > 0) {
      if (rs == nullptr)
        ++steps_without_array;
    }
    if (b.num_prefills == 0) {
      int prev = max_decode_rows.load();
      while (b.num_reqs > prev &&
             !max_decode_rows.compare_exchange_weak(prev, b.num_reqs)) {}
      if (b.num_reqs > 3) {
        // A padded decode-only step must NEVER carry prefill rows.
        prefill_rows_on_padded_steps += b.num_prefills;
      }
    }
    for (int32_t i = 0; i < b.num_reqs; ++i) {
      if (tnd::BatchAssembler::is_pad_req_id(b.req_ids[i], 8)) {
        ++pad_rows_seen;
        EXPECT_EQ(b.slot_mapping[b.query_start_loc[i]], -1)
            << "pad row must not write K/V";
        if (rs != nullptr && rs->seeds[i] != -1)
          ++pads_carrying_a_seed;
      } else if (rs != nullptr && rs->seeds[i] != 4242) {
        // The other half: a real row must still carry its OWN seed, so a fix
        // that simply zeroed every row would not pass.
        ++real_rows_missing_their_seed;
      }
      rid[i] = b.req_ids[i];  // echo every row exactly like the runner does
      tok[i] = 5;
      fin[i] = false;
    }
    return b.num_reqs;
  };
  server::DecodeFn decode = [](const std::vector<int32_t> &ids) {
    return std::string(ids.size(), 'x');
  };

  {
    server::ServeConfig cfg;
    cfg.num_blocks = 256;
    cfg.max_num_seqs = 8;
    cfg.max_num_tokens = 4096;
    server::ServeLoop loop(cfg, stub, decode);
    // The synchronous driver submits before it drives, and `accepting_` starts
    // FALSE -- submit() refuses everything until acceptance opens. Without this
    // every request was rejected, so the forward never ran and every assertion
    // below failed on zero rather than on the behaviour it names.
    loop.open_for_test();

    std::vector<std::shared_ptr<server::CollectingSink>> sinks;
    for (int i = 0; i < 3; ++i) {
      auto s = std::make_shared<server::CollectingSink>();
      server::ServerSamplingParams sp;
      sp.max_new_tokens = 4;
      // Greedy: a verify row answers only a temperature-0 request exactly, and any other
      // takes no draft (ServerSamplingParams::no_draft_reason, D2), so these rows would
      // not be verify rows at all.
      sp.temperature = 0.0f;
      // SEEDED on purpose. The pad-row assertions in the stub are vacuous
      // otherwise: with every request unseeded the cohort's seed is -1, so
      // handing a pad row "the cohort's seed" produces the same -1 the correct
      // branch produces and no mutation could go red. A real seed here makes
      // the two answers differ. `seed` is not part of the cohort key, so this
      // changes nothing about how the batch is formed or padded.
      sp.seed = 4242;
      // Asserted, so a closed loop can never fail silently again.
      ASSERT_TRUE(loop.submit({1, 2, 3}, sp, s).accepted)
          << "submit " << i << " was refused; the loop is not accepting";
      sinks.push_back(s);
    }
    loop.run_until_drained_for_test(/*max_steps=*/40);

    // 3 real decode rows pad to bucket 4 on decode-only steps (world=1, the
    // coordinator quantizes T_group with the default bucket list).
    EXPECT_GE(max_decode_rows.load(), 4)
        << "decode steps must pad to the graph bucket";
    EXPECT_GT(pad_rows_seen.load(), 0) << "pad rows must reach the forward";
    EXPECT_EQ(steps_without_array.load(), 0)
        << "a non-empty step reached the forward with no row-seed array; Python "
           "reads that as the in-process engine and falls back to the cohort seed";
    EXPECT_EQ(pads_carrying_a_seed.load(), 0)
        << "a convoy pad row carried a seed; every row of the batch then reads "
           "as seeded and genuinely unseeded rows lose their own noise stream";
    EXPECT_EQ(real_rows_missing_their_seed.load(), 0)
        << "a real row lost the seed it asked for";
    EXPECT_EQ(prefill_rows_on_padded_steps.load(), 0)
        << "decode-shaped pads must keep num_prefills == 0 (graph gate)";
    for (auto &s : sinks) {
      EXPECT_EQ(s->deltas.size(), 4u)
          << "real requests get exactly their own tokens (pad outputs dropped)";
      EXPECT_TRUE(s->done);
    }
  }

  ::unsetenv("TND_EP_WORLD_SIZE");
  ::unsetenv("TND_EP_WORLD1");
  ::unsetenv("TND_EP_RANK");
  ::unsetenv("TND_EP_CONVOY_PORT");
}

// DSpark step D0:
// speculative decoding under the EP convoy, world=1. A stub runner accepts
// every draft (K=2): a verify row (1 + K = 3 tokens) emits 3 tokens, a prefill
// row emits 1. Each request of 7 tokens is then 1 + 3 + 3, exactly.
// `pads_first` makes the runner return the pad rows' outputs BEFORE the real
// rows (a runner may order its outputs any way); pad tokens decode to 'P'.
namespace {
struct SpecConvoyRun {
  std::vector<std::shared_ptr<server::CollectingSink>> sinks;
  int decode_rows_after_verify = 0; // real 1-token rows once verifying began
  int verify_rows = 0;              // real rows that carried 1 + K tokens
  // Steps whose verify rows are decode rows and whose only prefill rows are
  // pads: the local step has no prefill-labelled row of its own.
  int verify_steps_with_only_pad_prefills = 0;
};

// Where each row of a padded speculative batch sits (speculative
// decoding, build step 5). Verify rows are decode rows: the last num_spec_rows rows of
// the decode region. ep_row_shape still counts them as prefill rows, so the
// group pads with prefill-shaped rows, which the assembler appends after
// every real row. Every row's positions end at seq_len - 1 and it samples
// from its last token. Returns true when the step had verify rows and no
// real prefill row, only pads.
// One row: a verify row carries 1 + k tokens and sits in the last
// num_spec_rows rows of the decode region; its positions end at seq_len - 1
// and it samples from its last token.
void check_spec_row(const tnd::BatchAssembler::AssembledBatch &b, int32_t i, int32_t k) {
  const int32_t lo = b.query_start_loc[i];
  const int32_t q = b.query_start_loc[i + 1] - lo;
  const bool in_spec_rows = i >= b.num_decodes - b.num_spec_rows && i < b.num_decodes;
  EXPECT_EQ(b.spec_k[i] > 0, in_spec_rows) << "row " << i;
  EXPECT_EQ(b.spec_k[i] > 0 ? q : 1 + k, 1 + k) << "row " << i;
  for (int32_t t = 0; t < q; ++t)
    EXPECT_EQ(b.positions[lo + t], b.seq_lens[i] - q + t) << "row " << i;
  EXPECT_EQ(b.sample_indices[i], lo + q - 1) << "row " << i;
}

bool check_spec_rows(const tnd::BatchAssembler::AssembledBatch &b, int32_t k) {
  EXPECT_EQ(b.num_decode_tokens, b.query_start_loc[b.num_decodes]);
  int32_t pads = 0;
  for (int32_t i = 0; i < b.num_reqs; ++i) {
    const bool pad = tnd::BatchAssembler::is_pad_req_id(b.req_ids[i], 8);
    pads += pad ? 1 : 0;
    // Pads come after every real row, outside the decode region.
    EXPECT_EQ(pad ? i >= b.num_decodes : pads == 0, true) << "row " << i;
    check_spec_row(b, i, k);
  }
  return b.num_spec_rows > 0 && pads > 0 && b.num_prefills == pads;
}

SpecConvoyRun run_spec_convoy(bool pads_first, const char *prefill_cap = nullptr, int n_requests = 3) {
  SpecConvoyRun out;
  if (prefill_cap)
    ::setenv("TND_EP_CONVOY_PREFILL_CAP", prefill_cap, 1);
  const int32_t port = free_port();
  EXPECT_GT(port, 0);
  ::setenv("TND_EP_WORLD_SIZE", "1", 1);
  ::setenv("TND_EP_WORLD1", "1", 1);  // a world of 1 attaches the convoy only on request
  ::setenv("TND_EP_RANK", "0", 1);
  const std::string port_str = std::to_string(port);
  ::setenv("TND_EP_CONVOY_PORT", port_str.c_str(), 1);
  constexpr int32_t kSpec = 2;
  constexpr int32_t kPadToken = 99;
  bool verifying = false;

  server::ForwardSampleFn stub =
      [&](const tnd::BatchAssembler::AssembledBatch &b,
          const server::ServerSamplingParams &,
          const std::vector<std::vector<int32_t>> *, const tnd::server::RowSampling *,
          uint64_t *rid, int32_t *tok, bool *fin, int32_t *acc, int32_t *new_tok,
          int32_t *off) -> int32_t {
    EXPECT_NE(acc, nullptr);
    EXPECT_NE(off, nullptr);
    out.verify_steps_with_only_pad_prefills += static_cast<int>(check_spec_rows(b, kSpec));
    // Output order: real rows then pads, or pads then real rows.
    std::vector<int32_t> order;
    for (int pass = 0; pass < 2; ++pass)
      for (int32_t i = 0; i < b.num_reqs; ++i) {
        const bool pad = tnd::BatchAssembler::is_pad_req_id(b.req_ids[i], 8);
        if (pad == (pads_first ? pass == 0 : pass == 1))
          order.push_back(i);
      }
    off[0] = 0;
    for (int32_t j = 0; j < static_cast<int32_t>(order.size()); ++j) {
      const int32_t i = order[j];
      const bool pad = tnd::BatchAssembler::is_pad_req_id(b.req_ids[i], 8);
      const int32_t q = b.query_start_loc[i + 1] - b.query_start_loc[i];
      const bool verify = !pad && q == 1 + kSpec;
      if (verify) {
        verifying = true;
        ++out.verify_rows;
      }
      else if (!pad && q == 1 && verifying)
        ++out.decode_rows_after_verify;
      const int32_t n_tok = verify ? 1 + kSpec : 1;
      rid[j] = b.req_ids[i];
      tok[j] = pad ? kPadToken : 5;
      fin[j] = false;
      acc[j] = n_tok;
      for (int32_t t = 0; t < n_tok; ++t)
        new_tok[off[j] + t] = pad ? kPadToken : 5;
      off[j + 1] = off[j] + n_tok;
    }
    return static_cast<int32_t>(order.size());
  };
  server::DecodeFn decode = [](const std::vector<int32_t> &ids) {
    std::string s;
    for (int32_t id : ids)
      s += (id == kPadToken) ? 'P' : 'x';
    return s;
  };
  {
    server::ServeConfig cfg;
    cfg.num_blocks = 256;
    cfg.max_num_seqs = 8;
    cfg.max_num_tokens = 4096;
    cfg.num_spec_tokens = kSpec;
    server::ServeLoop loop(cfg, stub, decode);
    loop.open_for_test();
    for (int i = 0; i < n_requests; ++i) {
      auto s = std::make_shared<server::CollectingSink>();
      server::ServerSamplingParams sp;
      sp.max_new_tokens = 7;
      // Greedy: a verify row answers only a temperature-0 request exactly, and any other
      // takes no draft (ServerSamplingParams::no_draft_reason, D2), so these rows would
      // not be verify rows at all.
      sp.temperature = 0.0f;
      EXPECT_TRUE(loop.submit({1, 2, 3, 4, 5}, sp, s).accepted);
      out.sinks.push_back(s);
    }
    loop.run_until_drained_for_test(/*max_steps=*/40);
  }
  ::unsetenv("TND_EP_WORLD_SIZE");
  ::unsetenv("TND_EP_WORLD1");
  ::unsetenv("TND_EP_RANK");
  ::unsetenv("TND_EP_CONVOY_PORT");
  ::unsetenv("TND_EP_CONVOY_PREFILL_CAP");
  return out;
}
} // namespace

TEST(ConvoyServeLoop, ConvoyFoldUsesAcceptedCounts) {
  const SpecConvoyRun r = run_spec_convoy(/*pads_first=*/false);
  for (const auto &s : r.sinks) {
    EXPECT_TRUE(s->done);
    EXPECT_EQ(s->completion_tokens, 7u)
        << "the convoy fold advanced each verify row by 1+K but appended one "
           "token, so the request overran max_new_tokens";
  }
  EXPECT_GT(r.verify_rows, 0);
  EXPECT_EQ(r.decode_rows_after_verify, 0)
      << "after verifying began, every real decode row must be a verify row";
}

// Two requests: a verify-only step is 2 rows of 1 + K = 3 tokens, 6 tokens,
// which the coordinator rounds up to the capture bucket 8. The 2 pad tokens
// are prefill-shaped because ep_row_shape counts the verify rows as prefill
// rows, and the local step has no prefill-labelled row of its own. The pads
// must still sit after both verify rows (check_spec_rows), and every request
// gets exactly its own 7 tokens.
TEST(ConvoyServeLoop, PrefillPadsFollowDecodeLabelledVerifyRows) {
  const SpecConvoyRun r =
      run_spec_convoy(/*pads_first=*/true, /*prefill_cap=*/nullptr, /*n_requests=*/2);
  EXPECT_GT(r.verify_steps_with_only_pad_prefills, 0)
      << "no step put prefill-shaped pads beside decode-labelled verify rows";
  for (const auto &s : r.sinks) {
    EXPECT_TRUE(s->done);
    std::string text;
    for (const auto &d : s->deltas)
      text += d;
    EXPECT_EQ(text.find('P'), std::string::npos) << text;
    EXPECT_EQ(s->completion_tokens, 7u);
  }
}

// TND_EP_CONVOY_PREFILL_CAP bounds prefill chunks. Its default formula
// (prompt + output - computed) is 1 for a verify row, so it used to cap every
// verify row to a single token: speculation silently never ran. A cap of 8 is
// above the 5-token prompt, so no prefill is chunked either.
TEST(ConvoyServeLoop, ThePrefillCapLeavesVerifyRowsWhole) {
  const SpecConvoyRun r = run_spec_convoy(/*pads_first=*/false, /*prefill_cap=*/"8");
  EXPECT_GT(r.verify_rows, 0) << "the prefill cap shrank every verify row to 1 token";
  for (const auto &s : r.sinks) {
    EXPECT_TRUE(s->done);
    EXPECT_EQ(s->completion_tokens, 7u);
  }
}

TEST(ConvoyServeLoop, PadRowCompactionKeepsSpecCsr) {
  const SpecConvoyRun r = run_spec_convoy(/*pads_first=*/true);
  for (const auto &s : r.sinks) {
    EXPECT_TRUE(s->done);
    std::string text;
    for (const auto &d : s->deltas)
      text += d;
    EXPECT_EQ(text.find('P'), std::string::npos)
        << "a real row read a pad row's tokens after compaction: " << text;
    EXPECT_EQ(s->completion_tokens, 7u);
  }
}

// Regression for the r2-gate lockstep-M trap (2026-07-23). World=2: rank 0
// decodes a 13-row cohort while rank 1 lands a small prefill mid-stream, so
// the group-prefill step has t_max == rank 0's decode-row count (13, NOT a
// capture bucket) with rank 0 reporting zero prefill rows — the exact
// run-20260723-212419 step-1343 shape. Pre-fix, the raw-max T_group=13 left
// rank 0 with a zero pad deficit: num_prefills == 0 -> the runner's
// use_graph gate (model_runner.py:743) would fire and the graph replay would
// re-pad 13 -> 16 (cuda_graph.py:389), dispatching M=96 vs rank 1's eager
// 78 -> route_plan.cu M-agreement __trap.
//
// The stub forward models the runner's graph gate: effective dispatch
// tokens = bucket(num_tokens) when num_prefills == 0, else num_tokens. The
// invariant under test: effective tokens are IDENTICAL across ranks on every
// step (that is what the device-side M check compares), and on the
// group-prefill step the decode-only boundary rank is forced off the graph
// hole (num_prefills >= 1 or already on a bucket).
TEST(ConvoyServeLoop, PrefillStepForcesDecodeBoundaryRankOffGraph) {
  const int32_t port = free_port();
  ASSERT_GT(port, 0);
  ::setenv("TND_EP_WORLD_SIZE", "2", 1);
  const std::string port_str = std::to_string(port);
  ::setenv("TND_EP_CONVOY_PORT", port_str.c_str(), 1);
  ::setenv("TND_EP_CONVOY_TIMEOUT_MS", "10000", 1);

  // The coordinator's injected bucket list with max_num_seqs=16 (mirrors the
  // runner's capture list: _DEFAULT_BUCKETS filtered <= 16).
  const std::vector<int32_t> kBuckets = {1, 2, 4, 8, 16};
  auto next_bucket = [&](int32_t t) {
    for (int32_t b : kBuckets) {
      if (b >= t) return b;
    }
    return t;  // above the top bucket the runner goes eager (raw T)
  };
  auto is_bucket = [&](int32_t t) {
    return std::find(kBuckets.begin(), kBuckets.end(), t) != kBuckets.end();
  };

  struct Obs {
    int32_t num_tokens;
    int32_t num_prefills;
    // EP lockstep agreement stamped on the batch (python/tnd/_ep_runner.py)
    // and this rank's own real row shape, to check it against the agreement.
    int32_t ep_valid, ep_tokens, ep_multi, ep_single, ep_prefill;
    int32_t local_multi;
    bool local_single;
    int32_t ep_route;  // convoy wire v7: rank 0's lockstep route
  };
  struct Rig {
    std::mutex mu;
    std::vector<Obs> steps;  // one entry per forward (T_group > 0 rounds)
  };
  Rig rig[2];

  auto make_stub = [&](int r) {
    return server::ForwardSampleFn(
        [r, &rig](const tnd::BatchAssembler::AssembledBatch &b,
                  const server::ServerSamplingParams &,
                  const std::vector<std::vector<int32_t>> *, const tnd::server::RowSampling*, uint64_t *rid,
                  int32_t *tok, bool *fin,
                  int32_t *, int32_t *, int32_t *) -> int32_t {
          {
            int32_t local_multi = 0;
            bool local_single = false;
            for (int32_t i = 0; i < b.num_reqs; ++i) {
              if (b.req_indices[i] == -1) continue;  // convoy pad row
              const int32_t n = b.query_start_loc[i + 1] - b.query_start_loc[i];
              if (n > 1) ++local_multi;
              else if (n == 1) local_single = true;
            }
            std::lock_guard<std::mutex> lk(rig[r].mu);
            rig[r].steps.push_back({b.num_tokens, b.num_prefills,
                                    b.ep_lockstep_valid, b.ep_group_tokens,
                                    b.ep_group_multi_rows, b.ep_group_has_single,
                                    b.ep_group_has_prefill, local_multi,
                                    local_single, b.ep_lockstep_route});
          }
          for (int32_t i = 0; i < b.num_reqs; ++i) {
            rid[i] = b.req_ids[i];  // echo every row like the runner does
            tok[i] = 5;
            fin[i] = false;
          }
          return b.num_reqs;
        });
  };
  server::DecodeFn decode = [](const std::vector<int32_t> &ids) {
    return std::string(ids.size(), 'x');
  };

  server::ServeConfig cfg;
  cfg.num_blocks = 512;
  cfg.max_num_seqs = 16;
  cfg.max_num_tokens = 4096;

  // Rank env is read at ctor time; construct rank 0 (coordinator owner) first.
  ::setenv("TND_EP_RANK", "0", 1);
  server::ServeLoop loop0(cfg, make_stub(0), decode);
  ::setenv("TND_EP_RANK", "1", 1);
  server::ServeLoop loop1(cfg, make_stub(1), decode);
  // Convoy wire v7 (the lockstep route): only rank 0 prices
  // the lockstep route; both ranks read its answer from the convoy.
  EXPECT_TRUE(loop0.set_lockstep_route(16384));
  EXPECT_FALSE(loop1.set_lockstep_route(16384));
  // Both ranks must accept before either is driven; see the world-one test.
  loop0.open_for_test();
  loop1.open_for_test();

  // Rank 0: a 13-request decode cohort (13 == the hole t_max; not a bucket).
  std::vector<std::shared_ptr<server::CollectingSink>> sinks;
  for (int i = 0; i < 13; ++i) {
    auto s = std::make_shared<server::CollectingSink>();
    server::ServerSamplingParams sp;
    sp.max_new_tokens = 60;  // long decode phase: rank 1 prefill lands inside
    ASSERT_TRUE(loop0.submit({1, 2, 3}, sp, s).accepted)
        << "rank-0 submit " << i << " was refused";
    sinks.push_back(s);
  }

  std::thread t0([&] { loop0.run_until_drained_for_test(/*max_steps=*/4000); });
  std::thread t1([&] { loop1.run_until_drained_for_test(/*max_steps=*/4000); });

  // Wait until rank 0 is past its prefill and decoding (>= 2 forwards), then
  // land rank 1's 5-token prefill — the group-prefill step that follows has
  // rank 0 decode-only at T_r == 13 == t_max.
  bool reached_decode = false;
  {
    server::ServerSamplingParams sp;
    sp.max_new_tokens = 8;
    auto s = std::make_shared<server::CollectingSink>();
    sinks.push_back(s);
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (std::chrono::steady_clock::now() < deadline) {
      {
        std::lock_guard<std::mutex> lk(rig[0].mu);
        if (rig[0].steps.size() >= 2) {
          reached_decode = true;
          break;
        }
      }
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    EXPECT_TRUE(loop1.submit({9, 9, 9, 9, 9}, sp, s).accepted)
        << "rank-1 submit was refused";
  }

  t0.join();
  t1.join();

  ::unsetenv("TND_EP_WORLD_SIZE");
  ::unsetenv("TND_EP_WORLD1");
  ::unsetenv("TND_EP_RANK");
  ::unsetenv("TND_EP_CONVOY_PORT");
  ::unsetenv("TND_EP_CONVOY_TIMEOUT_MS");

  ASSERT_TRUE(reached_decode) << "rank 0 never reached its decode phase";

  // Lockstep: both ranks forwarded on exactly the same (T_group > 0) rounds.
  ASSERT_EQ(rig[0].steps.size(), rig[1].steps.size())
      << "ranks diverged in forwarded step count (rendezvous broken)";

  int32_t hole_shape_steps = 0;
  int32_t open_steps = 0;
  for (size_t i = 0; i < rig[0].steps.size(); ++i) {
    const Obs a = rig[0].steps[i];
    const Obs b = rig[1].steps[i];
    // Wire v7: one route per step on every rank; a step with a choice (some
    // rank prefills, two forwards or more) gets one, the others none. Narrow
    // and with no context row, the token rule's per-kind answer.
    EXPECT_EQ(a.ep_route, b.ep_route) << "step " << i;
    const bool open = a.ep_prefill == 1 && a.ep_multi + a.ep_single >= 2;
    EXPECT_EQ(a.ep_route, open ? int32_t{tnd::kLockstepRoutePerKind}
                               : int32_t{tnd::kLockstepRouteNone})
        << "step " << i;
    open_steps += open ? 1 : 0;
    // Runner-model effective dispatch tokens must match across ranks on
    // EVERY step — the batch-level form of the route_plan.cu M check.
    const int32_t eff_a = a.num_prefills == 0 ? next_bucket(a.num_tokens)
                                              : a.num_tokens;
    const int32_t eff_b = b.num_prefills == 0 ? next_bucket(b.num_tokens)
                                              : b.num_tokens;
    EXPECT_EQ(eff_a, eff_b) << "step " << i << ": effective dispatch tokens "
                            << "diverge across ranks (the r2 trap shape)";
    // The per-forward agreement a multi-forward model (DeepSeek-V4) runs on:
    // stamped on every convoy batch, identical on both ranks, and never
    // smaller than what either rank actually holds.
    EXPECT_EQ(a.ep_valid, 1) << "step " << i;
    EXPECT_EQ(b.ep_valid, 1) << "step " << i;
    EXPECT_EQ(a.ep_tokens, a.num_tokens) << "step " << i;
    EXPECT_EQ(a.ep_tokens, b.ep_tokens) << "step " << i;
    EXPECT_EQ(a.ep_multi, b.ep_multi) << "step " << i;
    EXPECT_EQ(a.ep_single, b.ep_single) << "step " << i;
    EXPECT_EQ(a.ep_prefill, b.ep_prefill) << "step " << i;
    EXPECT_LE(a.local_multi, a.ep_multi) << "step " << i;
    EXPECT_LE(b.local_multi, b.ep_multi) << "step " << i;
    EXPECT_EQ(std::max(a.local_multi, b.local_multi), a.ep_multi)
        << "step " << i << ": group_multi_rows is the max over ranks";
    if (a.local_single || b.local_single) {
      EXPECT_EQ(a.ep_single, 1) << "step " << i;
    }
    if (b.num_prefills > 0 && b.num_tokens < 20) {
      // The group-prefill step with rank 0 decode-only: rank 0 must NOT be
      // left graph-eligible at a non-bucket T (the hole). Witnessed on the
      // small-T prefill steps (rank 1's 5-token prefill + continuation).
      ++hole_shape_steps;
      EXPECT_TRUE(a.num_prefills > 0 || is_bucket(a.num_tokens))
          << "step " << i << ": decode-only boundary rank left graph-eligible "
          << "at non-bucket T=" << a.num_tokens << " (the r2 hole)";
    }
  }
  EXPECT_GT(hole_shape_steps, 0)
      << "test never produced the group-prefill boundary step it exists to "
      << "exercise (rank 1 prefill while rank 0 decode-only)";
  // Rank 0 timed every routed step for its price; rank 1 holds none.
  ASSERT_GT(open_steps, 0);
  ASSERT_NE(loop0.lockstep_price(), nullptr);
  EXPECT_EQ(loop0.lockstep_price()->counters().samples_per_kind, open_steps);
  EXPECT_EQ(loop1.lockstep_price(), nullptr);

  for (auto &s : sinks) {
    EXPECT_TRUE(s->done);
  }
}

// Aligned admission, end to end through two real ServeLoops. Rank 0
// decodes a cohort and never has a new turn; rank 1 gets one prompt while
// rank 0 decodes. With TND_EP_CONVOY_ALIGN_PREFILL=N rank 1 holds the prompt
// until the hold age reaches N, so its prompt reaches the forward about N
// steps after it arrived, not on the next step. Every request still finishes,
// and both ranks run the same number of steps.
namespace {
struct AlignRun {
  int32_t steps_before_prompt = -1;  // rank-1 forwards from submit to prompt
  bool all_done = true;
  bool lockstep = false;
};

AlignRun run_aligned_admission(const char *hold) {
  AlignRun out;
  const int32_t port = free_port();
  EXPECT_GT(port, 0);
  ::setenv("TND_EP_WORLD_SIZE", "2", 1);
  const std::string port_str = std::to_string(port);
  ::setenv("TND_EP_CONVOY_PORT", port_str.c_str(), 1);
  ::setenv("TND_EP_CONVOY_TIMEOUT_MS", "10000", 1);
  if (hold)
    ::setenv("TND_EP_CONVOY_ALIGN_PREFILL", hold, 1);
  else
    ::unsetenv("TND_EP_CONVOY_ALIGN_PREFILL");

  struct Rig {
    std::mutex mu;
    std::vector<int32_t> prefills;  // num_prefills per forward
  };
  Rig rig[2];
  auto make_stub = [&](int r) {
    return server::ForwardSampleFn(
        [r, &rig](const tnd::BatchAssembler::AssembledBatch &b,
                  const server::ServerSamplingParams &,
                  const std::vector<std::vector<int32_t>> *,
                  const tnd::server::RowSampling *, uint64_t *rid,
                  int32_t *tok, bool *fin, int32_t *, int32_t *,
                  int32_t *) -> int32_t {
          int32_t real_prefills = 0;
          for (int32_t i = 0; i < b.num_reqs; ++i) {
            if (b.req_indices[i] != -1 &&
                b.query_start_loc[i + 1] - b.query_start_loc[i] > 1)
              ++real_prefills;
            rid[i] = b.req_ids[i];
            tok[i] = 5;
            fin[i] = false;
          }
          {
            std::lock_guard<std::mutex> lk(rig[r].mu);
            rig[r].prefills.push_back(real_prefills);
          }
          // Slow the steps a little so the submit below lands mid-decode.
          std::this_thread::sleep_for(std::chrono::microseconds(200));
          return b.num_reqs;
        });
  };
  server::DecodeFn decode = [](const std::vector<int32_t> &ids) {
    return std::string(ids.size(), 'x');
  };
  server::ServeConfig cfg;
  cfg.num_blocks = 512;
  cfg.max_num_seqs = 16;
  cfg.max_num_tokens = 4096;

  ::setenv("TND_EP_RANK", "0", 1);
  server::ServeLoop loop0(cfg, make_stub(0), decode);
  ::setenv("TND_EP_RANK", "1", 1);
  server::ServeLoop loop1(cfg, make_stub(1), decode);
  loop0.open_for_test();
  loop1.open_for_test();

  std::vector<std::shared_ptr<server::CollectingSink>> sinks;
  for (int i = 0; i < 4; ++i) {
    auto s = std::make_shared<server::CollectingSink>();
    server::ServerSamplingParams sp;
    sp.max_new_tokens = 80;
    EXPECT_TRUE(loop0.submit({1, 2, 3}, sp, s).accepted);
    sinks.push_back(s);
  }
  std::thread t0([&] { loop0.run_until_drained_for_test(4000); });
  std::thread t1([&] { loop1.run_until_drained_for_test(4000); });

  // Wait until rank 0 decodes, then give rank 1 its prompt.
  size_t submitted_at = 0;
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (std::chrono::steady_clock::now() < deadline) {
    {
      std::lock_guard<std::mutex> lk(rig[1].mu);
      if (rig[1].prefills.size() >= 5) {
        submitted_at = rig[1].prefills.size();
        break;
      }
    }
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
  {
    auto s = std::make_shared<server::CollectingSink>();
    server::ServerSamplingParams sp;
    sp.max_new_tokens = 8;
    EXPECT_TRUE(loop1.submit({9, 9, 9, 9, 9}, sp, s).accepted);
    sinks.push_back(s);
  }
  t0.join();
  t1.join();

  for (const char *k : {"TND_EP_WORLD_SIZE", "TND_EP_RANK", "TND_EP_CONVOY_PORT",
                        "TND_EP_CONVOY_TIMEOUT_MS",
                        "TND_EP_CONVOY_ALIGN_PREFILL"})
    ::unsetenv(k);

  out.lockstep = rig[0].prefills.size() == rig[1].prefills.size();
  for (size_t i = submitted_at; i < rig[1].prefills.size(); ++i) {
    if (rig[1].prefills[i] > 0) {
      out.steps_before_prompt = static_cast<int32_t>(i - submitted_at);
      break;
    }
  }
  for (auto &s : sinks) out.all_done = out.all_done && s->done;
  return out;
}
}  // namespace

TEST(ConvoyServeLoop, AlignedAdmissionHoldsANewTurnUpToN) {
  const AlignRun held = run_aligned_admission("6");
  EXPECT_TRUE(held.lockstep) << "ranks diverged in forwarded step count";
  EXPECT_TRUE(held.all_done) << "a request never finished under the hold";
  ASSERT_GE(held.steps_before_prompt, 0) << "rank 1's prompt never ran";
  // Held for 6 rounds; the submit can land mid-step, so allow one either side.
  EXPECT_GE(held.steps_before_prompt, 5);
  EXPECT_LE(held.steps_before_prompt, 8);
}

// The override =0 turns the auto-config default off: the next step admits.
TEST(ConvoyServeLoop, AlignedAdmissionOffAdmitsOnTheNextStep) {
  const AlignRun off = run_aligned_admission("0");
  EXPECT_TRUE(off.lockstep);
  EXPECT_TRUE(off.all_done);
  ASSERT_GE(off.steps_before_prompt, 0);
  EXPECT_LE(off.steps_before_prompt, 2);
}

// No variable: a world-2 convoy on one host (MASTER_ADDR unset) holds with
// auto-config's measured bound, 8 rounds (convoy_align_choice).
TEST(ConvoyServeLoop, AlignedAdmissionIsOnByDefaultForAConvoy) {
  ::unsetenv("MASTER_ADDR");
  ::unsetenv("TND_TP_WORLD_SIZE");
  const AlignRun dflt = run_aligned_admission(nullptr);
  EXPECT_TRUE(dflt.lockstep);
  EXPECT_TRUE(dflt.all_done);
  ASSERT_GE(dflt.steps_before_prompt, 0);
  EXPECT_GE(dflt.steps_before_prompt, tnd::kConvoyAlignHoldMeasured - 1);
  EXPECT_LE(dflt.steps_before_prompt, tnd::kConvoyAlignHoldMeasured + 2);
}

// `wants_admit` means admissible. A waiting request the fit cap refuses for
// certain (the running request already promised the pool) is not reported, so
// an idle round stays group idle and the release is not held behind it; once
// the running request finishes, the same request is reported.
TEST(ConvoyServeLoop, AFitCapRefusedHeadDoesNotWantToAdmit) {
  tnd::BlockManager bm(10, 16, 8, false);
  tnd::SchedulerCore sched(bm, 512, 8, 16, false);
  sched.set_fit_cap(true);
  std::vector<int32_t> big(32, 7), small(16, 9);
  sched.add_request(1, big.data(), static_cast<int32_t>(big.size()), 1000);
  sched.schedule();  // nothing runs: the oversize request (need 64 > 10) goes
  ASSERT_EQ(sched.num_running(), 1);
  EXPECT_FALSE(sched.waiting_head_admissible()) << "nothing waits";
  sched.add_request(2, small.data(), static_cast<int32_t>(small.size()), 4);
  ASSERT_EQ(sched.num_waiting(), 1);
  EXPECT_FALSE(sched.waiting_head_admissible())
      << "request 1 promised 64 of 10 blocks: the fit cap refuses request 2";

  // Two ranks, both at zero rows this round (the refused rank's running row
  // aside, the bit is what is tested): the refused head does not keep the group
  // awake, and the release still comes.
  const int32_t port = free_port();
  tnd::ConvoyConfig c0cfg;
  c0cfg.world_size = 2;
  c0cfg.rank = 0;
  c0cfg.port = port;
  c0cfg.master_addr = "127.0.0.1";
  c0cfg.align_hold_max = tnd::kConvoyAlignHoldMeasured;
  tnd::ConvoyConfig c1cfg = c0cfg;
  c1cfg.rank = 1;
  tnd::ConvoyCoordinator c0(c0cfg);
  tnd::ConvoyCoordinator c1(c1cfg);
  tnd::ConvoyState s1;
  std::thread t([&] {
    s1 = c1.rendezvous(0, 0, 0, 0, false, false, sched.waiting_head_admissible(), false);
  });
  const tnd::ConvoyState s0 = c0.rendezvous(0, 0, 0);
  t.join();
  EXPECT_TRUE(s0.group_idle);
  EXPECT_TRUE(s1.group_idle);
  EXPECT_TRUE(s0.admit_release);
  EXPECT_TRUE(s1.admit_release);

  // Request 1 finishes: request 2 fits, and is reported.
  sched.abort_request(1);
  ASSERT_EQ(sched.num_running(), 0);
  EXPECT_TRUE(sched.waiting_head_admissible());
}

// Aligned-admission replay: does the hold cut slow steps in the REAL C++ path?
// 4 ServeLoops (real scheduler, real convoy over TCP) with a fake GPU that
// sleeps as long as a step would take, at 1/10 of the measured B200 time:
// a generate-only step 5.3 ms, plus 4 + 5 * tokens / 1000 ms per prompt row
// on this rank (one autobench run: 53 ms, ~215 ms at 3,459 tokens). The
// rendezvous makes every rank wait for the slowest. Each rank keeps 30
// sessions generating, and a new turn (456..7,024 tokens) arrives with
// probability 3.7% per step, from a fixed seed, so every config sees the same
// arrivals. Gated: TND_RUN_ALIGN_REPLAY=1 (it sleeps for ~1 minute).
namespace {
struct ReplayResult {
  double mean_step_ms = 0;
  int steps = 0;
  int reading_steps = 0;
  double ranks_per_reading_step = 0;
  double ttft_steps = 0, ttft_ms_p50 = 0, ttft_ms_mean = 0;
  int turns = 0;
};

ReplayResult run_replay(const char *hold, int kSteps) {
  constexpr int kWorld = 4, kWarm = 60, kSessions = 30;
  const int32_t port = free_port();
  ::setenv("TND_EP_WORLD_SIZE", "4", 1);
  const std::string port_str = std::to_string(port);
  ::setenv("TND_EP_CONVOY_PORT", port_str.c_str(), 1);
  ::setenv("TND_EP_CONVOY_TIMEOUT_MS", "20000", 1);
  if (hold) ::setenv("TND_EP_CONVOY_ALIGN_PREFILL", hold, 1);
  else ::unsetenv("TND_EP_CONVOY_ALIGN_PREFILL");

  struct Rank {
    std::mutex mu;
    std::atomic<int> step{0};
    std::vector<char> reading;                 // per step: a real prompt row
    std::vector<uint64_t> step_start_ns;       // per step
    std::map<uint64_t, std::pair<int, uint64_t>> submitted;  // id -> step, ns
    std::map<uint64_t, std::pair<int, uint64_t>> first_read; // id -> step, ns
  };
  Rank rk[kWorld];
  auto now = [] {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
  };
  auto make_stub = [&](int r) {
    return server::ForwardSampleFn(
        [r, &rk, &now](const tnd::BatchAssembler::AssembledBatch &b,
                       const server::ServerSamplingParams &,
                       const std::vector<std::vector<int32_t>> *,
                       const tnd::server::RowSampling *, uint64_t *rid,
                       int32_t *tok, bool *fin, int32_t *, int32_t *,
                       int32_t *) -> int32_t {
          const uint64_t t0 = now();
          double cost_ms = 5.3;
          bool reading = false;
          {
            std::lock_guard<std::mutex> lk(rk[r].mu);
            const int s = rk[r].step.load();
            for (int32_t i = 0; i < b.num_reqs; ++i) {
              const int32_t n = b.query_start_loc[i + 1] - b.query_start_loc[i];
              if (b.req_indices[i] != -1 && n > 1) {
                cost_ms += 4.0 + 5.0 * n / 1000.0;
                if (n > 100) {  // a turn tail, not a 3-token session start
                  reading = true;
                  rk[r].first_read.emplace(b.req_ids[i], std::make_pair(s, t0));
                }
              }
              rid[i] = b.req_ids[i];
              tok[i] = 5;
              fin[i] = false;
            }
            rk[r].reading.push_back(reading ? 1 : 0);
            rk[r].step_start_ns.push_back(t0);
          }
          std::this_thread::sleep_for(
              std::chrono::microseconds(static_cast<int64_t>(cost_ms * 1000)));
          rk[r].step.fetch_add(1);
          return b.num_reqs;
        });
  };
  server::DecodeFn decode = [](const std::vector<int32_t> &ids) {
    return std::string(ids.size(), 'x');
  };
  server::ServeConfig cfg;
  cfg.num_blocks = 40000;
  cfg.max_num_seqs = 64;
  cfg.max_num_tokens = 16384;
  cfg.max_blocks_per_seq = 1024;  // 16k tokens: tails reach 7,024

  std::vector<std::unique_ptr<server::ServeLoop>> loops;
  for (int r = 0; r < kWorld; ++r) {
    const std::string rs = std::to_string(r);
    ::setenv("TND_EP_RANK", rs.c_str(), 1);
    loops.push_back(std::make_unique<server::ServeLoop>(cfg, make_stub(r), decode));
    loops.back()->open_for_test();
  }
  std::vector<std::shared_ptr<server::CollectingSink>> keep;
  for (int r = 0; r < kWorld; ++r)
    for (int i = 0; i < kSessions; ++i) {
      auto s = std::make_shared<server::CollectingSink>();
      server::ServerSamplingParams sp;
      sp.max_new_tokens = kSteps + 100;  // keeps generating for the whole run
      loops[r]->submit({1, 2, 3}, sp, s);
      keep.push_back(s);
    }
  std::atomic<bool> done{false};
  std::vector<std::thread> drivers, arrivals;
  for (int r = 0; r < kWorld; ++r)
    drivers.emplace_back([&, r] { loops[r]->run_until_drained_for_test(kSteps); });
  for (int r = 0; r < kWorld; ++r)
    arrivals.emplace_back([&, r] {
      std::mt19937 rng(1234 + r);
      std::uniform_real_distribution<double> coin(0, 1);
      std::uniform_int_distribution<int> tail(456, 7024);
      int seen = 0;
      while (!done.load()) {
        const int s = rk[r].step.load();
        while (seen < s && seen < kSteps - 40) {
          ++seen;
          if (coin(rng) < 0.037) {
            const int n = tail(rng);
            std::vector<int32_t> prompt(n, 7);
            for (int k = 0; k < n; ++k) prompt[k] = 10 + (k * 31 + seen) % 1000;
            auto sink = std::make_shared<server::CollectingSink>();
            server::ServerSamplingParams sp;
            sp.max_new_tokens = 16;
            const uint64_t t = now();
            const auto res = loops[r]->submit(std::move(prompt), sp, sink);
            std::lock_guard<std::mutex> lk(rk[r].mu);
            rk[r].submitted.emplace(res.id, std::make_pair(seen, t));
            keep.push_back(sink);
          }
        }
        std::this_thread::sleep_for(std::chrono::microseconds(100));
      }
    });
  for (auto &t : drivers) t.join();
  done = true;
  for (auto &t : arrivals) t.join();
  loops.clear();
  for (const char *k : {"TND_EP_WORLD_SIZE", "TND_EP_RANK", "TND_EP_CONVOY_PORT",
                        "TND_EP_CONVOY_TIMEOUT_MS", "TND_EP_CONVOY_ALIGN_PREFILL"})
    ::unsetenv(k);

  ReplayResult out;
  size_t n = rk[0].step_start_ns.size();
  for (int r = 1; r < kWorld; ++r) n = std::min(n, rk[r].step_start_ns.size());
  EXPECT_GT(n, static_cast<size_t>(kWarm + 60)) << "the replay ran too few steps";
  if (n <= static_cast<size_t>(kWarm + 60)) return out;
  const size_t last = n - 30;  // drop the tail (arrivals stop 40 steps early)
  out.steps = static_cast<int>(last - kWarm);
  out.mean_step_ms =
      (rk[0].step_start_ns[last] - rk[0].step_start_ns[kWarm]) / 1e6 / out.steps;
  int ranks_reading = 0;
  for (size_t i = kWarm; i < last; ++i) {
    int c = 0;
    for (int r = 0; r < kWorld; ++r) c += rk[r].reading[i];
    if (c > 0) { ++out.reading_steps; ranks_reading += c; }
  }
  out.ranks_per_reading_step =
      out.reading_steps ? double(ranks_reading) / out.reading_steps : 0;
  std::vector<double> ttft_ms;
  double ttft_steps = 0;
  for (int r = 0; r < kWorld; ++r)
    for (const auto &kv : rk[r].submitted) {
      auto it = rk[r].first_read.find(kv.first);
      if (it == rk[r].first_read.end() || kv.second.first < kWarm) continue;
      ttft_steps += it->second.first - kv.second.first;
      ttft_ms.push_back((it->second.second - kv.second.second) / 1e6);
    }
  out.turns = static_cast<int>(ttft_ms.size());
  if (!ttft_ms.empty()) {
    std::sort(ttft_ms.begin(), ttft_ms.end());
    out.ttft_ms_p50 = ttft_ms[ttft_ms.size() / 2];
    double sum = 0;
    for (double v : ttft_ms) sum += v;
    out.ttft_ms_mean = sum / ttft_ms.size();
    out.ttft_steps = ttft_steps / ttft_ms.size();
  }
  return out;
}
}  // namespace

TEST(ConvoyServeLoop, AlignedAdmissionReplayStepTime) {
  const char *on = std::getenv("TND_RUN_ALIGN_REPLAY");
  if (on == nullptr || on[0] != '1') GTEST_SKIP() << "set TND_RUN_ALIGN_REPLAY=1";
  const char *st = std::getenv("TND_ALIGN_REPLAY_STEPS");
  const int steps = st ? std::atoi(st) : 1500;
  std::printf("\n[ALIGN-REPLAY] 4 ranks, %d steps, times at 1/10 of B200\n", steps);
  std::printf("[ALIGN-REPLAY] %-6s %10s %8s %8s %10s %12s %12s %12s %6s\n", "hold",
              "step_ms", "change", "reading", "ranks/rd", "wait_steps",
              "wait_ms_p50", "wait_ms_avg", "turns");
  double base = 0;
  for (const char *hold : {(const char *)nullptr, "4", "8", "16"}) {
    const ReplayResult r = run_replay(hold, steps);
    if (hold == nullptr) base = r.mean_step_ms;
    std::printf("[ALIGN-REPLAY] %-6s %10.2f %7.1f%% %7.1f%% %10.2f %12.2f %12.1f %12.1f %6d\n",
                hold ? hold : "off", r.mean_step_ms,
                100.0 * (r.mean_step_ms - base) / base,
                100.0 * r.reading_steps / r.steps, r.ranks_per_reading_step,
                r.ttft_steps, r.ttft_ms_p50, r.ttft_ms_mean, r.turns);
    std::fflush(stdout);
    EXPECT_GT(r.turns, 0);
  }
}

// ---------------------------------------------------------------------------
// ep_row_shape: what a rank reports to the convoy. With TND_V4_CONTEXT_BATCH
// the context rows (multi-token, first position past 0) are ONE forward.
// ---------------------------------------------------------------------------

struct RowSpec {
  int32_t n_tokens;
  int32_t num_computed;  // the row's first position
  bool prefill;
};

ScheduleResult schedule_of(const std::vector<RowSpec> &rows) {
  ScheduleResult r;
  r.resize(static_cast<int32_t>(rows.size()) + 1, 4);
  for (const RowSpec &row : rows) {
    const int32_t k = r.num_scheduled++;
    r.num_scheduled_tokens[k] = row.n_tokens;
    r.num_computed_tokens[k] = row.num_computed;
    r.is_prefill[k] = row.prefill;
    r.total_tokens += row.n_tokens;
  }
  return r;
}

TEST(EpRowShape, EveryMultiTokenRowIsAForwardWithoutTheFlag) {
  // a fresh prompt, two context rows (prefix-cache suffix, chunk 2), a decode
  const ScheduleResult r = schedule_of(
      {{300, 0, true}, {200, 128, true}, {64, 2048, true}, {1, 77, false}});
  const server::EpRowShape s = server::ep_row_shape(r, false);
  EXPECT_EQ(s.n_prefill_rows, 3);
  EXPECT_EQ(s.n_multi_rows, 3);
  EXPECT_EQ(s.n_context_rows, 2) << "the two rows past position 0 (wire v7)";
  EXPECT_TRUE(s.has_single);
}

TEST(EpRowShape, ContextRowsCountOnceWithTheFlag) {
  // context rows ending at 2,100 and 2,112: one band
  const ScheduleResult r = schedule_of(
      {{300, 0, true}, {200, 1900, true}, {64, 2048, true}, {1, 77, false}});
  const server::EpRowShape s = server::ep_row_shape(r, true);
  EXPECT_EQ(s.n_prefill_rows, 3);
  EXPECT_EQ(s.n_multi_rows, 2) << "one fresh prompt + one forward for both context rows";
  EXPECT_EQ(s.n_context_rows, 1) << "the band is the one context forward (wire v7)";
  EXPECT_TRUE(s.has_single);
}

TEST(EpRowShape, FreshPromptsStillCountPerRowWithTheFlag) {
  const ScheduleResult r = schedule_of({{30, 0, true}, {40, 0, true}});
  EXPECT_EQ(server::ep_row_shape(r, true).n_multi_rows, 2);
}

TEST(EpRowShape, NoContextRowAddsNoForward) {
  const ScheduleResult r = schedule_of({{1, 5, false}, {1, 9, false}});
  const server::EpRowShape s = server::ep_row_shape(r, true);
  EXPECT_EQ(s.n_multi_rows, 0);
  EXPECT_EQ(s.n_prefill_rows, 0);
  EXPECT_TRUE(s.has_single);
}

TEST(EpRowShape, ContextRowsFarApartInLengthAreSeparateBands) {
  // ends 64,000 and 4,000 + 2,048 = 6,048: 2 x 6,048 < 64,000 -> two bands,
  // the same split tnd._ep_runner.context_bands makes
  const ScheduleResult r = schedule_of({{2, 63998, true}, {2048, 4000, true}});
  EXPECT_EQ(server::ep_row_shape(r, true).n_multi_rows, 2);
}

TEST(EpRowShape, BandBoundaryIsHalfTheLongestEnd) {
  // ends 1,000 / 500 / 499: 500 joins (2 x 500 is not < 1,000), 499 opens a band
  std::vector<int64_t> ends = {499, 1000, 500};
  EXPECT_EQ(server::count_context_bands(ends), 2);
  std::vector<int64_t> one = {1000, 500};
  EXPECT_EQ(server::count_context_bands(one), 1);
}

TEST(EpRowShape, EmptyStep) {
  const ScheduleResult r = schedule_of({});
  const server::EpRowShape s = server::ep_row_shape(r, true);
  EXPECT_EQ(s.n_multi_rows, 0);
  EXPECT_EQ(s.n_prefill_rows, 0);
  EXPECT_FALSE(s.has_single);
}

// A verify row (spec_k > 0) counts as a prefill row whatever its label, so a
// schedule whose verify rows are labelled decode (speculative
// decoding, build step 5) reports the shape it reports today, with them labelled
// prefill. The group then pads prefill-shaped, as it does today.
ScheduleResult with_drafts(const std::vector<RowSpec> &rows,
                           const std::vector<int32_t> &spec_k) {
  ScheduleResult r = schedule_of(rows);
  for (size_t k = 0; k < spec_k.size(); ++k)
    r.spec_k[k] = spec_k[k];
  return r;
}

void expect_same_shape(const server::EpRowShape &a, const server::EpRowShape &b) {
  EXPECT_EQ(a.n_prefill_rows, b.n_prefill_rows);
  EXPECT_EQ(a.n_multi_rows, b.n_multi_rows);
  EXPECT_EQ(a.has_single, b.has_single);
}

TEST(EpRowShape, AVerifyRowCountsAsPrefillWhateverItsLabel) {
  // a 1-token decode, two verify rows (1 + 1 draft), a fresh prompt
  const std::vector<int32_t> k = {0, 1, 1, 0};
  const ScheduleResult today = with_drafts(
      {{1, 77, false}, {2, 90, true}, {2, 120, true}, {300, 0, true}}, k);
  const ScheduleResult flipped = with_drafts(
      {{1, 77, false}, {2, 90, false}, {2, 120, false}, {300, 0, true}}, k);
  for (const bool merge : {false, true}) {
    const server::EpRowShape t = server::ep_row_shape(today, merge);
    EXPECT_EQ(t.n_prefill_rows, 3) << "labelled and drafted rows count once";
    expect_same_shape(server::ep_row_shape(flipped, merge), t);
  }
}

TEST(EpRowShape, AVerifyOnlyStepStillReportsPrefillRows) {
  const std::vector<int32_t> k = {1, 1};
  const ScheduleResult today = with_drafts({{2, 90, true}, {2, 120, true}}, k);
  const ScheduleResult flipped = with_drafts({{2, 90, false}, {2, 120, false}}, k);
  const server::EpRowShape f = server::ep_row_shape(flipped, false);
  EXPECT_EQ(f.n_prefill_rows, 2) << "decode pads must not follow 2-token rows";
  expect_same_shape(f, server::ep_row_shape(today, false));
}

// Pad mode (DeepSeek-V4 MTP): a decode-labelled 1-token row is reported as the
// pair the assembler makes of it: 2 tokens in T_r, prefill-class, a 2-token
// context row like a verify row, not has_single. A 1-token prefill row is not
// padded. With the flag off every field is today's and T_r is total_tokens.
TEST(EpRowShape, APaddedRowReportsAsAPairUnderPadMode) {
  // a 1-token decode, a verify row (1 + 1 draft), a 1-token prompt, a prompt
  const std::vector<int32_t> k = {0, 1, 0, 0};
  const ScheduleResult r = with_drafts(
      {{1, 77, false}, {2, 90, false}, {1, 0, true}, {300, 0, true}}, k);
  ASSERT_EQ(r.total_tokens, 304);
  for (const bool merge : {false, true}) {
    const server::EpRowShape on = server::ep_row_shape(r, merge, /*pad_decode_rows=*/true);
    EXPECT_EQ(on.n_padded_rows, 1);
    EXPECT_EQ(on.tokens, 305) << "the dead position is in T_r";
    EXPECT_EQ(on.n_prefill_rows, 4) << "the padded row is prefill-class, like the verify row";
    EXPECT_TRUE(on.has_single) << "the 1-token prompt is not padded";
    // Merge off: the padded row (first 77) and the verify row (first 90) are
    // context forwards, the prompt a fresh one. Merge on: the two context rows
    // end at 79 and 92, one band; the prompt is its own forward.
    EXPECT_EQ(on.n_multi_rows, merge ? 2 : 3);
    EXPECT_EQ(on.n_context_rows, merge ? 1 : 2);
    // Flag off: today's rule, by hand. Prefill-class: the verify row and the
    // two prompts. Forwards: the verify row (context, first 90) and the
    // 300-token prompt; with merge the verify row is a band of one. The
    // 1-token decode row and the 1-token prompt set has_single.
    const server::EpRowShape off = server::ep_row_shape(r, merge, /*pad_decode_rows=*/false);
    EXPECT_EQ(off.n_padded_rows, 0);
    EXPECT_EQ(off.tokens, 304) << "T_r is total_tokens with the flag off";
    EXPECT_EQ(off.n_prefill_rows, 3);
    EXPECT_EQ(off.n_multi_rows, 2);
    EXPECT_EQ(off.n_context_rows, 1);
    EXPECT_TRUE(off.has_single);
  }
  // Only padded rows: no 1-token row is left, so has_single is not set.
  const ScheduleResult d = with_drafts({{1, 77, false}, {2, 90, false}}, {0, 1});
  const server::EpRowShape s = server::ep_row_shape(d, false, true);
  EXPECT_FALSE(s.has_single);
  EXPECT_EQ(s.n_prefill_rows, 2);
  EXPECT_EQ(s.tokens, 4);
  EXPECT_TRUE(server::ep_row_shape(d, false, false).has_single);
}

// The chain a convoy step runs under pad mode: schedule, the rank's report
// (ep_row_shape, what convoy_edge sends as T_r), the padded assemble. The
// batch must be exactly the width the group agreed: at T_group == T_r no
// convoy pad row, at T_group == T_r + d exactly d tokens of convoy pads after
// every real row, never pairs. A width that leaves the dead positions out is
// refused loudly (it would hang or corrupt the convoy).
namespace {
void fold_sampled(SchedulerCore &sch, const ScheduleResult &s) {
  std::vector<uint64_t> ids;
  for (int32_t i = 0; i < s.num_scheduled; ++i)
    if (s.emits_token[i])
      ids.push_back(s.req_ids[i]);
  std::vector<int32_t> toks(ids.size(), 7);
  std::unique_ptr<bool[]> fin(new bool[ids.size() + 1]());
  sch.update_from_output(ModelOutput{static_cast<int32_t>(ids.size()), ids.data(),
                                     nullptr, toks.data(), fin.get()});
}
} // namespace

TEST(ConvoyServeLoop, PadModeReportMatchesTheAssembledWidth) {
  // The scheduler's budget of 48 tokens cuts request 5's 17-token prompt to
  // 16 in the first step, so its last chunk is ONE token in the second step.
  constexpr int32_t kBlock = 16, kSeqs = 8, kBudget = 48, kTokens = 512, kBlocksPerSeq = 32;
  BlockManager bm(128, kBlock, 256, false);
  SchedulerCore sch(bm, kBudget, kSeqs, kBlock, false);
  BatchAssembler as(kSeqs, kBlocksPerSeq, kTokens, kBlock, /*vocab=*/1000);
  sch.set_pad_decode_rows(true);
  as.set_pad_decode_rows(true);
  // Request 1 drafts (K = 1), request 2 does not (K = 0).
  for (uint64_t id = 1; id <= 2; ++id) {
    std::vector<int32_t> p(16, static_cast<int32_t>(100 * id));
    sch.add_request(id, p.data(), 16, 32, TaskType::GENERATE, nullptr,
                    /*num_spec_tokens=*/id == 1 ? 1 : 0);
  }
  std::vector<int32_t> p5(17, 500);
  sch.add_request(5, p5.data(), 17, 8);
  const ScheduleResult first = sch.schedule();
  ASSERT_EQ(first.num_scheduled, 3);
  ASSERT_EQ(first.total_tokens, 48) << "request 5 is cut to 16 of its 17 prompt tokens";
  fold_sampled(sch, first);
  const int32_t one = 5;
  sch.add_request(3, &one, 1, 8);  // a 1-token prompt from the waiting queue
  std::vector<int32_t> p4(10, 400);
  sch.add_request(4, p4.data(), 10, 32);
  const ScheduleResult s = sch.schedule();
  ASSERT_EQ(s.num_scheduled, 5);
  // By hand: 1 verify (2) + 2 decode (1) + 5 last chunk (1) + 3 prompt (1) +
  // 4 prompt (10) = 15 scheduled tokens; requests 2 and 5 are padded.
  ASSERT_EQ(s.total_tokens, 15);
  for (int32_t i = 0; i < s.num_scheduled; ++i) {
    if (s.req_ids[i] == 5) {
      EXPECT_EQ(s.num_scheduled_tokens[i], 1);
      EXPECT_FALSE(s.is_prefill[i]) << "a running prompt's 1-token last chunk is decode-labelled";
    }
    if (s.req_ids[i] == 3) {
      EXPECT_EQ(s.num_scheduled_tokens[i], 1);
      EXPECT_TRUE(s.is_prefill[i]) << "a waiting-queue admission is prefill-labelled";
    }
  }

  for (const bool merge : {false, true}) {
    const server::EpRowShape shape = server::ep_row_shape(s, merge, /*pad_decode_rows=*/true);
    const int32_t T_r = shape.tokens;
    EXPECT_EQ(T_r, 17) << "15 scheduled tokens + 2 dead positions, merge " << merge;
    EXPECT_EQ(shape.n_prefill_rows, 5) << "every row is prefill-class, merge " << merge;
    EXPECT_TRUE(shape.has_single) << "the 1-token waiting-queue admission is not padded";

    // T_group == T_r: no convoy pad row.
    auto b = as.assemble(s, bm, sch, /*pad_to_tokens=*/T_r, /*pad_as_prefill=*/true);
    EXPECT_EQ(b.num_tokens, T_r);
    EXPECT_EQ(b.num_reqs, s.num_scheduled);
    // The padded rows, read off the ASSEMBLED batch: a decode row of two
    // positions without a draft whose second position writes no KV.
    int32_t padded = 0;
    for (int32_t i = 0; i < b.num_reqs; ++i) {
      EXPECT_FALSE(BatchAssembler::is_pad_req_id(b.req_ids[i], as.max_rows())) << i;
      const int32_t lo = b.query_start_loc[i];
      const int32_t q = b.query_start_loc[i + 1] - lo;
      const bool dead = i < b.num_decodes && q == 2 && b.spec_k[i] == 0 &&
                        b.slot_mapping[lo + 1] == -1;
      padded += dead ? 1 : 0;
      if (b.req_ids[i] == 5)
        EXPECT_TRUE(dead) << "the 1-token last chunk is padded";
      if (b.req_ids[i] == 3) {
        EXPECT_GE(i, b.num_decodes) << "the 1-token admission sits in the prefill region";
        EXPECT_EQ(q, 1) << "the 1-token admission is not padded";
      }
    }
    EXPECT_EQ(padded, 2);
    EXPECT_EQ(T_r, s.total_tokens + padded) << "the report counts the assembled dead positions";

    // T_group == T_r + d: exactly d tokens of convoy pads, after every real row.
    constexpr int32_t d = 5;
    auto c = as.assemble(s, bm, sch, /*pad_to_tokens=*/T_r + d, /*pad_as_prefill=*/true);
    EXPECT_EQ(c.num_tokens, T_r + d);
    EXPECT_EQ(c.query_start_loc[s.num_scheduled], T_r) << "the real rows end at T_r";
    ASSERT_GT(c.num_reqs, s.num_scheduled);
    for (int32_t i = 0; i < c.num_reqs; ++i) {
      const bool pad = BatchAssembler::is_pad_req_id(c.req_ids[i], as.max_rows());
      EXPECT_EQ(pad, i >= s.num_scheduled) << "convoy pads come after every real row: " << i;
      if (pad) {
        EXPECT_GE(i, c.num_decodes) << "a convoy pad is prompt-shaped, never a decode pair";
        EXPECT_EQ(c.spec_k[i], 0);
        for (int32_t t = c.query_start_loc[i]; t < c.query_start_loc[i + 1]; ++t)
          EXPECT_EQ(c.slot_mapping[t], -1);
      }
    }
  }

  // The report pad mode replaced: T_r without the dead positions.
  EXPECT_THROW(as.assemble(s, bm, sch, /*pad_to_tokens=*/s.total_tokens,
                           /*pad_as_prefill=*/true),
               std::runtime_error);
}

// The wiring: ServeLoop::convoy_edge reports ep_row_shape's T_r with the pad
// flag the loop was given. World 1, one request of temperature 0 and no
// drafting (num_spec_tokens 0), so every decode step holds one 1-token decode
// row: T_r is 2 with pad mode on (1 scheduled token + its dead position) and
// 1 with it off. The one bucket 8 keeps T_group at 8 either way, so a wrong
// T_r shows in the [TND-CONVOY-STEP] line (which prints the T_r sent), not
// as an assembler abort.
namespace {
std::vector<int> convoy_step_t_r(bool pad_mode) {
  const int32_t port = free_port();
  EXPECT_GT(port, 0);
  ::setenv("TND_EP_WORLD_SIZE", "1", 1);
  ::setenv("TND_EP_WORLD1", "1", 1);
  ::setenv("TND_EP_RANK", "0", 1);
  const std::string port_str = std::to_string(port);
  ::setenv("TND_EP_CONVOY_PORT", port_str.c_str(), 1);
  ::setenv("TND_EP_CONVOY_BUCKETS", "8", 1);
  ::setenv("TND_EP_CONVOY_LOG_STEPS", "1", 1);
  server::ForwardSampleFn stub =
      [&](const tnd::BatchAssembler::AssembledBatch &b, const server::ServerSamplingParams &,
          const std::vector<std::vector<int32_t>> *, const tnd::server::RowSampling *,
          uint64_t *rid, int32_t *tok, bool *fin, int32_t *, int32_t *, int32_t *) -> int32_t {
    for (int32_t i = 0; i < b.num_reqs; ++i) {
      rid[i] = b.req_ids[i];
      tok[i] = 5;
      fin[i] = false;
    }
    return b.num_reqs;
  };
  server::DecodeFn decode = [](const std::vector<int32_t> &ids) {
    return std::string(ids.size(), 'x');
  };
  std::string err;
  {
    server::ServeConfig cfg;
    cfg.num_blocks = 256;
    cfg.max_num_seqs = 8;
    cfg.max_num_tokens = 4096;
    server::ServeLoop loop(cfg, stub, decode);
    if (pad_mode)
      loop.set_pad_decode_rows(true);
    loop.open_for_test();
    auto sink = std::make_shared<server::CollectingSink>();
    server::ServerSamplingParams sp;
    sp.max_new_tokens = 3;
    sp.temperature = 0.0f;
    EXPECT_TRUE(loop.submit({1, 2, 3}, sp, sink).accepted);
    ::testing::internal::CaptureStderr();
    loop.run_until_drained_for_test(/*max_steps=*/20);
    err = ::testing::internal::GetCapturedStderr();
    EXPECT_TRUE(sink->done);
    EXPECT_EQ(sink->deltas.size(), 3u);
  }
  for (const char *v : {"TND_EP_WORLD_SIZE", "TND_EP_WORLD1", "TND_EP_RANK",
                        "TND_EP_CONVOY_PORT", "TND_EP_CONVOY_BUCKETS", "TND_EP_CONVOY_LOG_STEPS"})
    ::unsetenv(v);
  std::vector<int> t_r;
  const std::string key = "[TND-CONVOY-STEP] rank=0 ";
  for (size_t at = err.find(key); at != std::string::npos; at = err.find(key, at + 1)) {
    const size_t p = err.find(" T_r=", at);
    if (p != std::string::npos)
      t_r.push_back(std::atoi(err.c_str() + p + 5));
  }
  return t_r;
}
} // namespace

TEST(ConvoyServeLoop, TheEdgeReportsThePadFlagsTr) {
  // The prompt step reports 3 either way; the decode steps 2 (on) or 1 (off).
  const std::vector<int> on = convoy_step_t_r(/*pad_mode=*/true);
  ASSERT_FALSE(on.empty()) << "no [TND-CONVOY-STEP] line was printed";
  EXPECT_EQ(on.front(), 3);
  EXPECT_NE(std::find(on.begin(), on.end(), 2), on.end());
  EXPECT_EQ(std::find(on.begin(), on.end(), 1), on.end())
      << "a padded row was reported as one token";
  const std::vector<int> off = convoy_step_t_r(/*pad_mode=*/false);
  ASSERT_FALSE(off.empty());
  EXPECT_EQ(off.front(), 3);
  EXPECT_NE(std::find(off.begin(), off.end(), 1), off.end());
  EXPECT_EQ(std::find(off.begin(), off.end(), 2), off.end())
      << "the flag-off report changed";
}

// ---------------------------------------------------------------------------
// The async serve loop under the convoy (Phase 4 of the
// V4.1-Flash 8x B300 placement work). Until 2026-10-11 set_async_forward refused whenever a
// coordinator was attached. Now each async step schedules step k, rendezvouses
// on its shape, assembles it padded to T_group and launches it before step k-1
// is collected. These tests pin the three things that change:
//   * set_async_forward accepts a convoy loop, and the launched batches carry
//     the group agreement and the pad rows the synchronous convoy step has;
//   * pad-row outputs never reach the scheduler fold (stale frames stay 0) and
//     every request still gets exactly its own tokens;
//   * with two ranks, both launch the same number of steps at the same
//     T_group, including all-pad launches on the rank that ran out of work.

namespace {

// One launched step as the stub saw it.
struct Launch {
  int32_t num_reqs = 0, num_tokens = 0, real_rows = 0;
  int32_t ep_valid = 0, ep_tokens = 0;
  bool any_in_flight = false;
};

// Echo stub with the async contract: launch records every row's output (pads
// included, like the runner), collect hands back that slot's outputs.
struct AsyncEcho {
  int32_t max_num_seqs;
  std::mutex mu;
  std::vector<Launch> launches;
  std::map<int32_t, std::vector<uint64_t>> pending;

  explicit AsyncEcho(int32_t mns) : max_num_seqs(mns) {}

  server::AsyncForwardFns fns() {
    server::AsyncForwardFns f;
    f.launch = [this](const tnd::BatchAssembler::AssembledBatch &b,
                      const server::ServerSamplingParams &,
                      const tnd::server::RowSampling *, int32_t slot) {
      Launch l;
      l.num_reqs = b.num_reqs;
      l.num_tokens = b.num_tokens;
      l.ep_valid = b.ep_lockstep_valid;
      l.ep_tokens = b.ep_group_tokens;
      std::vector<uint64_t> rows(b.req_ids, b.req_ids + b.num_reqs);
      for (int32_t i = 0; i < b.num_reqs; ++i) {
        if (!tnd::BatchAssembler::is_pad_req_id(b.req_ids[i], max_num_seqs))
          ++l.real_rows;
        if (b.row_token_in_flight[i] != 0)
          l.any_in_flight = true;
      }
      std::lock_guard<std::mutex> lk(mu);
      launches.push_back(l);
      pending[slot] = std::move(rows);
    };
    f.collect = [this](int32_t slot, uint64_t *rid, int32_t *tok,
                       bool *fin) -> int32_t {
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
  return [](const tnd::BatchAssembler::AssembledBatch &,
            const server::ServerSamplingParams &,
            const std::vector<std::vector<int32_t>> *,
            const tnd::server::RowSampling *, uint64_t *, int32_t *, bool *,
            int32_t *, int32_t *, int32_t *) -> int32_t {
    ADD_FAILURE() << "the synchronous forward ran in async mode";
    return 0;
  };
}

server::DecodeFn x_decode() {
  return [](const std::vector<int32_t> &ids) {
    return std::string(ids.size(), 'x');
  };
}

} // namespace

TEST(ConvoyServeLoop, AsyncWorldOneGivesEveryRequestItsOwnTokens) {
  const int32_t port = free_port();
  ASSERT_GT(port, 0);
  ::setenv("TND_EP_WORLD_SIZE", "1", 1);
  ::setenv("TND_EP_WORLD1", "1", 1);  // a world of 1 attaches the convoy only on request
  ::setenv("TND_EP_RANK", "0", 1);
  const std::string port_str = std::to_string(port);
  ::setenv("TND_EP_CONVOY_PORT", port_str.c_str(), 1);

  AsyncEcho echo(/*max_num_seqs=*/8);
  {
    server::ServeConfig cfg;
    cfg.num_blocks = 256;
    cfg.max_num_seqs = 8;
    cfg.max_num_tokens = 4096;
    server::ServeLoop loop(cfg, no_sync_forward(), x_decode());
    loop.open_for_test();
    ASSERT_TRUE(loop.set_async_forward(echo.fns()))
        << "the async loop must be accepted under the convoy";
    ASSERT_TRUE(loop.async_active());

    std::vector<std::shared_ptr<server::CollectingSink>> sinks;
    for (int i = 0; i < 3; ++i) {
      auto s = std::make_shared<server::CollectingSink>();
      server::ServerSamplingParams sp;
      sp.max_new_tokens = 6;
      ASSERT_TRUE(loop.submit({1, 2, 3}, sp, s).accepted);
      sinks.push_back(s);
    }
    loop.run_until_drained_for_test(/*max_steps=*/80);

    for (auto &s : sinks) {
      EXPECT_TRUE(s->done);
      EXPECT_EQ(s->deltas.size(), 6u)
          << "each request gets exactly its own tokens";
    }
    EXPECT_EQ(loop.stale_frames_dropped_for_test(), 0)
        << "a convoy pad row's output reached the scheduler fold";
  }

  ASSERT_FALSE(echo.launches.empty());
  int pad_rows = 0, in_flight_launches = 0;
  for (const Launch &l : echo.launches) {
    EXPECT_EQ(l.ep_valid, 1) << "every convoy launch carries the agreement";
    EXPECT_EQ(l.ep_tokens, l.num_tokens)
        << "the batch is padded to exactly the agreed token count";
    pad_rows += l.num_reqs - l.real_rows;
    in_flight_launches += l.any_in_flight ? 1 : 0;
  }
  EXPECT_GT(pad_rows, 0) << "3 decode rows pad to the bucket of 4";
  EXPECT_GT(in_flight_launches, 0)
      << "no launch carried an in-flight row: the loop never ran ahead";

  ::unsetenv("TND_EP_WORLD_SIZE");
  ::unsetenv("TND_EP_WORLD1");
  ::unsetenv("TND_EP_RANK");
  ::unsetenv("TND_EP_CONVOY_PORT");
}

TEST(ConvoyServeLoop, AsyncTwoRanksLaunchEveryStepTogether) {
  const int32_t port = free_port();
  ASSERT_GT(port, 0);
  ::setenv("TND_EP_WORLD_SIZE", "2", 1);
  const std::string port_str = std::to_string(port);
  ::setenv("TND_EP_CONVOY_PORT", port_str.c_str(), 1);
  ::setenv("TND_EP_CONVOY_TIMEOUT_MS", "10000", 1);

  server::ServeConfig cfg;
  cfg.num_blocks = 512;
  cfg.max_num_seqs = 16;
  cfg.max_num_tokens = 4096;

  AsyncEcho echo0(16), echo1(16);
  ::setenv("TND_EP_RANK", "0", 1);
  server::ServeLoop loop0(cfg, no_sync_forward(), x_decode());
  ::setenv("TND_EP_RANK", "1", 1);
  server::ServeLoop loop1(cfg, no_sync_forward(), x_decode());
  loop0.open_for_test();
  loop1.open_for_test();
  ASSERT_TRUE(loop0.set_async_forward(echo0.fns()));
  ASSERT_TRUE(loop1.set_async_forward(echo1.fns()));

  // Rank 0 decodes long; rank 1 finishes early and must then launch all-pad
  // steps for as long as rank 0 has work.
  std::vector<std::shared_ptr<server::CollectingSink>> sinks0, sinks1;
  for (int i = 0; i < 5; ++i) {
    auto s = std::make_shared<server::CollectingSink>();
    server::ServerSamplingParams sp;
    sp.max_new_tokens = 24;
    ASSERT_TRUE(loop0.submit({1, 2, 3}, sp, s).accepted);
    sinks0.push_back(s);
  }
  for (int i = 0; i < 2; ++i) {
    auto s = std::make_shared<server::CollectingSink>();
    server::ServerSamplingParams sp;
    sp.max_new_tokens = 3;
    ASSERT_TRUE(loop1.submit({7, 8, 9, 10}, sp, s).accepted);
    sinks1.push_back(s);
  }

  std::thread t0([&] { loop0.run_until_drained_for_test(/*max_steps=*/4000); });
  std::thread t1([&] { loop1.run_until_drained_for_test(/*max_steps=*/4000); });
  t0.join();
  t1.join();

  ::unsetenv("TND_EP_WORLD_SIZE");
  ::unsetenv("TND_EP_WORLD1");
  ::unsetenv("TND_EP_RANK");
  ::unsetenv("TND_EP_CONVOY_PORT");
  ::unsetenv("TND_EP_CONVOY_TIMEOUT_MS");

  for (auto &s : sinks0) {
    EXPECT_TRUE(s->done);
    EXPECT_EQ(s->deltas.size(), 24u);
  }
  for (auto &s : sinks1) {
    EXPECT_TRUE(s->done);
    EXPECT_EQ(s->deltas.size(), 3u);
  }
  EXPECT_EQ(loop0.stale_frames_dropped_for_test(), 0);
  EXPECT_EQ(loop1.stale_frames_dropped_for_test(), 0);

  ASSERT_EQ(echo0.launches.size(), echo1.launches.size())
      << "the ranks launched a different number of steps (lockstep broken)";
  int all_pad_on_rank1 = 0;
  for (size_t i = 0; i < echo0.launches.size(); ++i) {
    const Launch &a = echo0.launches[i];
    const Launch &b = echo1.launches[i];
    EXPECT_EQ(a.ep_tokens, b.ep_tokens) << "step " << i;
    EXPECT_EQ(a.num_tokens, b.num_tokens) << "step " << i;
    if (b.real_rows == 0)
      ++all_pad_on_rank1;
  }
  EXPECT_GT(all_pad_on_rank1, 0)
      << "rank 1 never launched an all-pad step after its own requests ended";
}

// ---------------------------------------------------------------------------
// E3b: the collect order
// and the step-time sample under pad mode. With pad mode on, every decode row
// is a pair and prefill-class, so every round with a real row pads
// prompt-shaped. Rank 0 holds 4 pairs (T_r 8 = T_group, no convoy pad), rank 1
// holds 1 pair (T_r 2, a prompt-shaped convoy pad row of 6 tokens). Counting
// that pad row as a prompt row, rank 1 collected behind on every decode round
// and rank 0 ahead. Under pad mode the collect rule reads this rank's real
// prompt rows, so on a pairs-only round both ranks collect ahead.
//
// The step-time sample under pad mode (sample_prompt_tokens_) has three cases:
// the padded width when this rank prefills, or when the round's agreement
// proves a peer does (group_has_single, or group_multi_rows >
// group_context_rows); 0 when this rank holds pairs only and no convoy pad; no
// sample when it holds no prompt row but convoy pads and nothing proves a
// peer's prompt. Once rank 0 has launched 3 steps, rank 1 gets a 20-token and
// a 1-token prompt, so rank 0 pads for a peer's prompt that group_has_single
// proves. With pad mode off every value is what it was. Both loops (the sync
// loop has no collect order). No speculation: pad mode alone makes every
// decode row a pair (as TheEdgeReportsThePadFlagsTr does). Async speculation
// under the convoy is PadModeRanksRunAsyncSpeculation, below.
namespace {

struct OrderLaunch {
  bool outstanding = false;  // async: step k-1 was not yet collected when step k launched
  int32_t num_prefills = 0, real_prompt_rows = 0, pad_rows = 0;
  int32_t query_tokens = 0, group_prefill = 0;
  int32_t group_single = 0, group_multi = 0, group_context = 0;
};

OrderLaunch read_launch(const tnd::BatchAssembler::AssembledBatch &b) {
  OrderLaunch l;
  l.num_prefills = b.num_prefills;
  l.query_tokens = b.num_tokens - b.num_decode_tokens;
  l.group_prefill = b.ep_group_has_prefill;
  l.group_single = b.ep_group_has_single;
  l.group_multi = b.ep_group_multi_rows;
  l.group_context = b.ep_group_context_rows;
  for (int32_t i = 0; i < b.num_reqs; ++i) {
    const bool pad = tnd::BatchAssembler::is_pad_req_id(b.req_ids[i], 1 << 16);
    l.pad_rows += pad ? 1 : 0;
    if (!pad && i >= b.num_decodes)
      ++l.real_prompt_rows;
  }
  return l;
}

// The sample the loop must take for one launch, written from the rule; -1 = none.
int64_t expected_sample(const OrderLaunch &l, bool pad_mode) {
  const int64_t width = l.group_prefill ? std::max(0, l.query_tokens) : 0;
  if (!pad_mode || l.real_prompt_rows > 0)
    return width;
  if (l.pad_rows == 0)
    return 0;
  if (l.group_single != 0 || l.group_multi > l.group_context)
    return width;
  return -1;
}

struct OrderEcho {
  std::mutex mu;
  std::vector<OrderLaunch> launches;
  std::map<int32_t, std::vector<uint64_t>> pending;

  size_t count() {
    std::lock_guard<std::mutex> lk(mu);
    return launches.size();
  }
  server::AsyncForwardFns fns() {
    server::AsyncForwardFns f;
    f.launch = [this](const tnd::BatchAssembler::AssembledBatch &b,
                      const server::ServerSamplingParams &,
                      const tnd::server::RowSampling *, int32_t slot) {
      OrderLaunch l = read_launch(b);
      std::lock_guard<std::mutex> lk(mu);
      l.outstanding = !pending.empty();
      launches.push_back(l);
      pending[slot] = std::vector<uint64_t>(b.req_ids, b.req_ids + b.num_reqs);
    };
    f.collect = [this](int32_t slot, uint64_t *rid, int32_t *tok, bool *fin) -> int32_t {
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
  server::ForwardSampleFn sync_fn() {
    return [this](const tnd::BatchAssembler::AssembledBatch &b,
                  const server::ServerSamplingParams &, const std::vector<std::vector<int32_t>> *,
                  const tnd::server::RowSampling *, uint64_t *rid, int32_t *tok, bool *fin,
                  int32_t *, int32_t *, int32_t *) -> int32_t {
      {
        std::lock_guard<std::mutex> lk(mu);
        launches.push_back(read_launch(b));
      }
      for (int32_t i = 0; i < b.num_reqs; ++i) {
        rid[i] = b.req_ids[i];
        tok[i] = 5;
        fin[i] = false;
      }
      return b.num_reqs;
    };
  }
};

struct OrderRun {
  std::vector<OrderLaunch> launches[2];
  int64_t samples[2] = {0, 0}, sample_tokens[2] = {0, 0}, skipped[2] = {0, 0};
  bool all_done = true;
};

OrderRun run_pad_order(bool pad_mode, bool async) {
  OrderRun out;
  const int32_t port = free_port();
  EXPECT_GT(port, 0);
  ::setenv("TND_EP_WORLD_SIZE", "2", 1);
  const std::string port_str = std::to_string(port);
  ::setenv("TND_EP_CONVOY_PORT", port_str.c_str(), 1);
  ::setenv("TND_EP_CONVOY_TIMEOUT_MS", "10000", 1);
  ::setenv("TND_EP_CONVOY_BUCKETS", "8,16,32", 1);
  server::ServeConfig cfg;
  cfg.num_blocks = 512;
  cfg.max_num_seqs = 16;
  cfg.max_num_tokens = 4096;
  OrderEcho echo[2];
  ::setenv("TND_EP_RANK", "0", 1);
  server::ServeLoop loop0(cfg, async ? no_sync_forward() : echo[0].sync_fn(), x_decode());
  ::setenv("TND_EP_RANK", "1", 1);
  server::ServeLoop loop1(cfg, async ? no_sync_forward() : echo[1].sync_fn(), x_decode());
  server::ServeLoop *loops[2] = {&loop0, &loop1};
  std::vector<std::shared_ptr<server::CollectingSink>> sinks;
  auto submit = [&](int r, std::vector<int32_t> prompt) {
    auto s = std::make_shared<server::CollectingSink>();
    server::ServerSamplingParams sp;
    sp.max_new_tokens = 12;
    sp.temperature = 0.0f;
    EXPECT_TRUE(loops[r]->submit(prompt, sp, s).accepted);
    sinks.push_back(s);
  };
  for (int r = 0; r < 2; ++r) {
    if (pad_mode)
      loops[r]->set_pad_decode_rows(true);
    loops[r]->open_for_test();
    if (async)
      EXPECT_TRUE(loops[r]->set_async_forward(echo[r].fns()));
    for (int i = 0; i < (r == 0 ? 4 : 1); ++i)
      submit(r, {1, 2, 3});
  }
  std::thread t0([&] { loop0.run_until_drained_for_test(/*max_steps=*/4000); });
  std::thread t1([&] { loop1.run_until_drained_for_test(/*max_steps=*/4000); });
  // While rank 0 decodes: a fresh 20-token prompt and a one-token admission on
  // rank 1, wider than rank 0's 4 pairs.
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (echo[0].count() < 3 && std::chrono::steady_clock::now() < deadline)
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  submit(1, std::vector<int32_t>(20, 9));
  submit(1, {5});
  t0.join();
  t1.join();
  for (const char *v : {"TND_EP_WORLD_SIZE", "TND_EP_RANK", "TND_EP_CONVOY_PORT",
                        "TND_EP_CONVOY_TIMEOUT_MS", "TND_EP_CONVOY_BUCKETS"})
    ::unsetenv(v);
  for (auto &s : sinks)
    out.all_done = out.all_done && s->done && s->deltas.size() == 12u;
  for (int r = 0; r < 2; ++r) {
    out.launches[r] = echo[r].launches;
    out.samples[r] = async ? loops[r]->prefill_step_samples()
                           : loops[r]->sync_prefill_step_samples();
    out.sample_tokens[r] = async ? loops[r]->prefill_step_sample_tokens()
                                 : loops[r]->sync_prefill_step_sample_tokens();
    out.skipped[r] = loops[r]->prefill_step_samples_skipped();
  }
  return out;
}

}  // namespace

TEST(ConvoyServeLoop, PadModeRanksCollectByTheirOwnPromptRows) {
  for (const bool async : {true, false}) {
    for (const bool pad_mode : {true, false}) {
      SCOPED_TRACE(std::string(async ? "async" : "sync") +
                   (pad_mode ? ", pad mode on" : ", pad mode off"));
      const OrderRun run = run_pad_order(pad_mode, async);
      EXPECT_TRUE(run.all_done) << "every request gets exactly its own 12 tokens";
      ASSERT_EQ(run.launches[0].size(), run.launches[1].size()) << "lockstep broken";
      ASSERT_FALSE(run.launches[0].empty());
      int own_prompt = 0, pairs_only = 0, peer_proven = 0, unknown = 0;
      for (int r = 0; r < 2; ++r) {
        const std::vector<OrderLaunch> &ls = run.launches[r];
        int64_t want_tokens = 0, want_samples = 0, want_skipped = 0;
        for (size_t i = 0; i < ls.size(); ++i) {
          const OrderLaunch &l = ls[i];
          if (async) {
            // A step with prompt rows collects step k-1 behind (before its
            // launch); any other launches first, with step k-1 still out.
            // Every launch of this run follows a launch of the previous round.
            const int32_t prompt = pad_mode ? l.real_prompt_rows : l.num_prefills;
            if (prompt > 0)
              EXPECT_FALSE(l.outstanding) << "rank " << r << " step " << i << " collects behind";
            else if (i > 0)
              EXPECT_TRUE(l.outstanding) << "rank " << r << " step " << i << " collects ahead";
          }
          const int64_t want = expected_sample(l, pad_mode);
          if (want < 0) {
            ++want_skipped;
          } else {
            ++want_samples;
            want_tokens += want;
          }
          if (pad_mode) {
            if (l.real_prompt_rows > 0)
              ++own_prompt;
            else if (l.pad_rows == 0)
              ++pairs_only;
            else if (want >= 0)
              ++peer_proven;
            else
              ++unknown;
          }
        }
        EXPECT_EQ(run.sample_tokens[r], want_tokens) << "rank " << r << ": sampled prompt tokens";
        EXPECT_EQ(run.samples[r], want_samples) << "rank " << r << ": samples";
        EXPECT_EQ(run.skipped[r], want_skipped) << "rank " << r << ": steps without a sample";
        if (!pad_mode)
          EXPECT_EQ(run.skipped[r], 0) << "pad mode off never skips a sample";
      }
      if (!pad_mode)
        continue;
      EXPECT_GT(own_prompt, 0) << "case (i), a rank's own prompt, never occurred";
      EXPECT_GT(pairs_only, 0) << "case (ii), pairs only at T_group, never occurred";
      EXPECT_GT(peer_proven, 0) << "a peer's prompt proven by the agreement never occurred";
      EXPECT_GT(unknown, 0) << "case (iii), pads with nothing proven, never occurred";
      if (!async)
        continue;
      // The round the old collect rule split: rank 0 at exactly T_group with no
      // pad, rank 1 narrower with a prompt-shaped pad and no real prompt row.
      // Both collect ahead now; counting the pad, rank 1 collected behind.
      int split_rounds = 0;
      for (size_t i = 1; i < run.launches[0].size(); ++i) {
        const OrderLaunch &a = run.launches[0][i];
        const OrderLaunch &b = run.launches[1][i];
        if (a.real_prompt_rows == 0 && b.real_prompt_rows == 0)
          EXPECT_EQ(a.outstanding, b.outstanding) << "step " << i << ": the ranks disagree";
        if (a.pad_rows == 0 && a.real_prompt_rows == 0 && b.pad_rows > 0 &&
            b.num_prefills > 0 && b.real_prompt_rows == 0) {
          ++split_rounds;
          EXPECT_TRUE(a.outstanding && b.outstanding) << "step " << i;
        }
      }
      EXPECT_GT(split_rounds, 0) << "the run never made the pad-mode case it tests";
    }
  }
}

// The last E3b piece of (item 13): async
// speculation under the convoy, now that spec_async_refusal admits it. Two
// ranks, pad mode on, K = 1, a trash block, and a collect_spec stub in the
// file's style: a verify row (spec_k 1) accepts its draft on every other step
// of its request (2 tokens, else 1), every other row (a padded row, a prompt
// row, a convoy pad row) yields 1 token. Rank 0 decodes 3 long requests; rank 1
// finishes a short one, sits idle (all-pad steps), then gets a 20-token and a
// 1-token prompt. The stub checks each result against the loop's capacities as
// the bridge does (check_ragged_rows, check_ragged_fits). The stub forward makes
// no exchange: what this proves is the loop and the rendezvous, not the model.
namespace {

struct SpecLaunch {
  int32_t ep_tokens = 0, num_tokens = 0, real_rows = 0, verify_rows = 0, prompt_rows = 0;
  int32_t flagged = 0;  // rows built behind an unsettled verify frame (the shift carry)
};

struct SpecEcho {
  std::mutex mu;
  std::vector<SpecLaunch> launches;
  struct Out {
    std::vector<uint64_t> rid;
    std::vector<int32_t> acc;
  };
  std::map<int32_t, Out> pending;
  std::map<uint64_t, int32_t> verify_seen;  // per request: verify rows so far
  int32_t rows_cap = -1, ids_cap = -1, max_rows = 0;
  int64_t accepted_two = 0;

  server::AsyncForwardFns fns() {
    server::AsyncForwardFns f;
    f.launch = [this](const tnd::BatchAssembler::AssembledBatch &b,
                      const server::ServerSamplingParams &, const tnd::server::RowSampling *,
                      int32_t slot) {
      std::lock_guard<std::mutex> lk(mu);
      SpecLaunch l;
      l.ep_tokens = b.ep_group_tokens;
      l.num_tokens = b.num_tokens;
      Out o;
      for (int32_t i = 0; i < b.num_reqs; ++i) {
        const bool pad = tnd::BatchAssembler::is_pad_req_id(b.req_ids[i], 1 << 16);
        const bool verify = b.spec_k != nullptr && b.spec_k[i] > 0;
        l.real_rows += pad ? 0 : 1;
        l.verify_rows += verify ? 1 : 0;
        l.prompt_rows += (!pad && i >= b.num_decodes) ? 1 : 0;
        l.flagged += (b.row_token_in_flight != nullptr && b.row_token_in_flight[i] != 0) ? 1 : 0;
        int32_t acc = 1;
        if (verify && (verify_seen[b.req_ids[i]]++ % 2) == 0) {
          acc = 2;
          ++accepted_two;
        }
        o.rid.push_back(b.req_ids[i]);
        o.acc.push_back(acc);
      }
      launches.push_back(l);
      pending[slot] = std::move(o);
    };
    f.collect = [](int32_t, uint64_t *, int32_t *, bool *) -> int32_t {
      ADD_FAILURE() << "the plain collect ran on a speculating loop";
      return 0;
    };
    f.collect_spec = [this](int32_t slot, uint64_t *rid, int32_t *tok, bool *fin, int32_t *acc,
                            int32_t *ids, int32_t *off, int32_t cap,
                            server::SpecCutOut *cut) -> int32_t {
      Out o;
      {
        std::lock_guard<std::mutex> lk(mu);
        o = std::move(pending.at(slot));
        pending.erase(slot);
        rows_cap = cut != nullptr ? cut->rows_cap : -1;
        ids_cap = cap;
        max_rows = std::max<int32_t>(max_rows, static_cast<int32_t>(o.rid.size()));
      }
      int64_t tokens = 0;
      for (int32_t a : o.acc)
        tokens += a;
      // as the bridge does, before any write
      server::check_ragged_rows(static_cast<int64_t>(o.rid.size()), rows_cap);
      server::check_ragged_fits(tokens, cap);
      int32_t at = 0;
      for (size_t i = 0; i < o.rid.size(); ++i) {
        rid[i] = o.rid[i];
        tok[i] = 5;
        fin[i] = false;
        acc[i] = o.acc[i];
        off[i] = at;
        for (int32_t t = 0; t < o.acc[i]; ++t)
          ids[at++] = 5;
      }
      off[o.rid.size()] = at;
      return static_cast<int32_t>(o.rid.size());
    };
    return f;
  }
};

}  // namespace

TEST(ConvoyServeLoop, PadModeRanksRunAsyncSpeculation) {
  const int32_t port = free_port();
  ASSERT_GT(port, 0);
  ::setenv("TND_EP_WORLD_SIZE", "2", 1);
  const std::string port_str = std::to_string(port);
  ::setenv("TND_EP_CONVOY_PORT", port_str.c_str(), 1);
  ::setenv("TND_EP_CONVOY_TIMEOUT_MS", "10000", 1);
  ::setenv("TND_EP_CONVOY_BUCKETS", "8,16,32", 1);
  server::ServeConfig cfg;
  cfg.num_blocks = 512;
  cfg.max_num_seqs = 16;
  cfg.max_num_tokens = 4096;
  cfg.num_spec_tokens = 1;
  cfg.async_spec = true;
  cfg.spec_trash_block = cfg.num_blocks;
  SpecEcho echo[2];
  ::setenv("TND_EP_RANK", "0", 1);
  server::ServeLoop loop0(cfg, no_sync_forward(), x_decode());
  ::setenv("TND_EP_RANK", "1", 1);
  server::ServeLoop loop1(cfg, no_sync_forward(), x_decode());
  server::ServeLoop *loops[2] = {&loop0, &loop1};
  struct Want {
    std::shared_ptr<server::CollectingSink> sink;
    size_t tokens;
  };
  std::vector<Want> want;
  auto submit = [&](int r, std::vector<int32_t> prompt, int32_t max_new) {
    auto s = std::make_shared<server::CollectingSink>();
    server::ServerSamplingParams sp;
    sp.max_new_tokens = max_new;
    sp.temperature = 0.0f;  // greedy: the request drafts
    EXPECT_TRUE(loops[r]->submit(prompt, sp, s).accepted);
    want.push_back({s, static_cast<size_t>(max_new)});
  };
  for (int r = 0; r < 2; ++r) {
    loops[r]->set_pad_decode_rows(true);
    loops[r]->open_for_test();
    ASSERT_TRUE(loops[r]->set_async_forward(echo[r].fns()))
        << "spec_async_refusal must admit async speculation under the convoy";
    ASSERT_TRUE(loops[r]->async_active());
  }
  for (int i = 0; i < 3; ++i)
    submit(0, {1, 2, 3, 4}, 30);
  submit(1, {7, 8, 9}, 3);
  std::thread t0([&] { loop0.run_until_drained_for_test(/*max_steps=*/4000); });
  std::thread t1([&] { loop1.run_until_drained_for_test(/*max_steps=*/4000); });
  // Once rank 1 has gone idle (an all-pad step after its request ended): a fresh
  // 20-token prompt and a one-token admission on rank 1.
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  auto rank1_idle = [&] {
    std::lock_guard<std::mutex> lk(echo[1].mu);
    return echo[1].launches.size() > 4 && echo[1].launches.back().real_rows == 0;
  };
  while (!rank1_idle() && std::chrono::steady_clock::now() < deadline)
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  submit(1, std::vector<int32_t>(20, 9), 6);
  submit(1, {5}, 6);
  t0.join();
  t1.join();
  for (const char *v : {"TND_EP_WORLD_SIZE", "TND_EP_RANK", "TND_EP_CONVOY_PORT",
                        "TND_EP_CONVOY_TIMEOUT_MS", "TND_EP_CONVOY_BUCKETS"})
    ::unsetenv(v);

  for (size_t i = 0; i < want.size(); ++i) {
    EXPECT_TRUE(want[i].sink->done) << "request " << i;
    EXPECT_EQ(want[i].sink->deltas.size(), want[i].tokens)
        << "request " << i << ": exactly its own tokens, the accepted drafts included";
  }
  // A request that finishes with its next row in flight drains that frame
  // (FINISHING, counted as stale). Under async K = 1 a request has at most one
  // row in flight, so at most one such frame per request: 3 requests on each
  // rank (rank 0: three; rank 1: one, then two). Whether a request's last row
  // was already scheduled when it finished depends on which step its length
  // cut lands in (an accepted draft can end it a step early), so the bound is
  // the count of requests, not an exact number (5 of 5 runs gave 3 and 3).
  for (int r = 0; r < 2; ++r)
    EXPECT_LE(loops[r]->stale_frames_dropped_for_test(), 3) << "rank " << r;
  ASSERT_EQ(echo[0].launches.size(), echo[1].launches.size()) << "lockstep broken";
  int idle1 = 0, prompt1 = 0, verify0 = 0, flagged = 0;
  for (size_t i = 0; i < echo[0].launches.size(); ++i) {
    const SpecLaunch &a = echo[0].launches[i];
    const SpecLaunch &b = echo[1].launches[i];
    EXPECT_EQ(a.ep_tokens, b.ep_tokens) << "step " << i;
    EXPECT_EQ(a.num_tokens, a.ep_tokens) << "step " << i;
    EXPECT_EQ(b.num_tokens, b.ep_tokens) << "step " << i;
    idle1 += (b.real_rows == 0) ? 1 : 0;
    prompt1 += b.prompt_rows > 0 ? 1 : 0;
    verify0 += a.verify_rows;
    flagged += a.flagged + b.flagged;
  }
  EXPECT_GT(idle1, 0) << "rank 1 never ran an idle (all-pad) step";
  EXPECT_GT(prompt1, 0) << "rank 1 never held a prompt row";
  EXPECT_GT(verify0, 0) << "rank 0 never ran a verify row";
  EXPECT_GT(flagged, 0) << "no row was built behind an unsettled verify frame";
  // Accepted drafts folded: rank 0's 3 requests of 30 tokens took fewer decode steps
  // than tokens (each 2-token accept saves one).
  EXPECT_GT(echo[0].accepted_two + echo[1].accepted_two, 0);
  EXPECT_LT(echo[0].launches.size(), 30u + 4u);
  // The ragged buffers hold a whole convoy batch: batch_rows_, not max_num_seqs.
  for (int r = 0; r < 2; ++r) {
    EXPECT_EQ(echo[r].rows_cap, loops[r]->batch_rows()) << "rank " << r;
    EXPECT_GT(loops[r]->batch_rows(), cfg.max_num_seqs) << "rank " << r;
    EXPECT_LE(echo[r].max_rows, echo[r].rows_cap) << "rank " << r;
    EXPECT_EQ(echo[r].ids_cap, loops[r]->batch_rows() * (cfg.num_spec_tokens + 1))
        << "rank " << r;
  }
}

// E3b (§2.4 row 43): a convoy assemble that throws after a rendezvous that
// succeeded. The peer is then launching the step, and its exchanges wait for
// the failing rank. Two cases, both loops:
//
//   * the pad-mode width check (the assembler's tripwire for a report that
//     left the dead positions out), reached through the test-only pad target:
//     the failing rank runs the step as an idle rank (one all-pad batch at the
//     agreed T_group), so a real peer could finish the step's exchanges; then
//     it fails the convoy;
//   * T_group past the failing rank's max_num_tokens (ranks with unequal
//     max_num_tokens): the idle batch cannot be assembled either, so the
//     failing rank launches nothing and a real peer would wait in the step's
//     exchanges until its transport gives up.
//
// The stub forwards make NO exchange. So what this test proves for the peer is
// the rendezvous link only: once the failing rank's loop is gone, the peer's
// next rendezvous fails at once, on the closed link (its log line), well under
// the convoy's start-up budget of 3 s, and the peer stops through its own
// fail_convoy. Every accepted request on both ranks gets its terminal. Before
// E3b the failing rank died in std::terminate.
namespace {
struct ThrowRun {
  bool fatal0 = false, fatal1 = false, done0 = false, done1 = false;
  double release_ms = -1;
  size_t launches0 = 0, launches1 = 0, pad_only1 = 0;
  // Rank 1's all-pad (idle) launch: its shape, and on the async loop whether
  // it was collected (waited for) and nothing of it is still pending.
  int32_t idle_tokens = -1, idle_group_tokens = -1, idle_decodes = -1, idle_prefills = -1;
  int32_t idle_reqs = -1, peer_group_tokens = -1;
  int collects1 = 0;
  bool pending1_empty = false;
  std::string err;
};

ThrowRun run_assemble_throw(bool async, bool width_check) {
  ThrowRun out;
  const int32_t port = free_port();
  EXPECT_GT(port, 0);
  ::setenv("TND_EP_WORLD_SIZE", "2", 1);
  const std::string port_str = std::to_string(port);
  ::setenv("TND_EP_CONVOY_PORT", port_str.c_str(), 1);
  ::setenv("TND_EP_CONVOY_TIMEOUT_MS", "3000", 1);
  server::ServeConfig cfg;
  cfg.num_blocks = 512;
  cfg.max_num_seqs = 8;
  cfg.max_num_tokens = 4096;
  server::ServeConfig cfg1 = cfg;
  if (!width_check)
    cfg1.max_num_tokens = 16;
  struct Count {
    std::mutex mu;
    size_t launches = 0, pad_only = 0;
  } count[2];
  // Rank 1's idle launch, by either loop. A marker line goes to stderr at the
  // launch, so the test can order it against the FATAL line.
  auto note_idle = [&out](const tnd::BatchAssembler::AssembledBatch &b) {
    std::fprintf(stderr, "[TEST-IDLE-LAUNCH] rank 1\n");
    std::fflush(stderr);
    out.idle_tokens = b.num_tokens;
    out.idle_group_tokens = b.ep_group_tokens;
    out.idle_decodes = b.num_decodes;
    out.idle_prefills = b.num_prefills;
    out.idle_reqs = b.num_reqs;
  };
  auto sync_fn = [&count, &note_idle, &out](int r) {
    return server::ForwardSampleFn(
        [r, &count, &note_idle, &out](const tnd::BatchAssembler::AssembledBatch &b,
                    const server::ServerSamplingParams &, const std::vector<std::vector<int32_t>> *,
                    const tnd::server::RowSampling *, uint64_t *rid, int32_t *tok, bool *fin,
                    int32_t *, int32_t *, int32_t *) -> int32_t {
          int32_t real = 0;
          for (int32_t i = 0; i < b.num_reqs; ++i) {
            real += tnd::BatchAssembler::is_pad_req_id(b.req_ids[i], 1 << 16) ? 0 : 1;
            rid[i] = b.req_ids[i];
            tok[i] = 5;
            fin[i] = false;
          }
          if (r == 1 && real == 0)
            note_idle(b);
          if (r == 0 && out.peer_group_tokens < 0)
            out.peer_group_tokens = b.ep_group_tokens;
          std::lock_guard<std::mutex> lk(count[r].mu);
          ++count[r].launches;
          count[r].pad_only += real == 0 ? 1 : 0;
          return b.num_reqs;
        });
  };
  AsyncEcho echo0(8), echo1(8);
  ::setenv("TND_EP_RANK", "0", 1);
  auto loop0 = std::make_unique<server::ServeLoop>(cfg, sync_fn(0), x_decode());
  ::setenv("TND_EP_RANK", "1", 1);
  auto loop1 = std::make_unique<server::ServeLoop>(cfg1, sync_fn(1), x_decode());
  if (width_check) {
    loop0->set_pad_decode_rows(true);
    loop1->set_pad_decode_rows(true);
    loop1->force_next_convoy_pad_target_for_test(1);  // below rank 1's 3 real tokens
  }
  loop0->open_for_test();
  loop1->open_for_test();
  if (async) {
    server::AsyncForwardFns f0 = echo0.fns();
    const auto launch0 = f0.launch;
    f0.launch = [launch0, &out](const tnd::BatchAssembler::AssembledBatch &b,
                                const server::ServerSamplingParams &sp,
                                const tnd::server::RowSampling *rs, int32_t slot) {
      if (out.peer_group_tokens < 0)
        out.peer_group_tokens = b.ep_group_tokens;
      launch0(b, sp, rs, slot);
    };
    EXPECT_TRUE(loop0->set_async_forward(std::move(f0)));
    server::AsyncForwardFns f1 = echo1.fns();
    const auto launch1 = f1.launch;
    const auto collect1 = f1.collect;
    f1.launch = [launch1, &note_idle](const tnd::BatchAssembler::AssembledBatch &b,
                                      const server::ServerSamplingParams &sp,
                                      const tnd::server::RowSampling *rs, int32_t slot) {
      int32_t real = 0;
      for (int32_t i = 0; i < b.num_reqs; ++i)
        real += tnd::BatchAssembler::is_pad_req_id(b.req_ids[i], 1 << 16) ? 0 : 1;
      if (real == 0)
        note_idle(b);
      launch1(b, sp, rs, slot);
    };
    f1.collect = [collect1, &out](int32_t slot, uint64_t *rid, int32_t *tok,
                                  bool *fin) -> int32_t {
      ++out.collects1;
      return collect1(slot, rid, tok, fin);
    };
    EXPECT_TRUE(loop1->set_async_forward(std::move(f1)));
  }
  auto sink0 = std::make_shared<server::CollectingSink>();
  auto sink1 = std::make_shared<server::CollectingSink>();
  server::ServerSamplingParams sp;
  sp.max_new_tokens = 4;
  sp.temperature = 0.0f;
  EXPECT_TRUE(loop0->submit(std::vector<int32_t>(40, 9), sp, sink0).accepted);
  EXPECT_TRUE(loop1->submit({1, 2, 3}, sp, sink1).accepted);

  ::testing::internal::CaptureStderr();
  std::thread t0([&] {
    for (int i = 0; i < 2000 && !loop0->fatal(); ++i)
      loop0->run_iteration_for_test();
  });
  std::thread t1([&] {
    for (int i = 0; i < 200 && !loop1->fatal(); ++i)
      loop1->run_iteration_for_test();
  });
  t1.join();
  out.fatal1 = loop1->fatal();
  // Rank 1's process would stop here; its convoy link closes with the loop.
  const auto t_gone = std::chrono::steady_clock::now();
  loop1.reset();
  out.done1 = sink1->done;
  t0.join();
  out.release_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_gone)
          .count();
  out.fatal0 = loop0->fatal();
  loop0.reset();
  out.done0 = sink0->done;
  out.err = ::testing::internal::GetCapturedStderr();
  for (const char *v : {"TND_EP_WORLD_SIZE", "TND_EP_RANK", "TND_EP_CONVOY_PORT",
                        "TND_EP_CONVOY_TIMEOUT_MS"})
    ::unsetenv(v);
  if (async) {
    out.launches0 = echo0.launches.size();
    out.launches1 = echo1.launches.size();
    for (const Launch &l : echo1.launches)
      out.pad_only1 += l.real_rows == 0 ? 1 : 0;
    out.pending1_empty = echo1.pending.empty();
  } else {
    out.launches0 = count[0].launches;
    out.launches1 = count[1].launches;
    out.pad_only1 = count[1].pad_only;
  }
  return out;
}
}  // namespace

TEST(ConvoyServeLoop, AConvoyAssembleThatThrowsFailsTheConvoy) {
  for (const bool async : {false, true}) {
    for (const bool width_check : {true, false}) {
      SCOPED_TRACE(std::string(async ? "async" : "sync") +
                   (width_check ? ", pad-mode width check" : ", T_group past max_num_tokens"));
      const ThrowRun r = run_assemble_throw(async, width_check);
      EXPECT_TRUE(r.fatal1) << "the rank whose assemble threw did not stop through fail_convoy";
      EXPECT_NE(r.err.find("FATAL: the EP convoy step failed after its rendezvous: the convoy "
                           "assemble threw"),
                std::string::npos)
          << r.err;
      EXPECT_TRUE(r.done1) << "the failing rank's request got no terminal";
      // The assembler's error is out before the idle step runs (the sync idle
      // forward blocks while a peer cannot exchange).
      const size_t announced = r.err.find("FATAL: the convoy assemble threw after its rendezvous");
      EXPECT_NE(announced, std::string::npos) << r.err;
      if (width_check) {
        const size_t idle_at = r.err.find("[TEST-IDLE-LAUNCH] rank 1");
        ASSERT_NE(idle_at, std::string::npos) << "the idle step was never launched";
        EXPECT_LT(announced, idle_at) << "the failure was announced only after the idle step";
        EXPECT_LT(idle_at, r.err.find("FATAL: the EP convoy step failed after its rendezvous"))
            << "fail_convoy ran before the idle step";
        // The idle batch: the agreed width, prompt-shaped (the round prefills),
        // pads only.
        EXPECT_EQ(r.idle_group_tokens, r.peer_group_tokens) << "the idle step's T_group";
        EXPECT_EQ(r.idle_tokens, r.peer_group_tokens) << "the idle batch is T_group tokens wide";
        EXPECT_GE(r.idle_tokens, 40);
        EXPECT_EQ(r.idle_decodes, 0) << "the idle batch is prompt-shaped";
        EXPECT_EQ(r.idle_prefills, r.idle_reqs);
        if (async) {
          EXPECT_EQ(r.collects1, 1) << "the idle launch was not waited for (collected)";
          EXPECT_TRUE(r.pending1_empty) << "a launch of the failing rank was left uncollected";
        }
        EXPECT_NE(r.err.find("past the pad target 1"), std::string::npos)
            << "the assembler's own message is kept";
        EXPECT_NE(r.err.find("ran the step as an idle rank"), std::string::npos);
        EXPECT_EQ(r.launches1, 1u) << "the failing rank runs exactly the failed step, all pads";
        EXPECT_EQ(r.pad_only1, 1u);
        EXPECT_EQ(r.launches0, 1u) << "the peer ran the same one step";
      } else {
        EXPECT_NE(r.err.find("exceed max_num_tokens 16"), std::string::npos)
            << "the assembler's own message is kept";
        EXPECT_NE(r.err.find("could not run the step"), std::string::npos);
        EXPECT_EQ(r.launches1, 0u) << "the failing rank launched something";
        if (async)
          EXPECT_EQ(r.collects1, 0) << "nothing was launched, so nothing is collected";
      }
      EXPECT_TRUE(r.fatal0) << "the peer was not released by its next rendezvous";
      EXPECT_NE(r.err.find("rank 1 closed its heartbeat link"), std::string::npos)
          << "the peer's round did not fail on the closed link";
      EXPECT_LT(r.release_ms, 2000.0) << "the peer waited toward the convoy's 3 s budget";
      EXPECT_TRUE(r.done0) << "the peer's request got no terminal";
    }
  }
}

// ---------------------------------------------------------------------------
// Convoy wire v3, the agreed stop, through real driver threads (start/stop).
//
// One autobench run (4 EP ranks): every rank got SIGTERM, rank 0
// left its loop one edge early, the round its peers were parked in ended at
// the 30 s deadline, and ranks 1..3 died in std::terminate without printing
// degraded_batches=. With the agreed stop, the rank that leaves reports
// `leaving`, every rank gets group_stop on that same step, and every stop()
// returns long before the deadline.
// ---------------------------------------------------------------------------
namespace {

struct TwoRankLoops {
  server::ServeConfig cfg;
  AsyncEcho echo0{16}, echo1{16};
  std::unique_ptr<server::ServeLoop> loop0, loop1;
  std::vector<std::shared_ptr<server::CollectingSink>> sinks;

  TwoRankLoops() {
    const int32_t port = free_port();
    ::setenv("TND_EP_WORLD_SIZE", "2", 1);
    const std::string port_str = std::to_string(port);
    ::setenv("TND_EP_CONVOY_PORT", port_str.c_str(), 1);
    // Long on purpose: a stop that waited for the round deadline takes 10 s.
    ::setenv("TND_EP_CONVOY_TIMEOUT_MS", "10000", 1);
    cfg.num_blocks = 1024;
    cfg.max_num_seqs = 16;
    cfg.max_num_tokens = 4096;
    ::setenv("TND_EP_RANK", "0", 1);
    loop0 = std::make_unique<server::ServeLoop>(cfg, no_sync_forward(), x_decode());
    ::setenv("TND_EP_RANK", "1", 1);
    loop1 = std::make_unique<server::ServeLoop>(cfg, no_sync_forward(), x_decode());
    loop0->open_for_test();
    loop1->open_for_test();
    EXPECT_TRUE(loop0->set_async_forward(echo0.fns()));
    EXPECT_TRUE(loop1->set_async_forward(echo1.fns()));
    // Requests long enough to still be decoding when the stop comes.
    for (server::ServeLoop *l : {loop0.get(), loop1.get()}) {
      for (int i = 0; i < 2; ++i) {
        auto s = std::make_shared<server::CollectingSink>();
        server::ServerSamplingParams sp;
        sp.max_new_tokens = 3000;
        EXPECT_TRUE(l->submit({1, 2, 3}, sp, s).accepted);
        sinks.push_back(s);
      }
    }
    loop0->start();
    loop1->start();
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }

  ~TwoRankLoops() {
    loop0.reset();
    loop1.reset();
    ::unsetenv("TND_EP_WORLD_SIZE");
  ::unsetenv("TND_EP_WORLD1");
    ::unsetenv("TND_EP_RANK");
    ::unsetenv("TND_EP_CONVOY_PORT");
    ::unsetenv("TND_EP_CONVOY_TIMEOUT_MS");
  }
};

double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
      .count();
}

} // namespace

TEST(ConvoyServeLoop, StaggeredStopEndsBothRanksTogether) {
  TwoRankLoops g;
  const auto t0 = std::chrono::steady_clock::now();
  double stop0_ms = -1, stop1_ms = -1;
  std::thread a([&] {
    const auto t = std::chrono::steady_clock::now();
    g.loop0->stop();
    stop0_ms = ms_since(t);
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  std::thread b([&] {
    const auto t = std::chrono::steady_clock::now();
    g.loop1->stop();
    stop1_ms = ms_since(t);
  });
  a.join();
  b.join();
  const double total_ms = ms_since(t0);

  EXPECT_LT(stop0_ms, 3000.0) << "rank 0's stop waited for the round deadline";
  EXPECT_LT(stop1_ms, 3000.0) << "rank 1's stop waited for the round deadline";
  EXPECT_LT(total_ms, 3000.0);
  EXPECT_FALSE(g.loop0->fatal()) << "an agreed stop is not a failure";
  EXPECT_FALSE(g.loop1->fatal()) << "an agreed stop is not a failure";
  for (auto &s : g.sinks)
    EXPECT_TRUE(s->done) << "every accepted request gets its terminal";
}

TEST(ConvoyServeLoop, APeerThatNeverCallsStopStopsWithTheGroup) {
  TwoRankLoops g;
  const auto t0 = std::chrono::steady_clock::now();
  g.loop0->stop();
  EXPECT_LT(ms_since(t0), 3000.0) << "rank 0's stop waited for the round deadline";

  // Rank 1 was never told to stop. Its group stop closes acceptance and ends
  // its driver loop on its own.
  bool refused = false;
  for (int i = 0; i < 300 && !refused; ++i) {
    auto s = std::make_shared<server::CollectingSink>();
    server::ServerSamplingParams sp;
    sp.max_new_tokens = 1;
    refused = !g.loop1->submit({4, 5}, sp, s).accepted;
    if (!refused)
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  EXPECT_TRUE(refused) << "rank 1 kept accepting after its group stopped";
  const auto t1 = std::chrono::steady_clock::now();
  g.loop1->stop();
  EXPECT_LT(ms_since(t1), 3000.0);
  EXPECT_FALSE(g.loop1->fatal());
}

// From the auto-config optimality review:
// rank 0 holds more requests than it has rows, so every row is taken (the c256
// shape on 2x B200, 128 rows per rank). Rank 1 then prefills a prompt longer
// than rank 0's decode tokens, so rank 0 must add a prefill-shaped pad row to
// reach T_group. Before fec8a27aa that row was row max_num_seqs + 1 and the
// assembler threw "padded batch 9 rows exceeds max_num_seqs 8" on both ranks.
// fec8a27aa kept the pad row free in the scheduler, so rank 0 ran 7 requests.
// Since the convoy pad-row capacity rule the batch has rows for the
// pads past max_num_seqs (BatchAssembler::max_rows): rank 0 runs all 8
// requests, the padded batch has 9 rows, and every request finishes.
TEST(ConvoyServeLoop, AFullRankStillPadsForAPeerPrefill) {
  const int32_t port = free_port();
  ASSERT_GT(port, 0);
  ::setenv("TND_EP_WORLD_SIZE", "2", 1);
  const std::string port_str = std::to_string(port);
  ::setenv("TND_EP_CONVOY_PORT", port_str.c_str(), 1);
  ::setenv("TND_EP_CONVOY_TIMEOUT_MS", "3000", 1);

  constexpr int32_t kRows = 8;
  struct Rig {
    std::mutex mu;
    int32_t forwards = 0;
    int32_t max_rows = 0;        // largest num_reqs the forward saw
    int32_t max_real_rows = 0;   // largest count of non-pad rows
    int32_t full_pad_steps = 0;  // prefill pad row next to max_real_rows rows
  };
  Rig rig[2];
  auto make_stub = [&](int r) {
    return server::ForwardSampleFn(
        [r, &rig](const tnd::BatchAssembler::AssembledBatch &b,
                  const server::ServerSamplingParams &,
                  const std::vector<std::vector<int32_t>> *,
                  const tnd::server::RowSampling *, uint64_t *rid, int32_t *tok,
                  bool *fin, int32_t *, int32_t *, int32_t *) -> int32_t {
          int32_t real = 0;
          bool prefill_pad = false;
          for (int32_t i = 0; i < b.num_reqs; ++i) {
            if (b.req_indices[i] != -1) {
              ++real;
            } else if (b.query_start_loc[i + 1] - b.query_start_loc[i] > 1) {
              prefill_pad = true;
            }
            rid[i] = b.req_ids[i];  // echo every row like the runner does
            tok[i] = 5;
            fin[i] = false;
          }
          std::lock_guard<std::mutex> lk(rig[r].mu);
          ++rig[r].forwards;
          rig[r].max_rows = std::max(rig[r].max_rows, b.num_reqs);
          rig[r].max_real_rows = std::max(rig[r].max_real_rows, real);
          if (prefill_pad && real == rig[r].max_real_rows)
            ++rig[r].full_pad_steps;
          return b.num_reqs;
        });
  };
  server::DecodeFn decode = [](const std::vector<int32_t> &ids) {
    return std::string(ids.size(), 'x');
  };

  server::ServeConfig cfg;
  // 4,096 blocks, not 512: the queue cap (queue_cap_sessions) is
  // max(max_num_seqs, blocks / max_blocks_per_seq). With 512 blocks that is
  // max(8, 512 / 256) = 8, and this test queues kRows + 4 = 12 requests before
  // the first step, so the 9th was refused. 4,096 / 256 = 16 >= 12.
  // max_blocks_per_seq stays at its default of 256: the convoy pad row is
  // sized by it.
  cfg.num_blocks = 4096;
  cfg.max_num_seqs = kRows;
  cfg.max_num_tokens = 4096;
  ::setenv("TND_EP_RANK", "0", 1);
  server::ServeLoop loop0(cfg, make_stub(0), decode);
  ::setenv("TND_EP_RANK", "1", 1);
  server::ServeLoop loop1(cfg, make_stub(1), decode);
  loop0.open_for_test();
  loop1.open_for_test();

  // Rank 0: more requests than rows, so every row it can schedule is taken.
  std::vector<std::shared_ptr<server::CollectingSink>> sinks;
  for (int i = 0; i < kRows + 4; ++i) {
    auto s = std::make_shared<server::CollectingSink>();
    server::ServerSamplingParams sp;
    sp.max_new_tokens = 40;
    ASSERT_TRUE(loop0.submit({1, 2, 3}, sp, s).accepted);
    sinks.push_back(s);
  }

  std::string err[2];
  auto drive = [&](server::ServeLoop &l, int r) {
    try {
      l.run_until_drained_for_test(/*max_steps=*/2000);
    } catch (const std::exception &e) {
      err[r] = e.what();
    }
  };
  std::thread t0([&] { drive(loop0, 0); });
  std::thread t1([&] { drive(loop1, 1); });

  // Once rank 0 decodes, land a 20-token prompt on rank 1: T_group (20) is
  // above every bucket of 8 rows, so rank 0 gets a prefill-shaped pad row.
  {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (std::chrono::steady_clock::now() < deadline) {
      {
        std::lock_guard<std::mutex> lk(rig[0].mu);
        if (rig[0].forwards >= 3)
          break;
      }
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    auto s = std::make_shared<server::CollectingSink>();
    server::ServerSamplingParams sp;
    sp.max_new_tokens = 8;
    EXPECT_TRUE(loop1.submit(std::vector<int32_t>(20, 9), sp, s).accepted);
    sinks.push_back(s);
  }
  t0.join();
  t1.join();

  ::unsetenv("TND_EP_WORLD_SIZE");
  ::unsetenv("TND_EP_RANK");
  ::unsetenv("TND_EP_CONVOY_PORT");
  ::unsetenv("TND_EP_CONVOY_TIMEOUT_MS");

  EXPECT_EQ(err[0], "") << "rank 0 aborted";
  EXPECT_EQ(err[1], "") << "rank 1 aborted";
  EXPECT_FALSE(loop0.fatal());
  EXPECT_FALSE(loop1.fatal());
  EXPECT_EQ(loop0.convoy_pad_rows(), 1) << "one pad row covers a 4096-token step";
  EXPECT_EQ(rig[0].max_real_rows, kRows) << "every request row runs a request";
  EXPECT_LE(rig[0].max_rows, kRows + loop0.convoy_pad_rows())
      << "a padded batch outgrew the batch's rows";
  EXPECT_GT(rig[0].full_pad_steps, 0)
      << "the test never padded a full rank for a peer's prefill";
  for (auto &s : sinks)
    EXPECT_TRUE(s->done) << "every request finishes";
}

} // namespace
} // namespace tnd
