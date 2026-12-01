// The EP convoy's pad rows go past max_num_seqs, so every rank serves
// max_num_seqs requests
// (the convoy pad-row capacity rule).
//
// Expert parallelism (EP): each rank is one process with its own requests,
// scheduler and KV pool. Every step, the ranks meet at the convoy
// (csrc/distributed/convoy_coordinator.h) and agree on T_group, the token
// count every rank's batch is padded to. A rank short of T_group gets pad rows
// appended after its schedule (BatchAssembler::assemble). When any rank has a
// multi-token row, the pads are prefill-shaped: one row per up to
// max_blocks_per_seq * block_size tokens, so at least one row.
//
// 2026-11-23, 4x B300, DeepSeek-V4-Flash, EP4, c512: three ranks held 128
// decode rows (max_num_seqs) when rank 0 admitted a prompt. Each got one
// prefill-shaped pad row, 129 rows in a 128-row batch, and aborted.
// fec8a27aa then kept that row free in the scheduler: every rank ran 127
// requests and kept 1 waiting for the whole lg4 c512 cell (2026-11-24), and
// the 4 left over ran almost alone for 55 s after the wave.
//
// The fix: the batch has max_num_seqs + max_prefill_pad_rows() rows
// (BatchAssembler::max_rows); the scheduler admits max_num_seqs requests.

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <stdexcept>
#include <thread>
#include <vector>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include "csrc/core/engine_core.h"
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

constexpr int32_t kRanks = 4;
constexpr int32_t kMaxSeqs = 8;

// What one rank's forward saw at one step.
struct Seen {
  int32_t rows = 0;          // batch rows, pads included
  int32_t real_rows = 0;
  int32_t prompt_rows = 0;   // real rows with more than one token
  int32_t long_pads = 0;     // prefill-shaped pad rows (more than one token)
};

// One rank's echo forward: every row (pads included) gets token 5, as the
// Python runner returns them. Sleeps `sleep_us` so a submission from the test
// thread lands between steps.
struct Rig {
  int32_t sleep_us = 300;
  std::mutex mu;
  std::vector<Seen> seen;
  std::map<int32_t, std::vector<uint64_t>> pending;  // async: slot -> rows

  int32_t steps() {
    std::lock_guard<std::mutex> lk(mu);
    return static_cast<int32_t>(seen.size());
  }

  void record(const BatchAssembler::AssembledBatch &b) {
    Seen s;
    s.rows = b.num_reqs;
    for (int32_t i = 0; i < b.num_reqs; ++i) {
      const int32_t q = b.query_start_loc[i + 1] - b.query_start_loc[i];
      // A pad row's sentinel id is kPadReqIdSentinel - row; the bound is the
      // row count so a row past max_num_seqs would still be recognised.
      if (BatchAssembler::is_pad_req_id(b.req_ids[i], b.num_reqs)) {
        if (q > 1)
          ++s.long_pads;
        continue;
      }
      ++s.real_rows;
      if (q > 1)
        ++s.prompt_rows;
    }
    std::lock_guard<std::mutex> lk(mu);
    seen.push_back(s);
  }

  server::ForwardSampleFn sync_fn() {
    return [this](const BatchAssembler::AssembledBatch &b, const ServerSamplingParams &,
                  const std::vector<std::vector<int32_t>> *, const server::RowSampling *,
                  uint64_t *rid, int32_t *tok, bool *fin, int32_t *, int32_t *,
                  int32_t *) -> int32_t {
      record(b);
      for (int32_t i = 0; i < b.num_reqs; ++i) {
        rid[i] = b.req_ids[i];
        tok[i] = 5;
        fin[i] = false;
      }
      std::this_thread::sleep_for(std::chrono::microseconds(sleep_us));
      return b.num_reqs;
    };
  }

  server::AsyncForwardFns async_fns() {
    server::AsyncForwardFns f;
    f.launch = [this](const BatchAssembler::AssembledBatch &b, const ServerSamplingParams &,
                      const server::RowSampling *, int32_t slot) {
      record(b);
      std::vector<uint64_t> rows(b.req_ids, b.req_ids + b.num_reqs);
      std::lock_guard<std::mutex> lk(mu);
      pending[slot] = std::move(rows);
    };
    f.collect = [this](int32_t slot, uint64_t *rid, int32_t *tok, bool *fin) -> int32_t {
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
  return [](const BatchAssembler::AssembledBatch &, const ServerSamplingParams &,
            const std::vector<std::vector<int32_t>> *, const server::RowSampling *,
            uint64_t *, int32_t *, bool *, int32_t *, int32_t *, int32_t *) -> int32_t {
    ADD_FAILURE() << "the synchronous forward ran in async mode";
    return 0;
  };
}

server::DecodeFn x_decode() {
  return [](const std::vector<int32_t> &ids) { return std::string(ids.size(), 'x'); };
}

std::vector<int32_t> tokens(int32_t base, int32_t n) {
  std::vector<int32_t> t(n);
  for (int32_t i = 0; i < n; ++i)
    t[i] = base + i;
  return t;
}

struct PadCapRun {
  std::string thrown[kRanks];   // what each rank's driver threw, if anything
  bool fatal = false;
  bool all_done = false;
  bool lockstep = false;
  int32_t widest = 0;             // the most rows any forward saw
  int32_t pad_rows[kRanks] = {};    // rows for pads past max_num_seqs
  // Step 1 on ranks 1-3: real rows and prefill-shaped pad rows of the batch.
  int32_t first_real[kRanks] = {};
  int32_t first_long_pads[kRanks] = {};
  int32_t most_real[kRanks] = {};   // the most real rows one forward saw
  int32_t full_beside_prompt = 0;   // steps: a full decode rank padded beside a prompt
};

// Geometry: 8 request rows; a row's block table covers 2 blocks of 16 = 32
// tokens, so a prefill-shaped pad row carries at most 32 tokens and a 128-token
// step can take 4 of them. The batch has 8 + 4 = 12 rows.
constexpr int32_t kRowTokens = 32;
constexpr int32_t kStepTokens = 128;
constexpr int32_t kPadRows = kStepTokens / kRowTokens;

// Step 1, every request submitted before the drivers start: ranks 1-3 each
// read 8 two-token prompts (16 tokens); rank 0 reads 6 two-token prompts and
// two 28-token prompts (68 tokens). T_group = 68, above every capture bucket,
// so each of ranks 1-3 is 52 tokens short: two prefill-shaped pad rows (32 +
// 20 tokens) on top of its 8 real rows, rows 8 and 9 of the batch.
// Later, once every rank decodes, rank 0 reads a 24-token prompt beside its 6
// decode rows (T_group = 30) while ranks 1-3 decode 8 rows each: one pad row,
// row 8 -- the 4x B300 c512 shape.
PadCapRun run_pad_cap(bool async) {
  PadCapRun out;
  ServeConfig cfg;
  cfg.num_blocks = 256;
  cfg.block_size = 16;
  cfg.max_num_seqs = kMaxSeqs;
  cfg.max_blocks_per_seq = kRowTokens / 16;
  cfg.max_num_tokens = kStepTokens;
  Env env;
  for (const char *k : {"TND_KV_STAY_SET", "TND_KV_FIT_CAP", "TND_LPM_SCHEDULING",
                        "TND_EP_CONVOY_ALIGN_PREFILL", "TND_KV_HOST_SLOTS",
                        "TND_MAX_PREFILL_TOKENS", "TND_MAX_PREFILL_SEQS",
                        "TND_EP_CONVOY_BUCKETS", "TND_EP_CONVOY_PREFILL_CAP"})
    env.unset(k);
  const int32_t port = free_port();
  EXPECT_GT(port, 0);
  env.set("TND_EP_WORLD_SIZE", std::to_string(kRanks));
  env.set("TND_EP_CONVOY_PORT", std::to_string(port));
  env.set("TND_EP_CONVOY_TIMEOUT_MS", "3000");

  Rig rig[kRanks];
  std::unique_ptr<ServeLoop> loop[kRanks];
  for (int r = 0; r < kRanks; ++r) {
    env.set("TND_EP_RANK", std::to_string(r));
    loop[r] = std::make_unique<ServeLoop>(cfg, async ? no_sync_forward() : rig[r].sync_fn(),
                                          x_decode());
  }
  for (int r = 0; r < kRanks; ++r) {
    loop[r]->open_for_test();
    if (async)
      EXPECT_TRUE(loop[r]->set_async_forward(rig[r].async_fns()));
  }

  std::vector<std::shared_ptr<CollectingSink>> sinks;
  auto submit = [&](int r, const std::vector<int32_t> &prompt, int32_t max_new) {
    auto s = std::make_shared<CollectingSink>();
    ServerSamplingParams sp;
    sp.max_new_tokens = max_new;
    EXPECT_TRUE(loop[r]->submit(prompt, sp, s).accepted) << "rank " << r;
    sinks.push_back(s);
  };
  // Every request fits one row's 32 tokens. Rank 0 decodes longest (29
  // tokens), so every round has a row somewhere until the others finish.
  for (int r = 0; r < kRanks; ++r) {
    const int32_t n = r == 0 ? kMaxSeqs - 2 : kMaxSeqs;
    for (int32_t i = 0; i < n; ++i)
      submit(r, tokens(1000 * (r + 1) + 10 * i, 2), r == 0 ? 29 : 20);
  }
  submit(0, tokens(40000, 28), 2);
  submit(0, tokens(41000, 28), 2);

  std::vector<std::thread> drivers;
  for (int r = 0; r < kRanks; ++r)
    drivers.emplace_back([&, r] {
      try {
        loop[r]->run_until_drained_for_test(4000);
      } catch (const std::exception &e) {
        out.thrown[r] = e.what();
      }
    });

  // Rank 0's late prompt lands once every rank decodes.
  const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (rig[0].steps() < 4 && std::chrono::steady_clock::now() < end)
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  EXPECT_GE(rig[0].steps(), 4) << "rank 0 never reached its decode steps";
  submit(0, tokens(50000, 24), 4);

  for (auto &t : drivers)
    t.join();

  for (int r = 0; r < kRanks; ++r)
    out.pad_rows[r] = loop[r]->convoy_pad_rows();
  out.all_done = true;
  for (const auto &s : sinks)
    out.all_done = out.all_done && s->done;
  for (int r = 0; r < kRanks; ++r)
    out.fatal = out.fatal || loop[r]->fatal();
  out.lockstep = true;
  for (int r = 1; r < kRanks; ++r)
    out.lockstep = out.lockstep && rig[r].seen.size() == rig[0].seen.size();
  for (int r = 0; r < kRanks; ++r) {
    for (const Seen &s : rig[r].seen) {
      out.widest = std::max(out.widest, s.rows);
      out.most_real[r] = std::max(out.most_real[r], s.real_rows);
    }
    if (!rig[r].seen.empty()) {
      out.first_real[r] = rig[r].seen[0].real_rows;
      out.first_long_pads[r] = rig[r].seen[0].long_pads;
    }
  }
  if (out.lockstep) {
    for (size_t i = 1; i < rig[0].seen.size(); ++i) {
      if (rig[0].seen[i].prompt_rows == 0)
        continue;
      for (int r = 1; r < kRanks; ++r) {
        const Seen &s = rig[r].seen[i];
        if (s.real_rows == kMaxSeqs && s.prompt_rows == 0 && s.long_pads > 0)
          ++out.full_beside_prompt;
      }
    }
  }
  return out;
}

// 1. The 4x B300 shape on a CPU: a rank with max_num_seqs real rows beside a
// peer's prompt builds a padded batch past max_num_seqs rows and serves it.
// Before this fix the rank held max_num_seqs - pad rows requests; before
// fec8a27aa it aborted.
TEST(ConvoyPadCap, AFullRankBesideAPeersPromptKeepsEveryRequestRow) {
  for (bool async : {false, true}) {
    SCOPED_TRACE(async ? "async loop" : "synchronous loop");
    const PadCapRun r = run_pad_cap(async);
    for (int k = 0; k < kRanks; ++k) {
      EXPECT_TRUE(r.thrown[k].empty()) << "rank " << k << " threw: " << r.thrown[k];
      EXPECT_EQ(r.pad_rows[k], kPadRows) << "rank " << k;
    }
    EXPECT_FALSE(r.fatal);
    EXPECT_TRUE(r.all_done);
    EXPECT_TRUE(r.lockstep);
    EXPECT_LE(r.widest, kMaxSeqs + kPadRows);
    for (int k = 1; k < kRanks; ++k) {
      // Step 1: all 8 prompts run, and two pad rows (rows 8 and 9) ride on top.
      EXPECT_EQ(r.first_real[k], kMaxSeqs) << "rank " << k << " step 1";
      EXPECT_EQ(r.first_long_pads[k], 2) << "rank " << k << " step 1";
      EXPECT_EQ(r.most_real[k], kMaxSeqs) << "rank " << k;
    }
    // The case itself: 8 decode rows + 1 prefill-shaped pad row (9 rows) on a
    // rank, on the step a peer reads a prompt.
    EXPECT_GT(r.full_beside_prompt, 0)
        << "the test never built the shape it exists for: a full decode rank "
           "padded beside a peer's prompt";
  }
}

// 2. Under the convoy the scheduler admits max_num_seqs requests, and a
// request past them waits (it is not admissible, so the rank does not report
// it as waiting to read). No socket: the engine, as the serve loop drives it.
TEST(ConvoyPadCap, TheSchedulerAdmitsMaxNumSeqsUnderTheConvoy) {
  constexpr int32_t kSeqs = 8, kBlock = 16, kTokens = 256, kRowBlocks = 16;
  EngineCore e(/*num_blocks=*/64, kBlock, kSeqs, kTokens, kRowBlocks,
               /*enable_caching=*/false);
  // One pad row covers a whole step: 16 blocks x 16 tokens = 256 tokens.
  ASSERT_EQ(e.reserve_convoy_pad_rows(), 1);
  for (uint64_t id = 1; id <= kSeqs + 1; ++id) {
    const std::vector<int32_t> p = tokens(static_cast<int32_t>(id * 100), 4);
    e.add_request_raw(id, p.data(), 4, /*max_output=*/8);
  }
  std::vector<FinishedRequestInfo> fin_info;
  const ScheduleResult &first =
      e.step_schedule_raw(0, nullptr, nullptr, nullptr, nullptr, fin_info);
  ASSERT_EQ(first.num_scheduled, kSeqs) << "every request row is a request's";
  EXPECT_EQ(e.num_waiting(), 1);
  EXPECT_FALSE(e.waiting_head_admissible()) << "max_num_seqs requests run";

  BatchAssembler::AssembledBatch b{};
  // A peer's prompt: T_group 40 tokens past this rank's 32.
  e.assemble_padded_raw(first, b, first.total_tokens + 40, /*pad_as_prefill=*/true);
  EXPECT_EQ(b.num_reqs, kSeqs + 1);
  EXPECT_EQ(b.req_indices[kSeqs], -1) << "the pad row sits past max_num_seqs";

  // Every request decodes; the 9th still waits.
  std::vector<uint64_t> ids(first.req_ids.begin(), first.req_ids.begin() + kSeqs);
  std::vector<int32_t> toks(kSeqs, 42);
  std::unique_ptr<bool[]> fins(new bool[kSeqs]());
  const ScheduleResult &step =
      e.step_schedule_raw(kSeqs, ids.data(), toks.data(), fins.get(), nullptr, fin_info);
  ASSERT_EQ(step.num_scheduled, kSeqs);
  EXPECT_EQ(step.total_tokens, kSeqs);
  EXPECT_EQ(e.num_waiting(), 1);
  EXPECT_FALSE(e.waiting_head_admissible());
  e.assemble_padded_raw(step, b, /*pad_to_tokens=*/kTokens, /*pad_as_prefill=*/true);
  EXPECT_EQ(b.num_reqs, kSeqs + 1);
  EXPECT_EQ(b.num_decodes, kSeqs);
  EXPECT_EQ(b.num_prefills, 1);
  EXPECT_EQ(b.num_tokens, kTokens);
}

// 3. The boundary: the widest deficit a peer can send (T_group =
// max_num_tokens) on a rank with max_num_seqs decode rows fills the batch to
// its last row, max_num_seqs + max_prefill_pad_rows(), in both buffer sets.
// Every pad row is inert. One token wider, or a decode-shaped pad past
// max_num_seqs, still throws. No socket, no EngineCore.
TEST(ConvoyPadCap, TheWidestPrefillDeficitFillsTheLastPadRow) {
  constexpr int32_t kSeqs = 8, kBlock = 16, kRowBlocks = 4, kTokens = 128;
  constexpr int32_t kVocab = 64;  // 2 bitmask words per row
  BlockManager bm(200, kBlock, kSeqs, /*enable_caching=*/false);
  SchedulerCore sched(bm, kTokens, kSeqs, kBlock, /*enable_caching=*/false);
  BatchAssembler asmblr(kSeqs, kRowBlocks, kTokens, kBlock, kVocab);
  ASSERT_EQ(asmblr.max_prefill_pad_rows(), 2) << "128 tokens over 64-token pad rows";
  const int32_t rows = kSeqs + 2;

  for (uint64_t id = 1; id <= kSeqs; ++id) {
    const std::vector<int32_t> p = tokens(static_cast<int32_t>(id * 100), 16);
    sched.add_request(id, p.data(), 16, 32);
  }
  const ScheduleResult &first = sched.schedule();
  ASSERT_EQ(first.num_scheduled, kSeqs);
  std::vector<uint64_t> ids(first.req_ids.begin(), first.req_ids.begin() + kSeqs);
  std::vector<int32_t> toks(kSeqs, 42);
  std::unique_ptr<bool[]> fins(new bool[kSeqs]());
  sched.update_from_output(ModelOutput{kSeqs, ids.data(), nullptr, toks.data(), fins.get()});
  const ScheduleResult &step = sched.schedule();
  ASSERT_EQ(step.num_scheduled, kSeqs);
  ASSERT_EQ(step.total_tokens, kSeqs);

  asmblr.set_double_buffered(true);
  for (int set = 0; set < 2; ++set) {
    SCOPED_TRACE(set == 0 ? "buffer set 0" : "buffer set 1");
    BatchAssembler::AssembledBatch b{};
    ASSERT_NO_THROW(b = asmblr.assemble(step, bm, sched, /*pad_to_tokens=*/kTokens,
                                        /*pad_as_prefill=*/true));
    ASSERT_EQ(b.num_reqs, rows) << "8 real rows + 2 pad rows: the batch's last row";
    EXPECT_EQ(b.num_tokens, kTokens);
    EXPECT_EQ(b.num_decodes, kSeqs);
    EXPECT_EQ(b.num_prefills, 2);
    // The pad rows: 64 tokens, then the 56 left.
    const int32_t pad_len[2] = {kRowBlocks * kBlock, kTokens - kSeqs - kRowBlocks * kBlock};
    for (int32_t p = 0; p < 2; ++p) {
      const int32_t row = kSeqs + p;
      SCOPED_TRACE("pad row " + std::to_string(row));
      EXPECT_EQ(b.req_indices[row], -1);
      EXPECT_TRUE(BatchAssembler::is_pad_req_id(b.req_ids[row], rows));
      EXPECT_EQ(b.seq_lens[row], pad_len[p]);
      EXPECT_EQ(b.query_start_loc[row + 1] - b.query_start_loc[row], pad_len[p]);
      EXPECT_EQ(b.sample_indices[row], b.query_start_loc[row + 1] - 1);
      EXPECT_EQ(b.positions[b.query_start_loc[row]], 0);
      for (int32_t c = 0; c < kRowBlocks; ++c)
        EXPECT_EQ(b.block_table[row * kRowBlocks + c], 0) << "column " << c;
      for (int32_t w = 0; w < 2; ++w)
        EXPECT_EQ(b.logit_bitmasks[row * 2 + w], 0xFFFFFFFFu) << "word " << w;
    }
    EXPECT_EQ(b.query_start_loc[rows], kTokens);
    for (int32_t t = kSeqs; t < kTokens; ++t)
      ASSERT_EQ(b.slot_mapping[t], -1) << "a pad token writes no KV, token " << t;
  }
  // One token past max_num_tokens: the tripwire.
  EXPECT_THROW(asmblr.assemble(step, bm, sched, kTokens + 1, true), std::runtime_error);
  // A decode-shaped pad on a full rank would need row 9 of a decode round:
  // the decode graphs hold max_num_seqs rows, so the coordinator never sends it.
  EXPECT_THROW(asmblr.assemble(step, bm, sched, kSeqs + 1, false), std::runtime_error);
}

}  // namespace
}  // namespace tnd
