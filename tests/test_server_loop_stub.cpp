#include <gtest/gtest.h>
#include <atomic>
#include <chrono>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#include "csrc/core/batch_assembler.h"
#include "csrc/sampling/grammar_state.h"
#include "csrc/server/grammar_compiler.h"
#include "csrc/server/serve_loop.h"
using namespace tnd::server;
TEST(ServeLoop, BatchesConcurrentRequestsIntoOneStep) {
  std::atomic<int> max_num_reqs{0};
  ForwardSampleFn stub = [&](const tnd::BatchAssembler::AssembledBatch& b,
      const ServerSamplingParams&, const std::vector<std::vector<int32_t>>*, const RowSampling*,
      uint64_t* rid, int32_t* tok, bool* fin,
      int32_t*, int32_t*, int32_t*) -> int32_t {
    int n = b.num_reqs;                       // (use the real count field name)
    int prev = max_num_reqs.load(); while (n > prev && !max_num_reqs.compare_exchange_weak(prev, n)) {}
    for (int i = 0; i < n; ++i) { rid[i] = b.req_ids[i]; tok[i] = 5; fin[i] = false; }
    return n;
  };
  DecodeFn decode = [](const std::vector<int32_t>& ids) {
    std::string s; for (size_t i = 0; i < ids.size(); ++i) s += 'x'; return s; };
  ServeConfig cfg; cfg.num_blocks = 256; cfg.max_num_seqs = 8; cfg.max_num_tokens = 4096;
  ServeLoop loop(cfg, stub, decode);
  loop.open_for_test();  // the synchronous path submits before it drives the loop
  std::vector<std::shared_ptr<CollectingSink>> sinks;
  for (int i = 0; i < 3; ++i) {
    auto s = std::make_shared<CollectingSink>();
    ServerSamplingParams sp; sp.max_new_tokens = 4;
    loop.submit({1, 2, 3}, sp, s); sinks.push_back(s);
  }
  loop.run_until_drained_for_test(/*max_steps=*/12);
  EXPECT_GE(max_num_reqs.load(), 3);          // THE batching invariant
  for (auto& s : sinks) EXPECT_GT(s->deltas.size(), 0u);
}
// A model runner that cannot restore a request's state calls undo_failed_rows from
// the forward and drops the row from its output. The loop applies the rewind after
// the forward returns: the request recomputes from token 0 and still finishes.
TEST(ServeLoop, ARowRewoundFromTheForwardRecomputesAndFinishes) {
  ServeLoop *lp = nullptr;
  int calls = 0, recomputes = 0;
  ForwardSampleFn stub = [&](const tnd::BatchAssembler::AssembledBatch& b,
      const ServerSamplingParams&, const std::vector<std::vector<int32_t>>*, const RowSampling*,
      uint64_t* rid, int32_t* tok, bool* fin,
      int32_t*, int32_t*, int32_t*) -> int32_t {
    const int call = calls++;
    if (call == 0) {
      const uint64_t id = b.req_ids[0];
      const int32_t n = b.query_start_loc[1] - b.query_start_loc[0];
      const uint8_t requeue = 1;
      lp->undo_failed_rows(&id, &n, &requeue, 1);
      return 0;                               // the runner dropped the row
    }
    if (call == 1 && b.seq_lens[0] == 3) ++recomputes;
    for (int i = 0; i < b.num_reqs; ++i) { rid[i] = b.req_ids[i]; tok[i] = 5; fin[i] = false; }
    return b.num_reqs;
  };
  DecodeFn decode = [](const std::vector<int32_t>& ids) {
    std::string s; for (size_t i = 0; i < ids.size(); ++i) s += 'x'; return s; };
  ServeConfig cfg; cfg.num_blocks = 256; cfg.max_num_seqs = 8; cfg.max_num_tokens = 4096;
  ServeLoop loop(cfg, stub, decode);
  lp = &loop;
  loop.open_for_test();
  auto sink = std::make_shared<CollectingSink>();
  ServerSamplingParams sp; sp.max_new_tokens = 3;
  loop.submit({1, 2, 3}, sp, sink);
  loop.run_until_drained_for_test(/*max_steps=*/12);
  EXPECT_EQ(recomputes, 1);                   // the retried step prefills all 3 prompt tokens
  EXPECT_GT(sink->deltas.size(), 0u);
  EXPECT_TRUE(loop.idle_for_test());
}
// Per-row seeds. Two requests with IDENTICAL sampling params -- so they share a
// cohort and are co-batched, which is the whole point -- but DIFFERENT seeds.
// `seed` is deliberately not part of the cohort key, so before the per-row array
// existed the forward saw only active_cohort_.seed (the first admitted
// request's) and model_runner broadcast that one value across the batch. Every
// other row lost the seed it asked for, with no signal to the caller.
TEST(ServeLoop, SeedsAreAppliedPerRowNotPerCohort) {
  std::mutex rec_mu;
  std::map<uint64_t, std::set<long>> seen_seed;  // req_id -> seeds it ran under
  std::atomic<int> max_batch{0};
  std::atomic<int> null_arrays{0};

  ForwardSampleFn stub = [&](const tnd::BatchAssembler::AssembledBatch& b,
      const ServerSamplingParams&, const std::vector<std::vector<int32_t>>*,
      const RowSampling* rs, uint64_t* rid, int32_t* tok, bool* fin,
      int32_t*, int32_t*, int32_t*) -> int32_t {
    int n = b.num_reqs;
    { int prev = max_batch.load();
      while (n > prev && !max_batch.compare_exchange_weak(prev, n)) {} }
    if (rs == nullptr) {
      null_arrays.fetch_add(1);
    } else {
      std::lock_guard<std::mutex> lk(rec_mu);
      for (int i = 0; i < n; ++i)
        seen_seed[b.req_ids[i]].insert(static_cast<long>(rs->seeds[i]));
    }
    for (int i = 0; i < n; ++i) { rid[i] = b.req_ids[i]; tok[i] = 5; fin[i] = false; }
    return n;
  };
  DecodeFn decode = [](const std::vector<int32_t>& ids) {
    return std::string(ids.size(), 'x'); };
  ServeConfig cfg; cfg.num_blocks = 256; cfg.max_num_seqs = 8; cfg.max_num_tokens = 4096;
  ServeLoop loop(cfg, stub, decode);
  loop.open_for_test();

  std::vector<std::shared_ptr<CollectingSink>> sinks;
  std::vector<long> want = {4242, 777};
  for (long seed : want) {
    auto s = std::make_shared<CollectingSink>();
    ServerSamplingParams sp;              // identical everywhere EXCEPT seed
    sp.max_new_tokens = 4; sp.temperature = 0.7f; sp.seed = seed;
    loop.submit({1, 2, 3}, sp, s); sinks.push_back(s);
  }
  loop.run_until_drained_for_test(/*max_steps=*/16);

  // They really were co-batched -- otherwise this test would pass for the wrong
  // reason, by serialising the two requests into separate single-row batches.
  EXPECT_GE(max_batch.load(), 2);
  EXPECT_EQ(null_arrays.load(), 0) << "a seeded batch must carry a row_seeds array";
  ASSERT_EQ(seen_seed.size(), 2u);
  std::set<long> distinct;
  for (auto& kv : seen_seed) {
    EXPECT_EQ(kv.second.size(), 1u) << "req " << kv.first << " saw >1 seed";
    distinct.insert(*kv.second.begin());
  }
  // THE INVARIANT: two distinct seeds went in, two distinct seeds came out. One
  // value here is the defect -- both rows running under the cohort opener's.
  EXPECT_EQ(distinct, std::set<long>(want.begin(), want.end()));
}

// An unseeded cohort must not leave a STALE seeds entry behind. The dict is
// reused across steps, so a value written for a row that has since finished
// would outlive the batch that owned it and seed whatever row inherits the slot.
//
// This test previously asserted the opposite of the line below -- that an
// unseeded batch hands up nullptr. That contract was the live defect: Python
// cannot tell "no row is seeded" from "in-process engine", and on the
// in-process path the cohort scalar is authoritative, so an all-unseeded step
// of a cohort a seeded request had opened was sampled with that request's seed.
// Every non-empty step now carries an explicit array instead.
TEST(ServeLoop, AnUnseededCohortNeverCarriesAStaleSeed) {
  std::atomic<int> steps{0};
  std::atomic<int> seeded_rows{0};
  std::atomic<int> null_arrays{0};
  ForwardSampleFn stub = [&](const tnd::BatchAssembler::AssembledBatch& b,
      const ServerSamplingParams&, const std::vector<std::vector<int32_t>>*,
      const RowSampling* rs, uint64_t* rid, int32_t* tok, bool* fin,
      int32_t*, int32_t*, int32_t*) -> int32_t {
    if (b.num_reqs > 0) {
      steps.fetch_add(1);
      if (rs == nullptr) {
        null_arrays.fetch_add(1);
      } else {
        // EVERY row of EVERY step, so a value surviving into a later, smaller
        // batch is caught rather than averaged away.
        for (int i = 0; i < b.num_reqs; ++i)
          if (rs->seeds[i] != -1) seeded_rows.fetch_add(1);
      }
    }
    for (int i = 0; i < b.num_reqs; ++i) {
      rid[i] = b.req_ids[i]; tok[i] = 5; fin[i] = false; }
    return b.num_reqs;
  };
  DecodeFn decode = [](const std::vector<int32_t>& ids) {
    return std::string(ids.size(), 'x'); };
  ServeConfig cfg; cfg.num_blocks = 256; cfg.max_num_seqs = 8; cfg.max_num_tokens = 4096;
  ServeLoop loop(cfg, stub, decode);
  loop.open_for_test();
  // Staggered lengths, so the batch SHRINKS mid-cohort and a stale slot would
  // be reused by a surviving row.
  for (int i = 0; i < 3; ++i) {
    auto s = std::make_shared<CollectingSink>();
    ServerSamplingParams sp; sp.max_new_tokens = 2 + i;   // seed stays -1
    loop.submit({1, 2, 3}, sp, s);
  }
  loop.run_until_drained_for_test(/*max_steps=*/24);
  EXPECT_GT(steps.load(), 0);
  EXPECT_EQ(null_arrays.load(), 0);
  EXPECT_EQ(seeded_rows.load(), 0)
      << "a row of an entirely unseeded cohort carried a seed";
}

// Per-row sampling (the sampling cohort gate is removed). Requests with
// DIFFERENT sampling settings share a step, and each row reaches the forward
// with ITS OWN settings in the RowSampling arrays. This replaces
// MixedCohortsNeverCoBatchedAndEachUsesOwnParams, which asserted the opposite
// batching rule (never co-batch two settings) because the sampler then took one
// SamplingParams per step. The per-request half of that test is kept: no row
// may ever be sampled with another request's temperature.
TEST(ServeLoop, MixedSamplingSharesAStepEachRowUsesOwnParams) {
  std::mutex rec_mu;
  std::map<uint64_t, std::set<float>> seen_temp;   // req_id -> temps its row carried
  std::atomic<int> mixed_steps{0};                  // steps holding both temperatures
  std::atomic<int> bad_uniform{0};                  // `uniform` disagreed with the rows
  std::atomic<int> bad_step{0};                     // `step` was not row 0's settings
  std::atomic<int> null_rows{0};

  ForwardSampleFn stub = [&](const tnd::BatchAssembler::AssembledBatch& b,
      const ServerSamplingParams& step, const std::vector<std::vector<int32_t>>*,
      const RowSampling* rs, uint64_t* rid, int32_t* tok, bool* fin,
      int32_t*, int32_t*, int32_t*) -> int32_t {
    int n = b.num_reqs;
    if (rs == nullptr) {
      null_rows.fetch_add(1);
    } else {
      std::lock_guard<std::mutex> lk(rec_mu);
      std::set<float> temps;
      for (int i = 0; i < n; ++i) {
        seen_temp[b.req_ids[i]].insert(rs->temperature[i]);
        temps.insert(rs->temperature[i]);
      }
      if (temps.size() > 1) mixed_steps.fetch_add(1);
      if (rs->uniform != (temps.size() == 1)) bad_uniform.fetch_add(1);
      if (n > 0 && step.temperature != rs->temperature[0]) bad_step.fetch_add(1);
      if (step.seed != -1 || step.ignore_eos) bad_step.fetch_add(1);
    }
    for (int i = 0; i < n; ++i) { rid[i] = b.req_ids[i]; tok[i] = 5; fin[i] = false; }
    return n;
  };
  DecodeFn decode = [](const std::vector<int32_t>& ids){ return std::string(ids.size(), 'x'); };
  ServeConfig cfg; cfg.num_blocks = 256; cfg.max_num_seqs = 16; cfg.max_num_tokens = 4096;
  ServeLoop loop(cfg, stub, decode);
  loop.open_for_test();

  // Group A: temperature 0.0 (greedy). Group B: temperature 0.7. Interleaved.
  std::vector<std::shared_ptr<CollectingSink>> sinks;
  std::map<uint64_t, float> submitted_temp;
  for (int i = 0; i < 4; ++i) {
    auto sa = std::make_shared<CollectingSink>();
    ServerSamplingParams a; a.temperature = 0.0f; a.max_new_tokens = 4;
    uint64_t ida = loop.submit({1, 2, 3}, a, sa).id; sinks.push_back(sa);
    submitted_temp[ida] = 0.0f;

    auto sb = std::make_shared<CollectingSink>();
    ServerSamplingParams b; b.temperature = 0.7f; b.max_new_tokens = 4;
    uint64_t idb = loop.submit({4, 5, 6}, b, sb).id; sinks.push_back(sb);
    submitted_temp[idb] = 0.7f;
  }

  loop.run_until_drained_for_test(/*max_steps=*/200);

  for (auto& kv : submitted_temp) {
    const auto& temps = seen_temp[kv.first];
    ASSERT_EQ(temps.size(), 1u) << "req " << kv.first << " ran under another row's temperature";
    EXPECT_FLOAT_EQ(*temps.begin(), kv.second)
        << "req " << kv.first << " sampled with the WRONG params";
  }
  EXPECT_GT(mixed_steps.load(), 0) << "the two settings never shared a step";
  EXPECT_EQ(bad_uniform.load(), 0) << "`uniform` disagreed with the row arrays";
  EXPECT_EQ(bad_step.load(), 0) << "`step` was not row 0's settings with seed/ignore_eos cleared";
  EXPECT_EQ(null_rows.load(), 0) << "a non-empty step carried no RowSampling";
  for (auto& s : sinks) EXPECT_TRUE(s->done);
}

// A request whose id was reserved before submit keeps that id: the driver's
// batch rows and the sink name it by the reserved number, and a later request
// with no reserved id gets a different one. This is what lets an ADMISSION
// provider see the request's id in its first `admit` call (admission.h).
TEST(ServeLoop, AReservedRequestIdIsTheIdTheDriverUses) {
  std::mutex mu;
  std::set<uint64_t> seen;
  ForwardSampleFn stub = [&](const tnd::BatchAssembler::AssembledBatch& b,
      const ServerSamplingParams&, const std::vector<std::vector<int32_t>>*,
      const RowSampling*, uint64_t* rid, int32_t* tok, bool* fin,
      int32_t*, int32_t*, int32_t*) -> int32_t {
    const int n = b.num_reqs;
    std::lock_guard<std::mutex> lk(mu);
    for (int i = 0; i < n; ++i) { rid[i] = b.req_ids[i]; tok[i] = 5; fin[i] = false; seen.insert(rid[i]); }
    return n;
  };
  DecodeFn decode = [](const std::vector<int32_t>& ids){ return std::string(ids.size(), 'x'); };
  ServeConfig cfg; cfg.num_blocks = 256; cfg.max_num_seqs = 16; cfg.max_num_tokens = 4096;
  ServeLoop loop(cfg, stub, decode);
  loop.open_for_test();

  const uint64_t skipped = loop.reserve_req_id();  // reserved, never submitted
  const uint64_t reserved = loop.reserve_req_id();
  ASSERT_NE(reserved, 0u);
  ASSERT_NE(reserved, skipped);
  ServerSamplingParams sp; sp.max_new_tokens = 2;
  tnd_request_ctx ctx{};
  ctx.req_id = reserved;
  auto s1 = std::make_shared<CollectingSink>();
  auto s2 = std::make_shared<CollectingSink>();
  const SubmitResult r1 = loop.submit({1, 2, 3}, sp, s1, 0, {}, &ctx);
  const SubmitResult r2 = loop.submit({4, 5, 6}, sp, s2);
  ASSERT_TRUE(r1.accepted);
  EXPECT_EQ(r1.id, reserved);
  EXPECT_NE(r2.id, reserved);
  EXPECT_NE(r2.id, skipped);
  loop.run_until_drained_for_test(/*max_steps=*/50);
  EXPECT_TRUE(s1->done);
  EXPECT_TRUE(s2->done);
  EXPECT_EQ(seen, (std::set<uint64_t>{reserved, r2.id}));
}

// A step whose rows all share the batch-wide settings is `uniform`, and `step`
// carries exactly those settings -- the Python side then takes the scalar path
// it always took (CUDA graph included). Distinct seeds do not break uniformity:
// seed is per row on every path.
TEST(ServeLoop, UniformStepCarriesTheSharedSettings) {
  std::atomic<int> steps{0};
  std::atomic<int> non_uniform{0};
  std::atomic<int> bad_step{0};
  ForwardSampleFn stub = [&](const tnd::BatchAssembler::AssembledBatch& b,
      const ServerSamplingParams& step, const std::vector<std::vector<int32_t>>*,
      const RowSampling* rs, uint64_t* rid, int32_t* tok, bool* fin,
      int32_t*, int32_t*, int32_t*) -> int32_t {
    int n = b.num_reqs;
    steps.fetch_add(1);
    if (rs == nullptr || !rs->uniform) non_uniform.fetch_add(1);
    if (step.temperature != 0.7f || step.top_p != 0.9f || step.top_k != 40)
      bad_step.fetch_add(1);
    for (int i = 0; i < n; ++i) { rid[i] = b.req_ids[i]; tok[i] = 5; fin[i] = false; }
    return n;
  };
  DecodeFn decode = [](const std::vector<int32_t>& ids){ return std::string(ids.size(), 'x'); };
  ServeConfig cfg; cfg.num_blocks = 256; cfg.max_num_seqs = 8; cfg.max_num_tokens = 4096;
  ServeLoop loop(cfg, stub, decode);
  loop.open_for_test();
  std::vector<std::shared_ptr<CollectingSink>> sinks;
  for (int i = 0; i < 3; ++i) {
    auto s = std::make_shared<CollectingSink>();
    ServerSamplingParams sp;
    sp.temperature = 0.7f; sp.top_p = 0.9f; sp.top_k = 40; sp.max_new_tokens = 3;
    sp.seed = 100 + i;
    loop.submit({1, 2, 3}, sp, s); sinks.push_back(s);
  }
  loop.run_until_drained_for_test(/*max_steps=*/40);
  EXPECT_GT(steps.load(), 0);
  EXPECT_EQ(non_uniform.load(), 0);
  EXPECT_EQ(bad_step.load(), 0);
  for (auto& s : sinks) EXPECT_TRUE(s->done);
}

TEST(ServeLoop, RequestsRetireByMaxTokens) {
  ForwardSampleFn stub = [](const tnd::BatchAssembler::AssembledBatch& b,
      const ServerSamplingParams&, const std::vector<std::vector<int32_t>>*, const RowSampling*,
      uint64_t* rid, int32_t* tok, bool* fin,
      int32_t*, int32_t*, int32_t*) -> int32_t {
    for (int i = 0; i < b.num_reqs; ++i) { rid[i] = b.req_ids[i]; tok[i] = 5; fin[i] = false; }
    return b.num_reqs;
  };
  DecodeFn decode = [](const std::vector<int32_t>& ids){ return std::string(ids.size(), 'x'); };
  ServeConfig cfg; ServeLoop loop(cfg, stub, decode);
  loop.open_for_test();
  auto s = std::make_shared<CollectingSink>();
  ServerSamplingParams sp; sp.max_new_tokens = 3;
  loop.submit({1,2,3}, sp, s);
  loop.run_until_drained_for_test(20);
  EXPECT_TRUE(s->done);                        // retired by length
}

// skip_special_tokens picks the decode per request. A request that omits it
// (every /v1/completions body) gets the stripping decode; the gpt-oss chat
// handler's false gets the one that keeps `<|channel|>`. Before, a gpt-oss
// server kept the markers on every endpoint, and the gpt-oss chat template
// raised when a client sent such a reply back.
TEST(ServeLoop, SkipSpecialTokensPicksTheDecodePerRequest) {
  ForwardSampleFn stub = [](const tnd::BatchAssembler::AssembledBatch& b,
      const ServerSamplingParams&, const std::vector<std::vector<int32_t>>*, const RowSampling*,
      uint64_t* rid, int32_t* tok, bool* fin,
      int32_t*, int32_t*, int32_t*) -> int32_t {
    for (int i = 0; i < b.num_reqs; ++i) { rid[i] = b.req_ids[i]; tok[i] = 5; fin[i] = false; }
    return b.num_reqs;
  };
  DecodeFn strip = [](const std::vector<int32_t>& ids){ return std::string(ids.size(), 'x'); };
  DecodeFn keep = [](const std::vector<int32_t>& ids){ return std::string(ids.size(), 'S'); };
  ServeConfig cfg; ServeLoop loop(cfg, stub, strip);
  loop.set_keep_special_decode(keep);
  loop.open_for_test();
  auto plain = std::make_shared<CollectingSink>();
  auto raw = std::make_shared<CollectingSink>();
  ServerSamplingParams sp; sp.max_new_tokens = 3;
  EXPECT_TRUE(sp.skip_special_tokens);  // vLLM's default
  loop.submit({1,2,3}, sp, plain);
  sp.skip_special_tokens = false;
  loop.submit({1,2,3}, sp, raw);
  loop.run_until_drained_for_test(20);
  ASSERT_TRUE(plain->done); ASSERT_TRUE(raw->done);
  EXPECT_EQ(plain->wait_text(), "xxx");
  EXPECT_EQ(raw->wait_text(), "SSS");
}

// With a decode-stream factory set, every request gets its own stream, made
// with its skip_special_tokens; the window decode is not called. A factory
// that returns no stream leaves the request on the window decode
// (step H3).
TEST(ServeLoop, ADecodeStreamFactoryServesEachRequestItsOwnStream) {
  ForwardSampleFn stub = [](const tnd::BatchAssembler::AssembledBatch& b,
      const ServerSamplingParams&, const std::vector<std::vector<int32_t>>*, const RowSampling*,
      uint64_t* rid, int32_t* tok, bool* fin,
      int32_t*, int32_t*, int32_t*) -> int32_t {
    for (int i = 0; i < b.num_reqs; ++i) { rid[i] = b.req_ids[i]; tok[i] = 5; fin[i] = false; }
    return b.num_reqs;
  };
  DecodeFn window = [](const std::vector<int32_t>& ids){ return std::string(ids.size(), 'w'); };
  ServeConfig cfg; ServeLoop loop(cfg, stub, window);
  std::vector<bool> made;  // skip flag of every stream made
  loop.set_decode_stream_factory([&made](bool skip) {
    DecodeStreamFns f;
    if (!skip) return f;  // no stream: this request stays on the window decode
    made.push_back(skip);
    auto steps = std::make_shared<int>(0);
    f.step = [steps](int32_t, std::string* out) { out->append(1, char('a' + (*steps)++)); return true; };
    f.flush = [](std::string* out) { out->append("!"); return true; };
    return f;
  });
  loop.open_for_test();
  auto streamed = std::make_shared<CollectingSink>();
  auto windowed = std::make_shared<CollectingSink>();
  ServerSamplingParams sp; sp.max_new_tokens = 3;
  loop.submit({1,2,3}, sp, streamed);
  sp.skip_special_tokens = false;
  loop.submit({1,2,3}, sp, windowed);
  loop.run_until_drained_for_test(20);
  ASSERT_TRUE(streamed->done); ASSERT_TRUE(windowed->done);
  EXPECT_EQ(streamed->wait_text(), "abc!");  // own counter, flush at the end
  EXPECT_EQ(windowed->wait_text(), "www");
  EXPECT_EQ(made, std::vector<bool>({true}));
}

// More requests than max_num_seqs: the queue gives some of them a request
// index >= max_num_seqs, yet every row the forward sees carries a request slot
// in [0, max_num_seqs), distinct within the step and fixed for the request.
TEST(ServeLoop, EveryRowCarriesARequestSlotBelowMaxNumSeqs) {
  constexpr int32_t kMaxSeqs = 2;
  std::map<uint64_t, int32_t> slot_of;
  std::atomic<int> high_index_rows{0};
  ForwardSampleFn stub = [&](const tnd::BatchAssembler::AssembledBatch& b,
      const ServerSamplingParams&, const std::vector<std::vector<int32_t>>*, const RowSampling*,
      uint64_t* rid, int32_t* tok, bool* fin,
      int32_t*, int32_t*, int32_t*) -> int32_t {
    EXPECT_NE(b.req_slot, nullptr);
    std::set<int32_t> step_slots;
    for (int i = 0; i < b.num_reqs; ++i) {
      const int32_t slot = b.req_slot[i];
      EXPECT_GE(slot, 0) << "request " << b.req_ids[i];
      EXPECT_LT(slot, kMaxSeqs) << "request " << b.req_ids[i];
      EXPECT_TRUE(step_slots.insert(slot).second) << "slot " << slot << " twice";
      auto [it, fresh] = slot_of.emplace(b.req_ids[i], slot);
      if (!fresh) EXPECT_EQ(it->second, slot) << "request " << b.req_ids[i];
      if (b.req_indices[i] >= kMaxSeqs) high_index_rows.fetch_add(1);
      rid[i] = b.req_ids[i]; tok[i] = 5; fin[i] = false;
    }
    return b.num_reqs;
  };
  DecodeFn decode = [](const std::vector<int32_t>& ids){ return std::string(ids.size(), 'x'); };
  ServeConfig cfg; cfg.num_blocks = 256; cfg.max_num_seqs = kMaxSeqs; cfg.max_num_tokens = 4096;
  // 256 blocks / 32 per sequence = 8 sessions, so the queue cap (8) admits the
  // five requests submitted below before the first step; at the default 256
  // per sequence the cap is max_num_seqs = 2 and three would be refused.
  cfg.max_blocks_per_seq = 32;
  ServeLoop loop(cfg, stub, decode);
  ASSERT_EQ(loop.queue_cap(), 8);
  loop.set_request_slots(true);
  loop.open_for_test();
  std::vector<std::shared_ptr<CollectingSink>> sinks;
  for (int i = 0; i < 5; ++i) {
    auto s = std::make_shared<CollectingSink>();
    ServerSamplingParams sp; sp.max_new_tokens = 3 + i;
    loop.submit({1, 2, 3}, sp, s); sinks.push_back(s);
  }
  loop.run_until_drained_for_test(/*max_steps=*/60);
  for (auto& s : sinks) EXPECT_TRUE(s->done);
  EXPECT_EQ(slot_of.size(), 5u);
  EXPECT_GT(high_index_rows.load(), 0)
      << "no row had a request index >= max_num_seqs; the test lost its point";
}

// Usage must count GENERATED tokens, not emitted deltas. The incremental
// detokenizer suppresses a delta whose bytes do not yet form a stable prefix,
// so deltas <= tokens; reporting deltas as completion_tokens under-counts by a
// content-dependent amount and makes cross-engine tok/s incomparable.
// Here token 7 decodes to nothing, so exactly half the tokens emit a delta.
// usage.prompt_tokens_details.cached_tokens: the second of two identical
// 40-token prompts finds the first one's two full 16-token blocks in the
// prefix cache, so 32 of its prompt tokens are served from cache.
// A pool too small for two growing requests: the scheduler preempts one, and
// the loop counts it. Without the count a served run cannot tell a client's
// prompt from a preempted request prefilling its context again.
TEST(ServeLoop, PreemptionsAreCounted) {
  ForwardSampleFn stub = [&](const tnd::BatchAssembler::AssembledBatch& b,
      const ServerSamplingParams&, const std::vector<std::vector<int32_t>>*, const RowSampling*,
      uint64_t* rid, int32_t* tok, bool* fin,
      int32_t*, int32_t*, int32_t*) -> int32_t {
    for (int i = 0; i < b.num_reqs; ++i) {
      rid[i] = b.req_ids[i];
      tok[i] = 5;
      fin[i] = false;
    }
    return b.num_reqs;
  };
  DecodeFn decode = [](const std::vector<int32_t>& ids) { return std::string(ids.size(), 'x'); };
  ServerSamplingParams sp; sp.max_new_tokens = 60;
  auto run = [&](int num_blocks) -> uint64_t {
    ServeConfig cfg; cfg.num_blocks = num_blocks; cfg.max_num_seqs = 4;
    cfg.max_num_tokens = 4096; cfg.enable_caching = false;
    ServeLoop loop(cfg, stub, decode);
    loop.open_for_test();
    // two different 40-token prompts: 3 blocks of 16 each at the start, 7 each
    // by the end (40 + 60 tokens)
    std::vector<std::shared_ptr<CollectingSink>> sinks;
    for (int r = 0; r < 2; ++r) {
      std::vector<int32_t> prompt(40);
      for (int i = 0; i < 40; ++i) prompt[i] = 100 + 50 * r + i;
      sinks.push_back(std::make_shared<CollectingSink>());
      loop.submit(prompt, sp, sinks.back());
    }
    loop.run_until_drained_for_test(/*max_steps=*/2000);
    for (const auto& s : sinks)
      EXPECT_TRUE(s->done) << "pool of " << num_blocks << " blocks";
    return loop.preemptions();
  };
  EXPECT_EQ(run(64), 0u) << "14 blocks are needed and 64 are there";
  EXPECT_GT(run(10), 0u) << "14 blocks are needed and 10 are there";
}

TEST(ServeLoop, CachedTokensComeFromThePrefixCache) {
  ForwardSampleFn stub = [&](const tnd::BatchAssembler::AssembledBatch& b,
      const ServerSamplingParams&, const std::vector<std::vector<int32_t>>*, const RowSampling*,
      uint64_t* rid, int32_t* tok, bool* fin,
      int32_t*, int32_t*, int32_t*) -> int32_t {
    for (int i = 0; i < b.num_reqs; ++i) {
      rid[i] = b.req_ids[i];
      tok[i] = 5;
      fin[i] = false;
    }
    return b.num_reqs;
  };
  DecodeFn decode = [](const std::vector<int32_t>& ids) { return std::string(ids.size(), 'x'); };
  ServeConfig cfg; cfg.num_blocks = 256; cfg.max_num_seqs = 4;
  cfg.max_num_tokens = 4096;
  ASSERT_TRUE(cfg.enable_caching) << "the fixture needs the prefix cache on";
  ServeLoop loop(cfg, stub, decode);
  loop.open_for_test();
  std::vector<int32_t> prompt(40);
  for (int i = 0; i < 40; ++i) prompt[i] = 100 + i;
  ServerSamplingParams sp; sp.max_new_tokens = 2;

  auto first = std::make_shared<CollectingSink>();
  loop.submit(prompt, sp, first);
  loop.run_until_drained_for_test(/*max_steps=*/16);
  auto second = std::make_shared<CollectingSink>();
  loop.submit(prompt, sp, second);
  loop.run_until_drained_for_test(/*max_steps=*/16);

  ASSERT_TRUE(first->done);
  ASSERT_TRUE(second->done);
  EXPECT_EQ(first->cached_tokens, 0) << "a cold prompt has nothing cached";
  EXPECT_EQ(second->cached_tokens, 32) << "two full 16-token blocks of the repeat are cached";
}

// The agent pattern, through the real scheduler: turn 2 re-sends turn 1's
// prompt, the 10 tokens the model generated, and 20 new tokens. Turn 1
// computed 40 + 9 tokens (the last generated token is never fed back), so 3
// full 16-token blocks are cached -- the third one holds 8 prompt tokens and 8
// GENERATED tokens. A cache that only kept prompt blocks would report 32.
TEST(ServeLoop, GeneratedTokensAreCachedForTheNextTurn) {
  ForwardSampleFn stub = [&](const tnd::BatchAssembler::AssembledBatch& b,
      const ServerSamplingParams&, const std::vector<std::vector<int32_t>>*, const RowSampling*,
      uint64_t* rid, int32_t* tok, bool* fin,
      int32_t*, int32_t*, int32_t*) -> int32_t {
    for (int i = 0; i < b.num_reqs; ++i) {
      rid[i] = b.req_ids[i];
      tok[i] = 5;  // every generated token is 5, so turn 2 can replay them
      fin[i] = false;
    }
    return b.num_reqs;
  };
  DecodeFn decode = [](const std::vector<int32_t>& ids) { return std::string(ids.size(), 'x'); };
  ServeConfig cfg; cfg.num_blocks = 256; cfg.max_num_seqs = 4;
  cfg.max_num_tokens = 4096;
  ServeLoop loop(cfg, stub, decode);
  loop.open_for_test();
  std::vector<int32_t> turn1(40);
  for (int i = 0; i < 40; ++i) turn1[i] = 100 + i;
  ServerSamplingParams sp; sp.max_new_tokens = 10;

  auto first = std::make_shared<CollectingSink>();
  loop.submit(turn1, sp, first);
  loop.run_until_drained_for_test(/*max_steps=*/32);
  ASSERT_TRUE(first->done);
  ASSERT_EQ(first->completion_tokens, 10u);

  std::vector<int32_t> turn2 = turn1;
  turn2.insert(turn2.end(), 10, 5);                 // the reply, as generated
  for (int i = 0; i < 20; ++i) turn2.push_back(200 + i);  // the new observation
  auto second = std::make_shared<CollectingSink>();
  loop.submit(turn2, sp, second);
  loop.run_until_drained_for_test(/*max_steps=*/32);
  ASSERT_TRUE(second->done);
  EXPECT_EQ(second->cached_tokens, 48)
      << "the block holding prompt tokens 32..39 and generated tokens 0..7 must be reused";
}

// TND_KV_EVICTION* (published by serve.py --kv-eviction ...) reach the block
// manager, and the second turn of a conversation still hits under LRFU.
TEST(ServeLoop, KvEvictionComesFromTheEnvironment) {
  ForwardSampleFn stub = [&](const tnd::BatchAssembler::AssembledBatch& b,
      const ServerSamplingParams&, const std::vector<std::vector<int32_t>>*, const RowSampling*,
      uint64_t* rid, int32_t* tok, bool* fin,
      int32_t*, int32_t*, int32_t*) -> int32_t {
    for (int i = 0; i < b.num_reqs; ++i) {
      rid[i] = b.req_ids[i];
      tok[i] = 5;
      fin[i] = false;
    }
    return b.num_reqs;
  };
  DecodeFn decode = [](const std::vector<int32_t>& ids) { return std::string(ids.size(), 'x'); };
  ServeConfig cfg; cfg.num_blocks = 256; cfg.max_num_seqs = 4;
  cfg.max_num_tokens = 4096;
  {
    ServeLoop loop(cfg, stub, decode);
    EXPECT_EQ(loop.kv_eviction_policy(), "lru") << "unset keeps LRU";
  }
  ::setenv("TND_KV_EVICTION", "lfu", 1);
  {
    ServeLoop loop(cfg, stub, decode);
    EXPECT_EQ(loop.kv_eviction_policy(), "lru") << "an unknown policy is ignored, LRU stays";
  }
  ::setenv("TND_KV_EVICTION", "lrfu", 1);
  ::setenv("TND_KV_EVICTION_HALF_LIFE", "8192", 1);
  ::setenv("TND_KV_EVICTION_DEPTH", "0", 1);
  {
    ServeLoop loop(cfg, stub, decode);
    EXPECT_EQ(loop.kv_eviction_policy(), "lrfu");
    EXPECT_EQ(loop.kv_eviction_half_life(), 8192.0);
    EXPECT_FALSE(loop.kv_eviction_depth());
    loop.open_for_test();
    std::vector<int32_t> turn1(40);
    for (int i = 0; i < 40; ++i) turn1[i] = 100 + i;
    ServerSamplingParams sp; sp.max_new_tokens = 10;
    auto first = std::make_shared<CollectingSink>();
    loop.submit(turn1, sp, first);
    loop.run_until_drained_for_test(/*max_steps=*/32);
    std::vector<int32_t> turn2 = turn1;
    turn2.insert(turn2.end(), 10, 5);
    for (int i = 0; i < 20; ++i) turn2.push_back(200 + i);
    auto second = std::make_shared<CollectingSink>();
    loop.submit(turn2, sp, second);
    loop.run_until_drained_for_test(/*max_steps=*/32);
    ASSERT_TRUE(second->done);
    EXPECT_EQ(second->cached_tokens, 48);
    // After a reset the same conversation finds nothing cached.
    loop.reset_prefix_cache();
    auto third = std::make_shared<CollectingSink>();
    loop.submit(turn2, sp, third);
    loop.run_until_drained_for_test(/*max_steps=*/32);
    ASSERT_TRUE(third->done);
    EXPECT_EQ(third->cached_tokens, 0);
  }
  ::unsetenv("TND_KV_EVICTION");
  ::unsetenv("TND_KV_EVICTION_HALF_LIFE");
  ::unsetenv("TND_KV_EVICTION_DEPTH");
}

// TND_KV_FIT_CAP* / TND_LPM_* (published by serve.py --kv-fit-cap ...) reach
// the scheduler. Unset: LPM + fit cap + linger 1 when prefix caching is on and
// no EP/TP world is set (kv_admission_auto_on); all off without caching or
// under EP/TP. Age and hold stay off unless set, and are ignored while LPM is
// off. The stay set follows the fit
// cap; TND_KV_STAY_SET=0 turns it off.
TEST(ServeLoop, AdmissionKnobsComeFromTheEnvironment) {
  ForwardSampleFn stub = [&](const tnd::BatchAssembler::AssembledBatch& b,
      const ServerSamplingParams&, const std::vector<std::vector<int32_t>>*, const RowSampling*,
      uint64_t* rid, int32_t* tok, bool* fin,
      int32_t*, int32_t*, int32_t*) -> int32_t {
    for (int i = 0; i < b.num_reqs; ++i) {
      rid[i] = b.req_ids[i];
      tok[i] = 5;
      fin[i] = false;
    }
    return b.num_reqs;
  };
  DecodeFn decode = [](const std::vector<int32_t>& ids) { return std::string(ids.size(), 'x'); };
  ServeConfig cfg; cfg.num_blocks = 256; cfg.max_num_seqs = 4;
  cfg.max_num_tokens = 4096;
  ASSERT_TRUE(cfg.enable_caching);
  {
    ServeLoop loop(cfg, stub, decode);
    EXPECT_TRUE(loop.lpm_scheduling()) << "default with prefix caching on";
    EXPECT_TRUE(loop.kv_fit_cap()) << "default with prefix caching on";
    EXPECT_EQ(loop.kv_fit_cap_linger_steps(), kKvAdmissionAutoLingerSteps);
    EXPECT_EQ(loop.lpm_age_steps(), 0);
    EXPECT_FALSE(loop.lpm_hold());
    EXPECT_TRUE(loop.kv_stay_set()) << "default with the fit cap";
  }
  ::setenv("TND_KV_STAY_SET", "0", 1);
  {
    ServeLoop loop(cfg, stub, decode);
    EXPECT_FALSE(loop.kv_stay_set()) << "the off arm";
    EXPECT_TRUE(loop.kv_fit_cap());
  }
  ::unsetenv("TND_KV_STAY_SET");
  {
    ServeConfig off = cfg; off.enable_caching = false;
    ServeLoop loop(off, stub, decode);
    EXPECT_FALSE(loop.lpm_scheduling()) << "no default without prefix caching";
    EXPECT_FALSE(loop.kv_fit_cap());
    EXPECT_EQ(loop.kv_fit_cap_linger_steps(), 0);
    EXPECT_FALSE(loop.kv_stay_set());
  }
  ::setenv("TND_TP_WORLD_SIZE", "2", 1);
  {
    ServeLoop loop(cfg, stub, decode);
    EXPECT_FALSE(loop.lpm_scheduling()) << "TP: left off, not measured";
    EXPECT_FALSE(loop.kv_fit_cap());
  }
  ::unsetenv("TND_TP_WORLD_SIZE");
  EXPECT_FALSE(kv_admission_auto_on(false));
  EXPECT_TRUE(kv_admission_auto_on(true));
  ::setenv("TND_LPM_SCHEDULING", "0", 1);
  ::setenv("TND_KV_FIT_CAP", "0", 1);
  {
    ServeLoop loop(cfg, stub, decode);
    EXPECT_FALSE(loop.lpm_scheduling()) << "an explicit 0 wins over the default";
    EXPECT_FALSE(loop.kv_fit_cap());
    EXPECT_EQ(loop.kv_fit_cap_linger_steps(), 0);
    EXPECT_FALSE(loop.kv_stay_set()) << "no fit cap, no stay set";
  }
  ::setenv("TND_KV_FIT_CAP", "1", 1);
  ::setenv("TND_KV_FIT_CAP_LINGER", "0", 1);
  {
    ServeLoop loop(cfg, stub, decode);
    EXPECT_TRUE(loop.kv_fit_cap());
    EXPECT_EQ(loop.kv_fit_cap_linger_steps(), 0) << "an explicit linger 0 wins";
  }
  ::setenv("TND_KV_FIT_CAP_LINGER", "32", 1);
  ::setenv("TND_LPM_AGE_STEPS", "256", 1);
  ::setenv("TND_LPM_HOLD", "1", 1);
  {
    ServeLoop loop(cfg, stub, decode);
    EXPECT_TRUE(loop.kv_fit_cap());
    EXPECT_EQ(loop.kv_fit_cap_linger_steps(), 32);
    EXPECT_EQ(loop.lpm_age_steps(), 0) << "LPM is off: the age term is ignored";
    EXPECT_FALSE(loop.lpm_hold()) << "LPM is off: the hold is ignored";
  }
  ::setenv("TND_LPM_SCHEDULING", "1", 1);
  {
    ServeLoop loop(cfg, stub, decode);
    EXPECT_EQ(loop.lpm_age_steps(), 256);
    EXPECT_TRUE(loop.lpm_hold());
  }
  ::unsetenv("TND_LPM_SCHEDULING");
  ::unsetenv("TND_KV_FIT_CAP");
  ::unsetenv("TND_KV_FIT_CAP_LINGER");
  ::unsetenv("TND_LPM_AGE_STEPS");
  ::unsetenv("TND_LPM_HOLD");
}

TEST(ServeLoop, UsageCountsGeneratedTokensNotEmittedDeltas) {
  constexpr int kTokens = 4;
  ForwardSampleFn stub = [&](const tnd::BatchAssembler::AssembledBatch& b,
      const ServerSamplingParams&, const std::vector<std::vector<int32_t>>*, const RowSampling*,
      uint64_t* rid, int32_t* tok, bool* fin,
      int32_t*, int32_t*, int32_t*) -> int32_t {
    const int n = b.num_reqs;
    for (int i = 0; i < n; ++i) {
      rid[i] = b.req_ids[i];
      // Alternate a visible token with one the decoder renders as nothing.
      tok[i] = (b.seq_lens[i] % 2 == 0) ? 5 : 7;
      fin[i] = false;
    }
    return n;
  };
  // Token 7 contributes no text => IncrementalDetokenizer::push returns "".
  DecodeFn decode = [](const std::vector<int32_t>& ids) {
    std::string s;
    for (int32_t id : ids) if (id != 7) s += 'x';
    return s;
  };
  ServeConfig cfg; cfg.num_blocks = 256; cfg.max_num_seqs = 4;
  cfg.max_num_tokens = 4096;
  ServeLoop loop(cfg, stub, decode);
  loop.open_for_test();  // the synchronous path submits before it drives the loop
  auto sink = std::make_shared<CollectingSink>();
  ServerSamplingParams sp; sp.max_new_tokens = kTokens;
  loop.submit({1, 2, 3}, sp, sink);
  loop.run_until_drained_for_test(/*max_steps=*/16);

  EXPECT_EQ(sink->completion_tokens, static_cast<uint64_t>(kTokens))
      << "usage must report every generated token";
  EXPECT_LT(sink->deltas.size(), sink->completion_tokens)
      << "this fixture must actually suppress deltas, or it proves nothing";
}

// min_tokens floor: a request that keeps sampling EOS must NOT retire before
// producing sp.min_tokens output tokens (mirrors vllm_adapter.py:202). The
// stub reports fin=true on every step (EOS every token); with min_tokens=5 the
// request must survive until 5 tokens are generated, then retire on the next
// EOS. Length retirement (max_new_tokens) stays engine-side and ungated.
TEST(ServeLoop, MinTokensSuppressesEosFinishUntilFloor) {
  ForwardSampleFn stub = [](const tnd::BatchAssembler::AssembledBatch& b,
      const ServerSamplingParams&, const std::vector<std::vector<int32_t>>*, const RowSampling*,
      uint64_t* rid, int32_t* tok, bool* fin,
      int32_t*, int32_t*, int32_t*) -> int32_t {
    for (int i = 0; i < b.num_reqs; ++i) { rid[i] = b.req_ids[i]; tok[i] = 5; fin[i] = true; }
    return b.num_reqs;
  };
  DecodeFn decode = [](const std::vector<int32_t>& ids){ return std::string(ids.size(), 'x'); };
  ServeConfig cfg; cfg.num_blocks = 256; cfg.max_num_seqs = 4; cfg.max_num_tokens = 4096;
  ServeLoop loop(cfg, stub, decode);
  loop.open_for_test();  // the synchronous path submits before it drives the loop
  auto s = std::make_shared<CollectingSink>();
  ServerSamplingParams sp; sp.max_new_tokens = 10; sp.min_tokens = 5;
  loop.submit({1, 2, 3}, sp, s);
  loop.run_until_drained_for_test(/*max_steps=*/20);
  EXPECT_TRUE(s->done);                         // retires once the floor is met
  EXPECT_EQ(s->completion_tokens, 5u)           // NOT earlier: EOS below the floor is suppressed
      << "request retired before min_tokens=5 despite EOS every step";
  EXPECT_EQ(s->finish_reason, "stop");
}

// ignore_eos is per row. Requests that differ only in ignore_eos share a step,
// each row carries its own flag, and `step.ignore_eos` is always false (the
// array is authoritative). Replaces IgnoreEosMismatchNeverCoBatched, which kept
// the two apart because the forward used to read ignore_eos from one cohort.
TEST(ServeLoop, IgnoreEosIsPerRow) {
  std::mutex rec_mu;
  std::map<uint64_t, std::set<int>> seen_flag;   // req_id -> ignore_eos values its row carried
  std::atomic<int> mixed_steps{0};
  std::atomic<int> step_flag_set{0};

  ForwardSampleFn stub = [&](const tnd::BatchAssembler::AssembledBatch& b,
      const ServerSamplingParams& step, const std::vector<std::vector<int32_t>>*,
      const RowSampling* rs, uint64_t* rid, int32_t* tok, bool* fin,
      int32_t*, int32_t*, int32_t*) -> int32_t {
    int n = b.num_reqs;
    if (step.ignore_eos) step_flag_set.fetch_add(1);
    if (rs != nullptr) {
      std::lock_guard<std::mutex> lk(rec_mu);
      std::set<int> flags;
      for (int i = 0; i < n; ++i) {
        seen_flag[b.req_ids[i]].insert(rs->ignore_eos[i]);
        flags.insert(rs->ignore_eos[i]);
      }
      if (flags.size() > 1) mixed_steps.fetch_add(1);
      // Differing only in ignore_eos keeps a step uniform.
      if (!rs->uniform) step_flag_set.fetch_add(1000);
    }
    for (int i = 0; i < n; ++i) { rid[i] = b.req_ids[i]; tok[i] = 5; fin[i] = false; }
    return n;
  };
  DecodeFn decode = [](const std::vector<int32_t>& ids){ return std::string(ids.size(), 'x'); };
  ServeConfig cfg; cfg.num_blocks = 256; cfg.max_num_seqs = 16; cfg.max_num_tokens = 4096;
  ServeLoop loop(cfg, stub, decode);
  loop.open_for_test();  // the synchronous path submits before it drives the loop

  std::vector<std::shared_ptr<CollectingSink>> sinks;
  std::map<uint64_t, int> submitted_flag;
  for (int i = 0; i < 3; ++i) {
    auto sa = std::make_shared<CollectingSink>();
    ServerSamplingParams a; a.ignore_eos = false; a.max_new_tokens = 4;
    uint64_t ida = loop.submit({1, 2, 3}, a, sa).id; sinks.push_back(sa);
    submitted_flag[ida] = 0;

    auto sb = std::make_shared<CollectingSink>();
    ServerSamplingParams b; b.ignore_eos = true; b.max_new_tokens = 4;
    uint64_t idb = loop.submit({4, 5, 6}, b, sb).id; sinks.push_back(sb);
    submitted_flag[idb] = 1;
  }

  loop.run_until_drained_for_test(/*max_steps=*/200);

  for (auto& kv : submitted_flag) {
    const auto& flags = seen_flag[kv.first];
    ASSERT_EQ(flags.size(), 1u) << "req " << kv.first << " carried another row's ignore_eos";
    EXPECT_EQ(*flags.begin(), kv.second)
        << "req " << kv.first << " carried the WRONG ignore_eos";
  }
  EXPECT_GT(mixed_steps.load(), 0) << "the two flags never shared a step";
  EXPECT_EQ(step_flag_set.load(), 0)
      << "step.ignore_eos was set, or a step differing only in ignore_eos was not uniform";
  for (auto& s : sinks) EXPECT_TRUE(s->done);
}

// PER-SEQUENCE CAPACITY IS ENFORCED AT ADMISSION, NOT DISCOVERED IN THE FORWARD.
//
// Run 31900202711: a 35,249-token prompt was admitted into a 32,768-token
// capacity (Qwen2.5-7B, --max-blocks-per-seq 2048). The forward hit
// `vectorized_gather_kernel index out of bounds`, a device-side assert, which
// poisons the CUDA context -- all 256 in-flight requests failed and the server
// never recovered (completed=0/256).
//
// The over-long request must cost ITSELF a 400 and cost the process nothing.
// Both halves are asserted: the request finishes with `prompt_too_long`, and
// the forward is never called with it — while a request that fits still runs.
TEST(ServeLoop, OverlongRequestIsRejectedAndNeverReachesTheForward) {
  std::mutex seen_mu;
  std::set<uint64_t> forwarded;

  ForwardSampleFn stub = [&](const tnd::BatchAssembler::AssembledBatch& b,
      const ServerSamplingParams&, const std::vector<std::vector<int32_t>>*, const RowSampling*,
      uint64_t* rid, int32_t* tok, bool* fin,
      int32_t*, int32_t*, int32_t*) -> int32_t {
    int n = b.num_reqs;
    {
      std::lock_guard<std::mutex> lk(seen_mu);
      for (int i = 0; i < n; ++i) forwarded.insert(b.req_ids[i]);
    }
    for (int i = 0; i < n; ++i) { rid[i] = b.req_ids[i]; tok[i] = 5; fin[i] = false; }
    return n;
  };
  DecodeFn decode = [](const std::vector<int32_t>& ids) {
    return std::string(ids.size(), 'x'); };

  // 8 blocks x 16 tokens = 128 tokens of per-sequence capacity.
  ServeConfig cfg;
  cfg.num_blocks = 256; cfg.max_num_seqs = 8; cfg.max_num_tokens = 4096;
  cfg.block_size = 16; cfg.max_blocks_per_seq = 8;
  ServeLoop loop(cfg, stub, decode);
  loop.open_for_test();

  // 200 prompt tokens: over capacity on its own.
  auto over = std::make_shared<CollectingSink>();
  ServerSamplingParams sp_over; sp_over.max_new_tokens = 4;
  uint64_t id_over = loop.submit(std::vector<int32_t>(200, 7), sp_over, over).id;

  // 100 prompt + 40 generated = 140 > 128: the generation counts too, because
  // it occupies the same per-sequence blocks.
  auto edge = std::make_shared<CollectingSink>();
  ServerSamplingParams sp_edge; sp_edge.max_new_tokens = 40;
  uint64_t id_edge = loop.submit(std::vector<int32_t>(100, 7), sp_edge, edge).id;

  // 100 prompt + 4 generated = 104 <= 128: unaffected.
  auto ok = std::make_shared<CollectingSink>();
  ServerSamplingParams sp_ok; sp_ok.max_new_tokens = 4;
  uint64_t id_ok = loop.submit(std::vector<int32_t>(100, 7), sp_ok, ok).id;

  loop.run_until_drained_for_test(/*max_steps=*/64);

  EXPECT_TRUE(over->done);
  EXPECT_EQ(over->finish_reason, "prompt_too_long");
  EXPECT_TRUE(edge->done);
  EXPECT_EQ(edge->finish_reason, "prompt_too_long");

  std::lock_guard<std::mutex> lk(seen_mu);
  EXPECT_EQ(forwarded.count(id_over), 0u) << "rejected request reached the forward";
  EXPECT_EQ(forwarded.count(id_edge), 0u) << "rejected request reached the forward";
  EXPECT_GT(forwarded.count(id_ok), 0u) << "a request that fits must still run";
}

// A REQUEST PAST THE KV POOL IS REFUSED, EVEN UNDER THE PER-SEQUENCE CAP.
//
// The derived cap follows the auto-config's pool estimate, which can be above
// the pool the runner built (cap 71,360, pool 63,744 tokens, a 70k
// prompt got 200 with no text) or absent (TP: cap 131,072, pool
// 50,928 tokens, a 60k prompt waited forever). A sequence needs all its blocks
// in the pool, so past the pool's ceiling it is refused like one past the cap.
// While KV growth may still map blocks, the ceiling counts them.
TEST(ServeLoop, RequestPastTheKvPoolIsRefusedUnderTheCap) {
  std::mutex seen_mu;
  std::set<uint64_t> forwarded;
  ForwardSampleFn stub = [&](const tnd::BatchAssembler::AssembledBatch& b,
      const ServerSamplingParams&, const std::vector<std::vector<int32_t>>*, const RowSampling*,
      uint64_t* rid, int32_t* tok, bool* fin, int32_t*, int32_t*, int32_t*) -> int32_t {
    {
      std::lock_guard<std::mutex> lk(seen_mu);
      for (int i = 0; i < b.num_reqs; ++i) forwarded.insert(b.req_ids[i]);
    }
    for (int i = 0; i < b.num_reqs; ++i) { rid[i] = b.req_ids[i]; tok[i] = 5; fin[i] = false; }
    return b.num_reqs;
  };
  DecodeFn decode = [](const std::vector<int32_t>& ids) { return std::string(ids.size(), 'x'); };

  // Pool 16 blocks x 16 = 256 tokens; derived per-sequence cap 32 blocks = 512.
  ServeConfig cfg;
  cfg.num_blocks = 16; cfg.block_size = 16; cfg.max_num_seqs = 4; cfg.max_num_tokens = 1024;
  cfg.max_blocks_per_seq = 32;
  ServeLoop loop(cfg, stub, decode);
  loop.open_for_test();

  // 300 + 4 tokens: under the cap (512), past the pool (256).
  const std::string why = loop.length_refusal(300, 4);
  EXPECT_NE(why.find("KV pool of 256 tokens"), std::string::npos) << why;
  EXPECT_EQ(loop.length_refusal(250, 6), "");   // 256 tokens: exactly the pool
  EXPECT_NE(loop.length_refusal(250, 7), "");   // 257 tokens: one block more

  // KV growth may still map 16 blocks: (headroom 260 - floor 100) / 10 bytes,
  // at most grow_room 16. The ceiling is 32 blocks, so 304 tokens may wait.
  loop.set_prompt_memory_ladder({{64, 100}}, 64);
  loop.set_prompt_memory_room(/*headroom=*/260, /*block_bytes=*/10, /*grow_room=*/16,
                              /*grow_chunk=*/1);
  EXPECT_EQ(loop.length_refusal(300, 4), "");
  // Growth stopped (grow_room 0): the ceiling is the pool again.
  loop.set_prompt_memory_room(260, 10, 0, 1);
  EXPECT_NE(loop.length_refusal(300, 4), "");

  auto over = std::make_shared<CollectingSink>();
  ServerSamplingParams sp_over; sp_over.max_new_tokens = 4;
  const uint64_t id_over = loop.submit(std::vector<int32_t>(300, 7), sp_over, over).id;
  auto ok = std::make_shared<CollectingSink>();
  ServerSamplingParams sp_ok; sp_ok.max_new_tokens = 4;
  const uint64_t id_ok = loop.submit(std::vector<int32_t>(200, 7), sp_ok, ok).id;
  loop.run_until_drained_for_test(/*max_steps=*/64);

  EXPECT_TRUE(over->done);
  EXPECT_EQ(over->finish_reason, "prompt_too_long");
  EXPECT_TRUE(ok->done);
  std::lock_guard<std::mutex> lk(seen_mu);
  EXPECT_EQ(forwarded.count(id_over), 0u) << "a request past the pool reached the forward";
  EXPECT_GT(forwarded.count(id_ok), 0u) << "a request that fits the pool must still run";
}

// C1: AN EXPLICIT PER-SEQUENCE CAP ABOVE THE KV POOL IS REFUSED AT START.
//
// A cap of 32 blocks over a 16-block pool can never be served: start() refuses
// it with a message naming the flag, before the driver runs. A derived cap of
// the same size is not checked (default behaviour unchanged), and a reserved
// capacity (KV growth) larger than the first map lets an explicit cap through.
TEST(ServeLoop, ExplicitCapAboveTheKvPoolIsRefusedAtStart) {
  ForwardSampleFn stub = [](const tnd::BatchAssembler::AssembledBatch& b,
      const ServerSamplingParams&, const std::vector<std::vector<int32_t>>*, const RowSampling*,
      uint64_t* rid, int32_t* tok, bool* fin, int32_t*, int32_t*, int32_t*) -> int32_t {
    for (int i = 0; i < b.num_reqs; ++i) { rid[i] = b.req_ids[i]; tok[i] = 5; fin[i] = false; }
    return b.num_reqs;
  };
  DecodeFn decode = [](const std::vector<int32_t>& ids) { return std::string(ids.size(), 'x'); };
  ServeConfig cfg;
  cfg.num_blocks = 16; cfg.block_size = 16; cfg.max_num_seqs = 4; cfg.max_num_tokens = 256;
  cfg.max_blocks_per_seq = 32;

  cfg.max_blocks_per_seq_explicit = true;
  {
    ServeLoop loop(cfg, stub, decode);
    try {
      loop.start();
      FAIL() << "an explicit cap above the KV pool started";
    } catch (const std::invalid_argument& e) {
      const std::string what = e.what();
      EXPECT_NE(what.find("--max-blocks-per-seq 32"), std::string::npos) << what;
      EXPECT_NE(what.find("16 blocks, 256 tokens"), std::string::npos) << what;
    }
  }
  cfg.kv_capacity_blocks = 64;  // KV growth: 16 mapped now, 64 reserved
  EXPECT_NO_THROW(ServeLoop(cfg, stub, decode).check_seq_capacity());
  cfg.kv_capacity_blocks = 0;
  cfg.max_blocks_per_seq_explicit = false;  // derived: never checked
  EXPECT_NO_THROW(ServeLoop(cfg, stub, decode).check_seq_capacity());
}

// C2: A REFUSED REQUEST HOLDS NO KV BLOCKS.
//
// admit_pending refuses a request before admit_one allocates anything, so a
// flood of refused requests cannot leak the KV pool. This pins it for both
// refusal paths there: the per-sequence capacity and atomic prefill. A request
// that fits runs beside the flood and gives its blocks back when it finishes.
TEST(ServeLoop, RefusedRequestsHoldNoKvBlocks) {
  for (const bool atomic : {false, true}) {
    SCOPED_TRACE(atomic ? "atomic prefill" : "per-sequence capacity");
    if (atomic) ::setenv("TND_ATOMIC_PREFILL", "1", 1);
    else ::unsetenv("TND_ATOMIC_PREFILL");
    std::mutex seen_mu;
    std::set<uint64_t> forwarded;
    ForwardSampleFn stub = [&](const tnd::BatchAssembler::AssembledBatch& b,
        const ServerSamplingParams&, const std::vector<std::vector<int32_t>>*, const RowSampling*,
        uint64_t* rid, int32_t* tok, bool* fin,
        int32_t*, int32_t*, int32_t*) -> int32_t {
      const int n = b.num_reqs;
      {
        std::lock_guard<std::mutex> lk(seen_mu);
        for (int i = 0; i < n; ++i) forwarded.insert(b.req_ids[i]);
      }
      for (int i = 0; i < n; ++i) { rid[i] = b.req_ids[i]; tok[i] = 5; fin[i] = false; }
      return n;
    };
    DecodeFn decode = [](const std::vector<int32_t>& ids) {
      return std::string(ids.size(), 'x'); };

    // 8 blocks x 16 tokens = 128 tokens per sequence; 100 tokens per step.
    // The flood and the one request that fits all wait before the first step,
    // so the queue cap (queue_cap_sessions: max(max_num_seqs, num_blocks /
    // max_blocks_per_seq)) has to admit kFlood + 1 requests. The pool is sized
    // for that: (kFlood + 1) sequences of max_blocks_per_seq blocks. A request
    // the cap turned away at submit would never reach admit_pending, the path
    // this test pins, so every submit below asserts it was accepted.
    constexpr int kFlood = 64;
    ServeConfig cfg;
    cfg.max_num_seqs = 8; cfg.max_num_tokens = 100;
    cfg.block_size = 16; cfg.max_blocks_per_seq = 8; cfg.enable_caching = false;
    cfg.num_blocks = (kFlood + 1) * cfg.max_blocks_per_seq;
    ServeLoop loop(cfg, stub, decode);
    loop.open_for_test();
    ASSERT_GE(loop.queue_cap(), kFlood + 1);
    const int32_t free0 = loop.num_free_blocks();
    ASSERT_EQ(free0, loop.num_total_blocks());

    auto ok = std::make_shared<CollectingSink>();
    ServerSamplingParams sp_ok; sp_ok.max_new_tokens = 8;
    const SubmitResult r_ok = loop.submit(std::vector<int32_t>(60, 7), sp_ok, ok);
    ASSERT_TRUE(r_ok.accepted);
    const uint64_t id_ok = r_ok.id;

    // Over the per-sequence capacity (200 + 4 > 128), or under atomic prefill
    // over one step (100 + 20 + 7 other rows > 100) while within the capacity
    // (120 <= 128).
    const size_t prompt = atomic ? 100 : 200;
    const int max_new = atomic ? 20 : 4;
    std::vector<std::shared_ptr<CollectingSink>> refused;
    std::vector<uint64_t> refused_ids;
    for (int i = 0; i < kFlood; ++i) {
      auto s = std::make_shared<CollectingSink>();
      ServerSamplingParams sp; sp.max_new_tokens = max_new;
      const SubmitResult r = loop.submit(std::vector<int32_t>(prompt, 7), sp, s);
      ASSERT_TRUE(r.accepted) << "request " << i << " was turned away at submit (queue cap "
                              << loop.queue_cap() << "), so admit_pending never saw it";
      refused_ids.push_back(r.id);
      refused.push_back(s);
    }
    loop.run_until_drained_for_test(/*max_steps=*/64);

    EXPECT_TRUE(ok->done);
    for (auto& s : refused) {
      EXPECT_TRUE(s->done);
      EXPECT_EQ(s->finish_reason, "prompt_too_long");
    }
    EXPECT_EQ(loop.num_running(), 0);
    EXPECT_EQ(loop.num_waiting(), 0);
    EXPECT_EQ(loop.num_free_blocks(), free0) << "a refused request kept KV blocks";
    std::lock_guard<std::mutex> lk(seen_mu);
    EXPECT_GT(forwarded.count(id_ok), 0u);
    for (uint64_t id : refused_ids)
      EXPECT_EQ(forwarded.count(id), 0u) << "refused request reached the forward";
  }
  ::unsetenv("TND_ATOMIC_PREFILL");
}

// Serving the checkpoint's sampling values: a request omitting `temperature`
// resolves to the checkpoint's value, and a request sending the protocol
// constant 1.0 keeps 1.0. The two used to be kept apart by the cohort gate (the
// second waited for the first to drain). With per-row sampling they share a
// step and each row carries its own temperature.
TEST(ServeLoop, CheckpointDefaultAndExplicitProtocolValueEachKeepTheirTemperature) {
  constexpr float kCheckpointTemp = 0.6f;   // what an omitting request now resolves to
  constexpr float kExplicitTemp   = 1.0f;   // a request naming the protocol constant

  std::mutex rec_mu;
  std::map<uint64_t, std::set<float>> seen_temp;
  std::map<uint64_t, float> submitted_temp;   // declared before the stub captures it
  std::atomic<int> mixed_steps{0};
  std::atomic<int> bad_uniform{0};

  ForwardSampleFn stub = [&](const tnd::BatchAssembler::AssembledBatch& b,
      const ServerSamplingParams&, const std::vector<std::vector<int32_t>>*,
      const RowSampling* rs, uint64_t* rid, int32_t* tok, bool* fin,
      int32_t*, int32_t*, int32_t*) -> int32_t {
    int n = b.num_reqs;
    if (rs != nullptr) {
      std::lock_guard<std::mutex> lk(rec_mu);
      std::set<float> in_this_step;
      for (int i = 0; i < n; ++i) {
        seen_temp[b.req_ids[i]].insert(rs->temperature[i]);
        in_this_step.insert(submitted_temp.at(b.req_ids[i]));
      }
      if (in_this_step.size() > 1) {
        mixed_steps.fetch_add(1);
        if (rs->uniform) bad_uniform.fetch_add(1);
      }
    }
    for (int i = 0; i < n; ++i) { rid[i] = b.req_ids[i]; tok[i] = 5; fin[i] = false; }
    return n;
  };
  DecodeFn decode = [](const std::vector<int32_t>& ids){ return std::string(ids.size(), 'x'); };
  ServeConfig cfg; cfg.num_blocks = 256; cfg.max_num_seqs = 16; cfg.max_num_tokens = 4096;
  ServeLoop loop(cfg, stub, decode);
  loop.open_for_test();

  // Interleaved, so a key that ignored temperature would mix them in one batch.
  // Every id is recorded before the loop runs, so the stub's .at() cannot miss.
  std::vector<std::shared_ptr<CollectingSink>> sinks;
  for (int i = 0; i < 3; ++i) {
    auto sd = std::make_shared<CollectingSink>();
    ServerSamplingParams d; d.temperature = kCheckpointTemp; d.max_new_tokens = 4;
    submitted_temp[loop.submit({1, 2, 3}, d, sd).id] = kCheckpointTemp;
    sinks.push_back(sd);

    auto se = std::make_shared<CollectingSink>();
    ServerSamplingParams e; e.temperature = kExplicitTemp; e.max_new_tokens = 4;
    submitted_temp[loop.submit({4, 5, 6}, e, se).id] = kExplicitTemp;
    sinks.push_back(se);
  }

  loop.run_until_drained_for_test(/*max_steps=*/200);

  for (auto& kv : submitted_temp) {
    const auto& temps = seen_temp[kv.first];
    ASSERT_EQ(temps.size(), 1u)
        << "req " << kv.first << " carried more than one temperature";
    EXPECT_FLOAT_EQ(*temps.begin(), kv.second)
        << "req " << kv.first << " carried the WRONG temperature";
  }
  EXPECT_GT(mixed_steps.load(), 0) << "the two temperatures never shared a step";
  EXPECT_EQ(bad_uniform.load(), 0) << "a mixed step was reported uniform";
  for (auto& s : sinks) EXPECT_TRUE(s->done);
}

// A request that joins an ALREADY-RUNNING cohort. The tests above submit every
// request before the loop is driven, so the whole batch is admitted in one go --
// and that is the shape that passes on live hardware. The live failure needs the
// second request to arrive at a cohort that is already decoding, which is what
// `run_until_drained_for_test(1)` reproduces: one iteration, then a submit, then
// drain. Both arrival orders, because a live A/B showed only ONE of them broken.
//
// The invariant is per-request and exact: a row must see its own seed and no
// other, and an UNSEEDED row must see -1 rather than the cohort opener's seed.
// Giving it the opener's is not a harmless extra guarantee -- `_murmur_hash32`
// carries no row identifier, so two rows under one seed draw byte-identical
// noise and independent requests stop being independent.
namespace {

struct SeedRecorder {
  std::mutex mu;
  std::map<uint64_t, std::set<long>> seen;   // req_id -> every seed it ran under
  std::atomic<int> max_batch{0};
  std::atomic<int> steps_with_array{0};

  ForwardSampleFn stub() {
    return [this](const tnd::BatchAssembler::AssembledBatch& b,
                  const ServerSamplingParams&,
                  const std::vector<std::vector<int32_t>>*,
                  const RowSampling* rs, uint64_t* rid, int32_t* tok,
                  bool* fin, int32_t*, int32_t*, int32_t*) -> int32_t {
      const int n = b.num_reqs;
      int prev = max_batch.load();
      while (n > prev && !max_batch.compare_exchange_weak(prev, n)) {}
      if (rs != nullptr) {
        steps_with_array.fetch_add(1);
        std::lock_guard<std::mutex> lk(mu);
        for (int i = 0; i < n; ++i)
          seen[b.req_ids[i]].insert(static_cast<long>(rs->seeds[i]));
      }
      for (int i = 0; i < n; ++i) { rid[i] = b.req_ids[i]; tok[i] = 5; fin[i] = false; }
      return n;
    };
  }

  std::set<long> seeds_of(uint64_t req_id) {
    std::lock_guard<std::mutex> lk(mu);
    auto it = seen.find(req_id);
    return it == seen.end() ? std::set<long>{} : it->second;
  }
};

DecodeFn xdecode() {
  return [](const std::vector<int32_t>& ids) { return std::string(ids.size(), 'x'); };
}

// Submit `first`, run ONE iteration so its cohort is open and decoding, then
// submit `second` and drain. Returns the two req_ids in submission order.
std::pair<uint64_t, uint64_t> interleave(ServeLoop& loop, long first, long second,
                                         std::vector<std::shared_ptr<CollectingSink>>& sinks) {
  auto make = [&](long seed) {
    auto s = std::make_shared<CollectingSink>();
    ServerSamplingParams sp;      // identical everywhere EXCEPT seed
    sp.max_new_tokens = 6; sp.temperature = 0.7f; sp.seed = seed;
    sinks.push_back(s);
    const SubmitResult r = loop.submit({1, 2, 3}, sp, s);
    EXPECT_TRUE(r.accepted) << "submit refused; the interleave never happened";
    return r.id;
  };
  const uint64_t a = make(first);
  loop.run_until_drained_for_test(/*max_steps=*/1);   // the cohort is now live
  const uint64_t b = make(second);
  loop.run_until_drained_for_test(/*max_steps=*/24);
  return {a, b};
}

}  // namespace

TEST(ServeLoop, AnUnseededRequestJoiningASeededCohortStaysUnseeded) {
  // THE ORDER THAT FAILS LIVE. The seeded request opens the cohort, so
  // active_cohort_.seed is a real seed and anything falling back to it is
  // indistinguishable from a correctly seeded row.
  SeedRecorder rec;
  ServeConfig cfg; cfg.num_blocks = 256; cfg.max_num_seqs = 8; cfg.max_num_tokens = 4096;
  ServeLoop loop(cfg, rec.stub(), xdecode());
  loop.open_for_test();
  std::vector<std::shared_ptr<CollectingSink>> sinks;
  auto ids = interleave(loop, /*first=*/4242, /*second=*/-1, sinks);

  EXPECT_GE(rec.max_batch.load(), 2)
      << "the two requests never shared a batch, so this test says nothing "
         "about the mixed path";
  EXPECT_EQ(rec.seeds_of(ids.first), std::set<long>{4242});
  // THE INVARIANT. 4242 here is the defect: the joining row inherited the
  // cohort opener's seed.
  EXPECT_EQ(rec.seeds_of(ids.second), std::set<long>{-1})
      << "the unseeded row was handed a seed it never asked for";
}

TEST(ServeLoop, ASeededRequestJoiningAnUnseededCohortKeepsItsSeed) {
  // The mirror order, which passes live. Kept because a fix that special-cases
  // one order must not break the other.
  SeedRecorder rec;
  ServeConfig cfg; cfg.num_blocks = 256; cfg.max_num_seqs = 8; cfg.max_num_tokens = 4096;
  ServeLoop loop(cfg, rec.stub(), xdecode());
  loop.open_for_test();
  std::vector<std::shared_ptr<CollectingSink>> sinks;
  auto ids = interleave(loop, /*first=*/-1, /*second=*/4242, sinks);

  EXPECT_GE(rec.max_batch.load(), 2);
  EXPECT_GT(rec.steps_with_array.load(), 0)
      << "no step carried a row_seeds array, so the seeded row's seed never "
         "reached the forward at all";
  EXPECT_EQ(rec.seeds_of(ids.second), std::set<long>{4242});
  EXPECT_EQ(rec.seeds_of(ids.first), std::set<long>{-1});
}

TEST(ServeLoop, TwoSeededRequestsInterleavedKeepTheirOwnSeeds) {
  // Both seeded, joined late. The already-green test covers this shape only
  // when both are submitted up front.
  SeedRecorder rec;
  ServeConfig cfg; cfg.num_blocks = 256; cfg.max_num_seqs = 8; cfg.max_num_tokens = 4096;
  ServeLoop loop(cfg, rec.stub(), xdecode());
  loop.open_for_test();
  std::vector<std::shared_ptr<CollectingSink>> sinks;
  auto ids = interleave(loop, /*first=*/4242, /*second=*/777, sinks);

  EXPECT_GE(rec.max_batch.load(), 2);
  EXPECT_EQ(rec.seeds_of(ids.first), std::set<long>{4242});
  EXPECT_EQ(rec.seeds_of(ids.second), std::set<long>{777});
}

// EVERY non-empty step must carry an explicit array, all-unseeded included.
// This is the live defect's entry point: nullptr used to mean "no row is
// seeded", which the Python side cannot tell apart from the in-process engine's
// dict -- and there the cohort scalar is authoritative, so an all-unseeded step
// of a cohort a SEEDED request had opened was sampled with that request's seed.
TEST(ServeLoop, EveryNonEmptyStepPublishesAnExplicitSeedArray) {
  std::atomic<int> steps{0};
  std::atomic<int> null_arrays{0};
  std::atomic<int> rows_seen{0};
  std::atomic<int> nonneg_seeds{0};

  ForwardSampleFn stub = [&](const tnd::BatchAssembler::AssembledBatch& b,
      const ServerSamplingParams&, const std::vector<std::vector<int32_t>>*,
      const RowSampling* rs, uint64_t* rid, int32_t* tok, bool* fin,
      int32_t*, int32_t*, int32_t*) -> int32_t {
    if (b.num_reqs > 0) {
      steps.fetch_add(1);
      if (rs == nullptr) {
        null_arrays.fetch_add(1);
      } else {
        for (int i = 0; i < b.num_reqs; ++i) {
          rows_seen.fetch_add(1);
          if (rs->seeds[i] >= 0) nonneg_seeds.fetch_add(1);
        }
      }
    }
    for (int i = 0; i < b.num_reqs; ++i) {
      rid[i] = b.req_ids[i]; tok[i] = 5; fin[i] = false; }
    return b.num_reqs;
  };
  ServeConfig cfg; cfg.num_blocks = 256; cfg.max_num_seqs = 8; cfg.max_num_tokens = 4096;
  ServeLoop loop(cfg, stub, xdecode());
  loop.open_for_test();
  for (int i = 0; i < 2; ++i) {
    auto s = std::make_shared<CollectingSink>();
    ServerSamplingParams sp; sp.max_new_tokens = 4;   // seed stays -1 everywhere
    loop.submit({1, 2, 3}, sp, s);
  }
  loop.run_until_drained_for_test(/*max_steps=*/16);

  EXPECT_GT(steps.load(), 0);
  EXPECT_EQ(null_arrays.load(), 0)
      << "an all-unseeded step sent nullptr; Python reads that as the in-process "
         "engine and falls back to the cohort scalar";
  EXPECT_GT(rows_seen.load(), 0);
  EXPECT_EQ(nonneg_seeds.load(), 0) << "an unseeded row carried a seed";
}

// The pad-row rule, asserted on the predicate the fill uses. A convoy pad row
// has no ReqState, so `states_` always misses it; handing it the cohort's seed
// would make every pad row read as seeded, and a batch whose rows are ALL
// seeded loses the mask that keeps genuinely unseeded rows independent.
// Reaching a real pad row needs a convoy attached, so what is pinned here is the
// classification the fill branches on -- and it is pinned in both directions.
TEST(ServeLoop, PadSentinelsAreDistinguishableFromRealRequestIds) {
  const int32_t max_rows = 8;
  const uint64_t sentinel = tnd::BatchAssembler::kPadReqIdSentinel;
  for (int32_t row = 0; row < max_rows; ++row) {
    EXPECT_TRUE(tnd::BatchAssembler::is_pad_req_id(
        sentinel - static_cast<uint64_t>(row), max_rows))
        << "pad row " << row << " was not recognised, so it would take the "
           "cohort's seed";
  }
  // The serve driver hands out sequential ids from 1. None of them may be
  // mistaken for a pad row, or a real request's missing state would be
  // swallowed instead of aborting.
  for (uint64_t rid = 1; rid <= 4096; ++rid)
    EXPECT_FALSE(tnd::BatchAssembler::is_pad_req_id(rid, max_rows)) << "rid " << rid;
}

// ---------------------------------------------------------------------------
// Async serve loop (TND_ASYNC_SCHED=1, ServeLoop::step_once_async). Step k+1 is
// launched before step k is collected and folded.
//
// The scripted model makes each sampled token a pure function of (request id,
// absolute sequence length after the step), the row's seq_lens entry. That is
// the same in both loop modes however the steps are batched or chunked, so the
// text every request receives must be IDENTICAL between the synchronous and
// the async loop. A difference is a wrong token, an extra token after EOS (the
// async loop learns of EOS one step late), or a garbage token from an
// intermediate prefill chunk (the async fold must skip those rows).
// ---------------------------------------------------------------------------
namespace {

struct ScriptedModel {
  std::map<uint64_t, int32_t> eos_at_len;  // finish with EOS at this seq_len
  static int32_t tok(uint64_t rid, int32_t seq_len) {
    return 1 + static_cast<int32_t>((rid * 7 + static_cast<uint64_t>(seq_len) * 3) % 20);
  }
  void run(const tnd::BatchAssembler::AssembledBatch& b, uint64_t* rid,
           int32_t* tok_out, bool* fin) const {
    for (int i = 0; i < b.num_reqs; ++i) {
      rid[i] = b.req_ids[i];
      tok_out[i] = tok(b.req_ids[i], b.seq_lens[i]);
      auto it = eos_at_len.find(b.req_ids[i]);
      fin[i] = (it != eos_at_len.end() && b.seq_lens[i] == it->second);
    }
  }
};

DecodeFn letter_decode() {
  return [](const std::vector<int32_t>& ids) {
    std::string s;
    for (int32_t id : ids) s += static_cast<char>('a' + id % 26);
    return s;
  };
}

struct Submission {
  std::vector<int32_t> prompt;
  int max_new = 0;
  std::vector<std::string> stops;
};

std::vector<Submission> async_workload() {
  std::vector<Submission> w;
  for (int r = 0; r < 6; ++r) {
    Submission s;
    s.prompt = {1, 2, 3, static_cast<int32_t>(r + 4)};
    s.max_new = 5 + r;
    w.push_back(s);
  }
  // A long prompt: with max_num_tokens = 16 it prefills in several chunks.
  Submission longp;
  for (int i = 0; i < 40; ++i) longp.prompt.push_back(1 + i % 11);
  longp.max_new = 6;
  w.push_back(longp);
  // A stop string. Whether and where it hits is fixed by the script.
  Submission stop;
  stop.prompt = {5, 6, 7};
  stop.max_new = 12;
  stop.stops = {"k"};
  w.push_back(stop);
  return w;
}

struct RunResult {
  std::vector<std::string> text;
  std::vector<std::string> reason;
  std::vector<bool> done;
};

RunResult run_workload(bool async, int* launches_with_inflight = nullptr,
                       int* distinct_token_buffers = nullptr, int early = 0,
                       int* early_hits = nullptr,
                       std::vector<std::pair<bool, bool>>* early_log = nullptr,
                       int max_num_seqs = 8) {
  // early: 0 no early collect; 1 enabled, and the launcher calls collect_early();
  // 2 the launcher calls it but the loop never enabled it.
  // early_log: one entry per launch with prompt rows: (the step launched before
  // it carried prompt rows, collect_early() collected from inside this launch).
  ScriptedModel model;
  model.eos_at_len[2] = 4 + 3;  // request 2: EOS on its 3rd generated token
  model.eos_at_len[5] = 4 + 2;  // request 5: EOS on its 2nd

  ForwardSampleFn sync_fwd = [&](const tnd::BatchAssembler::AssembledBatch& b,
      const ServerSamplingParams&, const std::vector<std::vector<int32_t>>*,
      const RowSampling*, uint64_t* rid, int32_t* tok, bool* fin,
      int32_t*, int32_t*, int32_t*) -> int32_t {
    model.run(b, rid, tok, fin);
    return b.num_reqs;
  };
  ServeConfig cfg;
  cfg.num_blocks = 256; cfg.max_num_seqs = max_num_seqs; cfg.max_num_tokens = 16;
  // 8 blocks (128 tokens) per sequence: the longest submission is 46 tokens. The queue cap
  // (queue_cap_sessions: max(max_num_seqs, num_blocks / max_blocks_per_seq) = 32) then admits
  // the whole workload at once even with 2 seats; at the default 256 blocks per sequence it was
  // max(2, 1) = 2, and 6 of the 8 submissions were refused.
  cfg.max_blocks_per_seq = 8;
  ServeLoop loop(cfg, sync_fwd, letter_decode());
  loop.open_for_test();
  EXPECT_GE(loop.queue_cap(), static_cast<int64_t>(async_workload().size()))
      << "the queue cap would refuse a submission this workload makes";
  bool prev_prompt = false; // the step launched before this one carried prompt rows

  struct Pending { std::vector<uint64_t> rid; std::vector<int32_t> tok; std::vector<bool> fin; };
  std::map<int32_t, Pending> pending;
  std::set<const int32_t*> buffers;
  if (async) {
    AsyncForwardFns fns;
    fns.launch = [&](const tnd::BatchAssembler::AssembledBatch& b,
                     const ServerSamplingParams&, const RowSampling*, int32_t slot) {
      Pending p;
      p.rid.resize(b.num_reqs); p.tok.resize(b.num_reqs);
      std::unique_ptr<bool[]> fin(new bool[b.num_reqs]);
      model.run(b, p.rid.data(), p.tok.data(), fin.get());
      p.fin.assign(fin.get(), fin.get() + b.num_reqs);
      bool any_inflight = false;
      for (int i = 0; i < b.num_reqs; ++i) any_inflight |= b.row_token_in_flight[i] != 0;
      if (any_inflight && launches_with_inflight) ++*launches_with_inflight;
      buffers.insert(b.token_ids);
      pending[slot] = std::move(p);
      // early collect: the launcher collects the step in flight from inside
      // every launch, after it has queued this one (python/tnd/step_hooks.py)
      const bool got = early != 0 && loop.collect_early();
      if (got && early_hits) ++*early_hits;
      if (early_log && b.num_prefills > 0) early_log->push_back({prev_prompt, got});
      prev_prompt = b.num_prefills > 0;
    };
    fns.collect = [&](int32_t slot, uint64_t* rid, int32_t* tok, bool* fin) -> int32_t {
      Pending p = std::move(pending.at(slot));
      pending.erase(slot);
      for (size_t i = 0; i < p.rid.size(); ++i) {
        rid[i] = p.rid[i]; tok[i] = p.tok[i]; fin[i] = p.fin[i];
      }
      return static_cast<int32_t>(p.rid.size());
    };
    EXPECT_TRUE(loop.set_async_forward(std::move(fns)));
    EXPECT_TRUE(loop.async_active());
    if (early == 1) loop.enable_early_collect();
  }

  std::vector<std::shared_ptr<CollectingSink>> sinks;
  for (const Submission& s : async_workload()) {
    auto sink = std::make_shared<CollectingSink>();
    ServerSamplingParams sp; sp.max_new_tokens = s.max_new;
    loop.submit(s.prompt, sp, s.stops, sink);
    sinks.push_back(sink);
  }
  loop.run_until_drained_for_test(/*max_steps=*/400);

  RunResult r;
  for (auto& s : sinks) {
    std::string t;
    for (auto& d : s->deltas) t += d;
    r.text.push_back(t);
    r.reason.push_back(s->finish_reason);
    r.done.push_back(s->done);
  }
  if (distinct_token_buffers) *distinct_token_buffers = static_cast<int>(buffers.size());
  return r;
}

} // namespace

TEST(ServeLoopAsync, EveryRequestGetsTheSameTextAsTheSynchronousLoop) {
  const RunResult sync = run_workload(false);
  int inflight_launches = 0, buffers = 0;
  const RunResult async = run_workload(true, &inflight_launches, &buffers);
  ASSERT_EQ(sync.text.size(), async.text.size());
  for (size_t i = 0; i < sync.text.size(); ++i) {
    EXPECT_TRUE(sync.done[i]) << "sync request " << i << " never finished";
    EXPECT_TRUE(async.done[i]) << "async request " << i << " never finished";
    EXPECT_EQ(async.text[i], sync.text[i]) << "request " << i << " text differs";
    EXPECT_EQ(async.reason[i], sync.reason[i]) << "request " << i << " finish reason differs";
  }
  // The async loop really ran ahead: some launched steps carried rows whose
  // input token was still in flight, and it alternated two batch buffers.
  EXPECT_GT(inflight_launches, 0);
  EXPECT_EQ(buffers, 2);
}

// Prompt launch: a prompt step is launched without collecting
// the step in flight first, and its launch collects that step from inside
// (ServeLoop::collect_early). Every request's text and finish reason equal the
// synchronous loop's, and the early path really ran.
TEST(ServeLoopAsync, EarlyCollectInsideAPromptLaunchKeepsEveryText) {
  const RunResult sync = run_workload(false);
  int early_hits = 0;
  const RunResult early = run_workload(true, nullptr, nullptr, /*early=*/1, &early_hits);
  ASSERT_EQ(sync.text.size(), early.text.size());
  for (size_t i = 0; i < sync.text.size(); ++i) {
    EXPECT_TRUE(early.done[i]) << "request " << i << " never finished";
    EXPECT_EQ(early.text[i], sync.text[i]) << "request " << i << " text differs";
    EXPECT_EQ(early.reason[i], sync.reason[i]) << "request " << i << " finish reason differs";
  }
  EXPECT_GT(early_hits, 0) << "no prompt step collected its predecessor early";
}

// Early collect only behind a prompt step (2026-11-24, 4x B300 replicas): a prompt
// step launched while a DECODE step is in flight collects it first, as without
// early collect, because a decode step's GPU work (10-20 ms) ends before the
// launcher's collect point and its tokens would wait (1x B200 c32 -12.2 %).
// Behind a prompt step it collects early.
// Two running requests at a time, so later prompts follow decode steps.
TEST(ServeLoopAsync, EarlyCollectRunsOnlyBehindAPromptStep) {
  const RunResult sync = run_workload(false, nullptr, nullptr, 0, nullptr, nullptr, 2);
  std::vector<std::pair<bool, bool>> log;
  int early_hits = 0;
  const RunResult early = run_workload(true, nullptr, nullptr, /*early=*/1, &early_hits, &log, 2);
  int behind_decode = 0, behind_prompt_early = 0;
  for (const auto& [prev_prompt, got] : log) {
    if (!prev_prompt) {
      ++behind_decode;
      EXPECT_FALSE(got) << "a prompt step collected a decode step in flight early";
    } else if (got) {
      ++behind_prompt_early;
    }
  }
  EXPECT_GT(behind_decode, 0) << "the workload never put a prompt step behind a decode step";
  EXPECT_GT(behind_prompt_early, 0) << "no prompt step collected a prompt step early";
  ASSERT_EQ(sync.text.size(), early.text.size());
  for (size_t i = 0; i < sync.text.size(); ++i) {
    EXPECT_TRUE(early.done[i]) << "request " << i << " never finished";
    EXPECT_EQ(early.text[i], sync.text[i]) << "request " << i << " text differs";
    EXPECT_EQ(early.reason[i], sync.reason[i]) << "request " << i;
  }
}

// The boundary: outside a launch, or with the switch off, collect_early collects
// nothing, so a launcher may call it unconditionally.
TEST(ServeLoopAsync, CollectEarlyOutsideAPromptLaunchIsANoOp) {
  ServeConfig cfg;
  cfg.num_blocks = 64; cfg.max_num_seqs = 4; cfg.max_num_tokens = 16;
  ForwardSampleFn unused = [](const tnd::BatchAssembler::AssembledBatch&,
      const ServerSamplingParams&, const std::vector<std::vector<int32_t>>*,
      const RowSampling*, uint64_t*, int32_t*, bool*, int32_t*, int32_t*, int32_t*) -> int32_t {
    return 0;
  };
  ServeLoop loop(cfg, unused, letter_decode());
  EXPECT_FALSE(loop.early_collect_enabled());
  EXPECT_FALSE(loop.collect_early());
  int early_hits = 0;
  const RunResult sync = run_workload(false);
  const RunResult off = run_workload(true, nullptr, nullptr, /*early=*/2, &early_hits);
  EXPECT_EQ(early_hits, 0);
  ASSERT_EQ(sync.text.size(), off.text.size());
  for (size_t i = 0; i < off.text.size(); ++i) {
    EXPECT_TRUE(off.done[i]);
    EXPECT_EQ(off.text[i], sync.text[i]) << "request " << i;
  }
}

TEST(ServeLoopAsync, AnAbortWhileAStepIsInFlightFinishesOnlyThatRequest) {
  ForwardSampleFn unused = [](const tnd::BatchAssembler::AssembledBatch&,
      const ServerSamplingParams&, const std::vector<std::vector<int32_t>>*,
      const RowSampling*, uint64_t*, int32_t*, bool*, int32_t*, int32_t*,
      int32_t*) -> int32_t {
    ADD_FAILURE() << "the synchronous forward ran in async mode";
    return 0;
  };
  ServeConfig cfg; cfg.num_blocks = 256; cfg.max_num_seqs = 8; cfg.max_num_tokens = 4096;
  ServeLoop loop(cfg, unused, letter_decode());
  loop.open_for_test();
  std::map<int32_t, std::vector<std::pair<uint64_t, int32_t>>> pending;
  AsyncForwardFns fns;
  fns.launch = [&](const tnd::BatchAssembler::AssembledBatch& b,
                   const ServerSamplingParams&, const RowSampling*, int32_t slot) {
    auto& v = pending[slot];
    v.clear();
    for (int i = 0; i < b.num_reqs; ++i)
      v.emplace_back(b.req_ids[i], ScriptedModel::tok(b.req_ids[i], b.seq_lens[i]));
  };
  fns.collect = [&](int32_t slot, uint64_t* rid, int32_t* tok, bool* fin) -> int32_t {
    auto v = pending.at(slot);
    for (size_t i = 0; i < v.size(); ++i) { rid[i] = v[i].first; tok[i] = v[i].second; fin[i] = false; }
    return static_cast<int32_t>(v.size());
  };
  ASSERT_TRUE(loop.set_async_forward(std::move(fns)));

  std::vector<std::shared_ptr<CollectingSink>> sinks;
  std::vector<uint64_t> ids;
  for (int i = 0; i < 3; ++i) {
    auto s = std::make_shared<CollectingSink>();
    ServerSamplingParams sp; sp.max_new_tokens = 20;
    ids.push_back(loop.submit({1, 2, 3}, sp, s).id);
    sinks.push_back(s);
  }
  loop.run_until_drained_for_test(/*max_steps=*/4);  // all decoding, a step in flight
  loop.request_abort(ids[1]);
  loop.run_until_drained_for_test(/*max_steps=*/200);

  EXPECT_TRUE(sinks[1]->done);
  EXPECT_LT(sinks[1]->completion_tokens, 20u) << "the abort did not stop the request";
  for (int i : {0, 2}) {
    EXPECT_TRUE(sinks[i]->done);
    EXPECT_EQ(sinks[i]->completion_tokens, 20u) << "request " << i << " was cut short";
  }
}

// The prefill ITL target (L2) needs a time for every step. The async loop sent
// none and switched the target off, so the per-step prompt budget was fixed on
// the one loop a served DeepSeek-V4 runs. It now times launch to collect.
TEST(ServeLoopAsync, StepTimesReachThePrefillBudgetModel) {
  ::setenv("TND_PREFILL_ITL_TARGET_MS", "100", 1);
  ::setenv("TND_PREFILL_CHUNK_BUCKETS", "16,32", 1);
  ForwardSampleFn unused = [](const tnd::BatchAssembler::AssembledBatch&,
      const ServerSamplingParams&, const std::vector<std::vector<int32_t>>*,
      const RowSampling*, uint64_t*, int32_t*, bool*, int32_t*, int32_t*,
      int32_t*) -> int32_t { return 0; };
  ServeConfig cfg; cfg.num_blocks = 256; cfg.max_num_seqs = 8; cfg.max_num_tokens = 4096;
  ServeLoop loop(cfg, unused, letter_decode());
  ::unsetenv("TND_PREFILL_ITL_TARGET_MS");
  ::unsetenv("TND_PREFILL_CHUNK_BUCKETS");
  loop.open_for_test();
  std::map<int32_t, std::vector<std::pair<uint64_t, int32_t>>> pending;
  AsyncForwardFns fns;
  fns.launch = [&](const tnd::BatchAssembler::AssembledBatch& b,
                   const ServerSamplingParams&, const RowSampling*, int32_t slot) {
    auto& v = pending[slot];
    v.clear();
    for (int i = 0; i < b.num_reqs; ++i)
      v.emplace_back(b.req_ids[i], ScriptedModel::tok(b.req_ids[i], b.seq_lens[i]));
  };
  fns.collect = [&](int32_t slot, uint64_t* rid, int32_t* tok, bool* fin) -> int32_t {
    auto v = pending.at(slot);
    for (size_t i = 0; i < v.size(); ++i) { rid[i] = v[i].first; tok[i] = v[i].second; fin[i] = false; }
    return static_cast<int32_t>(v.size());
  };
  ASSERT_TRUE(loop.set_async_forward(std::move(fns)));
  EXPECT_DOUBLE_EQ(loop.prefill_itl_target_ms(), 100.0)
      << "the async loop switched the target off";
  EXPECT_EQ(loop.prefill_step_samples(), 0);

  std::vector<std::shared_ptr<CollectingSink>> sinks;
  for (int i = 0; i < 3; ++i) {
    auto s = std::make_shared<CollectingSink>();
    ServerSamplingParams sp; sp.max_new_tokens = 12;
    std::vector<int32_t> prompt(40);
    for (int j = 0; j < 40; ++j) prompt[j] = 100 + 50 * i + j;
    loop.submit(prompt, sp, s);
    sinks.push_back(s);
  }
  loop.run_until_drained_for_test(/*max_steps=*/400);
  for (const auto& s : sinks) {
    EXPECT_TRUE(s->done);
    EXPECT_EQ(s->completion_tokens, 12u);
  }
  EXPECT_GE(loop.prefill_step_samples(), 12) << "one sample per collected step";
}

TEST(ServeLoopAsync, IsRefusedUnderSpeculativeDecoding) {
  ForwardSampleFn fwd = [](const tnd::BatchAssembler::AssembledBatch& b,
      const ServerSamplingParams&, const std::vector<std::vector<int32_t>>*,
      const RowSampling*, uint64_t*, int32_t*, bool*, int32_t*, int32_t*,
      int32_t*) -> int32_t { return b.num_reqs; };
  ServeConfig cfg; cfg.num_spec_tokens = 2;
  ServeLoop loop(cfg, fwd, letter_decode());
  AsyncForwardFns fns;
  fns.launch = [](const tnd::BatchAssembler::AssembledBatch&, const ServerSamplingParams&,
                  const RowSampling*, int32_t) {};
  fns.collect = [](int32_t, uint64_t*, int32_t*, bool*) -> int32_t { return 0; };
  EXPECT_FALSE(loop.set_async_forward(std::move(fns)));
  EXPECT_FALSE(loop.async_active());
}

// A closed-loop client sends its next request a few milliseconds after the last
// one's terminal. The synchronous loop is inside a forward by then and admits
// it into the next step. The async loop scheduled the next decode step
// microseconds after the terminal, so the new request waited behind one more
// step (ServeLoop::hold_for_resubmission). Here a "GPU step" is a 15 ms sleep in
// collect and the client resubmits 3 ms after the terminal: the new request
// must be in the first step launched after the collect that finished the old
// one. That collect runs after the next launch, so: last launch of the old
// request + 2. Without the hold it is + 3.
TEST(ServeLoopAsync, AResubmissionJoinsTheFirstStepAfterTheFinish) {
  ForwardSampleFn unused = [](const tnd::BatchAssembler::AssembledBatch&,
      const ServerSamplingParams&, const std::vector<std::vector<int32_t>>*,
      const RowSampling*, uint64_t*, int32_t*, bool*, int32_t*, int32_t*,
      int32_t*) -> int32_t {
    ADD_FAILURE() << "the synchronous forward ran in async mode";
    return 0;
  };
  ServeConfig cfg; cfg.num_blocks = 256; cfg.max_num_seqs = 8; cfg.max_num_tokens = 4096;
  ServeLoop loop(cfg, unused, letter_decode());
  loop.open_for_test();
  std::vector<std::vector<uint64_t>> launches;  // driver (= this) thread only
  std::map<int32_t, std::vector<std::pair<uint64_t, int32_t>>> pending;
  AsyncForwardFns fns;
  fns.launch = [&](const tnd::BatchAssembler::AssembledBatch& b,
                   const ServerSamplingParams&, const RowSampling*, int32_t slot) {
    auto& v = pending[slot];
    v.clear();
    launches.emplace_back();
    for (int i = 0; i < b.num_reqs; ++i) {
      v.emplace_back(b.req_ids[i], ScriptedModel::tok(b.req_ids[i], b.seq_lens[i]));
      launches.back().push_back(b.req_ids[i]);
    }
  };
  fns.collect = [&](int32_t slot, uint64_t* rid, int32_t* tok, bool* fin) -> int32_t {
    std::this_thread::sleep_for(std::chrono::milliseconds(15));  // the step's GPU time
    auto v = pending.at(slot);
    for (size_t i = 0; i < v.size(); ++i) { rid[i] = v[i].first; tok[i] = v[i].second; fin[i] = false; }
    return static_cast<int32_t>(v.size());
  };
  ASSERT_TRUE(loop.set_async_forward(std::move(fns)));

  ServerSamplingParams long_sp; long_sp.max_new_tokens = 24;  // keeps the loop busy
  auto busy = std::make_shared<CollectingSink>();
  loop.submit({1, 2, 3}, long_sp, busy);
  ServerSamplingParams sp; sp.max_new_tokens = 6;
  auto first = std::make_shared<CollectingSink>();
  const uint64_t first_id = loop.submit({4, 5, 6}, sp, first).id;
  auto next = std::make_shared<CollectingSink>();
  std::atomic<uint64_t> next_id{0};
  std::thread client([&] {
    first->wait_text();
    std::this_thread::sleep_for(std::chrono::milliseconds(3));  // round trip + tokenize
    next_id = loop.submit({7, 8, 9}, sp, next).id;
  });
  loop.run_until_drained_for_test(/*max_steps=*/200);
  client.join();
  loop.run_until_drained_for_test(/*max_steps=*/200);
  ASSERT_TRUE(next->done) << "the resubmitted request never ran";

  auto has = [&](size_t i, uint64_t id) {
    for (uint64_t r : launches[i]) if (r == id) return true;
    return false;
  };
  long last_first = -1, first_next = -1;
  for (size_t i = 0; i < launches.size(); ++i) {
    if (has(i, first_id)) last_first = static_cast<long>(i);
    if (first_next < 0 && has(i, next_id.load())) first_next = static_cast<long>(i);
  }
  ASSERT_GE(last_first, 0);
  EXPECT_EQ(first_next, last_first + 2)
      << "the resubmission waited behind an extra step launched after the finish";
  EXPECT_EQ(busy->completion_tokens, 24u);
  EXPECT_EQ(next->completion_tokens, 6u);
}

// plan-2026-11-09 M1a: on a speculative server the length cut belongs to the
// serve loop (before anything streams) and to the scheduler's fold. The stub
// plays the callback of a model that decides acceptance on the device: it
// returns the raw count, two tokens for every verify row (spec_k > 0), and no
// length cut. Each request must stream, count and retire at exactly its own
// max_new_tokens, whatever the step's first row asks for.
namespace {
ForwardSampleFn two_tokens_per_verify_row(int32_t eos_after_verify_rows = 0) {
  auto verify_rows = std::make_shared<int32_t>(0);
  return [verify_rows, eos_after_verify_rows](
             const tnd::BatchAssembler::AssembledBatch& b, const ServerSamplingParams&,
             const std::vector<std::vector<int32_t>>*, const RowSampling*, uint64_t* rid,
             int32_t* tok, bool* fin, int32_t* acc, int32_t* ids, int32_t* off) -> int32_t {
    int32_t w = 0;
    for (int i = 0; i < b.num_reqs; ++i) {
      rid[i] = b.req_ids[i];
      tok[i] = 5;
      fin[i] = false;
      int32_t cnt = 1;
      if (b.spec_k != nullptr && b.spec_k[i] > 0) {
        cnt = 2;
        // EOS on the first token of a pair: the callback cuts it to one.
        if (eos_after_verify_rows > 0 && ++*verify_rows == eos_after_verify_rows) {
          cnt = 1;
          fin[i] = true;
        }
      }
      acc[i] = cnt;
      off[i] = w;
      for (int32_t t = 0; t < cnt; ++t) ids[w++] = 5;
    }
    off[b.num_reqs] = w;
    return b.num_reqs;
  };
}

ServeConfig spec_config() {
  ServeConfig cfg;
  cfg.num_blocks = 256;
  cfg.max_num_seqs = 4;
  cfg.max_num_tokens = 4096;
  cfg.num_spec_tokens = 1;
  return cfg;
}
}  // namespace

TEST(ServeLoopSpec, EachRequestStopsAtItsOwnLimitInsideAPair) {
  ServeLoop loop(spec_config(), two_tokens_per_verify_row(), letter_decode());
  loop.open_for_test();
  auto first = std::make_shared<CollectingSink>();
  auto second = std::make_shared<CollectingSink>();
  ServerSamplingParams sp_first; sp_first.max_new_tokens = 6;    // 1 + 2 + 2 + (2 -> 1)
  ServerSamplingParams sp_second; sp_second.max_new_tokens = 4;  // 1 + 2 + (2 -> 1)
  loop.submit({1, 2, 3}, sp_first, first);
  loop.submit({4, 5, 6}, sp_second, second);
  loop.run_until_drained_for_test(/*max_steps=*/40);
  ASSERT_TRUE(first->done);
  ASSERT_TRUE(second->done);
  EXPECT_EQ(first->completion_tokens, 6u);
  EXPECT_EQ(second->completion_tokens, 4u);
  EXPECT_EQ(first->finish_reason, "length");
  EXPECT_EQ(second->finish_reason, "length");
  std::string text;
  for (const auto& d : second->deltas) text += d;
  EXPECT_EQ(text.size(), 4u) << "the cut token must not stream";
}

TEST(ServeLoopSpec, APairThatFitsIsStreamedWhole) {
  ServeLoop loop(spec_config(), two_tokens_per_verify_row(), letter_decode());
  loop.open_for_test();
  auto s = std::make_shared<CollectingSink>();
  ServerSamplingParams sp; sp.max_new_tokens = 5;                // 1 + 2 + 2
  loop.submit({1, 2, 3}, sp, s);
  loop.run_until_drained_for_test(/*max_steps=*/40);
  ASSERT_TRUE(s->done);
  EXPECT_EQ(s->completion_tokens, 5u);
}

TEST(ServeLoopSpec, AnEosCutFromTheCallbackEndsTheRequest) {
  ServeLoop loop(spec_config(), two_tokens_per_verify_row(/*eos_after_verify_rows=*/2),
                 letter_decode());
  loop.open_for_test();
  auto s = std::make_shared<CollectingSink>();
  ServerSamplingParams sp; sp.max_new_tokens = 64;
  sp.temperature = 0.0f;  // greedy: a request that drafts (D2)
  loop.submit({1, 2, 3}, sp, s);
  loop.run_until_drained_for_test(/*max_steps=*/40);
  ASSERT_TRUE(s->done);
  EXPECT_EQ(s->completion_tokens, 4u);                           // 1 + 2 + 1
  EXPECT_EQ(s->finish_reason, "stop");
}

// ===========================================================================
// Forward out-of-memory recovery (formerly tests/test_server_forward_oom.cpp)
// ===========================================================================
// A model forward that runs out of GPU memory fails or requeues only the rows
// of its own step; the server keeps serving.
//
// Scheduler level: after a failed step is undone, no block that step wrote is
// findable through the prefix hash, and an aborted request leaves the free
// count and the fit cap's running need where they were before it came.
//
// Serve-loop level, synchronous and async: a forward that raises
// ForwardOutOfMemory once is retried (the rows are requeued and re-prefill),
// every request gets the same text as an undisturbed run, and the counters say
// what happened. A request whose forward runs out of memory twice is failed
// with finish_reason "error"; the others finish.
#include <gtest/gtest.h>

#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "csrc/core/block_manager.h"
#include "csrc/core/prefix_hash_map.h"
#include "csrc/core/scheduler_core.h"
#include "csrc/server/serve_loop.h"

namespace {

using tnd::BlockManager;
using tnd::ModelOutput;
using tnd::SchedulerCore;
using namespace tnd::server;

// --------------------------------------------------------------------------
// Scheduler: the undo invariant.
// --------------------------------------------------------------------------
constexpr int32_t kBlocks = 64, kBs = 16, kMaxTok = 32, kSeqs = 8;

struct Sched {
  BlockManager bm{kBlocks, kBs, 256, /*enable_caching=*/true};
  SchedulerCore sc{bm, kMaxTok, kSeqs, kBs, /*enable_caching=*/true};
};

std::vector<int32_t> prompt(int n, int salt) {
  std::vector<int32_t> t(n);
  for (int i = 0; i < n; ++i) t[i] = 1 + (i * 7 + salt) % 97;
  return t;
}

// Hash chain of `toks`, as add_request computes it, to probe the prefix map.
int32_t cached_prefix_blocks(const BlockManager& bm, const std::vector<int32_t>& toks,
                             int32_t /*bs*/) {
  const int32_t nb = static_cast<int32_t>(toks.size()) / kBs;
  std::vector<uint64_t> lo(nb), hi(nb);
  tnd::BlockHasher h(kBs, 0, 0);
  h.append_tokens(toks.data(), static_cast<int32_t>(toks.size()), lo.data(), hi.data());
  return bm.find_longest_cache_hit(lo.data(), hi.data(), nb, nullptr);
}

TEST(ForwardOomUndo, AFailedChunkLeavesNoFindableBlockAndAbortRestoresTheAccounting) {
  Sched s;
  s.sc.set_overlap_mode(true);
  s.sc.set_fit_cap(true);
  const int32_t free0 = s.bm.num_free_blocks();
  const int64_t need0 = s.sc.running_need_blocks();
  const auto toks = prompt(96, 3);  // 6 blocks, three 32-token chunks
  s.sc.add_request(1, toks.data(), static_cast<int32_t>(toks.size()), 8);

  // Chunk 1 runs and is folded (an intermediate chunk emits no token).
  const auto& r1 = s.sc.schedule();
  ASSERT_EQ(r1.num_scheduled, 1);
  ASSERT_EQ(r1.num_scheduled_tokens[0], 32);
  s.sc.commit_scheduled();
  EXPECT_EQ(cached_prefix_blocks(s.bm, toks, kBs), 2);

  // Chunk 2 is scheduled: commit_scheduled registers blocks 2-3 before the
  // forward runs. Its forward fails.
  const auto& r2 = s.sc.schedule();
  ASSERT_EQ(r2.num_scheduled, 1);
  s.sc.commit_scheduled();
  ASSERT_EQ(cached_prefix_blocks(s.bm, toks, kBs), 4) << "the hazard: chunk 2's blocks are findable";
  const uint64_t id = 1;
  const int32_t n = r2.num_scheduled_tokens[0];
  const uint8_t abort_it = 0;
  s.sc.undo_failed_rows(&id, &n, &abort_it, 1);

  // Chunk 1's blocks are still valid and cached; chunk 2's are not findable.
  EXPECT_EQ(cached_prefix_blocks(s.bm, toks, kBs), 2);
  EXPECT_EQ(s.bm.num_free_blocks(), free0);
  EXPECT_EQ(s.sc.running_need_blocks(), need0);
  EXPECT_EQ(s.sc.num_running(), 0);
  EXPECT_EQ(s.sc.num_waiting(), 0);
}

TEST(ForwardOomUndo, ARequeuedRequestResumesFromItsValidPrefix) {
  Sched s;
  s.sc.set_overlap_mode(true);
  const auto toks = prompt(96, 5);
  s.sc.add_request(7, toks.data(), static_cast<int32_t>(toks.size()), 4);
  s.sc.schedule();
  s.sc.commit_scheduled();                     // chunk 1 (blocks 0-1)
  const auto& r2 = s.sc.schedule();
  s.sc.commit_scheduled();                     // chunk 2 (blocks 2-3), forward fails
  const uint64_t id = 7;
  const int32_t n = r2.num_scheduled_tokens[0];
  const uint8_t requeue = 1;
  s.sc.undo_failed_rows(&id, &n, &requeue, 1);
  EXPECT_EQ(s.sc.num_running(), 0);
  EXPECT_EQ(s.sc.num_waiting(), 1);
  // Re-admitted, it hits chunk 1's two blocks and recomputes chunk 2.
  const auto& r3 = s.sc.schedule();
  ASSERT_EQ(r3.num_scheduled, 1);
  EXPECT_EQ(r3.num_computed_tokens[0], 32);
  EXPECT_EQ(r3.num_scheduled_tokens[0], 32);
}

TEST(ForwardOomUndo, TheSynchronousFoldDoesNotAdvanceAnUndoneStep) {
  Sched s;  // overlap off: num_computed advances in update_from_output
  const auto toks = prompt(64, 9);
  s.sc.add_request(3, toks.data(), static_cast<int32_t>(toks.size()), 4);
  const auto& r1 = s.sc.schedule();
  const uint64_t id = 3;
  const int32_t n = r1.num_scheduled_tokens[0];
  const uint8_t requeue = 1;
  s.sc.undo_failed_rows(&id, &n, &requeue, 1);
  ModelOutput none{0, nullptr, nullptr, nullptr, nullptr};
  s.sc.update_from_output(none);
  EXPECT_EQ(cached_prefix_blocks(s.bm, toks, kBs), 0);
  const auto& r2 = s.sc.schedule();
  ASSERT_EQ(r2.num_scheduled, 1);
  EXPECT_EQ(r2.num_computed_tokens[0], 0);
}

TEST(ForwardOomUndo, TheOomCapBoundsThePromptRowsOfAStep) {
  Sched s;
  const auto toks = prompt(96, 1);
  s.sc.add_request(1, toks.data(), static_cast<int32_t>(toks.size()), 4);
  s.sc.set_oom_prefill_cap(16);
  const auto& r = s.sc.schedule();
  ASSERT_EQ(r.num_scheduled, 1);
  EXPECT_LE(r.num_scheduled_tokens[0], 16);
}

// --------------------------------------------------------------------------
// Serve loop.
// --------------------------------------------------------------------------
int32_t tok_of(uint64_t rid, int32_t seq_len) {
  return 1 + static_cast<int32_t>((rid * 7 + static_cast<uint64_t>(seq_len) * 3) % 20);
}

DecodeFn letters() {
  return [](const std::vector<int32_t>& ids) {
    std::string s;
    for (int32_t id : ids) s += static_cast<char>('a' + id % 26);
    return s;
  };
}

bool has_prefill(const tnd::BatchAssembler::AssembledBatch& b) { return b.num_prefills > 0; }

struct OomRun {
  std::vector<std::string> text, reason;
  std::vector<bool> done;
  uint64_t events = 0, requeued = 0, failed = 0;
};

// `fail_at`: forward calls (0-based) that raise ForwardOutOfMemory.
// `fail_rid`: when non-zero, EVERY call whose batch carries this request with a
// prompt row raises.
// `fail_above`: when > 0, every call whose batch carries more than this many prompt
// tokens raises (a step that fits only when it is cut smaller); the server then runs
// with 64 tokens a step.
int prompt_tokens_of(const tnd::BatchAssembler::AssembledBatch& b) {
  int t = 0;
  for (int i = 0; i < b.num_reqs; ++i) {
    const int n = b.query_start_loc[i + 1] - b.query_start_loc[i];
    if (n > 1) t += n;
  }
  return t;
}

OomRun run_loop(bool async, std::set<int> fail_at, uint64_t fail_rid = 0, bool decode_only = false,
                int fail_above = 0) {
  int calls = 0;
  auto should_fail = [&](const tnd::BatchAssembler::AssembledBatch& b) {
    const int c = calls++;
    if (fail_above > 0 && prompt_tokens_of(b) > fail_above) return true;
    if (fail_rid != 0 && has_prefill(b)) {
      for (int i = 0; i < b.num_reqs; ++i)
        if (b.req_ids[i] == fail_rid) return true;
    }
    if (!fail_at.count(c)) return false;
    if (decode_only && has_prefill(b)) { fail_at.insert(c + 1); return false; }
    return true;
  };
  ForwardSampleFn sync_fwd = [&](const tnd::BatchAssembler::AssembledBatch& b,
      const ServerSamplingParams&, const std::vector<std::vector<int32_t>>*,
      const RowSampling*, uint64_t* rid, int32_t* tok, bool* fin,
      int32_t*, int32_t*, int32_t*) -> int32_t {
    if (should_fail(b)) throw ForwardOutOfMemory("CUDA out of memory. Tried to allocate 512.00 MiB");
    for (int i = 0; i < b.num_reqs; ++i) {
      rid[i] = b.req_ids[i]; tok[i] = tok_of(b.req_ids[i], b.seq_lens[i]); fin[i] = false;
    }
    return b.num_reqs;
  };
  ServeConfig cfg;
  cfg.num_blocks = 256; cfg.max_num_seqs = 8; cfg.max_num_tokens = fail_above > 0 ? 64 : 16;
  if (fail_above > 0) cfg.block_size = 4;   // the floor a step is cut to
  ServeLoop loop(cfg, sync_fwd, letters());
  loop.open_for_test();
  std::map<int32_t, std::vector<std::pair<uint64_t, int32_t>>> pending;
  if (async) {
    AsyncForwardFns fns;
    fns.launch = [&](const tnd::BatchAssembler::AssembledBatch& b,
                     const ServerSamplingParams&, const RowSampling*, int32_t slot) {
      if (should_fail(b)) throw ForwardOutOfMemory("CUDA out of memory (async)");
      auto& v = pending[slot];
      v.clear();
      for (int i = 0; i < b.num_reqs; ++i)
        v.emplace_back(b.req_ids[i], tok_of(b.req_ids[i], b.seq_lens[i]));
    };
    fns.collect = [&](int32_t slot, uint64_t* rid, int32_t* tok, bool* fin) -> int32_t {
      auto v = pending.at(slot);
      pending.erase(slot);
      for (size_t i = 0; i < v.size(); ++i) { rid[i] = v[i].first; tok[i] = v[i].second; fin[i] = false; }
      return static_cast<int32_t>(v.size());
    };
    EXPECT_TRUE(loop.set_async_forward(std::move(fns)));
  }
  std::vector<std::shared_ptr<CollectingSink>> sinks;
  for (int r = 0; r < 4; ++r) {
    auto sink = std::make_shared<CollectingSink>();
    ServerSamplingParams sp; sp.max_new_tokens = 6 + r;
    std::vector<int32_t> p;
    for (int i = 0; i < 20 + 9 * r; ++i) p.push_back(1 + (i * 5 + r) % 13);
    loop.submit(p, sp, sink);
    sinks.push_back(sink);
  }
  loop.run_until_drained_for_test(/*max_steps=*/400);
  // The server is still serving: a request submitted after the failures runs.
  auto late = std::make_shared<CollectingSink>();
  ServerSamplingParams sp; sp.max_new_tokens = 3;
  loop.submit({4, 5, 6, 7}, sp, late);
  sinks.push_back(late);
  loop.run_until_drained_for_test(/*max_steps=*/100);
  OomRun out;
  for (auto& s : sinks) {
    std::string t;
    for (auto& d : s->deltas) t += d;
    out.text.push_back(t);
    out.reason.push_back(s->finish_reason);
    out.done.push_back(s->done);
  }
  out.events = loop.forward_oom_events();
  out.requeued = loop.forward_oom_requeued_rows();
  out.failed = loop.forward_oom_failed_rows();
  EXPECT_FALSE(loop.fatal()) << "an out-of-memory stopped the server";
  return out;
}

void expect_same(const OomRun& ref, const OomRun& got) {
  ASSERT_EQ(ref.text.size(), got.text.size());
  for (size_t i = 0; i < ref.text.size(); ++i) {
    EXPECT_TRUE(got.done[i]) << "request " << i << " never finished";
    EXPECT_EQ(got.text[i], ref.text[i]) << "request " << i << " text differs";
    EXPECT_EQ(got.reason[i], ref.reason[i]) << "request " << i;
  }
}

TEST(ForwardOomServe, SyncAPromptStepOomIsRetriedAndEveryTextMatches) {
  const OomRun ref = run_loop(false, {});
  const OomRun got = run_loop(false, {1});  // the second forward: a prompt step
  expect_same(ref, got);
  EXPECT_EQ(got.events, 1u);
  EXPECT_GE(got.requeued, 1u);
  EXPECT_EQ(got.failed, 0u);
}

TEST(ForwardOomServe, AsyncAPromptStepOomIsRetriedAndEveryTextMatches) {
  const OomRun ref = run_loop(false, {});
  const OomRun got = run_loop(true, {1});
  expect_same(ref, got);
  EXPECT_EQ(got.events, 1u);
  EXPECT_EQ(got.failed, 0u);
}

TEST(ForwardOomServe, AsyncADecodeStepOomWithAStepInFlightIsRetried) {
  const OomRun ref = run_loop(false, {});
  // The first decode-only step at or after call 8: the async loop launched it
  // with the previous step still in flight.
  const OomRun got = run_loop(true, {8}, 0, /*decode_only=*/true);
  expect_same(ref, got);
  EXPECT_EQ(got.events, 1u);
  EXPECT_EQ(got.failed, 0u);
}

TEST(ForwardOomServe, AtomicPrefillAWholePromptThatNeverFitsFailsInsteadOfLooping) {
  // Under atomic prefill a lone prompt row is exempt from every prompt cap, so it
  // cannot shrink. Request id 3 runs out of memory on every prompt step: it must
  // fail after its one retry, not be requeued "smaller" forever.
  // fail_above=1000 never fails a step by size; it selects the config whose step
  // budget (64 tokens, block 4) admits a 38-token prompt whole under atomic prefill.
  setenv("TND_ATOMIC_PREFILL", "1", 1);
  const OomRun got = run_loop(false, {}, /*fail_rid=*/3, /*decode_only=*/false, /*fail_above=*/1000);
  unsetenv("TND_ATOMIC_PREFILL");
  EXPECT_TRUE(got.done[2]) << "the prompt that never fits must finish";
  EXPECT_EQ(got.reason[2], "error");
  EXPECT_LT(got.events, 40u) << "out-of-memory steps must stay bounded";
}

TEST(ForwardOomServe, ASecondOomFailsThatRequestAndTheServerGoesOn) {
  for (bool async : {false, true}) {
    const OomRun ref = run_loop(false, {});
    // Request id 3 (the third submitted) runs out of memory on every prompt
    // step. Its second failed step fails it; a batch-mate that shared both
    // failed steps fails with it (the rule is per row, not per culprit).
    const OomRun got = run_loop(async, {}, /*fail_rid=*/3);
    EXPECT_GE(got.events, 2u) << "async=" << async;
    EXPECT_GE(got.failed, 1u) << "async=" << async;
    EXPECT_EQ(got.reason[2], "error") << "async=" << async;
    for (size_t i = 0; i < ref.text.size(); ++i) {
      EXPECT_TRUE(got.done[i]) << "request " << i;
      if (got.reason[i] != "error")
        EXPECT_EQ(got.text[i], ref.text[i]) << "request " << i << " async=" << async;
    }
    // The request submitted after the failures was served in full.
    EXPECT_EQ(got.text.back(), ref.text.back()) << "async=" << async;
    EXPECT_NE(got.reason.back(), "error");
  }
}

TEST(ForwardOomServe, AStepThatFitsOnlyWhenCutSmallerIsHalvedUntilItFitsAndNoRequestFails) {
  // Every step with more than 8 prompt tokens runs out of memory. The server starts
  // with 64 tokens a step: 64 -> 32 -> 16 -> 8 takes three failed steps on the same
  // rows. The old rule failed a request on its second; none may fail now.
  for (bool async : {false, true}) {
    const OomRun ref = run_loop(async, {}, 0, false, /*fail_above=*/1 << 20);   // same config, never fails
    const OomRun got = run_loop(async, {}, 0, false, /*fail_above=*/8);
    EXPECT_GE(got.events, 3u) << "async=" << async;
    EXPECT_EQ(got.failed, 0u) << "async=" << async;
    expect_same(ref, got);
  }
}

}  // namespace
namespace {
TEST(ForwardOomServe, SyncADecodeStepOomIsRetried) {
  const OomRun ref = run_loop(false, {});
  const OomRun got = run_loop(false, {8}, 0, /*decode_only=*/true);
  expect_same(ref, got);
  EXPECT_EQ(got.events, 1u);
  EXPECT_EQ(got.failed, 0u);
}
}  // namespace

// --------------------------------------------------------------------------
// Depth caps: a
// forward runs out of memory whenever its prompt rows exceed `limit` and one
// of its prompt chunks starts at `depth` tokens or deeper (the 2x B300 failure
// of 2026-11-17: the same chunk at the same depth, again and again).
// --------------------------------------------------------------------------
namespace {

struct DepthRun {
  std::vector<std::string> text;
  std::vector<bool> done;
  uint64_t events = 0, failed = 0;
  std::vector<tnd::SchedulerCore::PrefillDepthCap> caps;
};

// Deepest start context of a prompt chunk in `b` (seq_len - chunk length).
int deepest_prompt_start(const tnd::BatchAssembler::AssembledBatch& b) {
  int d = -1;
  for (int i = 0; i < b.num_reqs; ++i) {
    const int n = b.query_start_loc[i + 1] - b.query_start_loc[i];
    if (n > 1) d = std::max(d, b.seq_lens[i] - n);
  }
  return d;
}

// Requests arrive one at a time (each runs to the end before the next), so a
// long run sees many deep prompt chunks spread over many steps. `limit` <= 0:
// the forward never fails. `fit`: the fit fraction each failure carries.
// `max_fail`: stop failing after this many failures (0 = no limit).
DepthRun run_depth(bool async, int depth, int limit, double fit, int requests,
                   int max_fail = 0) {
  int fails = 0;
  auto should_fail = [&](const tnd::BatchAssembler::AssembledBatch& b) {
    if (limit <= 0 || (max_fail > 0 && fails >= max_fail)) return false;
    if (prompt_tokens_of(b) > limit && deepest_prompt_start(b) >= depth) {
      ++fails;
      return true;
    }
    return false;
  };
  ForwardSampleFn sync_fwd = [&](const tnd::BatchAssembler::AssembledBatch& b,
      const ServerSamplingParams&, const std::vector<std::vector<int32_t>>*,
      const RowSampling*, uint64_t* rid, int32_t* tok, bool* fin,
      int32_t*, int32_t*, int32_t*) -> int32_t {
    if (should_fail(b)) throw ForwardOutOfMemory("CUDA out of memory (depth)", fit);
    for (int i = 0; i < b.num_reqs; ++i) {
      rid[i] = b.req_ids[i]; tok[i] = tok_of(b.req_ids[i], b.seq_lens[i]); fin[i] = false;
    }
    return b.num_reqs;
  };
  ServeConfig cfg;
  cfg.num_blocks = 512; cfg.block_size = 4; cfg.max_num_seqs = 8; cfg.max_num_tokens = 64;
  ServeLoop loop(cfg, sync_fwd, letters());
  loop.open_for_test();
  std::map<int32_t, std::vector<std::pair<uint64_t, int32_t>>> pending;
  if (async) {
    AsyncForwardFns fns;
    fns.launch = [&](const tnd::BatchAssembler::AssembledBatch& b,
                     const ServerSamplingParams&, const RowSampling*, int32_t slot) {
      if (should_fail(b)) throw ForwardOutOfMemory("CUDA out of memory (depth, async)", fit);
      auto& v = pending[slot];
      v.clear();
      for (int i = 0; i < b.num_reqs; ++i)
        v.emplace_back(b.req_ids[i], tok_of(b.req_ids[i], b.seq_lens[i]));
    };
    fns.collect = [&](int32_t slot, uint64_t* rid, int32_t* tok, bool* fin) -> int32_t {
      auto v = pending.at(slot);
      pending.erase(slot);
      for (size_t i = 0; i < v.size(); ++i) { rid[i] = v[i].first; tok[i] = v[i].second; fin[i] = false; }
      return static_cast<int32_t>(v.size());
    };
    EXPECT_TRUE(loop.set_async_forward(std::move(fns)));
  }
  DepthRun out;
  for (int r = 0; r < requests; ++r) {
    auto sink = std::make_shared<CollectingSink>();
    ServerSamplingParams sp; sp.max_new_tokens = 120;
    std::vector<int32_t> p;
    for (int i = 0; i < 400; ++i) p.push_back(1 + (i * 5 + r * 11) % 23);
    loop.submit(p, sp, sink);
    loop.run_until_drained_for_test(/*max_steps=*/2000);
    std::string t;
    for (auto& d : sink->deltas) t += d;
    out.text.push_back(t);
    out.done.push_back(sink->done);
  }
  out.events = loop.forward_oom_events();
  out.failed = loop.forward_oom_failed_rows();
  out.caps = loop.prefill_depth_caps();
  EXPECT_FALSE(loop.fatal()) << "an out-of-memory stopped the server";
  return out;
}

struct EnvGuard {
  explicit EnvGuard(const char* v) {
    if (v) ::setenv("TND_OOM_DEPTH_CAP", v, 1); else ::unsetenv("TND_OOM_DEPTH_CAP");
  }
  ~EnvGuard() { ::unsetenv("TND_OOM_DEPTH_CAP"); }
};

TEST(DepthCapArithmetic, BucketFitAndRows) {
  EXPECT_EQ(depth_cap_bucket(0), 0);
  EXPECT_EQ(depth_cap_bucket(1), 1);
  EXPECT_EQ(depth_cap_bucket(155000), 131072);
  EXPECT_EQ(depth_cap_bucket(266186), 262144);
  EXPECT_EQ(depth_cap_bucket(262144), 262144);
  EXPECT_DOUBLE_EQ(depth_cap_fit(0.0), 0.5);
  EXPECT_DOUBLE_EQ(depth_cap_fit(0.8), 0.8);
  EXPECT_DOUBLE_EQ(depth_cap_fit(0.95), 0.5);
  EXPECT_EQ(depth_cap_rows(16384, 0.0, 128, 128), 8192);
  EXPECT_EQ(depth_cap_rows(16384, 0.878, 128, 128), 14336);
  EXPECT_EQ(depth_cap_rows(64, 0.8, 4, 4), 48);
  EXPECT_EQ(depth_cap_rows(6, 0.5, 4, 4), 4);   // never below the floor
}

TEST(ForwardOomServe, ADeepChunkThatDoesNotFitFailsOnlyUntilTheDepthCapLearnsIt) {
  // Chunks of 64 rows; past 128 tokens only 16 fit. The depth cap learns
  // 64 -> 32 -> 16 and keeps it: two failures in the whole run, however long.
  // The 256-step cap (TND_OOM_DEPTH_CAP=0) lifts and fails again, request
  // after request.
  for (bool async : {false, true}) {
    DepthRun ref, got, old;
    {
      EnvGuard g(nullptr);
      ref = run_depth(async, 128, /*limit=*/0, 0.0, 8);
      got = run_depth(async, 128, /*limit=*/16, 0.0, 8);
    }
    {
      EnvGuard g("0");
      old = run_depth(async, 128, /*limit=*/16, 0.0, 8);
    }
    EXPECT_EQ(got.events, 2u) << "async=" << async;
    EXPECT_EQ(got.failed, 0u) << "async=" << async;
    ASSERT_EQ(got.caps.size(), 1u) << "async=" << async;
    EXPECT_EQ(got.caps[0].ctx_from, 128) << "async=" << async;
    EXPECT_EQ(got.caps[0].rows, 16) << "async=" << async;
    for (size_t i = 0; i < ref.text.size(); ++i) {
      EXPECT_TRUE(got.done[i]) << "request " << i << " async=" << async;
      EXPECT_EQ(got.text[i], ref.text[i]) << "request " << i << " async=" << async;
      EXPECT_TRUE(old.done[i]) << "request " << i << " async=" << async;
    }
    EXPECT_GE(old.events, 6u) << "async=" << async
                              << ": the 256-step cap should fail again once it lifts";
    EXPECT_TRUE(old.caps.empty()) << "async=" << async;
  }
}

TEST(ForwardOomServe, ARequestThatFitsAtNoSizeLeavesNoDepthCapBehind) {
  // Past 128 tokens the forward fails at ANY prompt size (limit 1: every
  // chunk of two rows or more). Each request teaches 64 -> 32 -> ... -> one
  // block on its way down, then fails. Those caps must not outlive it: a cap
  // of one block per step at that depth would stay until restart.
  for (bool async : {false, true}) {
    EnvGuard g(nullptr);
    const DepthRun got = run_depth(async, 128, /*limit=*/1, 0.0, 3);
    EXPECT_GT(got.failed, 0u) << "async=" << async;
    EXPECT_GT(got.events, got.failed) << "async=" << async << ": it was halved before it failed";
    EXPECT_TRUE(got.caps.empty()) << "async=" << async << ": " << got.caps.size()
                                  << " cap(s) left by requests that fit at no size";
  }
}

TEST(ForwardOomServe, AMeasuredFitFractionLeavesALargerCapThanTheDefault) {
  EnvGuard g(nullptr);
  // One failure of a 64-row chunk at 128 tokens or deeper.
  const DepthRun half = run_depth(false, 128, 16, 0.0, 1, /*max_fail=*/1);
  const DepthRun measured = run_depth(false, 128, 16, 0.8, 1, /*max_fail=*/1);
  ASSERT_EQ(half.caps.size(), 1u);
  ASSERT_EQ(measured.caps.size(), 1u);
  EXPECT_EQ(half.caps[0].rows, 32);       // 64 x 0.5
  EXPECT_EQ(measured.caps[0].rows, 48);   // 64 x 0.8 = 51.2, down to a block multiple
  EXPECT_GT(measured.caps[0].rows, half.caps[0].rows);
}

// --------------------------------------------------------------------------
// Under the EP convoy. A rank whose forward runs out of memory and still issued every
// exchange the step owed (tnd.serve's drain: ForwardOutOfMemory.lockstep_kept)
// undoes only its own rows; the peers finished the step. Without the flag the
// group stops, as before. The convoy runs over TCP loopback: one rank with
// TND_EP_WORLD1=1, or two ranks on two threads.
// --------------------------------------------------------------------------
int32_t loopback_port() {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = 0;
  if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
    ::close(fd);
    return -1;
  }
  socklen_t len = sizeof(addr);
  ::getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &len);
  const int32_t port = ntohs(addr.sin_port);
  ::close(fd);
  return port;
}

// The environment that attaches the convoy, restored when the run ends.
struct ConvoyEnv {
  explicit ConvoyEnv(int world) {
    const std::string w = std::to_string(world), p = std::to_string(loopback_port());
    ::setenv("TND_EP_WORLD_SIZE", w.c_str(), 1);
    if (world == 1) ::setenv("TND_EP_WORLD1", "1", 1);
    ::setenv("TND_EP_RANK", "0", 1);
    ::setenv("TND_EP_CONVOY_PORT", p.c_str(), 1);
    ::setenv("TND_EP_CONVOY_TIMEOUT_MS", "10000", 1);
  }
  ~ConvoyEnv() {
    for (const char* n : {"TND_EP_WORLD_SIZE", "TND_EP_WORLD1", "TND_EP_RANK",
                          "TND_EP_CONVOY_PORT", "TND_EP_CONVOY_TIMEOUT_MS"})
      ::unsetenv(n);
  }
};

constexpr int32_t kConvoySeqs = 8;

int real_rows_of(const tnd::BatchAssembler::AssembledBatch& b) {
  int n = 0;
  for (int i = 0; i < b.num_reqs; ++i)
    if (!tnd::BatchAssembler::is_pad_req_id(b.req_ids[i], kConvoySeqs)) ++n;
  return n;
}

bool has_real_prompt_row(const tnd::BatchAssembler::AssembledBatch& b) {
  for (int i = 0; i < b.num_reqs; ++i) {
    if (tnd::BatchAssembler::is_pad_req_id(b.req_ids[i], kConvoySeqs)) continue;
    if (b.query_start_loc[i + 1] - b.query_start_loc[i] > 1) return true;
  }
  return false;
}

// Which forward calls of which rank raise.
struct ConvoyFault {
  int rank = -1;              // the failing rank; -1: none
  int at = -1;                // its first failing call (0-based)
  bool kept = true;           // the raised error's lockstep_kept
  bool all_pad = false;       // fail the first call at or after `at` that has no real row
  uint64_t decode_rid = 0;    // fail every call with no real prompt row that carries this request
};

struct ConvoyRankRun {
  std::vector<std::string> text, reason;
  std::vector<bool> done;
  uint64_t events = 0, requeued = 0, failed = 0;
  bool fatal = false;
  int forwards = 0;           // forward calls, the failed ones included
};

// Rank r serves `reqs[r]` requests (prompts and lengths differ per rank), then
// one late request after the first drain, to show the rank still serves.
std::vector<ConvoyRankRun> run_convoy(int world, bool async, const ConvoyFault& f,
                                      std::vector<int> reqs, int max_steps = 600) {
  ConvoyEnv env(world);
  ServeConfig cfg;
  cfg.num_blocks = 256; cfg.max_num_seqs = kConvoySeqs; cfg.max_num_tokens = 16;
  std::vector<int> calls(world, 0);
  std::vector<char> fired(world, 0);   // not vector<bool>: two threads write it
  std::vector<std::map<int32_t, std::vector<std::pair<uint64_t, int32_t>>>> pending(world);
  auto should_fail = [&](int r, const tnd::BatchAssembler::AssembledBatch& b) {
    const int c = calls[r]++;
    if (r != f.rank) return false;
    if (f.decode_rid != 0 && !has_real_prompt_row(b)) {
      for (int i = 0; i < b.num_reqs; ++i)
        if (b.req_ids[i] == f.decode_rid) return true;
      return false;
    }
    if (fired[r] || f.at < 0 || c < f.at) return false;
    if (f.all_pad && real_rows_of(b) != 0) return false;
    fired[r] = true;
    return true;
  };
  auto oom = [&](int r) {
    return ForwardOutOfMemory("CUDA out of memory on rank " + std::to_string(r), 0.0, f.kept,
                              /*drained=*/3, /*drain_ms=*/1.5);
  };
  std::vector<std::unique_ptr<ServeLoop>> loops;
  for (int r = 0; r < world; ++r) {
    ForwardSampleFn sync_fwd = [&, r](const tnd::BatchAssembler::AssembledBatch& b,
        const ServerSamplingParams&, const std::vector<std::vector<int32_t>>*,
        const RowSampling*, uint64_t* rid, int32_t* tok, bool* fin,
        int32_t*, int32_t*, int32_t*) -> int32_t {
      if (should_fail(r, b)) throw oom(r);
      for (int i = 0; i < b.num_reqs; ++i) {   // every row, pads too, as the runner does
        rid[i] = b.req_ids[i]; tok[i] = tok_of(b.req_ids[i], b.seq_lens[i]); fin[i] = false;
      }
      return b.num_reqs;
    };
    const std::string rank = std::to_string(r);
    ::setenv("TND_EP_RANK", rank.c_str(), 1);
    loops.push_back(std::make_unique<ServeLoop>(cfg, sync_fwd, letters()));
    loops.back()->open_for_test();
    if (async) {
      AsyncForwardFns fns;
      fns.launch = [&, r](const tnd::BatchAssembler::AssembledBatch& b,
                          const ServerSamplingParams&, const RowSampling*, int32_t slot) {
        if (should_fail(r, b)) throw oom(r);
        auto& v = pending[r][slot];
        v.clear();
        for (int i = 0; i < b.num_reqs; ++i)
          v.emplace_back(b.req_ids[i], tok_of(b.req_ids[i], b.seq_lens[i]));
      };
      fns.collect = [&, r](int32_t slot, uint64_t* rid, int32_t* tok, bool* fin) -> int32_t {
        auto v = pending[r].at(slot);
        pending[r].erase(slot);
        for (size_t i = 0; i < v.size(); ++i) { rid[i] = v[i].first; tok[i] = v[i].second; fin[i] = false; }
        return static_cast<int32_t>(v.size());
      };
      EXPECT_TRUE(loops.back()->set_async_forward(std::move(fns)));
    }
  }
  std::vector<std::vector<std::shared_ptr<CollectingSink>>> sinks(world);
  for (int r = 0; r < world; ++r) {
    for (int q = 0; q < reqs[r]; ++q) {
      auto sink = std::make_shared<CollectingSink>();
      ServerSamplingParams sp; sp.max_new_tokens = 4 + 2 * q + 3 * r;
      std::vector<int32_t> p;
      for (int i = 0; i < 18 + 7 * q + 5 * r; ++i) p.push_back(1 + (i * 5 + q + 3 * r) % 13);
      loops[r]->submit(p, sp, sink);
      sinks[r].push_back(sink);
    }
  }
  auto drive = [&] {
    std::vector<std::thread> ts;
    for (int r = 0; r < world; ++r)
      ts.emplace_back([&, r] { loops[r]->run_until_drained_for_test(max_steps); });
    for (auto& t : ts) t.join();
  };
  drive();
  for (int r = 0; r < world; ++r) {
    auto late = std::make_shared<CollectingSink>();
    ServerSamplingParams sp; sp.max_new_tokens = 3;
    loops[r]->submit({4, 5, 6, 7}, sp, late);
    sinks[r].push_back(late);
  }
  drive();
  std::vector<ConvoyRankRun> out(world);
  for (int r = 0; r < world; ++r) {
    for (auto& s : sinks[r]) {
      std::string t;
      for (auto& d : s->deltas) t += d;
      out[r].text.push_back(t);
      out[r].reason.push_back(s->finish_reason);
      out[r].done.push_back(s->done);
    }
    out[r].events = loops[r]->forward_oom_events();
    out[r].requeued = loops[r]->forward_oom_requeued_rows();
    out[r].failed = loops[r]->forward_oom_failed_rows();
    out[r].fatal = loops[r]->fatal();
    out[r].forwards = calls[r];
  }
  return out;
}

void expect_same_texts(const std::vector<ConvoyRankRun>& ref, const std::vector<ConvoyRankRun>& got,
                       const char* what) {
  ASSERT_EQ(ref.size(), got.size());
  for (size_t r = 0; r < ref.size(); ++r) {
    ASSERT_EQ(ref[r].text.size(), got[r].text.size());
    EXPECT_FALSE(got[r].fatal) << what << ": rank " << r << " stopped";
    for (size_t i = 0; i < ref[r].text.size(); ++i) {
      EXPECT_TRUE(got[r].done[i]) << what << ": rank " << r << " request " << i;
      EXPECT_EQ(got[r].text[i], ref[r].text[i]) << what << ": rank " << r << " request " << i;
    }
  }
}

TEST(ForwardOomConvoy, AKeptLockstepIsUndoneAndEveryTextMatches) {
  for (bool async : {false, true}) {
    const char* what = async ? "async" : "sync";
    const auto ref = run_convoy(1, async, {}, {4});
    ConvoyFault f;
    f.rank = 0; f.at = 1;     // the second forward: a prompt step
    const auto got = run_convoy(1, async, f, {4});
    expect_same_texts(ref, got, what);
    EXPECT_EQ(got[0].events, 1u) << what;
    EXPECT_GE(got[0].requeued, 1u) << what;
    EXPECT_EQ(got[0].failed, 0u) << what;
  }
}

TEST(ForwardOomConvoy, WithoutTheLockstepTheGroupStops) {
  for (bool async : {false, true}) {
    ConvoyFault f;
    f.rank = 0; f.at = 1; f.kept = false;
    const auto got = run_convoy(1, async, f, {4}, /*max_steps=*/40);
    EXPECT_TRUE(got[0].fatal) << (async ? "async" : "sync")
                              << ": a rank that did not finish the step's exchanges must stop";
    EXPECT_EQ(got[0].events, 0u) << (async ? "async" : "sync") << ": nothing was undone";
  }
}

TEST(ForwardOomConvoy, TwoRanksAPeerFailsOnceAndBothKeepServing) {
  for (bool async : {false, true}) {
    const char* what = async ? "async" : "sync";
    const auto ref = run_convoy(2, async, {}, {3, 3});
    ConvoyFault f;
    f.rank = 1; f.at = 2;
    const auto got = run_convoy(2, async, f, {3, 3});
    expect_same_texts(ref, got, what);
    EXPECT_EQ(got[0].events, 0u) << what << ": the peer undid nothing";
    EXPECT_EQ(got[1].events, 1u) << what;
    EXPECT_EQ(got[1].failed, 0u) << what;
    EXPECT_EQ(got[0].forwards, got[1].forwards)
        << what << ": the ranks ran a different number of steps (lockstep broken)";
  }
}

TEST(ForwardOomConvoy, AnAllPadRankThatFailsUndoesNoRow) {
  // Rank 1's one short request ends early; from then on it runs all-pad
  // batches for rank 0's work. One of those runs out of memory.
  for (bool async : {false, true}) {
    const char* what = async ? "async" : "sync";
    const auto ref = run_convoy(2, async, {}, {4, 1});
    ConvoyFault f;
    f.rank = 1; f.at = 3; f.all_pad = true;
    const auto got = run_convoy(2, async, f, {4, 1});
    expect_same_texts(ref, got, what);
    EXPECT_EQ(got[1].events, 1u) << what;
    EXPECT_EQ(got[1].requeued, 0u) << what << ": an all-pad batch has no row to put back";
    EXPECT_EQ(got[1].failed, 0u) << what;
    EXPECT_EQ(got[0].forwards, got[1].forwards) << what;
  }
}

TEST(ForwardOomConvoy, ADecodeStepThatFailsTwiceFailsItsRequestAndServingGoesOn) {
  for (bool async : {false, true}) {
    const char* what = async ? "async" : "sync";
    const auto ref = run_convoy(1, async, {}, {3});
    ConvoyFault f;
    f.rank = 0; f.decode_rid = 2;   // every decode step of the second request
    const auto got = run_convoy(1, async, f, {3});
    EXPECT_FALSE(got[0].fatal) << what;
    EXPECT_GE(got[0].events, 2u) << what;
    EXPECT_GE(got[0].failed, 1u) << what;
    EXPECT_EQ(got[0].reason[1], "error") << what;
    EXPECT_TRUE(got[0].done[1]) << what;
    // The late request is served in full.
    EXPECT_EQ(got[0].text.back(), ref[0].text.back()) << what;
    EXPECT_NE(got[0].reason.back(), "error") << what;
  }
}

// Graceful drain, decision 6: under the EP convoy
// a rank does not drain, because the ranks leave together and a rank that kept
// stepping alone would fail the round. begin_drain() returns false and changes
// nothing: the loop still accepts and serves. The same loop without the convoy
// drains, which shows the convoy is what refused.
TEST(DrainConvoy, ARankUnderTheConvoyDoesNotDrainAndStillAccepts) {
  ServeConfig cfg;
  cfg.num_blocks = 256; cfg.max_num_seqs = kConvoySeqs; cfg.max_num_tokens = 16;
  ForwardSampleFn fwd = [](const tnd::BatchAssembler::AssembledBatch& b,
      const ServerSamplingParams&, const std::vector<std::vector<int32_t>>*,
      const RowSampling*, uint64_t* rid, int32_t* tok, bool* fin,
      int32_t*, int32_t*, int32_t*) -> int32_t {
    for (int i = 0; i < b.num_reqs; ++i) {
      rid[i] = b.req_ids[i]; tok[i] = tok_of(b.req_ids[i], b.seq_lens[i]); fin[i] = false;
    }
    return b.num_reqs;
  };
  ServerSamplingParams sp; sp.max_new_tokens = 3;
  {
    ConvoyEnv env(1);
    ServeLoop loop(cfg, fwd, letters());
    loop.open_for_test();
    EXPECT_FALSE(loop.drain_supported());
    EXPECT_FALSE(loop.begin_drain());
    EXPECT_FALSE(loop.draining());
    auto sink = std::make_shared<CollectingSink>();
    EXPECT_TRUE(loop.submit({4, 5, 6, 7}, sp, sink).accepted);
    loop.run_until_drained_for_test(600);
    EXPECT_TRUE(sink->done);
    EXPECT_EQ(sink->deltas.size(), 3u);
  }
  {
    ServeLoop loop(cfg, fwd, letters());
    loop.open_for_test();
    EXPECT_TRUE(loop.drain_supported());
    EXPECT_TRUE(loop.begin_drain());
    EXPECT_FALSE(loop.submit({4, 5, 6, 7}, sp, std::make_shared<CollectingSink>()).accepted);
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// Structured output: a request's compiled grammar travels
// submit -> Pending -> admit_one -> the engine, and the assembler fills that
// row's token mask from it.
//
// The model below samples the way a masked greedy sampler does: the lowest
// token id the row's mask allows. So the text a grammar request receives shows
// which mask each of its steps carried. The vocabulary is a=0, b=1, c=2,
// <stop>=3 and the grammar is the regex "abcab".
//
// THE ASYNC LOOP. Step k+1 is assembled before step k's token is folded, and
// the fold is what advances the grammar. A grammar row scheduled in step k+1
// would carry step k's mask: after "a" the model would be offered "a" again and
// the text would read "aa...". The scheduler holds a grammar row out of a step
// while its previous token is in flight; rows with no grammar keep look-ahead.
// ---------------------------------------------------------------------------
namespace {

struct GrammarRun {
  std::string grammar_text, plain_text;
  std::string grammar_reason, plain_reason;
  bool grammar_done = false, plain_done = false;
  int steps_with_grammar_row = 0;
  int bad_grammar_row_counts = 0;     // steps whose num_grammar_rows is wrong
  int plain_rows_not_all_ones = 0;    // a plain row whose mask forbids a token
  int grammar_rows_all_ones = 0;      // a live grammar row whose mask forbids nothing
  int grammar_rows_in_flight = 0;     // a grammar row scheduled ahead of its token
  int plain_rows_in_flight = 0;       // a plain row scheduled ahead of its token
};

GrammarRun run_grammar_workload(bool async) {
  const std::vector<std::string> vocab = {"a", "b", "c", "<stop>"};
  auto compiler = GrammarCompilerService::from_vocab(vocab, {3});
  GrammarSpec spec;
  spec.kind = GrammarSpec::Kind::kRegex;
  spec.text = "abcab";

  GrammarRun out;
  uint64_t grammar_id = 0;
  auto model = [&](const tnd::BatchAssembler::AssembledBatch& b, uint64_t* rid,
                   int32_t* tok, bool* fin) {
    int grammar_rows_seen = 0;
    for (int i = 0; i < b.num_reqs; ++i) {
      const uint32_t mask = b.logit_bitmasks[i];  // 4 tokens: one word per row
      rid[i] = b.req_ids[i];
      int32_t t = 0;
      while (t < 3 && !(mask & (1u << t))) ++t;   // lowest allowed token
      tok[i] = t;
      fin[i] = (t == 3);
      if (b.req_ids[i] == grammar_id) {
        ++grammar_rows_seen;
        if ((mask & 0xFu) == 0xFu) ++out.grammar_rows_all_ones;
        if (b.row_token_in_flight[i]) ++out.grammar_rows_in_flight;
      } else {
        if (mask != 0xFFFFFFFFu) ++out.plain_rows_not_all_ones;
        if (b.row_token_in_flight[i]) ++out.plain_rows_in_flight;
      }
    }
    if (grammar_rows_seen > 0) ++out.steps_with_grammar_row;
    if (b.num_grammar_rows != grammar_rows_seen) ++out.bad_grammar_row_counts;
  };

  ForwardSampleFn sync_fwd = [&](const tnd::BatchAssembler::AssembledBatch& b,
      const ServerSamplingParams&, const std::vector<std::vector<int32_t>>*,
      const RowSampling*, uint64_t* rid, int32_t* tok, bool* fin,
      int32_t*, int32_t*, int32_t*) -> int32_t {
    model(b, rid, tok, fin);
    return b.num_reqs;
  };
  DecodeFn decode = [&vocab](const std::vector<int32_t>& ids) {
    std::string s;
    for (int32_t id : ids) if (id >= 0 && id < 3) s += vocab[id];
    return s;
  };
  ServeConfig cfg;
  cfg.num_blocks = 64; cfg.max_num_seqs = 4; cfg.max_num_tokens = 64;
  cfg.vocab_size = 4; cfg.logits_width = 4;
  ServeLoop loop(cfg, sync_fwd, decode);
  EXPECT_EQ(loop.grammar_refusal(), "");
  loop.open_for_test();

  struct Launched { std::vector<uint64_t> rid; std::vector<int32_t> tok; std::vector<bool> fin; };
  std::map<int32_t, Launched> pending;
  if (async) {
    AsyncForwardFns fns;
    fns.launch = [&](const tnd::BatchAssembler::AssembledBatch& b,
                     const ServerSamplingParams&, const RowSampling*, int32_t slot) {
      Launched p;
      p.rid.resize(b.num_reqs); p.tok.resize(b.num_reqs);
      std::unique_ptr<bool[]> fin(new bool[b.num_reqs]);
      model(b, p.rid.data(), p.tok.data(), fin.get());
      p.fin.assign(fin.get(), fin.get() + b.num_reqs);
      pending[slot] = std::move(p);
    };
    fns.collect = [&](int32_t slot, uint64_t* rid, int32_t* tok, bool* fin) -> int32_t {
      Launched p = std::move(pending.at(slot));
      pending.erase(slot);
      for (size_t i = 0; i < p.rid.size(); ++i) {
        rid[i] = p.rid[i]; tok[i] = p.tok[i]; fin[i] = p.fin[i];
      }
      return static_cast<int32_t>(p.rid.size());
    };
    EXPECT_TRUE(loop.set_async_forward(std::move(fns)));
  }

  auto plain = std::make_shared<CollectingSink>();
  auto constrained = std::make_shared<CollectingSink>();
  ServerSamplingParams sp;
  sp.max_new_tokens = 12;
  loop.submit({1, 2, 0}, sp, {}, plain);
  grammar_id = loop.submit({0, 1, 2}, sp, {}, constrained, 0, {}, compiler->compile(spec)).id;
  loop.run_until_drained_for_test(/*max_steps=*/200);

  for (auto& d : plain->deltas) out.plain_text += d;
  for (auto& d : constrained->deltas) out.grammar_text += d;
  out.plain_reason = plain->finish_reason;
  out.grammar_reason = constrained->finish_reason;
  out.plain_done = plain->done;
  out.grammar_done = constrained->done;
  return out;
}

void expect_grammar_run_is_right(const GrammarRun& r, const char* which) {
  SCOPED_TRACE(which);
  EXPECT_TRUE(r.grammar_done);
  EXPECT_TRUE(r.plain_done);
  // The regex, then the stop token: every step carried the mask of its own position.
  EXPECT_EQ(r.grammar_text, "abcab");
  EXPECT_EQ(r.grammar_reason, "stop");
  // The plain request shares those steps and is not constrained: all ones
  // means the model's lowest token, 12 times, until max_new_tokens.
  EXPECT_EQ(r.plain_text, std::string(12, 'a'));
  EXPECT_EQ(r.plain_reason, "length");
  EXPECT_EQ(r.plain_rows_not_all_ones, 0);
  EXPECT_EQ(r.grammar_rows_all_ones, 0);
  EXPECT_GE(r.steps_with_grammar_row, 6);  // 5 letters and the stop token
  EXPECT_EQ(r.bad_grammar_row_counts, 0) << "num_grammar_rows must count the grammar rows of each step";
}

} // namespace

TEST(ServeLoopGrammar, AGrammarReachesTheEngineAndOnlyItsRowIsMasked) {
  expect_grammar_run_is_right(run_grammar_workload(/*async=*/false), "sync");
}

TEST(ServeLoopGrammar, TheAsyncLoopNeverAssemblesAGrammarRowAheadOfItsToken) {
  const GrammarRun r = run_grammar_workload(/*async=*/true);
  expect_grammar_run_is_right(r, "async");
  EXPECT_EQ(r.grammar_rows_in_flight, 0) << "a grammar row was scheduled before its last token was folded";
  EXPECT_GT(r.plain_rows_in_flight, 0) << "rows with no grammar must keep look-ahead";
}

// Structured output: a server that runs speculative decoding, tensor parallelism or a
// model whose logits are wider than its token mask says so, once, at start.
TEST(ServeLoopGrammar, TheLoopNamesWhyItCannotMask) {
  ForwardSampleFn unused = [](const tnd::BatchAssembler::AssembledBatch&,
      const ServerSamplingParams&, const std::vector<std::vector<int32_t>>*,
      const RowSampling*, uint64_t*, int32_t*, bool*, int32_t*, int32_t*, int32_t*) -> int32_t {
    return 0;
  };
  DecodeFn decode = [](const std::vector<int32_t>&) { return std::string(); };
  ServeConfig cfg;
  cfg.num_blocks = 64; cfg.max_num_seqs = 4; cfg.max_num_tokens = 64;
  cfg.vocab_size = 151665; cfg.logits_width = 151665;
  EXPECT_EQ(ServeLoop(cfg, unused, decode).grammar_refusal(), "");
  {
    ServeConfig c = cfg; c.num_spec_tokens = 2;
    EXPECT_NE(ServeLoop(c, unused, decode).grammar_refusal().find("speculative decoding"),
              std::string::npos);
  }
  {
    // Qwen2.5: 151,936 logits, 151,665 tokens: 4,748 mask words against 4,740.
    ServeConfig c = cfg; c.logits_width = 151936;
    EXPECT_NE(ServeLoop(c, unused, decode).grammar_refusal().find("4748"), std::string::npos);
  }
  {
    // Wider logits inside the same last word share the stride: served.
    // GrammarState clears the row's bits past vocab_size, so the 15 logit
    // columns that have no token are never allowed.
    ServeConfig c = cfg; c.vocab_size = 151665; c.logits_width = 151680;
    EXPECT_EQ(ServeLoop(c, unused, decode).grammar_refusal(), "");
  }
  {
    ServeConfig c = cfg; c.logits_width = 0;
    EXPECT_NE(ServeLoop(c, unused, decode).grammar_refusal().find("logits width"),
              std::string::npos);
  }
  {
    ::setenv("TND_TP_WORLD_SIZE", "2", 1);
    const std::string why = ServeLoop(cfg, unused, decode).grammar_refusal();
    ::unsetenv("TND_TP_WORLD_SIZE");
    EXPECT_NE(why.find("tensor parallelism"), std::string::npos);
  }
}

// EP stay-set audit fix: TND_KV_STAY_SET=1 engages when TND_KV_FIT_CAP=1 and
// prefix caching are on, even when TND_LPM_SCHEDULING=0 (the B300 EP auto-config
// combination), keeps waiting first-turn counts fresh, pins finished conversations,
// and lets own-pin requests pass a refused head under a rotation bound.
TEST(ServeLoop, StaySetEngagesWithoutLpmWhenFitCapAndCachingAreOn) {
  ForwardSampleFn stub = [](const tnd::BatchAssembler::AssembledBatch& b,
      const ServerSamplingParams&, const std::vector<std::vector<int32_t>>*,
      const RowSampling*, uint64_t* rid, int32_t* tok, bool* fin,
      int32_t*, int32_t*, int32_t*) -> int32_t {
    for (int i = 0; i < b.num_reqs; ++i) {
      rid[i] = b.req_ids[i];
      tok[i] = 5;
      fin[i] = false;
    }
    return b.num_reqs;
  };
  DecodeFn decode = [](const std::vector<int32_t>& ids) { return std::string(ids.size(), 'x'); };
  ServeConfig cfg;
  cfg.num_blocks = 20;
  cfg.block_size = 16;
  cfg.max_num_seqs = 8;
  cfg.max_num_tokens = 512;

  ::setenv("TND_LPM_SCHEDULING", "0", 1);
  ::setenv("TND_KV_FIT_CAP", "1", 1);
  ::setenv("TND_KV_STAY_SET", "1", 1);
  ::setenv("TND_KV_STAY_ROUNDS", "2", 1);
  {
    ServeLoop loop(cfg, stub, decode);
    EXPECT_FALSE(loop.lpm_scheduling());
    EXPECT_TRUE(loop.kv_fit_cap());
    EXPECT_TRUE(loop.kv_stay_set())
        << "TND_KV_STAY_SET=1 must engage with fit cap + caching even when LPM is off";

    loop.open_for_test();
    std::vector<int32_t> a1(128);
    for (int i = 0; i < 128; ++i) a1[i] = 100 + i;
    ServerSamplingParams sp1;
    sp1.max_new_tokens = 1;
    auto s1 = std::make_shared<CollectingSink>();
    loop.submit(a1, sp1, s1);
    loop.run_until_drained_for_test(32);
    ASSERT_TRUE(s1->done);

    // Second turn of conversation A establishes return membership and pins its blocks.
    std::vector<int32_t> a2 = a1;
    for (int i = 0; i < 16; ++i) a2.push_back(7000 + i);
    auto s2 = std::make_shared<CollectingSink>();
    loop.submit(a2, sp1, s2);
    loop.run_until_drained_for_test(32);
    ASSERT_TRUE(s2->done);
    EXPECT_GT(loop.stay_pinned_blocks_for_test(), 0)
        << "stay set must pin a returning conversation's blocks without LPM";
  }
  // Still refused when fit cap is off.
  ::setenv("TND_KV_FIT_CAP", "0", 1);
  {
    ServeLoop loop(cfg, stub, decode);
    EXPECT_FALSE(loop.kv_stay_set()) << "stay set still requires fit cap";
  }
  ::unsetenv("TND_LPM_SCHEDULING");
  ::unsetenv("TND_KV_FIT_CAP");
  ::unsetenv("TND_KV_STAY_SET");
  ::unsetenv("TND_KV_STAY_ROUNDS");
}

// ServeLoop detached host-tier restore-ahead wiring (sync and async paths) and
// TND_KV_HOST_RESTORE_AHEAD=0 legacy fallback.
TEST(ServeLoop, HostRestoreAheadRunsEndToEndWithCallbacksAndOffModeStaysSync) {
  DecodeFn decode = [](const std::vector<int32_t>& ids) { return std::string(ids.size(), 'x'); };
  ServeConfig cfg;
  cfg.num_blocks = 12;
  cfg.block_size = 16;
  cfg.max_num_seqs = 8;
  cfg.max_num_tokens = 512;

  for (bool restore_ahead : {true, false}) {
    SCOPED_TRACE(restore_ahead ? "restore_ahead=on" : "restore_ahead=off");
    ::setenv("TND_KV_HOST_SLOTS", "64", 1);
    ::setenv("TND_KV_HOST_ARM", "start", 1);
    ::setenv("TND_KV_HOST_RESTORE_AHEAD", restore_ahead ? "1" : "0", 1);
    ::setenv("TND_KV_STAY_SET", "0", 1);
    ::setenv("TND_KV_FIT_CAP", "0", 1);
    ::setenv("TND_LPM_SCHEDULING", "0", 1);

    int32_t batch_restores_seen = 0;
    int32_t async_jobs_enqueued = 0;
    std::vector<int64_t> ready_ids;

    ForwardSampleFn stub = [&](const tnd::BatchAssembler::AssembledBatch& b,
        const ServerSamplingParams&, const std::vector<std::vector<int32_t>>*,
        const RowSampling*, uint64_t* rid, int32_t* tok, bool* fin,
        int32_t*, int32_t*, int32_t*) -> int32_t {
      if (b.host_copies) {
        batch_restores_seen += static_cast<int32_t>(b.host_copies->restore_blocks.size());
      }
      for (int i = 0; i < b.num_reqs; ++i) {
        rid[i] = b.req_ids[i];
        tok[i] = 5;
        fin[i] = false;
      }
      return b.num_reqs;
    };

    ServeLoop loop(cfg, stub, decode);
    HostRestoreFns fns;
    fns.poll_completed = [&]() {
      std::vector<int64_t> out;
      out.swap(ready_ids);
      return out;
    };
    fns.enqueue = [&](const std::vector<tnd::PendingRestoreJob>& jobs) {
      for (const auto& j : jobs) {
        ++async_jobs_enqueued;
        ready_ids.push_back(static_cast<int64_t>(j.req_id));
      }
    };
    EXPECT_EQ(loop.set_host_restore_fns(std::move(fns)), restore_ahead);
    EXPECT_EQ(loop.host_restore_ahead(), restore_ahead);
    loop.open_for_test();

    std::vector<int32_t> a(64), b(160);
    for (int i = 0; i < 64; ++i) a[i] = 100 + i;
    for (int i = 0; i < 160; ++i) b[i] = 5000 + i;
    ServerSamplingParams sp;
    sp.max_new_tokens = 1;
    auto s1 = std::make_shared<CollectingSink>();
    loop.submit(a, sp, s1);
    loop.run_until_drained_for_test(32);
    ASSERT_TRUE(s1->done);

    auto s2 = std::make_shared<CollectingSink>();
    loop.submit(b, sp, s2);
    loop.run_until_drained_for_test(32);
    ASSERT_TRUE(s2->done);

    auto s3 = std::make_shared<CollectingSink>();
    loop.submit(a, sp, s3);
    loop.run_until_drained_for_test(32);
    ASSERT_TRUE(s3->done);

    if (restore_ahead) {
      EXPECT_GT(async_jobs_enqueued, 0) << "host hit must dispatch via enqueue_host_restores";
      EXPECT_EQ(batch_restores_seen, 0) << "restore-ahead must emit 0 in-step batch restores";
    } else {
      EXPECT_EQ(async_jobs_enqueued, 0) << "off mode must not emit async restore jobs";
      EXPECT_GT(batch_restores_seen, 0) << "off mode must preserve synchronous in-step restores";
    }
  }
  ::unsetenv("TND_KV_HOST_SLOTS");
  ::unsetenv("TND_KV_HOST_ARM");
  ::unsetenv("TND_KV_HOST_RESTORE_AHEAD");
  ::unsetenv("TND_KV_STAY_SET");
  ::unsetenv("TND_KV_FIT_CAP");
  ::unsetenv("TND_LPM_SCHEDULING");
}

// ---- State checkpoint calls from forward_cb ----
// The model saves and restores its linear-attention state from forward_cb. The
// step holds no engine lock while forward_ runs, so ServeLoop's checkpoint calls
// (engine_mu_ inside EngineCore) must not deadlock there. The loop runs on its
// own thread so a deadlock fails the test after 20 s instead of hanging it. The
// shared state outlives that thread, which a deadlock would leave behind.
namespace {
struct CheckpointProbe {
  std::unique_ptr<ServeLoop> loop;
  std::atomic<int> forwards{0};
  std::atomic<int> saved{0};     // checkpoint_block returned a plane
  std::atomic<int> bad_ids{0};   // a plane id outside [-1, num_planes)
  std::atomic<int> restored{0};  // restore_checkpoint returned a plane
  std::atomic<int> miss_ok{0};   // restore at a block with no checkpoint returned -1
  std::atomic<int> released{0};
  int32_t num_planes = 0;
};
// A 32-token prompt is two blocks of 16. The probe saves the checkpoint at
// token 32 from every step, restores it, releases it, and asks for the one at
// token 16, which no step saves.
std::shared_ptr<CheckpointProbe> make_checkpoint_probe(int32_t num_planes) {
  auto probe = std::make_shared<CheckpointProbe>();
  probe->num_planes = num_planes;
  CheckpointProbe *raw = probe.get();
  ForwardSampleFn stub = [raw](const tnd::BatchAssembler::AssembledBatch &b,
      const ServerSamplingParams &, const std::vector<std::vector<int32_t>> *,
      const RowSampling *, uint64_t *rid, int32_t *tok, bool *fin,
      int32_t *, int32_t *, int32_t *) -> int32_t {
    raw->forwards.fetch_add(1);
    for (int i = 0; i < b.num_reqs; ++i) {
      const int32_t idx = b.req_indices[i];
      const int32_t p = raw->loop->checkpoint_block(idx, 32, /*turn_end=*/false);
      if (p >= 0) raw->saved.fetch_add(1);
      if (p < -1 || p >= raw->num_planes) raw->bad_ids.fetch_add(1);
      if (raw->loop->restore_checkpoint(idx, 32) >= 0) raw->restored.fetch_add(1);
      if (raw->loop->release_checkpoint(idx, 32)) raw->released.fetch_add(1);
      if (raw->loop->restore_checkpoint(idx, 16) == -1) raw->miss_ok.fetch_add(1);
      rid[i] = b.req_ids[i]; tok[i] = 5; fin[i] = false;
    }
    return b.num_reqs;
  };
  DecodeFn decode = [](const std::vector<int32_t> &ids) { return std::string(ids.size(), 'x'); };
  ServeConfig cfg; cfg.num_blocks = 256; cfg.max_num_seqs = 8; cfg.max_num_tokens = 4096;
  probe->loop = std::make_unique<ServeLoop>(cfg, stub, decode);
  return probe;
}
// Runs the request to completion on a worker thread. False: no finish in 20 s.
bool drive_checkpoint_probe(const std::shared_ptr<CheckpointProbe> &probe) {
  probe->loop->open_for_test();
  auto sink = std::make_shared<CollectingSink>();
  ServerSamplingParams sp; sp.max_new_tokens = 4;
  std::vector<int32_t> prompt(32);
  for (int i = 0; i < 32; ++i) prompt[i] = 100 + i;
  probe->loop->submit(prompt, sp, sink);
  auto done = std::make_shared<std::promise<void>>();
  auto fut = done->get_future();
  std::thread([probe, done] {
    probe->loop->run_until_drained_for_test(/*max_steps=*/16);
    done->set_value();
  }).detach();
  return fut.wait_for(std::chrono::seconds(20)) == std::future_status::ready;
}
}  // namespace

TEST(ServeLoop, StateCheckpointCallsFromForwardCbDoNotDeadlock) {
  auto probe = make_checkpoint_probe(4);
  probe->loop->set_state_checkpoints(4);
  ASSERT_TRUE(probe->loop->state_checkpoints_enabled());
  ASSERT_TRUE(drive_checkpoint_probe(probe)) << "a checkpoint call from forward_cb deadlocked";
  EXPECT_GE(probe->forwards.load(), 2);
  EXPECT_EQ(probe->bad_ids.load(), 0);
  // The prompt's two blocks are hashed after the prefill step, so the decode
  // steps save a plane, restore it (same block, same plane) and release it.
  EXPECT_GE(probe->saved.load(), 1);
  EXPECT_GE(probe->restored.load(), 1);
  EXPECT_GE(probe->released.load(), 1);
}

TEST(ServeLoop, RestoreOfABlockWithNoCheckpointIsMinusOne) {
  auto probe = make_checkpoint_probe(4);
  probe->loop->set_state_checkpoints(4);
  // No request yet: a request index and a position nothing saved are both -1.
  EXPECT_EQ(probe->loop->restore_checkpoint(0, 16), -1);
  EXPECT_EQ(probe->loop->restore_checkpoint(99, 32), -1);
  EXPECT_FALSE(probe->loop->release_checkpoint(0, 16));
  ASSERT_TRUE(drive_checkpoint_probe(probe));
  // Inside forward_cb: token 16 had no checkpoint on every step that asked.
  EXPECT_EQ(probe->miss_ok.load(), probe->forwards.load());
}

TEST(ServeLoop, ZeroStateCheckpointPlanesLeaveCheckpointsOff) {
  auto probe = make_checkpoint_probe(0);
  probe->loop->set_state_checkpoints(0);
  EXPECT_FALSE(probe->loop->state_checkpoints_enabled());
  ASSERT_TRUE(drive_checkpoint_probe(probe));
  EXPECT_GE(probe->forwards.load(), 2);
  EXPECT_EQ(probe->saved.load(), 0);
  EXPECT_EQ(probe->restored.load(), 0);
  EXPECT_EQ(probe->released.load(), 0);
  EXPECT_FALSE(probe->loop->state_checkpoints_enabled());
}

// A burst of short requests waits past queue_cap() while their blocks fit the
// pool; a request that does not fit is refused, with the block counts. On 1x
// RTX 5090 (Qwen3-8B, develop 141c840) the cap was 84 and 44 of 128 concurrent
// 640-token requests got 503, though the pool held them all.
TEST(ServeLoop, ShortRequestsWaitPastTheQueueCapWhileTheyFitThePool) {
  ForwardSampleFn stub = [](const tnd::BatchAssembler::AssembledBatch& b,
      const ServerSamplingParams&, const std::vector<std::vector<int32_t>>*, const RowSampling*,
      uint64_t* rid, int32_t* tok, bool* fin,
      int32_t*, int32_t*, int32_t*) -> int32_t {
    for (int i = 0; i < b.num_reqs; ++i) { rid[i] = b.req_ids[i]; tok[i] = 5; fin[i] = false; }
    return b.num_reqs;
  };
  DecodeFn decode = [](const std::vector<int32_t>& ids) { return std::string(ids.size(), 'x'); };
  ServeConfig cfg;
  cfg.max_num_seqs = 2; cfg.max_num_tokens = 4096;
  cfg.block_size = 16; cfg.max_blocks_per_seq = 64; cfg.num_blocks = 128;
  ServeLoop loop(cfg, stub, decode);
  loop.open_for_test();
  ASSERT_EQ(loop.queue_cap(), 2) << "max(2 seats, 128 / 64 = 2 full-length sessions)";

  // 120 requests of one block each (3 + 4 tokens), all before the first step.
  std::vector<std::shared_ptr<CollectingSink>> sinks;
  for (int i = 0; i < 120; ++i) {
    auto s = std::make_shared<CollectingSink>();
    ServerSamplingParams sp; sp.max_new_tokens = 4;
    ASSERT_TRUE(loop.submit({1, 2, 3}, sp, s).accepted) << "short request " << i << " was refused";
    sinks.push_back(s);
  }
  EXPECT_EQ(loop.num_never_placed(), 120);

  // 3 + 200 tokens = 13 blocks; 120 + 13 > 128, so it is refused.
  ServerSamplingParams longer; longer.max_new_tokens = 200;
  auto over = std::make_shared<CollectingSink>();
  const SubmitResult r = loop.submit({1, 2, 3}, longer, over);
  ASSERT_TRUE(r.refused);
  EXPECT_EQ(r.refusal.queue_cap, 120u) << "the requests waiting at the refusal";
  EXPECT_EQ(r.refusal.requests_ahead, 120u);
  EXPECT_EQ(r.refusal.blocks_waiting, 120u);
  EXPECT_EQ(r.refusal.blocks_needed, 13u);
  EXPECT_EQ(r.refusal.blocks_held, 128u);
  EXPECT_EQ(loop.num_never_placed(), 120) << "a refusal queues nothing";

  // Placing the burst gives its blocks back: the same request is accepted.
  loop.run_until_drained_for_test(/*max_steps=*/2000);
  for (auto& s : sinks) EXPECT_TRUE(s->done);
  EXPECT_EQ(loop.num_never_placed(), 0);
  auto again = std::make_shared<CollectingSink>();
  EXPECT_TRUE(loop.submit({1, 2, 3}, longer, again).accepted);
  loop.run_until_drained_for_test(/*max_steps=*/2000);
  EXPECT_TRUE(again->done);
}
