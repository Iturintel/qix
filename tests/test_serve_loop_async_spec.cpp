// The async loop under speculation on the C++ side (phase A3 of
// the async MTP reserve-for-accept work;
// the default under MTP since 2026-11-26, decided in python/tnd/serve.py):
// ServeLoop::set_async_forward refuses the async loop under speculation unless
// ServeConfig::async_spec is set, K = 1 and a trash block id is given. When it
// admits it, it turns SchedulerCore::set_spec_overlap_ok on through EngineCore
// and hands the trash id to the batch assembler. python/tnd/serve.py decides
// async_spec; its own conditions are tested in tests/test_serve_async_spec.py.
//
// GPU-free: the loop runs with stub launch/collect callbacks, the pattern of
// tests/test_server_loop_stub.cpp. The EP-convoy refusal is not tested here:
// building a ConvoyCoordinator needs the convoy environment and its peers.
#include <gtest/gtest.h>

#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "csrc/server/serve_loop.h"
#include "csrc/server/sink.h"

using namespace tnd::server;

namespace {

constexpr int kTrash = 256; // ServeConfig::num_blocks below: one past the pool

DecodeFn letters() {
  return [](const std::vector<int32_t> &ids) { return std::string(ids.size(), 'a'); };
}

ForwardSampleFn unused_forward() {
  return [](const tnd::BatchAssembler::AssembledBatch &, const ServerSamplingParams &,
            const std::vector<std::vector<int32_t>> *, const RowSampling *, uint64_t *,
            int32_t *, bool *, int32_t *, int32_t *, int32_t *) -> int32_t {
    ADD_FAILURE() << "the synchronous forward ran in async mode";
    return 0;
  };
}

ServeConfig spec_cfg(int k, bool async_spec, int trash) {
  ServeConfig cfg;
  cfg.num_blocks = 256;
  cfg.block_size = 16;
  cfg.max_num_seqs = 4;
  cfg.max_num_tokens = 256;
  cfg.max_blocks_per_seq = 16;
  cfg.num_spec_tokens = k;
  cfg.async_spec = async_spec;
  cfg.spec_trash_block = trash;
  return cfg;
}

// What a launch saw of its batch's first row.
struct Launched {
  int32_t num_reqs = 0;
  int32_t spec_k = 0;
  int32_t spec_slot = -1;  // row 0's slot in the model's draft state
  bool has_shift = false;
  int32_t shift = 0;
  std::vector<int32_t> bt_row; // block-table row 0
  int32_t seq_len = 0;
  int32_t max_seq_len = 0;
};

// Stub launch/collect: every launched row samples token 5, never finishes.
struct StubAsync {
  int32_t mbps = 16;
  std::vector<Launched> launches;
  std::map<int32_t, std::vector<uint64_t>> pending;

  AsyncForwardFns fns() {
    AsyncForwardFns f;
    f.launch = [this](const tnd::BatchAssembler::AssembledBatch &b,
                      const ServerSamplingParams &, const RowSampling *, int32_t slot) {
      Launched l;
      l.num_reqs = b.num_reqs;
      l.spec_k = b.spec_k[0];
      l.spec_slot = b.spec_slots != nullptr ? b.spec_slots[0] : -1;
      l.has_shift = b.row_shift_from_carry != nullptr;
      l.shift = l.has_shift ? b.row_shift_from_carry[0] : -1;
      l.bt_row.assign(b.block_table, b.block_table + mbps);
      l.seq_len = b.seq_lens[0];
      l.max_seq_len = b.max_seq_len;
      launches.push_back(l);
      pending[slot].assign(b.req_ids, b.req_ids + b.num_reqs);
    };
    f.collect = [this](int32_t slot, uint64_t *rid, int32_t *tok, bool *fin) -> int32_t {
      const std::vector<uint64_t> ids = pending.at(slot);
      for (size_t i = 0; i < ids.size(); ++i) {
        rid[i] = ids[i];
        tok[i] = 5;
        fin[i] = false;
      }
      return static_cast<int32_t>(ids.size());
    };
    return f;
  }
};

bool try_async(ServeConfig cfg) {
  ServeLoop loop(cfg, unused_forward(), letters());
  StubAsync stub;
  const bool on = loop.set_async_forward(stub.fns());
  EXPECT_EQ(on, loop.async_active());
  return on;
}

} // namespace

// Without async_spec the refusal stays, also at K = 1.
TEST(ServeLoopAsyncSpec, IsRefusedWithoutTheSwitch) {
  EXPECT_FALSE(try_async(spec_cfg(1, /*async_spec=*/false, kTrash)));
}

// The switch runs K = 1 only.
TEST(ServeLoopAsyncSpec, IsRefusedAtKTwoEvenWithTheSwitch) {
  EXPECT_FALSE(try_async(spec_cfg(2, /*async_spec=*/true, kTrash)));
}

// Without a trash block id the async verify rows would have no guard column.
TEST(ServeLoopAsyncSpec, IsRefusedWithoutATrashBlock) {
  EXPECT_FALSE(try_async(spec_cfg(1, /*async_spec=*/true, -1)));
}

// The plain async loop (no speculation) ignores the switch's fields.
TEST(ServeLoopAsyncSpec, PlainAsyncIsUnchangedByTheSwitchFields) {
  EXPECT_TRUE(try_async(spec_cfg(0, /*async_spec=*/false, -1)));
}

// Admitted: the first two steps run on the async loop with a drafting request.
// Step 1 is its prompt row (no trash column, flag 0); step 2 its first verify
// row, behind the prompt's plain frame (start 3, exact, flag 0), with the trash
// id in block-table column 1, the column past its one-block list. In a Debug
// build the scheduler would assert on overlap mode with a drafting request had
// set_async_forward not turned set_spec_overlap_ok on, and without it the batch
// would carry no row_shift_from_carry array.
TEST(ServeLoopAsyncSpec, TheSwitchAdmitsKOneAndTheAssemblerGetsTheTrashId) {
  ServeLoop loop(spec_cfg(1, /*async_spec=*/true, kTrash), unused_forward(), letters());
  loop.open_for_test();
  StubAsync stub;
  ASSERT_TRUE(loop.set_async_forward(stub.fns()));
  auto sink = std::make_shared<CollectingSink>();
  ServerSamplingParams sp;
  sp.temperature = 0.0f;  // greedy: a request that drafts (D2)
  sp.max_new_tokens = 20;
  ASSERT_TRUE(loop.submit({1, 2, 3}, sp, sink).accepted);
  loop.run_until_drained_for_test(/*max_steps=*/2);

  ASSERT_EQ(stub.launches.size(), 2u);
  const Launched &prompt = stub.launches[0];
  EXPECT_EQ(prompt.spec_k, 0);
  EXPECT_TRUE(prompt.has_shift);
  EXPECT_EQ(prompt.shift, 0);
  EXPECT_NE(prompt.bt_row[1], kTrash);

  const Launched &verify = stub.launches[1];
  EXPECT_EQ(verify.num_reqs, 1);
  EXPECT_EQ(verify.spec_k, 1);
  EXPECT_TRUE(verify.has_shift);
  EXPECT_EQ(verify.shift, 0);
  EXPECT_EQ(verify.seq_len, 5);
  EXPECT_EQ(verify.bt_row[1], kTrash);
  EXPECT_EQ(verify.max_seq_len, 5);
}

// MTP default-on without EP, D2. A verify row accepts a draft against
// the main model's raw argmax, so only a greedy request with no penalty and no
// logprobs may draft. Any other is admitted with K = 0: it never gets a verify row,
// keeps its own sampling, and still holds its own slot in the model's draft state.
TEST(ServeLoopAsyncSpec, ARequestAVerifyRowCannotAnswerExactlyTakesNoDraft) {
  ServerSamplingParams greedy;
  greedy.temperature = 0.0f;
  EXPECT_EQ(greedy.no_draft_reason(), nullptr);
  ServerSamplingParams sampled;  // the default temperature is 1.0
  ServerSamplingParams penalised = greedy, with_logprobs = greedy;
  penalised.repetition_penalty = 1.1f;
  with_logprobs.logprobs = 5;
  for (const ServerSamplingParams *sp : {&sampled, &penalised, &with_logprobs})
    EXPECT_NE(sp->no_draft_reason(), nullptr);

  ServeLoop loop(spec_cfg(1, /*async_spec=*/true, kTrash), unused_forward(), letters());
  loop.open_for_test();
  StubAsync stub;
  ASSERT_TRUE(loop.set_async_forward(stub.fns()));
  sampled.max_new_tokens = 20;
  ASSERT_TRUE(loop.submit({1, 2, 3}, sampled, std::make_shared<CollectingSink>()).accepted);
  loop.run_until_drained_for_test(/*max_steps=*/4);

  EXPECT_EQ(loop.spec_admitted(), 1u);
  EXPECT_EQ(loop.spec_no_draft(), 1u);
  ASSERT_EQ(stub.launches.size(), 4u);
  for (const Launched &l : stub.launches) {
    EXPECT_EQ(l.spec_k, 0);       // a prompt row, then plain decode rows: never a verify row
    EXPECT_GE(l.spec_slot, 0);    // its own slot, not -1
  }
  EXPECT_EQ(stub.launches[3].seq_len, 6);  // one token per decode step: 3 + 3
}

// Lossless one-hot rejection verification (csrc/sampling/spec_verify.cu) lifts
// the temperature != 0 refusal while keeping penalties and logprobs at K = 0.
TEST(ServeLoopAsyncSpec, LosslessNonGreedyVerifyAdmitsSampledRequestsForDrafting) {
  ServerSamplingParams sampled;  // default temperature = 1.0
  EXPECT_NE(sampled.no_draft_reason(), nullptr);
  EXPECT_NE(sampled.no_draft_reason(/*allow_non_greedy_verify=*/false), nullptr);
  EXPECT_EQ(sampled.no_draft_reason(/*allow_non_greedy_verify=*/true), nullptr);

  ServerSamplingParams neg = sampled;
  neg.temperature = -0.1f;
  EXPECT_NE(neg.no_draft_reason(/*allow_non_greedy_verify=*/true), nullptr);

  ServerSamplingParams penalised = sampled;
  penalised.repetition_penalty = 1.1f;
  EXPECT_NE(penalised.no_draft_reason(/*allow_non_greedy_verify=*/true), nullptr);

  ServerSamplingParams with_logprobs = sampled;
  with_logprobs.logprobs = 5;
  EXPECT_NE(with_logprobs.no_draft_reason(/*allow_non_greedy_verify=*/true), nullptr);

  // Explicit ServeConfig::spec_non_greedy_verify lifts the T != 0 refusal.
  {
    ServeConfig cfg = spec_cfg(1, /*async_spec=*/true, kTrash);
    cfg.spec_non_greedy_verify = true;
    ServeLoop loop(cfg, unused_forward(), letters());
    EXPECT_TRUE(loop.spec_non_greedy_verify_enabled());
    loop.open_for_test();
    StubAsync stub;
    ASSERT_TRUE(loop.set_async_forward(stub.fns()));
    sampled.max_new_tokens = 20;
    ASSERT_TRUE(loop.submit({1, 2, 3}, sampled, std::make_shared<CollectingSink>()).accepted);
    loop.run_until_drained_for_test(/*max_steps=*/2);

    EXPECT_EQ(loop.spec_admitted(), 1u);
    EXPECT_EQ(loop.spec_no_draft(), 0u);
    ASSERT_EQ(stub.launches.size(), 2u);
    EXPECT_EQ(stub.launches[0].spec_k, 0);  // prompt step
    EXPECT_EQ(stub.launches[1].spec_k, 1);  // verify step admitted at T = 1.0
  }

  // Enabling the C++ n-gram proposer automatically enables non-greedy verify
  // admission while still keeping penalties at K = 0.
  {
    ServeConfig cfg = spec_cfg(2, /*async_spec=*/false, -1);
    int steps = 0;
    auto fwd = [&](const tnd::BatchAssembler::AssembledBatch &b,
                   const ServerSamplingParams &,
                   const std::vector<std::vector<int32_t>> *,
                   const RowSampling *, uint64_t *out_rids, int32_t *out_toks,
                   bool *out_fin, int32_t *acc, int32_t *ids,
                   int32_t *off) -> int32_t {
      ++steps;
      int32_t pos = 0;
      for (int32_t i = 0; i < b.num_reqs; ++i) {
        out_rids[i] = b.req_ids[i];
        out_toks[i] = 7;
        out_fin[i] = false;
        acc[i] = 1;
        off[i] = pos;
        ids[pos++] = 7;
      }
      off[b.num_reqs] = pos;
      return b.num_reqs;
    };
    ServeLoop loop(cfg, fwd, letters());
    EXPECT_FALSE(loop.spec_non_greedy_verify_enabled());
    loop.enable_ngram_proposer(/*min_ngram=*/1, /*max_ngram=*/2, /*max_spec_tokens=*/2);
    EXPECT_TRUE(loop.spec_non_greedy_verify_enabled());
    loop.open_for_test();
    sampled.max_new_tokens = 3;
    penalised.max_new_tokens = 3;
    ASSERT_TRUE(loop.submit({1, 2, 3, 1, 2}, sampled, std::make_shared<CollectingSink>()).accepted);
    ASSERT_TRUE(loop.submit({1, 2, 3, 1, 2}, penalised, std::make_shared<CollectingSink>()).accepted);
    loop.run_until_drained_for_test(/*max_steps=*/1);
    EXPECT_EQ(loop.spec_admitted(), 2u);
    EXPECT_EQ(loop.spec_no_draft(), 1u);  // only penalised took K=0; sampled drafted
    EXPECT_GE(steps, 1);
  }
}

// Until phase A5 the async collect folds a verify row in the legacy form, with
// no accept count. A2's guard stops the process at that fold
// (SchedulerCore::update_from_output, "verify row folded without
// accepted_counts"); the switch's log line says so. Step 3 schedules the row
// behind the verify frame and then collects step 2, the first verify row.
TEST(ServeLoopAsyncSpecDeathTest, TheFirstVerifyFoldStopsUntilA5) {
  EXPECT_DEATH(
      {
        ServeLoop loop(spec_cfg(1, true, kTrash), unused_forward(), letters());
        loop.open_for_test();
        StubAsync stub;
        loop.set_async_forward(stub.fns());
        ServerSamplingParams sp;
        sp.temperature = 0.0f;  // greedy: a request that drafts (D2)
        sp.max_new_tokens = 20;
        loop.submit({1, 2, 3}, sp, std::make_shared<CollectingSink>());
        loop.run_until_drained_for_test(3);
      },
      "verify row folded without accepted_counts");
}
