// Host-side pad-row layout tests for the EP Phase 1 convoy pad execution
// (plan-ep-phase1 §6.4, task T3). These drive the real BatchAssembler +
// SchedulerCore + BlockManager (GPU-free, the serve_loop.h:31-32 pattern) and
// pin the sentinel-row contract:
//   * pad rows inflate the batch to T_group (decode-shaped iff the group is
//     prefill-free, prefill-shaped otherwise — the unanimous graph gate);
//   * slot_mapping == -1 on every pad token (no K/V write — the
//     TaskType::EMBED precedent, scheduler_core.h:20-26);
//   * pad block-table rows are zeroed (attention reads block 0, contained);
//   * sentinel req_ids (never collide with real ids; dropped at fan-out);
//   * real rows are byte-identical with and without pads;
//   * BlockManager is untouched (pads never allocate/free blocks);
//   * loud throw on buffer overflow (composition rule 6 tripwire).

#include <gtest/gtest.h>

#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

#include "csrc/core/batch_assembler.h"

namespace tnd {
namespace {

constexpr int32_t kNumBlocks = 200;
constexpr int32_t kBlockSize = 16;
constexpr int32_t kMaxTokens = 1024;
constexpr int32_t kMaxSeqs = 32;
constexpr int32_t kMaxBlocksPerSeq = 64;  // 64*16 = 1024-token pad-row cap
constexpr int32_t kVocab = 1000;

struct PadFixture {
  PadFixture(int32_t mbps = kMaxBlocksPerSeq, bool caching = false,
             int cascade_mode = 0)
      : bm(kNumBlocks, kBlockSize, kMaxSeqs, caching),
        sched(bm, kMaxTokens, kMaxSeqs, kBlockSize, caching),
        asmblr(kMaxSeqs, mbps, kMaxTokens, kBlockSize, kVocab,
               cascade_mode, /*cascade_min_prefix_blocks=*/1,
               /*cascade_min_seqs=*/2, /*cascade_max_seqs=*/64) {}

  void addRequest(uint64_t id, int32_t len) {
    std::vector<int32_t> tokens(len);
    for (int i = 0; i < len; ++i) tokens[i] = id * 1000 + i;
    sched.add_request(id, tokens.data(), len, 64);
  }

  // Drive `n` requests through prefill and one sampled token each so the next
  // schedule() yields pure decode rows (1 token each).
  void makeDecodeCohort(const std::vector<uint64_t> &ids) {
    for (uint64_t id : ids) addRequest(id, 16);
    sched.schedule();
    std::vector<int32_t> toks(ids.size(), 42);
    std::unique_ptr<bool[]> fins(new bool[ids.size()]);  // vector<bool>: no .data()
    for (size_t i = 0; i < ids.size(); ++i) fins[i] = false;
    sched.update_from_output(ModelOutput{static_cast<int32_t>(ids.size()),
                                         ids.data(), nullptr, toks.data(),
                                         fins.get()});
  }

  BlockManager bm;
  SchedulerCore sched;
  BatchAssembler asmblr;
};

// 1. Decode-only group step: pads are 1-token decode rows up to the bucket;
//    real rows byte-identical to the unpadded assembly.
TEST(ConvoyPadBatch, DecodePadsToBucket) {
  PadFixture f;
  f.makeDecodeCohort({1, 2, 3});
  const auto &sched = f.sched.schedule();
  ASSERT_EQ(sched.num_scheduled, 3);
  ASSERT_EQ(sched.total_tokens, 3);

  // Unpadded reference assembly; copy the real-row fields out (the buffers
  // are reused by the next assemble call).
  auto ref = f.asmblr.assemble(sched, f.bm, f.sched);
  ASSERT_EQ(ref.num_reqs, 3);
  ASSERT_EQ(ref.num_tokens, 3);
  std::vector<int32_t> ref_slots(ref.slot_mapping, ref.slot_mapping + 3);
  std::vector<int32_t> ref_tokens(ref.token_ids, ref.token_ids + 3);
  std::vector<int32_t> ref_seq_lens(ref.seq_lens, ref.seq_lens + 3);
  std::vector<uint64_t> ref_req_ids(ref.req_ids, ref.req_ids + 3);
  const int32_t ref_max_seq_len = ref.max_seq_len;

  // Pad to bucket 8 (T_group from the rendezvous). Pads must not allocate
  // BlockManager blocks: free count identical before/after.
  const int32_t free_before = f.bm.num_free_blocks();
  auto b = f.asmblr.assemble(sched, f.bm, f.sched, /*pad_to_tokens=*/8,
                             /*pad_as_prefill=*/false);
  EXPECT_EQ(f.bm.num_free_blocks(), free_before) << "pads allocated blocks";
  EXPECT_EQ(b.num_reqs, 8);
  EXPECT_EQ(b.num_tokens, 8);
  EXPECT_EQ(b.num_decodes, 8);   // pads stay in the decode region...
  EXPECT_EQ(b.num_prefills, 0);  // ...so the group graph gate holds
  EXPECT_EQ(b.max_seq_len, ref_max_seq_len);  // 1-token pads never raise it

  for (int32_t i = 0; i < 8; ++i) {
    EXPECT_EQ(b.query_start_loc[i], i) << "row " << i;
    EXPECT_EQ(b.sample_indices[i], i) << "row " << i;
    EXPECT_EQ(b.positions[i], b.seq_lens[i] - 1) << "row " << i;
  }
  EXPECT_EQ(b.query_start_loc[8], 8);

  // Real rows: byte-identical to the unpadded assembly.
  for (int32_t i = 0; i < 3; ++i) {
    EXPECT_EQ(b.slot_mapping[i], ref_slots[i]) << "real row " << i;
    EXPECT_EQ(b.token_ids[i], ref_tokens[i]) << "real row " << i;
    EXPECT_EQ(b.seq_lens[i], ref_seq_lens[i]) << "real row " << i;
    EXPECT_EQ(b.req_ids[i], ref_req_ids[i]) << "real row " << i;
    EXPECT_FALSE(BatchAssembler::is_pad_req_id(b.req_ids[i], kMaxSeqs));
  }
  // Pad rows [3,8): inert sentinel rows.
  for (int32_t i = 3; i < 8; ++i) {
    EXPECT_EQ(b.slot_mapping[i], -1) << "pad row " << i << " (no K/V write)";
    EXPECT_EQ(b.seq_lens[i], 1) << "pad row " << i;
    EXPECT_EQ(b.token_ids[i], 0) << "pad row " << i;
    EXPECT_EQ(b.positions[i], 0) << "pad row " << i;
    EXPECT_EQ(b.req_indices[i], -1) << "pad row " << i;
    EXPECT_TRUE(BatchAssembler::is_pad_req_id(b.req_ids[i], kMaxSeqs))
        << "pad row " << i << " must carry a sentinel req_id";
    for (int32_t j = 0; j < kMaxBlocksPerSeq; ++j) {
      EXPECT_EQ(b.block_table[i * kMaxBlocksPerSeq + j], 0)
          << "pad row " << i << " block_table must be zeroed";
    }
  }
}

// 2. group_has_prefill: pads are prefill-shaped so EVERY rank's batch carries
//    num_prefills > 0 and the group unanimously de-graphs to eager.
TEST(ConvoyPadBatch, PrefillShapedPadsDegraphGroup) {
  PadFixture f;
  f.makeDecodeCohort({1, 2});
  const auto &sched = f.sched.schedule();
  ASSERT_EQ(sched.num_scheduled, 2);
  ASSERT_EQ(sched.total_tokens, 2);

  auto b = f.asmblr.assemble(sched, f.bm, f.sched, /*pad_to_tokens=*/10,
                             /*pad_as_prefill=*/true);
  EXPECT_EQ(b.num_reqs, 3);
  EXPECT_EQ(b.num_tokens, 10);
  EXPECT_EQ(b.num_decodes, 2);
  EXPECT_EQ(b.num_prefills, 1);  // the pad row de-graphs the step on this rank
  EXPECT_EQ(b.max_seq_len, 17);  // real rows 17 > pad row 8 (pad still covered)

  EXPECT_EQ(b.query_start_loc[0], 0);
  EXPECT_EQ(b.query_start_loc[1], 1);
  EXPECT_EQ(b.query_start_loc[2], 2);
  EXPECT_EQ(b.query_start_loc[3], 10);
  // Pad prefill row at row 2: 8 tokens, positions 0..7, slot -1 throughout.
  EXPECT_EQ(b.seq_lens[2], 8);
  EXPECT_EQ(b.sample_indices[2], 9);
  EXPECT_TRUE(BatchAssembler::is_pad_req_id(b.req_ids[2], kMaxSeqs));
  for (int32_t t = 2; t < 10; ++t) {
    EXPECT_EQ(b.slot_mapping[t], -1) << "pad token " << t;
    EXPECT_EQ(b.token_ids[t], 0) << "pad token " << t;
    EXPECT_EQ(b.positions[t], t - 2) << "pad token " << t;
  }
}

// 3. Pad-idle rank at a decode-only group step: an all-pad batch that still
//    replays the bucket graph (num_prefills == 0, num_decodes == T_group).
TEST(ConvoyPadBatch, AllPadBatchDecodeOnly) {
  PadFixture f;
  const auto &sched = f.sched.schedule();
  ASSERT_EQ(sched.num_scheduled, 0);

  auto b = f.asmblr.assemble(sched, f.bm, f.sched, /*pad_to_tokens=*/4,
                             /*pad_as_prefill=*/false);
  EXPECT_EQ(b.num_reqs, 4);
  EXPECT_EQ(b.num_tokens, 4);
  EXPECT_EQ(b.num_decodes, 4);
  EXPECT_EQ(b.num_prefills, 0);
  for (int32_t i = 0; i < 4; ++i) {
    EXPECT_EQ(b.slot_mapping[i], -1);
    EXPECT_EQ(b.seq_lens[i], 1);
    EXPECT_EQ(b.query_start_loc[i], i);
    EXPECT_EQ(b.sample_indices[i], i);
    EXPECT_TRUE(BatchAssembler::is_pad_req_id(b.req_ids[i], kMaxSeqs));
  }
  EXPECT_EQ(b.max_seq_len, 1);
  // No request ever touched the BlockManager.
  EXPECT_EQ(f.bm.num_free_blocks(), kNumBlocks);
}

// 4. Pad-idle rank at a prefill-bearing group step: the deficit splits into
//    block-table-row-sized prefill pad chunks (cap = mbps * block_size) so the
//    kernel's block_table reads stay inside the zeroed row.
TEST(ConvoyPadBatch, AllPadBatchPrefillStepSplitsRows) {
  PadFixture f(/*mbps=*/4);  // cap = 64 tokens per pad row
  const auto &sched = f.sched.schedule();
  ASSERT_EQ(sched.num_scheduled, 0);

  auto b = f.asmblr.assemble(sched, f.bm, f.sched, /*pad_to_tokens=*/300,
                             /*pad_as_prefill=*/true);
  EXPECT_EQ(b.num_reqs, 5);  // 64+64+64+64+44
  EXPECT_EQ(b.num_tokens, 300);
  EXPECT_EQ(b.num_decodes, 0);
  EXPECT_EQ(b.num_prefills, 5);
  const int32_t want_lens[5] = {64, 64, 64, 64, 44};
  int32_t qsl = 0;
  for (int32_t i = 0; i < 5; ++i) {
    EXPECT_EQ(b.seq_lens[i], want_lens[i]) << "pad row " << i;
    EXPECT_EQ(b.query_start_loc[i], qsl) << "pad row " << i;
    EXPECT_EQ(b.sample_indices[i], qsl + want_lens[i] - 1) << "pad row " << i;
    for (int32_t t = 0; t < want_lens[i]; ++t) {
      EXPECT_EQ(b.slot_mapping[qsl + t], -1);
      EXPECT_EQ(b.positions[qsl + t], t);
    }
    qsl += want_lens[i];
  }
  EXPECT_EQ(b.query_start_loc[5], 300);
  EXPECT_EQ(b.max_seq_len, 64);
  EXPECT_EQ(f.bm.num_free_blocks(), kNumBlocks);
}

// 5. Defense-in-depth tripwires (composition rule 6): padding must never
//    overflow the max_num_tokens_/max_num_seqs_ buffers.
TEST(ConvoyPadBatch, GuardsThrowOnOverflow) {
  PadFixture f;
  f.makeDecodeCohort({1, 2, 3});
  const auto &sched = f.sched.schedule();
  ASSERT_EQ(sched.num_scheduled, 3);

  // Tokens overflow: prefill-shaped pads keep the row count small (2 pad
  // rows) so the max_num_tokens_ guard is the one that fires.
  EXPECT_THROW(
      f.asmblr.assemble(sched, f.bm, f.sched, /*pad_to_tokens=*/2000,
                        /*pad_as_prefill=*/true),
      std::runtime_error);
  // Rows overflow: 40 decode-pad rows > max_num_seqs 32 (tokens fit: 40).
  EXPECT_THROW(
      f.asmblr.assemble(sched, f.bm, f.sched, /*pad_to_tokens=*/40,
                        /*pad_as_prefill=*/false),
      std::runtime_error);
  // Decode-shaped pads with a local prefill present: the structural
  // group_has_prefill tripwire. (A real prefill row exists in this schedule.)
  PadFixture g;
  g.addRequest(7, 64);
  const auto &gsched = g.sched.schedule();
  ASSERT_GT(gsched.total_tokens, 0);
  EXPECT_THROW(
      g.asmblr.assemble(gsched, g.bm, g.sched, /*pad_to_tokens=*/100,
                        /*pad_as_prefill=*/false),
      std::runtime_error);
}

// 6. Cascade metadata uses REAL decodes only, and pads force should_cascade
//    off (pad rows cannot ride the cascade kernel — they hold no
//    shared-prefix blocks).
TEST(ConvoyPadBatch, CascadeSuppressedWhenPadsPresent) {
  PadFixture f(kMaxBlocksPerSeq, /*caching=*/true, /*cascade_mode=*/2);
  // Two requests sharing a 32-token prefix => 2 shared blocks (the
  // BatchAssemblerCascadeGate pattern).
  std::vector<int32_t> toks(32);
  for (int i = 0; i < 32; ++i) toks[i] = 7000 + i;
  f.sched.add_request(1, toks.data(), 32, 64);
  f.sched.schedule();
  {
    uint64_t ids[] = {1};
    int32_t t[] = {42};
    bool fin[] = {false};
    f.sched.update_from_output(ModelOutput{1, ids, nullptr, t, fin});
  }
  f.sched.add_request(2, toks.data(), 32, 64);
  f.sched.schedule();
  {
    uint64_t ids[] = {1, 2};
    int32_t t[] = {43, 44};
    bool fin[] = {false, false};
    f.sched.update_from_output(ModelOutput{2, ids, nullptr, t, fin});
  }
  const auto &sched = f.sched.schedule();
  auto unpadded = f.asmblr.assemble(sched, f.bm, f.sched);
  ASSERT_EQ(unpadded.num_decodes, 2);
  ASSERT_EQ(unpadded.should_cascade, 1)
      << "gate must engage without pads (mode 2, 2 decodes, shared prefix)";
  ASSERT_GE(unpadded.num_cascade_blocks, 1);

  auto padded = f.asmblr.assemble(sched, f.bm, f.sched, /*pad_to_tokens=*/6,
                                  /*pad_as_prefill=*/false);
  EXPECT_EQ(padded.num_decodes, 6);
  // Common-prefix count still computed over the 2 REAL decodes...
  EXPECT_EQ(padded.num_cascade_blocks, unpadded.num_cascade_blocks);
  // ...but cascade is forced off while pad rows are in the batch.
  EXPECT_EQ(padded.should_cascade, 0);
}

} // namespace
} // namespace tnd
