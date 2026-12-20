#include <gtest/gtest.h>
#include "csrc/core/batch_assembler.h"
#include "csrc/sampling/grammar_state.h"
#include <xgrammar/xgrammar.h>
#include <algorithm>

namespace tnd {
namespace {

class BatchAssemblerTest : public ::testing::Test {
protected:
    void SetUp() override {
        block_mgr_ = std::make_unique<BlockManager>(num_blocks_, block_size_, 256, false);
        scheduler_ = std::make_unique<SchedulerCore>(*block_mgr_, max_tokens_,
                                                      max_seqs_, block_size_, false);
        assembler_ = std::make_unique<BatchAssembler>(max_seqs_, max_blocks_per_seq_,
                                                       max_tokens_, block_size_, vocab_size_);
    }

    void addRequest(uint64_t id, int32_t len) {
        std::vector<int32_t> tokens(len);
        for (int i = 0; i < len; ++i) tokens[i] = id * 1000 + i;
        scheduler_->add_request(id, tokens.data(), len, 64);
    }

    static constexpr int32_t num_blocks_ = 200;
    static constexpr int32_t block_size_ = 16;
    static constexpr int32_t max_tokens_ = 1024;
    static constexpr int32_t max_seqs_ = 32;
    static constexpr int32_t max_blocks_per_seq_ = 64;
    static constexpr int32_t vocab_size_ = 1000;
    std::unique_ptr<BlockManager> block_mgr_;
    std::unique_ptr<SchedulerCore> scheduler_;
    std::unique_ptr<BatchAssembler> assembler_;
};

TEST_F(BatchAssemblerTest, SinglePrefill) {
    addRequest(1, 32);
    const auto& sched = scheduler_->schedule();

    auto batch = assembler_->assemble(sched, *block_mgr_, *scheduler_);
    EXPECT_EQ(batch.num_reqs, 1);
    EXPECT_EQ(batch.num_tokens, 32);
    EXPECT_EQ(batch.num_prefills, 1);
    EXPECT_EQ(batch.num_decodes, 0);
}

TEST_F(BatchAssemblerTest, SingleDecode) {
    addRequest(1, 16);
    scheduler_->schedule();

    // Simulate first step completing (now in decode mode)
    uint64_t ids[] = {1};
    int32_t tokens[] = {42};
    bool finished[] = {false};
    scheduler_->update_from_output(ModelOutput{1, ids, nullptr, tokens, finished});

    const auto& sched = scheduler_->schedule();
    auto batch = assembler_->assemble(sched, *block_mgr_, *scheduler_);

    EXPECT_EQ(batch.num_reqs, 1);
    // Decode: 1 new token (the output token)
    EXPECT_GE(batch.num_tokens, 1);
}

TEST_F(BatchAssemblerTest, MixedBatchReordering) {
    addRequest(1, 16);
    addRequest(2, 48); // Longer prompt — prefill

    // First schedule: both are prefill
    const auto& sched1 = scheduler_->schedule();
    auto batch1 = assembler_->assemble(sched1, *block_mgr_, *scheduler_);
    EXPECT_EQ(batch1.num_prefills, 2);
    EXPECT_EQ(batch1.num_decodes, 0);

    // After first step, request 1 becomes decode (16 tokens computed)
    uint64_t ids[] = {1, 2};
    int32_t tokens[] = {42, 43};
    bool finished[] = {false, false};
    scheduler_->update_from_output(ModelOutput{2, ids, nullptr, tokens, finished});

    // Second schedule: req 1 is decode (< prompt_tokens computed),
    // req 2 may still have prefill tokens
    const auto& sched2 = scheduler_->schedule();
    if (sched2.num_scheduled > 0) {
        auto batch2 = assembler_->assemble(sched2, *block_mgr_, *scheduler_);
        // Decodes should come first
        EXPECT_EQ(batch2.num_reqs, sched2.num_scheduled);
    }
}

TEST_F(BatchAssemblerTest, SlotMappingCorrectness) {
    addRequest(1, 32); // 2 blocks of 16
    const auto& sched = scheduler_->schedule();
    auto batch = assembler_->assemble(sched, *block_mgr_, *scheduler_);

    // Verify slot mapping: slot = block_id * block_size + block_offset
    for (int32_t t = 0; t < batch.num_tokens; ++t) {
        int32_t slot = batch.slot_mapping[t];
        int32_t expected_block_idx = t / block_size_;
        int32_t expected_offset = t % block_size_;
        int32_t expected_block_id = batch.block_table[expected_block_idx];
        EXPECT_EQ(slot, expected_block_id * block_size_ + expected_offset);
    }
}

TEST_F(BatchAssemblerTest, TokenIDsCorrect) {
    addRequest(1, 8);
    const auto& sched = scheduler_->schedule();
    auto batch = assembler_->assemble(sched, *block_mgr_, *scheduler_);

    // Tokens should match what we added (id * 1000 + i)
    for (int32_t i = 0; i < 8; ++i) {
        EXPECT_EQ(batch.token_ids[i], 1000 + i);
    }
}

TEST_F(BatchAssemblerTest, SeqLensCorrect) {
    addRequest(1, 32);
    addRequest(2, 16);
    const auto& sched = scheduler_->schedule();
    auto batch = assembler_->assemble(sched, *block_mgr_, *scheduler_);

    EXPECT_EQ(batch.num_reqs, 2);
    // Both are prefill, seq_lens = num_computed + num_scheduled
    int32_t total_seq = 0;
    for (int i = 0; i < batch.num_reqs; ++i) {
        EXPECT_GT(batch.seq_lens[i], 0);
        total_seq += batch.seq_lens[i];
    }
}

TEST_F(BatchAssemblerTest, QueryStartLocCorrect) {
    addRequest(1, 32);
    addRequest(2, 16);
    const auto& sched = scheduler_->schedule();
    auto batch = assembler_->assemble(sched, *block_mgr_, *scheduler_);

    EXPECT_EQ(batch.query_start_loc[0], 0);
    int32_t total = 0;
    for (int i = 0; i < batch.num_reqs; ++i) {
        total += sched.num_scheduled_tokens[i];
    }
    // Last entry should equal total tokens (in reordered order)
    EXPECT_EQ(batch.query_start_loc[batch.num_reqs], batch.num_tokens);
}

TEST_F(BatchAssemblerTest, EmptySchedule) {
    // No requests — schedule returns 0
    const auto& sched = scheduler_->schedule();
    EXPECT_EQ(sched.num_scheduled, 0);

    if (sched.num_scheduled > 0) {
        auto batch = assembler_->assemble(sched, *block_mgr_, *scheduler_);
        EXPECT_EQ(batch.num_reqs, 0);
    }
}

TEST_F(BatchAssemblerTest, MaxCapacity) {
    // Fill to max_seqs_
    for (int i = 0; i < max_seqs_; ++i) {
        addRequest(i + 1, 8);
    }
    const auto& sched = scheduler_->schedule();
    auto batch = assembler_->assemble(sched, *block_mgr_, *scheduler_);
    EXPECT_EQ(batch.num_reqs, max_seqs_);
}

// --- Embedding task plumbing tests (design 2026-05-13 §3.2) ---

// Helper: add an EMBED request directly via scheduler with TaskType::EMBED.
static void addEmbedRequest(SchedulerCore& sched, uint64_t id, int32_t len) {
    std::vector<int32_t> tokens(len);
    for (int i = 0; i < len; ++i) tokens[i] = static_cast<int32_t>(id * 1000 + i);
    sched.add_request(id, tokens.data(), len, /*max_output=*/0, TaskType::EMBED);
}


TEST_F(BatchAssemblerTest, EmbedOnlyBatchIndices) {
    // 2 EMBED requests of length 16 and 24.
    addEmbedRequest(*scheduler_, 1, 16);
    addEmbedRequest(*scheduler_, 2, 24);
    const auto& sched = scheduler_->schedule();
    auto batch = assembler_->assemble(sched, *block_mgr_, *scheduler_);

    EXPECT_EQ(batch.num_reqs, 2);
    EXPECT_EQ(batch.num_tokens, 40);
    EXPECT_EQ(batch.num_embed_reqs, 2);

    // slot_mapping should be -1 for every embed token (skips K/V write).
    for (int32_t t = 0; t < batch.num_tokens; ++t) {
        EXPECT_EQ(batch.slot_mapping[t], -1) << "token " << t;
    }

    // Embed indices: ordering follows assembler reorder (prefills appended in
    // schedule order). [starts, ends) span the full flat-token range for each.
    // The req-id order depends on reorder, so accept either permutation.
    std::vector<int32_t> starts{batch.embed_token_starts[0],
                                batch.embed_token_starts[1]};
    std::vector<int32_t> ends{batch.embed_token_ends[0],
                              batch.embed_token_ends[1]};
    EXPECT_EQ(starts[0], 0);
    EXPECT_GE(ends[0], 16);   // first slice is the first request
    EXPECT_EQ(starts[1], ends[0]);
    EXPECT_EQ(ends[1], batch.num_tokens);

    // Every embed_req_indices entry is a valid batch row, and embed_req_ids
    // matches the corresponding reordered req_ids.
    for (int32_t k = 0; k < batch.num_embed_reqs; ++k) {
        int32_t row = batch.embed_req_indices[k];
        ASSERT_GE(row, 0);
        ASSERT_LT(row, batch.num_reqs);
        EXPECT_EQ(batch.embed_req_ids[k], batch.req_ids[row]);
    }
}

TEST_F(BatchAssemblerTest, MixedBatchIndices) {
    // 2 GENERATE + 2 EMBED, all prefill in one step.
    addRequest(10, 16);              // generate, max_output default
    addRequest(11, 24);              // generate
    addEmbedRequest(*scheduler_, 20, 16);
    addEmbedRequest(*scheduler_, 21, 8);

    const auto& sched = scheduler_->schedule();
    auto batch = assembler_->assemble(sched, *block_mgr_, *scheduler_);

    EXPECT_EQ(batch.num_reqs, 4);
    EXPECT_EQ(batch.num_embed_reqs, 2);

    // Build a map row -> req_id, classify rows by task.
    int32_t embed_rows_seen = 0;
    int32_t generate_rows_seen = 0;
    for (int32_t out_idx = 0; out_idx < batch.num_reqs; ++out_idx) {
        uint64_t rid = batch.req_ids[out_idx];
        int32_t start = batch.query_start_loc[out_idx];
        int32_t end = batch.query_start_loc[out_idx + 1];
        bool is_embed = (rid == 20 || rid == 21);
        if (is_embed) {
            for (int32_t t = start; t < end; ++t) {
                EXPECT_EQ(batch.slot_mapping[t], -1)
                    << "EMBED row " << out_idx << " token " << t;
            }
            ++embed_rows_seen;
        } else {
            for (int32_t t = start; t < end; ++t) {
                EXPECT_NE(batch.slot_mapping[t], -1)
                    << "GENERATE row " << out_idx << " token " << t;
                EXPECT_GE(batch.slot_mapping[t], 0);
            }
            ++generate_rows_seen;
        }
    }
    EXPECT_EQ(embed_rows_seen, 2);
    EXPECT_EQ(generate_rows_seen, 2);

    // sample_indices covers all 4 rows (last token of each).
    for (int32_t out_idx = 0; out_idx < batch.num_reqs; ++out_idx) {
        int32_t expected = batch.query_start_loc[out_idx + 1] - 1;
        EXPECT_EQ(batch.sample_indices[out_idx], expected);
    }

    // embed_req_indices entries point at EMBED rows only.
    for (int32_t k = 0; k < batch.num_embed_reqs; ++k) {
        int32_t row = batch.embed_req_indices[k];
        ASSERT_GE(row, 0);
        ASSERT_LT(row, batch.num_reqs);
        uint64_t rid = batch.req_ids[row];
        EXPECT_TRUE(rid == 20 || rid == 21) << "row " << row << " rid " << rid;
        EXPECT_EQ(batch.embed_req_ids[k], rid);
    }
}

TEST_F(BatchAssemblerTest, ChunkedEmbedNoEmit) {
    // One EMBED req of length 200 with a 128-token chunk budget. First
    // schedule step processes 128 tokens; embed-index population must emit
    // NOTHING because prefill is incomplete. Second step completes prefill
    // and emits one entry.
    SchedulerPolicy policy;
    policy.chunk_fn = [](const RequestView& v, int32_t budget) -> int32_t {
        int32_t remaining = v.num_prompt_tokens + v.num_output_tokens
                            - v.num_computed_tokens;
        return std::min(std::min(128, budget), remaining);
    };
    scheduler_->set_policy(std::move(policy));

    addEmbedRequest(*scheduler_, 1, 200);

    const auto& s1 = scheduler_->schedule();
    auto b1 = assembler_->assemble(s1, *block_mgr_, *scheduler_);
    EXPECT_EQ(b1.num_reqs, 1);
    EXPECT_EQ(b1.num_tokens, 128);
    EXPECT_EQ(b1.num_embed_reqs, 0);  // chunked — first chunk emits nothing

    // Empty model output (no sampler tokens for EMBED).
    ModelOutput empty;
    empty.num_requests = 0;
    scheduler_->update_from_output(empty);

    // Request should still be running, not retired (prefill not done yet).
    EXPECT_EQ(scheduler_->num_running(), 1);
    auto fin_mid = scheduler_->drain_finished();
    EXPECT_EQ(fin_mid.size(), 0u);

    const auto& s2 = scheduler_->schedule();
    auto b2 = assembler_->assemble(s2, *block_mgr_, *scheduler_);
    EXPECT_EQ(b2.num_reqs, 1);
    EXPECT_EQ(b2.num_tokens, 72);  // remaining 200 - 128
    EXPECT_EQ(b2.num_embed_reqs, 1);
    EXPECT_EQ(b2.embed_token_starts[0], 0);
    EXPECT_EQ(b2.embed_token_ends[0], 72);
    EXPECT_EQ(b2.embed_req_ids[0], 1u);

    // All slot mappings for the embed request are sentinels in both steps.
    for (int32_t t = 0; t < b1.num_tokens; ++t) EXPECT_EQ(b1.slot_mapping[t], -1);
    for (int32_t t = 0; t < b2.num_tokens; ++t) EXPECT_EQ(b2.slot_mapping[t], -1);
}

TEST_F(BatchAssemblerTest, LogitBitmaskAssembly) {
    // 1. Create a request with grammar
    std::vector<std::string> vocab_list(vocab_size_);
    for(int i=0; i<vocab_size_; ++i) vocab_list[i] = "token_" + std::to_string(i);
    xgrammar::TokenizerInfo tokenizer_info(vocab_list, xgrammar::VocabType::RAW, vocab_size_, std::vector<int32_t>{vocab_size_-1});
    xgrammar::GrammarCompiler compiler(tokenizer_info);
    auto compiled = compiler.CompileRegex("token_10");
    auto grammar = std::make_shared<GrammarState>(compiled);

    std::vector<int32_t> tokens = {1, 2, 3};
    scheduler_->add_request(1, tokens.data(), 3, 10, TaskType::GENERATE, grammar);

    // 2. Schedule and assemble
    const auto& sched = scheduler_->schedule();
    auto batch = assembler_->assemble(sched, *block_mgr_, *scheduler_);

    EXPECT_EQ(batch.num_reqs, 1);
    ASSERT_NE(batch.logit_bitmasks, nullptr);

    // 3. Verify bitmask for token_10 (id 10)
    int bit_idx = 10 % 32;
    int word_idx = 10 / 32;
    uint32_t word = batch.logit_bitmasks[word_idx];
    EXPECT_TRUE(word & (1u << bit_idx));

    // Check id 11 (should be disallowed by "token_10" regex)
    EXPECT_FALSE(word & (1u << (11 % 32)));
}

// Token mask: the mask is written only for grammar rows and for the rows they
// leave. A request with no grammar that lands on a row a grammar used earlier
// in the same buffer set must still see all ones, with double buffering on.
TEST_F(BatchAssemblerTest, StaleMaskIsResetForTheNextRequest) {
    std::vector<std::string> vocab_list(vocab_size_);
    for (int i = 0; i < vocab_size_; ++i) vocab_list[i] = "token_" + std::to_string(i);
    xgrammar::TokenizerInfo info(vocab_list, xgrammar::VocabType::RAW, vocab_size_,
                                 std::vector<int32_t>{vocab_size_ - 1});
    xgrammar::GrammarCompiler compiler(info);
    auto grammar = std::make_shared<GrammarState>(compiler.CompileRegex("token_10"));
    assembler_->set_double_buffered(true);
    const int32_t words = (vocab_size_ + 31) / 32;
    auto all_ones = [&](const BatchAssembler::AssembledBatch& b) {
        for (int32_t i = 0; i < b.num_reqs * words; ++i)
            if (b.logit_bitmasks[i] != 0xFFFFFFFFu) return false;
        return true;
    };
    uint64_t id1[] = {1};
    int32_t tok[] = {7};
    bool done[] = {true};

    // Step 1 (set 0): the grammar request writes row 0.
    std::vector<int32_t> p1 = {1, 2, 3};
    scheduler_->add_request(1, p1.data(), 3, 10, TaskType::GENERATE, grammar);
    auto b1 = assembler_->assemble(scheduler_->schedule(), *block_mgr_, *scheduler_);
    ASSERT_EQ(b1.num_reqs, 1);
    EXPECT_EQ(b1.num_grammar_rows, 1);
    EXPECT_FALSE(all_ones(b1)) << "the grammar restricts row 0";
    scheduler_->update_from_output(ModelOutput{1, id1, nullptr, tok, done});
    scheduler_->drain_finished();

    // Steps 2 (set 1) and 3 (set 0, row 0 last held the grammar's mask): a
    // request with no grammar sees all ones on both.
    addRequest(2, 3);
    uint64_t id2[] = {2};
    bool more[] = {false};
    for (int step = 0; step < 2; ++step) {
        auto b = assembler_->assemble(scheduler_->schedule(), *block_mgr_, *scheduler_);
        ASSERT_EQ(b.num_reqs, 1) << step;
        EXPECT_EQ(b.num_grammar_rows, 0) << step;
        EXPECT_TRUE(all_ones(b)) << "stale grammar mask on step " << step;
        scheduler_->update_from_output(ModelOutput{1, id2, nullptr, tok, more});
    }
}

// --- Gap 3: cascade-attention metadata ---

TEST_F(BatchAssemblerTest, CascadeZeroForSingleDecode) {
    addRequest(1, 16);
    scheduler_->schedule();
    uint64_t ids[] = {1};
    int32_t tokens[] = {42};
    bool finished[] = {false};
    scheduler_->update_from_output(ModelOutput{1, ids, nullptr, tokens, finished});

    const auto& sched = scheduler_->schedule();
    auto batch = assembler_->assemble(sched, *block_mgr_, *scheduler_);
    // A single decoding request can never trigger cascade.
    EXPECT_EQ(batch.num_cascade_blocks, 0);
}

TEST(BatchAssemblerCascadeTest, CountsSharedPrefixAcrossDecodes) {
    const int32_t block_size = 16, num_blocks = 200, max_seqs = 32;
    const int32_t max_blocks_per_seq = 64, max_tokens = 1024, vocab = 1000;
    BlockManager bm(num_blocks, block_size, max_seqs, /*enable_caching=*/true);
    SchedulerCore sched(bm, max_tokens, max_seqs, block_size, /*enable_caching=*/true);
    BatchAssembler asmblr(max_seqs, max_blocks_per_seq, max_tokens, block_size, vocab);

    // Identical 32-token prefix => 2 shared blocks once cached.
    std::vector<int32_t> toks(32);
    for (int i = 0; i < 32; ++i) toks[i] = 7000 + i;

    sched.add_request(1, toks.data(), 32, 64);
    sched.schedule();
    {
        uint64_t ids[] = {1}; int32_t t[] = {42}; bool f[] = {false};
        sched.update_from_output(ModelOutput{1, ids, nullptr, t, f});
    }
    // req1 now decoding with its prefix cached; req2 shares it via cache hit.
    sched.add_request(2, toks.data(), 32, 64);
    sched.schedule();
    {
        uint64_t ids[] = {1, 2}; int32_t t[] = {43, 44}; bool f[] = {false, false};
        sched.update_from_output(ModelOutput{2, ids, nullptr, t, f});
    }
    const auto& s = sched.schedule();
    auto batch = asmblr.assemble(s, bm, sched);
    if (batch.num_decodes >= 2) {
        // Both decoders share the 2-block prompt prefix.
        EXPECT_GE(batch.num_cascade_blocks, 1);
        EXPECT_LE(batch.num_cascade_blocks, 2);
    }
}

BatchAssembler::AssembledBatch runCascadeGateTestSetup(BatchAssembler& asmblr) {
    const int32_t block_size = 16, num_blocks = 200, max_seqs = 32;
    const int32_t max_tokens = 1024;
    BlockManager bm(num_blocks, block_size, max_seqs, /*enable_caching=*/true);
    SchedulerCore sched(bm, max_tokens, max_seqs, block_size, /*enable_caching=*/true);

    // Identical 32-token prefix => 2 shared blocks once cached.
    std::vector<int32_t> toks(32);
    for (int i = 0; i < 32; ++i) toks[i] = 7000 + i;

    sched.add_request(1, toks.data(), 32, 64);
    sched.schedule();
    {
        uint64_t ids[] = {1}; int32_t t[] = {42}; bool f[] = {false};
        sched.update_from_output(ModelOutput{1, ids, nullptr, t, f});
    }
    // req1 now decoding with its prefix cached; req2 shares it via cache hit.
    sched.add_request(2, toks.data(), 32, 64);
    sched.schedule();
    {
        uint64_t ids[] = {1, 2}; int32_t t[] = {43, 44}; bool f[] = {false, false};
        sched.update_from_output(ModelOutput{2, ids, nullptr, t, f});
    }
    const auto& s = sched.schedule();
    return asmblr.assemble(s, bm, sched);
}

TEST(BatchAssemblerCascadeGate, AutoEngagesOnSharedPrefix) {
    const int32_t max_seqs = 32, max_blocks_per_seq = 64, max_tokens = 1024, block_size = 16, vocab = 1000;
    // cascade_mode=1: AUTO mode.
    // cascade_min_prefix_blocks=1: requires at least 1 shared prefix block to engage.
    // cascade_min_seqs=2: requires at least 2 co-decoding sequences to engage.
    // cascade_max_seqs=64: allows up to 64 sequences.
    // Result: 2 decodes (>=2) and 2 shared blocks (>=1) => auto engages (should_cascade=1).
    BatchAssembler asmblr(max_seqs, max_blocks_per_seq, max_tokens, block_size, vocab,
                         /*cascade_mode=*/1,
                         /*cascade_min_prefix_blocks=*/1,
                         /*cascade_min_seqs=*/2,
                         /*cascade_max_seqs=*/64);
    auto batch = runCascadeGateTestSetup(asmblr);
    if (batch.num_decodes >= 2) {
        EXPECT_EQ(batch.should_cascade, 1);
    }
}

TEST(BatchAssemblerCascadeGate, OnModeEngagesWithForcedThreshold) {
    const int32_t max_seqs = 32, max_blocks_per_seq = 64, max_tokens = 1024, block_size = 16, vocab = 1000;
    // cascade_mode=2: ON mode (forces minimum prefix blocks threshold to 1, ignoring cascade_min_prefix_blocks).
    // cascade_min_prefix_blocks=48: would block in AUTO mode, but ignored in ON mode (mode 2).
    // cascade_min_seqs=2: requires at least 2 co-decoding sequences.
    // cascade_max_seqs=64: allows up to 64 sequences.
    // Result: 2 decodes (>=2) and 2 shared blocks (>=1 threshold in ON mode) => engages (should_cascade=1).
    BatchAssembler asmblr(max_seqs, max_blocks_per_seq, max_tokens, block_size, vocab,
                         /*cascade_mode=*/2,
                         /*cascade_min_prefix_blocks=*/48,
                         /*cascade_min_seqs=*/2,
                         /*cascade_max_seqs=*/64);
    auto batch = runCascadeGateTestSetup(asmblr);
    if (batch.num_decodes >= 2) {
        EXPECT_EQ(batch.should_cascade, 1);
    }
}

TEST(BatchAssemblerCascadeGate, OffModeNeverEngages) {
    const int32_t max_seqs = 32, max_blocks_per_seq = 64, max_tokens = 1024, block_size = 16, vocab = 1000;
    // cascade_mode=0: OFF mode.
    // cascade_min_prefix_blocks=1: requires at least 1 shared block.
    // cascade_min_seqs=2: requires at least 2 decodes.
    // cascade_max_seqs=64: allows up to 64 sequences.
    // Result: even though decodes >= 2 and shared blocks >= 1, OFF mode prevents engagement (should_cascade=0).
    BatchAssembler asmblr(max_seqs, max_blocks_per_seq, max_tokens, block_size, vocab,
                         /*cascade_mode=*/0,
                         /*cascade_min_prefix_blocks=*/1,
                         /*cascade_min_seqs=*/2,
                         /*cascade_max_seqs=*/64);
    auto batch = runCascadeGateTestSetup(asmblr);
    if (batch.num_decodes >= 2) {
        EXPECT_EQ(batch.should_cascade, 0);
    }
}

TEST(BatchAssemblerCascadeGate, AutoBelowPrefixThresholdDoesNotEngage) {
    const int32_t max_seqs = 32, max_blocks_per_seq = 64, max_tokens = 1024, block_size = 16, vocab = 1000;
    // cascade_mode=1: AUTO mode.
    // cascade_min_prefix_blocks=48: requires at least 48 shared blocks to engage.
    // cascade_min_seqs=2: requires at least 2 decodes.
    // cascade_max_seqs=64: allows up to 64 sequences.
    // Result: we only have 2 shared blocks, which is < 48 threshold => does not engage (should_cascade=0).
    BatchAssembler asmblr(max_seqs, max_blocks_per_seq, max_tokens, block_size, vocab,
                         /*cascade_mode=*/1,
                         /*cascade_min_prefix_blocks=*/48,
                         /*cascade_min_seqs=*/2,
                         /*cascade_max_seqs=*/64);
    auto batch = runCascadeGateTestSetup(asmblr);
    if (batch.num_decodes >= 2) {
        EXPECT_EQ(batch.should_cascade, 0);
    }
}

TEST(BatchAssemblerCascadeGate, BelowMinSeqsDoesNotEngage) {
    const int32_t max_seqs = 32, max_blocks_per_seq = 64, max_tokens = 1024, block_size = 16, vocab = 1000;
    // cascade_mode=1: AUTO mode.
    // cascade_min_prefix_blocks=1: requires at least 1 shared block.
    // cascade_min_seqs=4: requires at least 4 decodes to engage.
    // cascade_max_seqs=64: allows up to 64 sequences.
    // Result: we have 2 decodes, which is < 4 min_seqs threshold => does not engage (should_cascade=0).
    BatchAssembler asmblr(max_seqs, max_blocks_per_seq, max_tokens, block_size, vocab,
                         /*cascade_mode=*/1,
                         /*cascade_min_prefix_blocks=*/1,
                         /*cascade_min_seqs=*/4,
                         /*cascade_max_seqs=*/64);
    auto batch = runCascadeGateTestSetup(asmblr);
    if (batch.num_decodes >= 2) {
        EXPECT_EQ(batch.should_cascade, 0);
    }
}

TEST(BatchAssemblerCascadeGate, AboveMaxSeqsDoesNotEngage) {
    const int32_t max_seqs = 32, max_blocks_per_seq = 64, max_tokens = 1024, block_size = 16, vocab = 1000;
    // cascade_mode=1: AUTO mode.
    // cascade_min_prefix_blocks=1: requires at least 1 shared block.
    // cascade_min_seqs=1: requires at least 1 decode.
    // cascade_max_seqs=1: allows up to 1 decode.
    // Result: we have 2 decodes, which exceeds the max_seqs threshold of 1 => does not engage (should_cascade=0).
    BatchAssembler asmblr(max_seqs, max_blocks_per_seq, max_tokens, block_size, vocab,
                         /*cascade_mode=*/1,
                         /*cascade_min_prefix_blocks=*/1,
                         /*cascade_min_seqs=*/1,
                         /*cascade_max_seqs=*/1);
    auto batch = runCascadeGateTestSetup(asmblr);
    if (batch.num_decodes >= 2) {
        EXPECT_EQ(batch.should_cascade, 0);
    }
}

} // namespace
} // namespace tnd

namespace tnd {

TEST_F(BatchAssemblerTest, ChunkedGenerateRowMetadata) {
    // GENERATE chunk rows: positions, slot_mapping, seq_lens, query_start_loc,
    // and sample_indices for chunk 2 of a chunked prefill (num_computed > 0).
    // No test asserted these fields for C>0 before (only EMBED's no-emit).
    SchedulerPolicy policy;
    policy.chunk_fn = [](const RequestView& v, int32_t budget) -> int32_t {
        int32_t remaining = v.num_prompt_tokens + v.num_output_tokens
                            - v.num_computed_tokens;
        return std::min(std::min(128, budget), remaining);
    };
    scheduler_->set_policy(std::move(policy));

    std::vector<int32_t> tokens(200);
    for (int i = 0; i < 200; ++i) tokens[i] = i + 1;
    scheduler_->add_request(1, tokens.data(), 200, /*max_output=*/4);

    // Chunk 1: 128 tokens at positions 0..127.
    const auto& s1 = scheduler_->schedule();
    auto b1 = assembler_->assemble(s1, *block_mgr_, *scheduler_);
    ASSERT_EQ(b1.num_reqs, 1);
    EXPECT_EQ(b1.num_tokens, 128);
    EXPECT_EQ(b1.seq_lens[0], 128);           // C + N = 0 + 128
    EXPECT_EQ(b1.query_start_loc[0], 0);
    EXPECT_EQ(b1.query_start_loc[1], 128);
    EXPECT_EQ(b1.positions[0], 0);
    EXPECT_EQ(b1.positions[127], 127);
    EXPECT_EQ(b1.token_ids[0], 1);
    EXPECT_EQ(b1.token_ids[127], 128);

    ModelOutput empty; empty.num_requests = 0;
    scheduler_->update_from_output(empty);

    // Chunk 2: 72 tokens at positions 128..199, kv_len = 200.
    const auto& s2 = scheduler_->schedule();
    ASSERT_EQ(s2.num_scheduled, 1);
    EXPECT_EQ(s2.num_computed_tokens[0], 128);
    auto b2 = assembler_->assemble(s2, *block_mgr_, *scheduler_);
    ASSERT_EQ(b2.num_reqs, 1);
    EXPECT_EQ(b2.num_tokens, 72);
    EXPECT_EQ(b2.seq_lens[0], 200);           // C + N = 128 + 72 (kv_len)
    EXPECT_EQ(b2.query_start_loc[1] - b2.query_start_loc[0], 72);  // q_len
    EXPECT_EQ(b2.positions[0], 128);          // resumes at C
    EXPECT_EQ(b2.positions[71], 199);
    EXPECT_EQ(b2.token_ids[0], 129);          // copy starts at index C
    EXPECT_EQ(b2.token_ids[71], 200);
    // slot_mapping: position 128 lands in block 8, offset 0 (block_size 16).
    // Slot ids are block_id * block_size + offset; assert intra-chunk
    // contiguity within each block span instead of hardcoding block ids.
    for (int t = 1; t < 72; ++t) {
        if (b2.slot_mapping[t] % 16 != 0) {
            EXPECT_EQ(b2.slot_mapping[t], b2.slot_mapping[t - 1] + 1);
        }
    }
    EXPECT_EQ(b2.slot_mapping[0] % 16, 0);    // 128 % 16 == 0 -> block start
    // sample_indices points at the LAST token of the chunk row (the value is
    // ignored for intermediate chunks — the fold gate drops the sample).
    EXPECT_EQ(b2.sample_indices[0], 71);
}
// Window planes: the plane table is the block table mapped through plane_of,
// and it is absent when planes are off.
TEST_F(BatchAssemblerTest, ThePlaneTableMirrorsTheBlockTable) {
    addRequest(1, 40);
    {
        const auto& sched = scheduler_->schedule();
        auto batch = assembler_->assemble(sched, *block_mgr_, *scheduler_);
        EXPECT_EQ(batch.window_plane_table, nullptr);
    }
    auto bm = std::make_unique<BlockManager>(num_blocks_, block_size_, 256, false);
    bm->enable_window_planes(16, block_size_);
    SchedulerCore sch(*bm, max_tokens_, max_seqs_, block_size_, false);
    std::vector<int32_t> t(40, 3);
    sch.add_request(9, t.data(), 40, 8);
    const auto& sched = sch.schedule();
    auto batch = assembler_->assemble(sched, *bm, sch);
    ASSERT_NE(batch.window_plane_table, nullptr);
    for (int32_t j = 0; j < max_blocks_per_seq_; ++j) {
        const int32_t blk = j < 3 ? batch.block_table[j] : -1;
        const int32_t want = j < 3 ? bm->plane_of(blk) : -1;
        EXPECT_EQ(batch.window_plane_table[j], want) << "column " << j;
    }
    EXPECT_EQ(batch.window_plane_table[0], -1);   // block 0 is behind the window of 40
    EXPECT_GE(batch.window_plane_table[1], 0);
    EXPECT_GE(batch.window_plane_table[2], 0);
}

// ---- Decode rows of more than one token, draft slots, spec_k ----
//
// MTP verify rows in the merged step, build steps 1-2. The
// scheduler does not yet label a verify row decode (build step 5), so the
// multi-token decode rows below are built by hand.
namespace {

// Admit `n` requests with `prompt_len`-token prompts (ids 1..n, token ids
// id * 1000 + i), run their prefill and fold one sampled token (42) each.
// Returns each request's internal index, in id order. Every request then holds
// prompt_len + 1 real tokens and blocks for positions [0, prompt_len).
std::vector<int32_t> prefill_and_fold(SchedulerCore& sch, int32_t n,
                                      int32_t prompt_len, int32_t K = 0) {
    for (int32_t id = 1; id <= n; ++id) {
        std::vector<int32_t> t(prompt_len);
        for (int32_t i = 0; i < prompt_len; ++i) t[i] = id * 1000 + i;
        sch.add_request(id, t.data(), prompt_len, 64, TaskType::GENERATE,
                        nullptr, K);
    }
    const auto& s = sch.schedule();
    std::vector<int32_t> idx(n);
    std::vector<uint64_t> ids(s.req_ids.begin(), s.req_ids.begin() + s.num_scheduled);
    for (int32_t i = 0; i < s.num_scheduled; ++i)
        idx[s.req_ids[i] - 1] = s.req_indices[i];
    std::vector<int32_t> toks(ids.size(), 42);
    std::unique_ptr<bool[]> fin(new bool[ids.size()]());
    sch.update_from_output(ModelOutput{static_cast<int32_t>(ids.size()), ids.data(),
                                       nullptr, toks.data(), fin.get()});
    return idx;
}

struct HandRow {
    int32_t req_index;
    int32_t computed;
    int32_t n;
    bool prefill;
    int32_t spec_k;
};

ScheduleResult hand_schedule(const std::vector<HandRow>& rows) {
    ScheduleResult r;
    r.resize(8, 8);
    for (const HandRow& row : rows) {
        const int32_t k = r.num_scheduled++;
        r.req_ids[k] = static_cast<uint64_t>(100 + k);
        r.req_indices[k] = row.req_index;
        r.num_scheduled_tokens[k] = row.n;
        r.num_computed_tokens[k] = row.computed;
        r.is_new_request[k] = false;
        r.is_prefill[k] = row.prefill;
        r.emits_token[k] = 1;
        r.spec_k[k] = row.spec_k;
        r.total_tokens += row.n;
    }
    return r;
}

template <size_t N>
void expect_values(const int32_t* got, const int32_t (&want)[N], const char* what) {
    for (size_t i = 0; i < N; ++i) EXPECT_EQ(got[i], want[i]) << what << "[" << i << "]";
}

// The batch's counts, in one comparison:
// {num_reqs, num_tokens, num_decodes, num_prefills, num_decode_tokens, num_spec_rows}.
void expect_counts(const BatchAssembler::AssembledBatch& b, const std::vector<int32_t>& want) {
    const std::vector<int32_t> got = {b.num_reqs, b.num_tokens, b.num_decodes,
                                      b.num_prefills, b.num_decode_tokens, b.num_spec_rows};
    EXPECT_EQ(got, want) << "{reqs, tokens, decodes, prefills, decode_tokens, spec_rows}";
}

int32_t count_prefill_rows(const ScheduleResult& s) {
    int32_t n = 0;
    for (int32_t i = 0; i < s.num_scheduled; ++i) n += s.is_prefill[i] ? 1 : 0;
    return n;
}

// Fold one step: every row that emits a token samples token 7.
void fold_emitting_rows(SchedulerCore& sch, const ScheduleResult& s) {
    std::vector<uint64_t> ids;
    for (int32_t i = 0; i < s.num_scheduled; ++i)
        if (s.emits_token[i]) ids.push_back(s.req_ids[i]);
    std::vector<int32_t> toks(ids.size(), 7);
    std::unique_ptr<bool[]> fin(new bool[ids.size() + 1]());
    sch.update_from_output(ModelOutput{static_cast<int32_t>(ids.size()), ids.data(),
                                       nullptr, toks.data(), fin.get()});
}

// What the one-token decode loop wrote before decode rows could hold more
// than one token: row i is token i, at position seq_len - 1, sampled from
// itself. No row carries drafts.
void expect_one_token_decode_region(const BatchAssembler::AssembledBatch& b) {
    EXPECT_EQ(b.num_decode_tokens, b.num_decodes);
    EXPECT_EQ(b.num_spec_rows, 0);
    for (int32_t i = 0; i < b.num_reqs; ++i) EXPECT_EQ(b.spec_k[i], 0) << i;
    for (int32_t i = 0; i < b.num_decodes; ++i) {
        EXPECT_EQ(b.query_start_loc[i], i);
        EXPECT_EQ(b.positions[i], b.seq_lens[i] - 1);
        EXPECT_EQ(b.sample_indices[i], i);
    }
}

}  // namespace

// A decode region of a 1-token row and a 2-token row (one confirmed token,
// one draft), then a prompt row. Each decode row's positions end at
// seq_len - 1 and it samples from its last token.
TEST_F(BatchAssemblerTest, DecodeRegionHoldsMultiTokenRows) {
    const auto idx = prefill_and_fold(*scheduler_, 3, 20);
    // The prompt row comes first, so the reorder has to move it.
    const ScheduleResult s = hand_schedule({{idx[2], 0, 20, true, 0},
                                            {idx[0], 20, 1, false, 0},
                                            {idx[1], 20, 2, false, 1}});
    auto b = assembler_->assemble(s, *block_mgr_, *scheduler_);
    expect_counts(b, {3, 23, 2, 1, 3, 1});
    EXPECT_EQ(b.max_seq_len, 22);
    expect_values(b.query_start_loc, {0, 1, 3, 23}, "query_start_loc");
    expect_values(b.seq_lens, {21, 22, 20}, "seq_lens");
    expect_values(b.sample_indices, {0, 2, 22}, "sample_indices");
    expect_values(b.spec_k, {0, 1, 0}, "spec_k");
    expect_values(b.positions, {20, 20, 21, 0, 1}, "positions");
    EXPECT_EQ(b.positions[22], 19);
    // Confirmed tokens are the sampled 42; the draft slot is 0.
    expect_values(b.token_ids, {42, 42, 0, 3000}, "token_ids");
    // The draft's slot follows its confirmed token's slot in the same block.
    EXPECT_EQ(b.slot_mapping[2], b.slot_mapping[1] + 1);
}

// Decode pads appended after a 2-token decode row: each pad is one token at
// position 0 and samples from itself; num_decode_tokens counts the pads.
TEST_F(BatchAssemblerTest, DecodePadsFollowAMultiTokenDecodeRow) {
    const auto idx = prefill_and_fold(*scheduler_, 2, 20);
    const ScheduleResult s = hand_schedule({{idx[0], 20, 1, false, 0},
                                            {idx[1], 20, 2, false, 1}});
    auto b = assembler_->assemble(s, *block_mgr_, *scheduler_,
                                  /*pad_to_tokens=*/5, /*pad_as_prefill=*/false);
    expect_counts(b, {4, 5, 4, 0, 5, 1});
    expect_values(b.query_start_loc, {0, 1, 3, 4, 5}, "query_start_loc");
    expect_values(b.sample_indices, {0, 2, 3, 4}, "sample_indices");
    expect_values(b.spec_k, {0, 1, 0, 0}, "spec_k");
    expect_values(b.positions, {20, 20, 21, 0, 0}, "positions");
}

// A verify row from the real scheduler (K = 1). The step before left a
// prompt's large ids in the token buffer; the verify row's draft slot reads 0
// and its confirmed token is the sampled one. The row carries a draft, so
// the scheduler labels it decode: it is the decode region's one verify row.
TEST_F(BatchAssemblerTest, DraftSlotsReadZero) {
    prefill_and_fold(*scheduler_, 1, 32, /*K=*/1);
    {
        // Fill slots 0..31 with ids >= 5000 (outside this vocab of 1000).
        BlockManager bm(num_blocks_, block_size_, 256, false);
        SchedulerCore other(bm, max_tokens_, max_seqs_, block_size_, false);
        std::vector<int32_t> big(32);
        for (int i = 0; i < 32; ++i) big[i] = 5000 + i;
        other.add_request(7, big.data(), 32, 4);
        auto filler = assembler_->assemble(other.schedule(), bm, other);
        ASSERT_EQ(filler.token_ids[1], 5001);
    }
    const auto& s = scheduler_->schedule();
    ASSERT_EQ(s.num_scheduled, 1);
    ASSERT_EQ(s.num_scheduled_tokens[0], 2);
    ASSERT_EQ(s.spec_k[0], 1);
    auto b = assembler_->assemble(s, *block_mgr_, *scheduler_);
    expect_values(b.token_ids, {42, 0}, "token_ids");
    expect_values(b.positions, {32, 33}, "positions");
    EXPECT_EQ(b.sample_indices[0], 1);
    EXPECT_EQ(b.spec_k[0], 1);
    expect_counts(b, {1, 2, 1, 0, 2, 1});
}

// The three-group order from the real scheduler: 1-token decode rows, then
// verify rows, then prompt rows, each group in schedule order. Requests 1 and
// 3 speculate (K = 1), request 2 does not, and request 4 is a new prompt.
// Every per-row value travels with its row.
TEST_F(BatchAssemblerTest, DecodeRegionHoldsVerifyRows) {
    for (uint64_t id = 1; id <= 3; ++id) {
        std::vector<int32_t> p(16, static_cast<int32_t>(100 * id));
        scheduler_->add_request(id, p.data(), 16, 32, TaskType::GENERATE, nullptr,
                                /*num_spec_tokens=*/id == 2 ? 0 : 1);
    }
    fold_emitting_rows(*scheduler_, scheduler_->schedule());
    std::vector<int32_t> p4(10, 400);
    scheduler_->add_request(4, p4.data(), 10, 32);
    const auto& s = scheduler_->schedule();
    ASSERT_EQ(s.num_scheduled, 4);
    // The schedule's order: 1 (verify), 2 (decode), 3 (verify), 4 (prompt).
    const std::vector<uint64_t> sched_order(s.req_ids.begin(), s.req_ids.begin() + 4);
    ASSERT_EQ(sched_order, (std::vector<uint64_t>{1, 2, 3, 4}));
    auto b = assembler_->assemble(s, *block_mgr_, *scheduler_);
    const std::vector<uint64_t> rows(b.req_ids, b.req_ids + 4);
    EXPECT_EQ(rows, (std::vector<uint64_t>{2, 1, 3, 4}));
    expect_counts(b, {4, 15, 3, 1, 5, 2});
    expect_values(b.spec_k, {0, 1, 1, 0}, "spec_k");
    expect_values(b.query_start_loc, {0, 1, 3, 5, 15}, "query_start_loc");
    expect_values(b.seq_lens, {17, 18, 18, 10}, "seq_lens");
    expect_values(b.sample_indices, {0, 2, 4, 14}, "sample_indices");
    expect_values(b.positions, {16, 16, 17, 16, 17, 0}, "positions");
    expect_values(b.token_ids, {7, 7, 0, 7, 0, 400}, "token_ids");
    // Each row's block table row and slots are its own request's.
    for (int32_t r = 0; r < 4; ++r) {
        const int32_t idx = b.req_indices[r];
        std::vector<int32_t> want(max_blocks_per_seq_);
        block_mgr_->write_block_table_row(idx, want.data(), max_blocks_per_seq_);
        const std::vector<int32_t> got(b.block_table + r * max_blocks_per_seq_,
                                       b.block_table + (r + 1) * max_blocks_per_seq_);
        EXPECT_EQ(got, want) << "row " << r;
        const int32_t first = b.query_start_loc[r];
        EXPECT_EQ(b.slot_mapping[first], want[b.positions[first] / block_size_] * block_size_ +
                                             b.positions[first] % block_size_)
            << "row " << r;
    }
}

// Pad mode (set_pad_decode_rows, DeepSeek-V4 MTP): request 2 (K = 0) has no
// draft, so its 1-token decode row gets a dead second position (token 0, slot
// -1, position 0) and samples its first; request 1 verifies; request 3 is a
// prompt. seq_len and max_seq_len stay; the fold advances request 2 by one
// token. With one budget token left the row waits. A convoy batch
// (pad_to_tokens > 0) is padded the same way, and the convoy's own pad rows
// (prompt-shaped, never pairs) come after every real row. Pad mode off
// assembles today's layout, on a convoy batch too.
TEST_F(BatchAssemblerTest, PadModeGivesEveryDecodeRowTwoPositions) {
    scheduler_->set_pad_decode_rows(true);
    assembler_->set_pad_decode_rows(true);
    for (uint64_t id = 1; id <= 2; ++id) {
        std::vector<int32_t> p(16, static_cast<int32_t>(100 * id));
        scheduler_->add_request(id, p.data(), 16, 32, TaskType::GENERATE, nullptr,
                                /*num_spec_tokens=*/id == 1 ? 1 : 0);
    }
    fold_emitting_rows(*scheduler_, scheduler_->schedule());
    std::vector<int32_t> p3(10, 300);
    scheduler_->add_request(3, p3.data(), 10, 32);
    const ScheduleResult s = scheduler_->schedule();
    ASSERT_EQ(s.num_scheduled, 3);
    auto b = assembler_->assemble(s, *block_mgr_, *scheduler_);
    EXPECT_EQ(std::vector<uint64_t>(b.req_ids, b.req_ids + 3), (std::vector<uint64_t>{2, 1, 3}));
    expect_counts(b, {3, 14, 2, 1, 4, 2});
    EXPECT_EQ(b.max_seq_len, 18);
    expect_values(b.spec_k, {0, 1, 0}, "spec_k");
    expect_values(b.query_start_loc, {0, 2, 4, 14}, "query_start_loc");
    expect_values(b.seq_lens, {17, 18, 10}, "seq_lens");
    expect_values(b.sample_indices, {0, 3, 13}, "sample_indices");
    expect_values(b.positions, {16, 0, 16, 17, 0}, "positions");
    expect_values(b.token_ids, {7, 0, 7, 0, 300}, "token_ids");
    const int32_t slot0 = b.slot_mapping[0];
    EXPECT_GE(slot0, 0);
    EXPECT_EQ(b.slot_mapping[1], -1);
    const int32_t idx2 = b.req_indices[0];
    // A convoy batch: 13 scheduled tokens + 1 dead position = 14 real tokens
    // (T_r), padded to the group's 17 by one prompt-shaped pad row of 3.
    auto c = assembler_->assemble(s, *block_mgr_, *scheduler_, /*pad_to_tokens=*/17,
                                  /*pad_as_prefill=*/true);
    expect_counts(c, {4, 17, 2, 2, 4, 2});
    EXPECT_EQ(std::vector<uint64_t>(c.req_ids, c.req_ids + 3), (std::vector<uint64_t>{2, 1, 3}));
    EXPECT_TRUE(BatchAssembler::is_pad_req_id(c.req_ids[3], assembler_->max_rows()));
    expect_values(c.spec_k, {0, 1, 0, 0}, "convoy spec_k");
    expect_values(c.query_start_loc, {0, 2, 4, 14, 17}, "convoy query_start_loc");
    expect_values(c.sample_indices, {0, 3, 13, 16}, "convoy sample_indices");
    expect_values(c.positions, {16, 0, 16, 17, 0}, "convoy positions");
    expect_values(c.token_ids, {7, 0, 7, 0, 300}, "convoy token_ids");
    EXPECT_EQ(c.slot_mapping[0], slot0);
    EXPECT_EQ(c.slot_mapping[1], -1) << "the dead position writes no KV";
    for (int32_t t = 14; t < 17; ++t) {
        EXPECT_EQ(c.slot_mapping[t], -1) << "convoy pad token " << t;
        EXPECT_EQ(c.positions[t], t - 14) << "a convoy pad row is prompt-shaped, not a pair";
    }
    // A width that leaves the dead position out is refused loudly.
    EXPECT_THROW(assembler_->assemble(s, *block_mgr_, *scheduler_, /*pad_to_tokens=*/13,
                                      /*pad_as_prefill=*/true),
                 std::runtime_error);
    // Pad mode off: the layout a fresh assembler writes, on a convoy batch too.
    // c_off checks the six counts only: the depth of the assertion this
    // replaced (2026-12-03), not a byte-for-byte check of the convoy layout.
    assembler_->set_pad_decode_rows(false);
    auto c_off = assembler_->assemble(s, *block_mgr_, *scheduler_, /*pad_to_tokens=*/13,
                                      /*pad_as_prefill=*/true);
    expect_counts(c_off, {3, 13, 2, 1, 3, 1});
    auto off = assembler_->assemble(s, *block_mgr_, *scheduler_);
    BatchAssembler fresh(max_seqs_, max_blocks_per_seq_, max_tokens_, block_size_, vocab_size_);
    auto ref = fresh.assemble(s, *block_mgr_, *scheduler_);
    expect_counts(off, {3, 13, 2, 1, 3, 1});
    EXPECT_TRUE(std::equal(off.positions, off.positions + 13, ref.positions));
    EXPECT_TRUE(std::equal(off.slot_mapping, off.slot_mapping + 13, ref.slot_mapping));
    EXPECT_TRUE(std::equal(off.token_ids, off.token_ids + 13, ref.token_ids));
    EXPECT_TRUE(std::equal(off.query_start_loc, off.query_start_loc + 4, ref.query_start_loc));
    EXPECT_TRUE(std::equal(off.sample_indices, off.sample_indices + 3, ref.sample_indices));
    // The fold advances request 2 by its one real token.
    fold_emitting_rows(*scheduler_, s);
    EXPECT_EQ(scheduler_->get_request_by_index(idx2).num_computed_tokens, 17);
    EXPECT_EQ(scheduler_->get_request_by_index(idx2).token_ids.size(), 18u);
    EXPECT_EQ(slot0 % block_size_, 16 % block_size_);

    // One budget token left after a verify row: the 1-token row waits.
    BlockManager bm(num_blocks_, block_size_, 256, false);
    SchedulerCore tight(bm, /*max_tokens=*/3, max_seqs_, block_size_, false);
    tight.set_pad_decode_rows(true);
    for (uint64_t id = 1; id <= 2; ++id) {
        const int32_t t = static_cast<int32_t>(id);
        tight.add_request(id, &t, 1, 8, TaskType::GENERATE, nullptr, id == 1 ? 1 : 0);
    }
    fold_emitting_rows(tight, tight.schedule());
    const auto& w = tight.schedule();
    ASSERT_EQ(w.num_scheduled, 1);
    EXPECT_EQ(w.req_ids[0], 1u);
    EXPECT_EQ(w.num_scheduled_tokens[0], 2);
    // A one-token budget could never run a padded row: refused.
    SchedulerCore one(bm, /*max_tokens=*/1, max_seqs_, block_size_, false);
    EXPECT_THROW(one.set_pad_decode_rows(true), std::invalid_argument);
}

// Decode-shaped convoy pads (pad_as_prefill false) beside a pair: under pad
// mode a padded row is prefill-class in the report, so a round that holds one
// never asks for decode pads. If it does, the assembler stops loudly. With pad
// mode off the same call pads the 1-token row's round with 1-token rows.
TEST_F(BatchAssemblerTest, PadModeRefusesDecodePadsBesideAPair) {
    scheduler_->set_pad_decode_rows(true);
    assembler_->set_pad_decode_rows(true);
    std::vector<int32_t> p(16, 200);
    scheduler_->add_request(2, p.data(), 16, 32, TaskType::GENERATE, nullptr,
                            /*num_spec_tokens=*/0);
    fold_emitting_rows(*scheduler_, scheduler_->schedule());
    const ScheduleResult s = scheduler_->schedule();
    ASSERT_EQ(s.num_scheduled, 1);
    ASSERT_EQ(s.num_scheduled_tokens[0], 1);
    EXPECT_THROW(assembler_->assemble(s, *block_mgr_, *scheduler_, /*pad_to_tokens=*/4,
                                      /*pad_as_prefill=*/false),
                 std::runtime_error);
    assembler_->set_pad_decode_rows(false);
    auto off = assembler_->assemble(s, *block_mgr_, *scheduler_, /*pad_to_tokens=*/4,
                                    /*pad_as_prefill=*/false);
    expect_counts(off, {4, 4, 4, 0, 4, 0});
}

// A 1-token row whose token is in flight (nothing left to copy) keeps
// whatever its slot held: the zero write touches multi-token rows only.
TEST_F(BatchAssemblerTest, InFlightOneTokenRowIsLeftAlone) {
    const auto idx = prefill_and_fold(*scheduler_, 1, 20);
    {
        // Another engine's prompt puts 9000 in slot 0.
        BlockManager bm(num_blocks_, block_size_, 256, false);
        SchedulerCore other(bm, max_tokens_, max_seqs_, block_size_, false);
        std::vector<int32_t> t = {9000, 9001, 9002, 9003};
        other.add_request(9, t.data(), 4, 4);
        auto filler = assembler_->assemble(other.schedule(), bm, other);
        ASSERT_EQ(filler.token_ids[0], 9000);
    }
    // Request 1 holds 21 real tokens; a row starting at 21 has none to copy.
    const ScheduleResult s = hand_schedule({{idx[0], 21, 1, false, 0}});
    auto b = assembler_->assemble(s, *block_mgr_, *scheduler_);
    EXPECT_EQ(b.row_token_in_flight[0], 1);
    EXPECT_EQ(b.token_ids[0], 9000);
}

// Speculation off: every decode row is one token, so the decode region gets
// exactly the old loop's values (position seq_len - 1, sample index == row,
// query_start_loc[i] == i), spec_k is all 0, num_decode_tokens == num_decodes
// and num_spec_rows == 0, over a run with chunked prompts, decodes and pads.
TEST_F(BatchAssemblerTest, NoSpecDecodeRegionMatchesTheOneTokenLoop) {
    for (uint64_t id = 1; id <= 8; ++id)
        addRequest(id, 10 + 37 * static_cast<int32_t>(id));
    int32_t decode_rows = 0;
    for (int step = 0; step < 40; ++step) {
        const auto& s = scheduler_->schedule();
        if (s.num_scheduled == 0) break;
        const bool has_prefill = count_prefill_rows(s) > 0;
        // Unpadded, then padded (decode pads on a decode-only step).
        for (const int32_t pad : {0, std::min(s.total_tokens + 2, max_tokens_)}) {
            auto b = assembler_->assemble(s, *block_mgr_, *scheduler_, pad, has_prefill);
            expect_one_token_decode_region(b);
            decode_rows += b.num_decodes;
        }
        fold_emitting_rows(*scheduler_, s);
    }
    EXPECT_GT(decode_rows, 40);
}

// ---- Readers of a decode region that holds verify rows (build step 4) ----
//
// After build step 5 the decode region is: 1-token rows, then the rows with
// spec_k > 0. These tests build that layout by hand and check the two readers
// inside the assembler: the cascade and the graph planner's decode count.
namespace {

// The real schedule of three decoding requests that share a 2-block prompt
// through the prefix cache (each one token per row), copied so a test can
// turn its last row into a verify row.
ScheduleResult three_cached_decodes(SchedulerCore& sch) {
    std::vector<int32_t> toks(32);
    for (int i = 0; i < 32; ++i) toks[i] = 7000 + i;
    for (uint64_t id = 1; id <= 3; ++id) {
        sch.add_request(id, toks.data(), 32, 64);
        fold_emitting_rows(sch, sch.schedule());
    }
    return sch.schedule();
}

// Turn row k into a verify row of one confirmed token and one draft.
void make_verify_row(ScheduleResult& s, int32_t k, bool labelled_prefill) {
    s.num_scheduled_tokens[k] += 1;
    s.total_tokens += 1;
    s.spec_k[k] = 1;
    s.is_prefill[k] = labelled_prefill;
}

// What the runner reads from a step's plan: {decode_n, decode_fam,
// decode_route, n_row_plans, then per row plan its row, start and len}.
std::vector<int32_t> plan_seen(const BatchAssembler::AssembledBatch& b) {
    std::vector<int32_t> v = {b.plan->decode_n, b.plan->decode_fam, b.plan->decode_route,
                              b.plan->n_row_plans};
    for (int i = 0; i < b.plan->n_row_plans; ++i) {
        v.push_back(b.row_plans[i].row);
        v.push_back(b.row_plans[i].start);
        v.push_back(b.row_plans[i].len);
    }
    return v;
}

}  // namespace

// The cascade treats every decode row as one token at seq_len - 1. A decode
// region with a verify row gets no cascade; without one it gets the cascade
// it got before.
TEST(BatchAssemblerSpecRows, CascadeIsOffWhenADecodeRowHasDrafts) {
    BlockManager bm(200, 16, 32, /*enable_caching=*/true);
    SchedulerCore sch(bm, 1024, 32, 16, /*enable_caching=*/true);
    BatchAssembler asmblr(32, 64, 1024, 16, 1000, /*cascade_mode=*/2,
                          /*cascade_min_prefix_blocks=*/1, /*cascade_min_seqs=*/2,
                          /*cascade_max_seqs=*/64);
    ScheduleResult s = three_cached_decodes(sch);
    ASSERT_EQ(s.num_scheduled, 3);
    ASSERT_EQ(count_prefill_rows(s), 0);
    auto plain = asmblr.assemble(s, bm, sch);
    expect_counts(plain, {3, 3, 3, 0, 3, 0});
    EXPECT_EQ(plain.should_cascade, 1);
    EXPECT_GE(plain.num_cascade_blocks, 1);

    make_verify_row(s, 2, /*labelled_prefill=*/false);
    auto spec = asmblr.assemble(s, bm, sch);
    expect_counts(spec, {3, 4, 3, 0, 4, 1});
    EXPECT_EQ(spec.should_cascade, 0);
    EXPECT_EQ(spec.num_cascade_blocks, 0);
}

// The graph planner plans rows [0, n) as 1-token decode rows and gets the
// count of the decode rows with drafts. A verify row in the decode region is
// no multi-token row to it: no row plan. Labelled prefill (the form before
// phase R) the same row was planned as one. Beside a later chunk, the chunk
// keeps its plan at its index after the reorder.
TEST(BatchAssemblerSpecRows, ThePlannerPlansNoChunkForAVerifyRow) {
    BlockManager bm(200, 16, 32, /*enable_caching=*/true);
    SchedulerCore sch(bm, 1024, 32, 16, /*enable_caching=*/true);
    BatchAssembler asmblr(32, 64, 1024, 16, 1000);
    graphs::GraphPlanner p;
    graphs::FamilySpec spec;
    spec.max_rows = 64;
    spec.ctx_limit = 100000;
    const int fam = p.add_family(spec);
    for (int32_t r : {1, 2, 4, 8}) p.add_recording(fam, r, 100.0, 0.0, 1000);
    p.start(false);
    asmblr.set_graph_planner(&p);

    const ScheduleResult base = three_cached_decodes(sch);
    ASSERT_EQ(base.num_scheduled, 3);
    auto plain = asmblr.assemble(base, bm, sch);
    EXPECT_EQ(plain.plan->decode_fam, fam);
    EXPECT_EQ(plain.plan->decode_n, 3);
    EXPECT_EQ(plain.plan->n_row_plans, 0);

    ScheduleResult today = base;
    make_verify_row(today, 2, /*labelled_prefill=*/true);
    const auto t = asmblr.assemble(today, bm, sch);
    expect_counts(t, {3, 4, 2, 1, 2, 0});
    const std::vector<int32_t> plan_today = plan_seen(t);

    ScheduleResult flipped = base;
    make_verify_row(flipped, 2, /*labelled_prefill=*/false);
    const auto f = asmblr.assemble(flipped, bm, sch);
    expect_counts(f, {3, 4, 3, 0, 4, 1});
    // labelled prefill, the 2-token row (row 2) is a row plan
    ASSERT_EQ(plan_today.size(), 7u);
    EXPECT_EQ(plan_today[3], 1);
    EXPECT_EQ(plan_today[4], 2);
    EXPECT_EQ(plan_today[6], 2);
    // as a decode row with a draft: the same 2 one-token decode rows, no row plan
    const std::vector<int32_t> want = {2, fam, plan_today[2], 0};
    EXPECT_EQ(plan_seen(f), want);

    // A verify row scheduled first, beside a 1-token row and a later chunk
    // (12 tokens from position 8). The assembler moves the verify row behind
    // the 1-token row; the chunk keeps its row plan, at its reordered index.
    BlockManager bm2(200, 16, 32, /*enable_caching=*/true);
    SchedulerCore sch2(bm2, 1024, 32, 16, /*enable_caching=*/true);
    const auto idx = prefill_and_fold(sch2, 3, 20);
    const ScheduleResult mixed = hand_schedule({{idx[0], 20, 2, false, 1},
                                                {idx[1], 20, 1, false, 0},
                                                {idx[2], 8, 12, true, 0}});
    const auto m = asmblr.assemble(mixed, bm2, sch2);
    expect_counts(m, {3, 15, 2, 1, 3, 1});
    expect_values(m.spec_k, {0, 1, 0}, "spec_k");
    expect_values(m.query_start_loc, {0, 1, 3, 15}, "query_start_loc");
    EXPECT_EQ(m.plan->decode_n, 1);
    ASSERT_EQ(m.plan->n_row_plans, 1);
    EXPECT_EQ(m.row_plans[0].row, m.num_decodes);
    EXPECT_EQ(m.row_plans[0].start, 8);
    EXPECT_EQ(m.row_plans[0].len, 12);
}
}  // namespace tnd

// ---- spec_slots: each row's slot travels with the row ----
//
// DeepSeek-V4 MTP production, M0 step 7. The assembler reorders rows
// (1-token decodes, verify rows, prompts) and the slot must move with its row:
// a row that read another request's slot would verify that request's draft.
// Requests 1 and 3 draft (K = 1) and take slots 0 and 1 at admission;
// request 2 (K = 0) and the new prompt 4 hold none. Decode pads hold none.
namespace tnd {

TEST_F(BatchAssemblerTest, SpecSlotsFollowTheirRowsAndPadsHaveNone) {
    for (uint64_t id = 1; id <= 3; ++id) {
        std::vector<int32_t> p(16, static_cast<int32_t>(100 * id));
        scheduler_->add_request(id, p.data(), 16, 32, TaskType::GENERATE, nullptr,
                                /*num_spec_tokens=*/id == 2 ? 0 : 1);
    }
    fold_emitting_rows(*scheduler_, scheduler_->schedule());
    std::vector<int32_t> p4(10, 400);
    scheduler_->add_request(4, p4.data(), 10, 32, TaskType::GENERATE, nullptr, 1);
    const auto& s = scheduler_->schedule();
    ASSERT_EQ(s.num_scheduled, 4);
    // Request 4 takes the next free slot, 2.
    EXPECT_EQ(scheduler_->get_request(4).spec_slot, 2);
    auto b = assembler_->assemble(s, *block_mgr_, *scheduler_);
    const std::vector<uint64_t> rows(b.req_ids, b.req_ids + 4);
    ASSERT_EQ(rows, (std::vector<uint64_t>{2, 1, 3, 4}));
    expect_values(b.spec_slots, {-1, 0, 1, 2}, "spec_slots");
    for (int32_t r = 0; r < 4; ++r)
        EXPECT_EQ(b.spec_slots[r], scheduler_->get_request(b.req_ids[r]).spec_slot) << r;
}

TEST_F(BatchAssemblerTest, DecodePadsHoldNoSpecSlot) {
    for (uint64_t id = 1; id <= 2; ++id) {
        std::vector<int32_t> p(16, static_cast<int32_t>(100 * id));
        scheduler_->add_request(id, p.data(), 16, 32, TaskType::GENERATE, nullptr, 1);
    }
    fold_emitting_rows(*scheduler_, scheduler_->schedule());
    const auto& s = scheduler_->schedule();
    ASSERT_EQ(s.num_scheduled, 2);
    auto b = assembler_->assemble(s, *block_mgr_, *scheduler_,
                                  /*pad_to_tokens=*/s.total_tokens + 3,
                                  /*pad_as_prefill=*/false);
    ASSERT_EQ(b.num_reqs, 5);
    expect_values(b.spec_slots, {0, 1, -1, -1, -1}, "spec_slots");
    expect_values(b.req_indices + 2, {-1, -1, -1}, "pad req_indices");
}

// req_slot follows its row through the decode-first reorder, and differs from
// req_indices where the two diverge; a pad row carries -1.
TEST_F(BatchAssemblerTest, ReqSlotFollowsTheRowReorderAndPadsCarryMinusOne) {
    scheduler_->set_request_slots(true);
    assembler_->set_request_slots(true);
    SchedulerPolicy policy;
    policy.priority_fn = [](const RequestView& v) { return double(v.req_id); };
    policy.chunk_fn = [](const RequestView&, int32_t budget) {
        return std::min(16, budget);
    };
    scheduler_->set_policy(std::move(policy));
    // Two aborted waiting requests give back indices 0 and 1 and no slot, so
    // request 3 takes index 1 and slot 0, request 4 index 0 and slot 1.
    addRequest(1, 16);
    addRequest(2, 16);
    scheduler_->abort_request(1);
    scheduler_->abort_request(2);
    addRequest(3, 48);
    addRequest(4, 16);

    {
        const auto& s = scheduler_->schedule();
        ASSERT_EQ(s.num_scheduled, 2);
        ASSERT_EQ(s.req_ids[0], 3u);
        ASSERT_EQ(s.req_ids[1], 4u);
        ASSERT_EQ(s.req_indices[0], 1);
        ASSERT_EQ(s.req_indices[1], 0);
        ASSERT_EQ(s.req_slot[0], 0);
        ASSERT_EQ(s.req_slot[1], 1);
    }
    uint64_t ids[] = {4};
    int32_t toks[] = {7};
    bool nf[] = {false};
    scheduler_->update_from_output(ModelOutput{1, ids, nullptr, toks, nf});

    // The schedule lists request 3's second chunk first; the batch puts
    // request 4's decode row first, then the chunk, then one prefill pad.
    const auto& s = scheduler_->schedule();
    ASSERT_EQ(s.num_scheduled, 2);
    ASSERT_EQ(s.req_ids[0], 3u);
    auto b = assembler_->assemble(s, *block_mgr_, *scheduler_,
                                  /*pad_to_tokens=*/20, /*pad_as_prefill=*/true);
    ASSERT_EQ(b.num_reqs, 3);
    ASSERT_EQ(b.num_decodes, 1);
    ASSERT_EQ(b.req_ids[0], 4u);
    EXPECT_EQ(b.req_indices[0], 0);
    EXPECT_EQ(b.req_slot[0], 1);
    ASSERT_EQ(b.req_ids[1], 3u);
    EXPECT_EQ(b.req_indices[1], 1);
    EXPECT_EQ(b.req_slot[1], 0);
    EXPECT_EQ(b.req_indices[2], -1) << "row 2 is not a pad";
    EXPECT_EQ(b.req_slot[2], -1);
}

// Window ring: with the ring off the batch is what it was before the ring
// existed (literal values below) and carries no window arrays. With the ring
// on, every existing array is byte-identical and the window arrays are filled.
TEST_F(BatchAssemblerTest, WindowRingLeavesTheExistingArraysUnchanged) {
    struct Run {
        std::unique_ptr<BlockManager> bm;
        std::unique_ptr<SchedulerCore> sch;
        std::unique_ptr<BatchAssembler> as;
    };
    auto make = [&](bool ring) {
        Run r;
        r.bm = std::make_unique<BlockManager>(num_blocks_, block_size_, 256, false);
        if (ring) r.bm->enable_window_ring(/*window_tokens=*/24, /*max_seqs=*/max_seqs_);
        r.sch = std::make_unique<SchedulerCore>(*r.bm, max_tokens_, max_seqs_, block_size_, false);
        r.as = std::make_unique<BatchAssembler>(max_seqs_, max_blocks_per_seq_, max_tokens_,
                                                block_size_, vocab_size_);
        for (uint64_t id : {1u, 2u}) {
            const int32_t len = id == 1 ? 20 : 40;
            std::vector<int32_t> t(len);
            for (int32_t i = 0; i < len; ++i) t[i] = static_cast<int32_t>(id * 1000 + i);
            r.sch->add_request(id, t.data(), len, 64);
        }
        return r;
    };
    Run off = make(false), on = make(true);
    auto same = [&](const int32_t* a, const int32_t* b, size_t n, const char* what) {
        EXPECT_EQ(std::memcmp(a, b, n * sizeof(int32_t)), 0) << what;
    };
    auto compare = [&](const BatchAssembler::AssembledBatch& a,
                       const BatchAssembler::AssembledBatch& b) {
        ASSERT_EQ(a.num_reqs, b.num_reqs);
        ASSERT_EQ(a.num_tokens, b.num_tokens);
        same(a.block_table, b.block_table, size_t(a.num_reqs) * max_blocks_per_seq_, "block_table");
        same(a.slot_mapping, b.slot_mapping, a.num_tokens, "slot_mapping");
        same(a.seq_lens, b.seq_lens, a.num_reqs, "seq_lens");
        same(a.query_start_loc, b.query_start_loc, a.num_reqs + 1, "query_start_loc");
        same(a.token_ids, b.token_ids, a.num_tokens, "token_ids");
        same(a.positions, b.positions, a.num_tokens, "positions");
        same(a.sample_indices, b.sample_indices, a.num_reqs, "sample_indices");
        EXPECT_EQ(a.max_seq_len, b.max_seq_len);
        EXPECT_EQ(a.window_block_table, nullptr);
        EXPECT_EQ(a.window_seq_lens, nullptr);
        EXPECT_EQ(a.window_slot_mapping, nullptr);
        EXPECT_EQ(a.window_ring_blocks, 0);
        ASSERT_NE(b.window_block_table, nullptr);
        ASSERT_NE(b.window_seq_lens, nullptr);
        ASSERT_NE(b.window_slot_mapping, nullptr);
    };

    // Step 1: two prefill rows (20 and 40 tokens).
    auto a1 = off.as->assemble(off.sch->schedule(), *off.bm, *off.sch);
    auto b1 = on.as->assemble(on.sch->schedule(), *on.bm, *on.sch);
    ASSERT_EQ(a1.num_reqs, 2);
    ASSERT_EQ(a1.num_tokens, 60);
    EXPECT_EQ(a1.block_table[0], 0);
    EXPECT_EQ(a1.block_table[1], 1);
    EXPECT_EQ(a1.block_table[max_blocks_per_seq_ + 0], 2);
    EXPECT_EQ(a1.block_table[max_blocks_per_seq_ + 2], 4);
    for (int32_t t = 0; t < 20; ++t) EXPECT_EQ(a1.slot_mapping[t], t);
    for (int32_t t = 0; t < 40; ++t) EXPECT_EQ(a1.slot_mapping[20 + t], 32 + t);
    EXPECT_EQ(a1.seq_lens[0], 20);
    EXPECT_EQ(a1.seq_lens[1], 40);
    compare(a1, b1);
    // R = ceil((24 + 1 - 2) / 16) + 1 = 3. Request 1 has ring 0 (blocks 0-2),
    // request 2 ring 1 (blocks 3-5). A prefill row sees its whole chunk here.
    ASSERT_EQ(b1.window_ring_blocks, 3);
    EXPECT_EQ(b1.window_seq_lens[0], 20);
    EXPECT_EQ(b1.window_seq_lens[1], 40);
    EXPECT_EQ(b1.window_block_table[0], 0);
    EXPECT_EQ(b1.window_block_table[1], 1);
    EXPECT_EQ(b1.window_block_table[3], 3);
    EXPECT_EQ(b1.window_block_table[5], 5);
    for (int32_t t = 0; t < 20; ++t) EXPECT_EQ(b1.window_slot_mapping[t], t);
    for (int32_t t = 0; t < 40; ++t) EXPECT_EQ(b1.window_slot_mapping[20 + t], 48 + t);

    // Step 2: both rows decode one token.
    uint64_t ids[] = {1, 2};
    int32_t toks[] = {7, 8};
    bool nf[] = {false, false};
    off.sch->update_from_output(ModelOutput{2, ids, nullptr, toks, nf});
    on.sch->update_from_output(ModelOutput{2, ids, nullptr, toks, nf});
    auto a2 = off.as->assemble(off.sch->schedule(), *off.bm, *off.sch);
    auto b2 = on.as->assemble(on.sch->schedule(), *on.bm, *on.sch);
    ASSERT_EQ(a2.num_reqs, 2);
    ASSERT_EQ(a2.num_decodes, 2);
    EXPECT_EQ(a2.slot_mapping[0], 1 * 16 + 4);   // position 20 in block 1
    EXPECT_EQ(a2.slot_mapping[1], 4 * 16 + 8);   // position 40 in block 4
    EXPECT_EQ(a2.seq_lens[0], 21);
    EXPECT_EQ(a2.seq_lens[1], 41);
    compare(a2, b2);
    // Row 0, position 20: reads [0, 20], visible from block 0: 21 tokens.
    EXPECT_EQ(b2.window_seq_lens[0], 21);
    EXPECT_EQ(b2.window_slot_mapping[0], 1 * 16 + 4);
    // Row 1, position 40: reads [17, 40], visible from logical block 1 (ring
    // block 4): 41 - 16 = 25 tokens <= W + B - 1 = 39.
    EXPECT_EQ(b2.window_seq_lens[1], 25);
    EXPECT_EQ(b2.window_block_table[3 + 0], 4);
    EXPECT_EQ(b2.window_block_table[3 + 1], 5);
    EXPECT_EQ(b2.window_slot_mapping[1], (3 + 2) * 16 + 8);
}

// Window ring hit back-off (BlockManager::window_ring_resume): request 2 shares
// a 10-block prefix with request 1, which still runs. Ring off: request 2
// starts at the hit end, position 160. Ring on (W = 24, N = 2 window layers):
// it starts ceil(N * (W - 1) / B) = ceil(46 / 16) = 3 blocks earlier, at 112,
// still attaches all 10 shared blocks, and positions 112..159 get slot -1, so
// the refill writes the ring and never a shared block. Ref counts and hash
// entries of the shared blocks are the same either way.
TEST_F(BatchAssemblerTest, WindowRingPrefixHitBacksOffAndKeepsTheSharedBlocks) {
    constexpr int32_t W = 24, N = 2, B = block_size_, kHit = 10;
    std::vector<int32_t> p1(kHit * B + 10), p2(kHit * B + 20);
    for (size_t i = 0; i < p1.size(); ++i) p1[i] = static_cast<int32_t>(5000 + i);
    for (size_t i = 0; i < p2.size(); ++i)
        p2[i] = i < static_cast<size_t>(kHit * B) ? p1[i] : static_cast<int32_t>(9000 + i);
    for (const bool ring : {false, true}) {
        SCOPED_TRACE(ring ? "ring on" : "ring off");
        BlockManager bm(num_blocks_, B, 256, /*enable_caching=*/true);
        if (ring) {
            bm.enable_window_ring(W, max_seqs_, /*max_step_tokens=*/1, /*window_layers=*/N);
            ASSERT_EQ(bm.window_ring_refill_blocks(), 3);
        }
        SchedulerCore sch(bm, max_tokens_, max_seqs_, B, /*enable_caching=*/true);
        BatchAssembler as(max_seqs_, max_blocks_per_seq_, max_tokens_, B, vocab_size_);
        sch.add_request(1, p1.data(), static_cast<int32_t>(p1.size()), 64);
        const int32_t idx1 = as.assemble(sch.schedule(), bm, sch).req_indices[0];
        uint64_t ids[] = {1};
        int32_t toks[] = {7};
        bool nf[] = {false};
        sch.update_from_output(ModelOutput{1, ids, nullptr, toks, nf});
        int32_t n1 = 0;
        const int32_t* own1 = bm.get_request_blocks(idx1, &n1);
        ASSERT_GE(n1, kHit);
        const std::vector<int32_t> shared(own1, own1 + kHit);

        sch.add_request(2, p2.data(), static_cast<int32_t>(p2.size()), 64);
        auto b = as.assemble(sch.schedule(), bm, sch);
        ASSERT_EQ(b.num_reqs, 2);
        const int32_t row = b.req_ids[0] == 2 ? 0 : 1;
        ASSERT_EQ(b.req_ids[row], 2u);
        const int32_t start = ring ? (kHit - 3) * B : kHit * B;
        const int32_t q0 = b.query_start_loc[row];
        ASSERT_EQ(b.seq_lens[row], static_cast<int32_t>(p2.size()));
        ASSERT_EQ(b.query_start_loc[row + 1] - q0, static_cast<int32_t>(p2.size()) - start);
        const int32_t* table = b.block_table + row * max_blocks_per_seq_;
        for (int32_t k = 0; k < kHit; ++k) {
            EXPECT_EQ(table[k], shared[k]) << "block " << k;
            EXPECT_EQ(bm.arena()[shared[k]].ref_cnt, 2) << "block " << k;
        }
        for (int32_t p = start; p < static_cast<int32_t>(p2.size()); ++p) {
            const int32_t want = p < kHit * B ? -1 : table[p / B] * B + p % B;
            EXPECT_EQ(b.slot_mapping[q0 + p - start], want) << "position " << p;
        }
        const RequestState& r2 = sch.get_request_by_index(b.req_indices[row]);
        std::vector<int32_t> hit(r2.block_hash_lo.size());
        ASSERT_EQ(bm.find_longest_cache_hit(r2.block_hash_lo.data(), r2.block_hash_hi.data(),
                                            static_cast<int32_t>(r2.block_hash_lo.size()),
                                            hit.data()),
                  kHit);
        for (int32_t k = 0; k < kHit; ++k) EXPECT_EQ(hit[k], shared[k]);
        if (ring) {
            EXPECT_EQ(bm.window_ring_valid_from(b.req_indices[row]), start);
            EXPECT_EQ(bm.window_ring_refill_end(b.req_indices[row]), kHit * B);
        }
    }
}

// Request slots off (the default): the batch carries no req_slot.
TEST_F(BatchAssemblerTest, ReqSlotIsNullUnlessEnabled) {
    addRequest(1, 16);
    const auto& s = scheduler_->schedule();
    ASSERT_EQ(s.num_scheduled, 1);
    auto b = assembler_->assemble(s, *block_mgr_, *scheduler_);
    EXPECT_EQ(b.req_slot, nullptr);
    EXPECT_EQ(b.slot_owner, nullptr);
    EXPECT_EQ(b.slot_owner_len, 0);
}

// Slot owner table (H6a): a request's slot names the block of its last token
// in the step, so a prompt in 16-token chunks moves its key one block per
// chunk. Every other slot stays -1.
TEST_F(BatchAssemblerTest, SlotOwnerTableKeysEachSlotByItsLastTokensBlock) {
    scheduler_->set_request_slots(true);
    assembler_->set_request_slots(true);
    assembler_->set_slot_owner_table(true);
    SchedulerPolicy policy;
    policy.chunk_fn = [](const RequestView&, int32_t budget) {
        return std::min(16, budget);
    };
    scheduler_->set_policy(std::move(policy));
    addRequest(1, 40);
    for (int32_t chunk = 0; chunk < 2; ++chunk) {
        const auto& s = scheduler_->schedule();
        ASSERT_EQ(s.num_scheduled, 1);
        auto b = assembler_->assemble(s, *block_mgr_, *scheduler_);
        ASSERT_NE(b.slot_owner, nullptr);
        ASSERT_EQ(b.slot_owner_len, max_seqs_);
        const int32_t slot = b.req_slot[0];
        ASSERT_GE(slot, 0);
        EXPECT_EQ(b.slot_owner[slot], b.block_table[chunk]) << "chunk " << chunk;
        for (int32_t k = 0; k < max_seqs_; ++k) {
            if (k != slot) EXPECT_EQ(b.slot_owner[k], -1) << "slot " << k;
        }
        uint64_t ids[] = {1};
        int32_t toks[] = {0};
        bool fin[] = {false};
        scheduler_->update_from_output(ModelOutput{1, ids, nullptr, toks, fin});
    }
}

// Slot owner table: a finished request's slot keeps naming its block until a
// row of a later step takes that block for another slot; then it is cleared,
// so no two slots name one block. A two-block pool forces the reuse: blocks
// come back first in, first out, slots last in, first out.
TEST(BatchAssemblerSlotOwner, ClearsAFinishedSlotWhoseBlockAnotherSlotTakes) {
    constexpr int32_t kBlock = 16, kSeqs = 4, kCols = 8;
    BlockManager bm(2, kBlock, 256, false);
    SchedulerCore sched(bm, 256, kSeqs, kBlock, false);
    BatchAssembler asm_(kSeqs, kCols, 256, kBlock, 0);
    sched.set_request_slots(true);
    asm_.set_request_slots(true);
    asm_.set_slot_owner_table(true);
    auto add = [&](uint64_t id) {
        std::vector<int32_t> t(kBlock, static_cast<int32_t>(id));
        sched.add_request(id, t.data(), kBlock, 1);
    };
    add(1);
    add(2);
    int32_t block_of_slot[kSeqs];
    {
        const auto& s = sched.schedule();
        ASSERT_EQ(s.num_scheduled, 2);
        auto b = asm_.assemble(s, bm, sched);
        ASSERT_EQ(b.req_slot[0], 0);
        ASSERT_EQ(b.req_slot[1], 1);
        std::copy(b.slot_owner, b.slot_owner + kSeqs, block_of_slot);
        ASSERT_EQ(block_of_slot[0], b.block_table[0]);
        ASSERT_EQ(block_of_slot[1], b.block_table[kCols]);
        ASSERT_NE(block_of_slot[0], block_of_slot[1]);
    }
    // Both finish: request 1's block goes back first, slot 1 last.
    uint64_t ids[] = {1, 2};
    int32_t toks[] = {0, 0};
    bool fin[] = {true, true};
    sched.update_from_output(ModelOutput{2, ids, nullptr, toks, fin});

    add(3);
    const auto& s = sched.schedule();
    ASSERT_EQ(s.num_scheduled, 1);
    auto b = asm_.assemble(s, bm, sched);
    ASSERT_EQ(b.req_slot[0], 1) << "the last freed slot is handed out first";
    ASSERT_EQ(b.block_table[0], block_of_slot[0])
        << "request 3 must take request 1's block for this test to mean anything";
    EXPECT_EQ(b.slot_owner[1], block_of_slot[0]);
    EXPECT_EQ(b.slot_owner[0], -1) << "slot 0 still named the block request 3 took";
    EXPECT_EQ(b.slot_owner[2], -1);
    EXPECT_EQ(b.slot_owner[3], -1);
}
}  // namespace tnd

namespace tnd {
namespace {

// State checkpoints, H6b: a prefix hit's checkpoint plane is chosen
// and held by the scheduler at admission, handed to the request's first row
// (ScheduleResult::restore_plane -> AssembledBatch::ckpt_restore_plane), and
// released when that step folds. Request 1 runs a 48-token prompt and its
// state is checkpointed at token 32; request 2 shares those 48 tokens, so its
// hit is cut back to the checkpoint at 32.
struct CheckpointRestoreRig {
    static constexpr int32_t kBlock = 16, kSeqs = 4, kCols = 8;
    BlockManager bm{64, kBlock, 256, /*enable_caching=*/true};
    SchedulerCore sched{bm, 512, kSeqs, kBlock, /*enable_caching=*/true};
    BatchAssembler asm_{kSeqs, kCols, 512, kBlock, 0};
    int32_t plane = -1;

    explicit CheckpointRestoreRig(int32_t planes = 4) {
        bm.enable_state_checkpoints(planes);
        sched.set_request_slots(true);
        asm_.set_request_slots(true);
    }
    static std::vector<int32_t> prompt(int32_t n, int32_t base = 100) {
        std::vector<int32_t> t(n);
        for (int32_t i = 0; i < n; ++i) t[i] = base + i;
        return t;
    }
    void fold(uint64_t id, bool finished) {
        uint64_t ids[] = {id};
        int32_t toks[] = {7};
        bool fin[] = {finished};
        sched.update_from_output(ModelOutput{1, ids, nullptr, toks, fin});
    }
    // Request 1: a 48-token prompt (ends on a block edge), one decode, finish. The
    // scheduler checkpoints token 48 on the decode row (H6c), so one plane is cached.
    void seed() {
        auto t = prompt(48);
        sched.add_request(1, t.data(), 48, 4);
        const auto& s = sched.schedule();
        ASSERT_EQ(s.num_scheduled, 1);
        ASSERT_EQ(s.restore_plane[0], -1) << "a cold prompt restores nothing";
        ASSERT_EQ(s.save_plane[0], -1) << "nothing is saved before the prompt ran";
        auto b = asm_.assemble(s, bm, sched);
        ASSERT_NE(b.ckpt_restore_plane, nullptr);
        ASSERT_NE(b.ckpt_save_plane, nullptr);
        EXPECT_EQ(b.ckpt_restore_plane[0], -1);
        fold(1, false);                       // hashes the prompt's blocks
        const auto& d = sched.schedule();
        ASSERT_EQ(d.num_scheduled, 1);
        ASSERT_EQ(d.num_computed_tokens[0], 48);
        plane = d.save_plane[0];
        ASSERT_GE(plane, 0) << "the row after an aligned prompt end saves";
        fold(1, true);
        ASSERT_EQ(bm.window_plane_stats().held, 0);
        ASSERT_EQ(bm.window_plane_stats().cached, 1);
    }
};

TEST(BatchAssemblerCheckpointRestore, AHitHoldsItsPlaneUntilItsFirstStepFolds) {
    CheckpointRestoreRig r;
    r.seed();
    auto t = CheckpointRestoreRig::prompt(64);
    r.sched.add_request(2, t.data(), 64, 4);
    {
        const auto& s = r.sched.schedule();
        ASSERT_EQ(s.num_scheduled, 1);
        ASSERT_EQ(s.num_computed_tokens[0], 48) << "the hit starts at the checkpoint";
        EXPECT_EQ(s.restore_plane[0], r.plane);
        EXPECT_EQ(r.bm.window_plane_stats().held, 1) << "held from admission";
        auto b = r.asm_.assemble(s, r.bm, r.sched);
        EXPECT_EQ(b.ckpt_restore_plane[0], r.plane);
    }
    EXPECT_EQ(r.bm.window_plane_stats().held, 1) << "still held: the step has not folded";
    r.fold(2, false);
    EXPECT_EQ(r.bm.window_plane_stats().held, 0) << "released once the step folds";
    const auto& s = r.sched.schedule();
    ASSERT_EQ(s.num_scheduled, 1);
    EXPECT_EQ(s.restore_plane[0], -1) << "only the first row restores";
    auto b = r.asm_.assemble(s, r.bm, r.sched);
    EXPECT_EQ(b.ckpt_restore_plane[0], -1);
    // The plane stays cached on its block, so a third request hits it again. Request 2's
    // prompt ended at 64, a block edge, so its decode row saved a second plane (H6c).
    EXPECT_GE(s.save_plane[0], 0);
    EXPECT_NE(s.save_plane[0], r.plane);
    EXPECT_EQ(r.bm.window_plane_stats().cached, 2);
}

TEST(BatchAssemblerCheckpointRestore, AnAbortBeforeTheFoldReleasesTheHold) {
    CheckpointRestoreRig r;
    r.seed();
    auto t = CheckpointRestoreRig::prompt(64);
    r.sched.add_request(2, t.data(), 64, 4);
    const auto& s = r.sched.schedule();
    ASSERT_EQ(s.restore_plane[0], r.plane);
    ASSERT_EQ(r.bm.window_plane_stats().held, 1);
    r.sched.abort_request(2);
    EXPECT_EQ(r.bm.window_plane_stats().held, 0);
    r.fold(2, false);                         // a stale frame for the aborted request
    EXPECT_EQ(r.bm.window_plane_stats().held, 0);
    EXPECT_EQ(r.bm.window_plane_stats().cached, 1);
}

// A hit whose plane the model cannot restore: undo_failed_rows with requeue rewinds the
// request to token 0, drops the plane and its hold, and re-admits it without a prefix hit.
TEST(BatchAssemblerCheckpointRestore, AMissedRestoreRewindsTheRequestToTokenZero) {
    CheckpointRestoreRig r;
    r.seed();
    auto t = CheckpointRestoreRig::prompt(64);
    r.sched.add_request(2, t.data(), 64, 4);
    const auto& s = r.sched.schedule();
    ASSERT_EQ(s.num_computed_tokens[0], 48);
    ASSERT_EQ(s.restore_plane[0], r.plane);
    const uint64_t id = 2;
    const int32_t n = s.num_scheduled_tokens[0];
    const uint8_t requeue = SchedulerCore::kUndoRestoreMiss;
    r.sched.undo_failed_rows(&id, &n, &requeue, 1);
    EXPECT_EQ(r.bm.window_plane_stats().held, 0) << "the hold ended";
    EXPECT_EQ(r.bm.window_plane_stats().cached, 0) << "the bad plane is dropped";
    EXPECT_EQ(r.sched.num_waiting(), 1);
    const auto& s2 = r.sched.schedule();
    ASSERT_EQ(s2.num_scheduled, 1);
    EXPECT_EQ(s2.num_computed_tokens[0], 0) << "recomputed from token 0, no hit";
    EXPECT_EQ(s2.restore_plane[0], -1);
}

// An out-of-memory requeue (requeue = 1) of a row whose restore plane is good keeps the
// plane: the retry takes the same prefix hit and restores it again.
TEST(BatchAssemblerCheckpointRestore, AnOomRequeueKeepsAGoodRestorePlane) {
    CheckpointRestoreRig r;
    r.seed();
    auto t = CheckpointRestoreRig::prompt(64);
    r.sched.add_request(2, t.data(), 64, 4);
    const auto& s = r.sched.schedule();
    ASSERT_EQ(s.restore_plane[0], r.plane);
    const uint64_t id = 2;
    const int32_t n = s.num_scheduled_tokens[0];
    const uint8_t requeue = 1;
    r.sched.undo_failed_rows(&id, &n, &requeue, 1);
    EXPECT_EQ(r.bm.window_plane_stats().cached, 1) << "a good plane is not dropped";
    const auto& s2 = r.sched.schedule();
    ASSERT_EQ(s2.num_scheduled, 1);
    EXPECT_EQ(s2.num_computed_tokens[0], 48) << "the retry keeps the prefix hit";
    EXPECT_EQ(s2.restore_plane[0], r.plane);
}

// A step of two rows where one restore missed: only that row leaves the step. The other
// row still advances at the fold, and the missed one recomputes from token 0.
TEST(BatchAssemblerCheckpointRestore, AMissRewindsOnlyTheMissedRowsOfAMultiRowStep) {
    CheckpointRestoreRig r;
    r.seed();
    auto hit = CheckpointRestoreRig::prompt(64);
    auto other = CheckpointRestoreRig::prompt(20, 5000);
    r.sched.add_request(2, hit.data(), 64, 4);
    r.sched.add_request(3, other.data(), 20, 4);
    const auto& s = r.sched.schedule();
    ASSERT_EQ(s.num_scheduled, 2);
    const uint64_t id = 2;
    const int32_t n = [&] {
        for (int32_t j = 0; j < s.num_scheduled; ++j)
            if (s.req_ids[j] == 2) return s.num_scheduled_tokens[j];
        return int32_t{-1};
    }();
    ASSERT_GT(n, 0);
    const uint8_t miss = SchedulerCore::kUndoRestoreMiss;
    r.sched.undo_failed_rows(&id, &n, &miss, 1);
    ASSERT_EQ(s.num_scheduled, 1) << "only the missed row left the step";
    ASSERT_EQ(s.req_ids[0], 3u);
    r.fold(3, false);                          // the runner's output holds row 3 only
    const auto& s2 = r.sched.schedule();
    int32_t c2 = -1, c3 = -1;
    for (int32_t j = 0; j < s2.num_scheduled; ++j) {
        if (s2.req_ids[j] == 2) c2 = s2.num_computed_tokens[j];
        if (s2.req_ids[j] == 3) c3 = s2.num_computed_tokens[j];
    }
    // Its 20-token prompt was cut to its last block edge (cut_to_save_edge): [0,16) ran.
    EXPECT_EQ(c3, 16) << "the other row advanced at the fold";
    EXPECT_EQ(c2, 0) << "the missed row recomputes from token 0";
}

// A restore miss and an out-of-memory requeue in one step (one call, requeue 2 and 1): the
// whole step is forgotten, the missed row rewinds to token 0 with its bad plane dropped, and
// the other row is requeued as a plain retry.
TEST(BatchAssemblerCheckpointRestore, AMissAndAnOomRequeueInOneCallBothRetry) {
    CheckpointRestoreRig r;
    r.seed();
    auto hit = CheckpointRestoreRig::prompt(64);
    auto other = CheckpointRestoreRig::prompt(20, 5000);
    r.sched.add_request(2, hit.data(), 64, 4);
    r.sched.add_request(3, other.data(), 20, 4);
    const auto& s = r.sched.schedule();
    ASSERT_EQ(s.num_scheduled, 2);
    uint64_t ids[2];
    int32_t ntok[2];
    uint8_t rq[2];
    for (int32_t j = 0; j < 2; ++j) {
        ids[j] = s.req_ids[j];
        ntok[j] = s.num_scheduled_tokens[j];
        rq[j] = ids[j] == 2 ? SchedulerCore::kUndoRestoreMiss : uint8_t{1};
    }
    r.sched.undo_failed_rows(ids, ntok, rq, 2);
    EXPECT_EQ(s.num_scheduled, 0) << "a mixed call forgets the whole step";
    EXPECT_EQ(r.bm.window_plane_stats().held, 0);
    EXPECT_EQ(r.bm.window_plane_stats().cached, 0) << "the missed row's bad plane is dropped";
    EXPECT_EQ(r.sched.num_waiting(), 2);
    const auto& s2 = r.sched.schedule();
    ASSERT_EQ(s2.num_scheduled, 2);
    for (int32_t j = 0; j < s2.num_scheduled; ++j) {
        EXPECT_EQ(s2.num_computed_tokens[j], 0) << "row " << s2.req_ids[j];
        EXPECT_EQ(s2.restore_plane[j], -1);
    }
}

// H6c: the save side. A prompt row that ends on a block edge makes the
// request's next row name a plane (checkpoint_block); the model copies the slot
// into it before that row's forward.
TEST(BatchAssemblerCheckpointSave, EachAlignedChunkEndIsSavedOnTheNextRowOnly) {
    static constexpr int32_t kBlock = 16;
    BlockManager bm{64, kBlock, 256, /*enable_caching=*/true};
    SchedulerCore sched{bm, /*max_num_batched_tokens=*/32, 4, kBlock, true};
    BatchAssembler asm_{4, 8, 32, kBlock, 0};
    bm.enable_state_checkpoints(4);
    sched.set_request_slots(true);
    asm_.set_request_slots(true);
    auto t = CheckpointRestoreRig::prompt(48);
    sched.add_request(1, t.data(), 48, 4);
    uint64_t ids[] = {1};
    int32_t toks[] = {7};
    bool fin[] = {false};
    std::vector<std::pair<int32_t, int32_t>> rows;  // (start, save plane) per step
    for (int step = 0; step < 4; ++step) {
        const auto& s = sched.schedule();
        ASSERT_EQ(s.num_scheduled, 1);
        auto b = asm_.assemble(s, bm, sched);
        EXPECT_EQ(b.ckpt_save_plane[0], s.save_plane[0]);
        rows.emplace_back(s.num_computed_tokens[0], s.save_plane[0]);
        sched.update_from_output(ModelOutput{1, ids, nullptr, toks, fin});
    }
    // chunk [0,32), chunk [32,48), decode at 48, decode at 49
    ASSERT_EQ(rows[0].first, 0);
    ASSERT_EQ(rows[1].first, 32);
    ASSERT_EQ(rows[2].first, 48);
    EXPECT_EQ(rows[0].second, -1);
    EXPECT_GE(rows[1].second, 0) << "the second chunk saves token 32";
    EXPECT_GE(rows[2].second, 0) << "the first decode row saves token 48";
    EXPECT_NE(rows[1].second, rows[2].second);
    EXPECT_EQ(rows[3].second, -1) << "a decode row's end is never saved";
    EXPECT_EQ(bm.window_plane_stats().cached, 2);
    // The plane at token 48, the prompt's last block edge, is the turn-end plane
    // (end class); the plane at token 32 is interior (D1).
    EXPECT_EQ(bm.window_plane_stats().cached_end, 1);
}

// An unaligned prompt end is cut back to its last block edge (cut_to_save_edge), so
// the tail row saves the state there; the decode row after the unaligned end saves
// nothing, and a request that finishes at its first fold never runs a next row.
TEST(BatchAssemblerCheckpointSave, AnUnalignedEndIsCutToItsLastEdgeAndAFinishedRequestSavesNothing) {
    CheckpointRestoreRig r;
    auto t = CheckpointRestoreRig::prompt(40);
    r.sched.add_request(1, t.data(), 40, 4);
    const auto& a = r.sched.schedule();
    ASSERT_EQ(a.num_scheduled, 1);
    EXPECT_EQ(a.num_scheduled_tokens[0], 32) << "the prompt row ends on its last edge";
    r.fold(1, false);
    const auto& tail = r.sched.schedule();
    ASSERT_EQ(tail.num_computed_tokens[0], 32);
    EXPECT_EQ(tail.num_scheduled_tokens[0], 8);
    EXPECT_GE(tail.save_plane[0], 0) << "the tail row saves token 32";
    r.fold(1, false);
    const auto& d = r.sched.schedule();
    ASSERT_EQ(d.num_computed_tokens[0], 40);
    EXPECT_EQ(d.save_plane[0], -1) << "40 is not a block edge";
    r.fold(1, true);
    // A 48-token prompt whose request finishes at its first fold never runs a next row.
    auto u = CheckpointRestoreRig::prompt(48, 500);
    r.sched.add_request(2, u.data(), 48, 1);
    r.sched.schedule();
    r.fold(2, true);
    EXPECT_EQ(r.sched.schedule().num_scheduled, 0);
    EXPECT_EQ(r.bm.window_plane_stats().cached, 1)
        << "request 1's plane at token 32 only: request 2 attached none without a copy";
}

// cut_to_save_edge keeps 2+ tokens on both sides: a 1-token row is decode-labelled and
// would never set the save it was cut for.
TEST(BatchAssemblerCheckpointSave, TheEdgeCutNeverLeavesAOneTokenRowOrTail) {
    EXPECT_EQ(SchedulerCore::cut_to_save_edge(0, 40, 16, true), 32);
    EXPECT_EQ(SchedulerCore::cut_to_save_edge(0, 40, 16, false), 40) << "checkpoints off";
    EXPECT_EQ(SchedulerCore::cut_to_save_edge(0, 48, 16, true), 48) << "already on an edge";
    EXPECT_EQ(SchedulerCore::cut_to_save_edge(31, 9, 16, true), 9) << "the cut row would be 1 token";
    EXPECT_EQ(SchedulerCore::cut_to_save_edge(0, 33, 16, true), 33) << "the tail would be 1 token";
    EXPECT_EQ(SchedulerCore::cut_to_save_edge(20, 10, 16, true), 10) << "inside one block";
}

// The turn tail moves the cut back to the last edge before the tokens the next turn does
// not repeat. Numbers from the Qwen3.6 c32 runs: slot 28's 13,442-token
// prompt (13,442 mod 16 = 2) saved at 13,440 and its second turn hit nothing; slot 0's
// 13,658-token prompt (mod 16 = 10) saved at 13,648 and hit there.
TEST(BatchAssemblerCheckpointSave, TheTurnTailMovesTheCutBeforeTheTokensTheNextTurnDrops) {
    EXPECT_EQ(SchedulerCore::cut_to_save_edge(0, 13442, 16, true, 0), 13440) << "no tail: the old cut";
    EXPECT_EQ(SchedulerCore::cut_to_save_edge(0, 13442, 16, true, 4), 13424) << "slot 28";
    EXPECT_EQ(SchedulerCore::cut_to_save_edge(0, 13658, 16, true, 4), 13648) << "slot 0 is unchanged";
    EXPECT_EQ(SchedulerCore::cut_to_save_edge(0, 13984, 16, true, 4), 13968) << "an aligned end is cut too";
    EXPECT_EQ(SchedulerCore::cut_to_save_edge(13968, 16, 16, true, 4), 16) << "the tail row is not cut again";
    EXPECT_EQ(SchedulerCore::cut_to_save_edge(0, 13442, 16, false, 4), 13442) << "checkpoints off";
}

// End to end: a conversation's second prompt repeats its first up to the 5-token
// generation prompt, so it measures a turn tail of 5. That prompt (66 tokens, 66 mod 16 = 2)
// restores turn 1's checkpoint at 32, saves its turn-end checkpoint at 48, not 64, and its
// next turn, which drops those 5 tokens, restores there. Before the fix the save sat at 64,
// inside the block the next turn changes, and the hit fell back to 32. An unrelated prompt
// with the same ending measures nothing.
TEST(BatchAssemblerCheckpointSave, ANextTurnThatDropsTheGenerationPromptStillHits) {
    CheckpointRestoreRig r;
    const std::vector<int32_t> gen = {9001, 9002, 9003, 9004, 9005};
    auto a = CheckpointRestoreRig::prompt(40, 100);
    std::copy(gen.begin(), gen.end(), a.end() - 5);
    auto other = CheckpointRestoreRig::prompt(40, 5000);
    std::copy(gen.begin(), gen.end(), other.end() - 5);
    // Turn 2 of `a`: its prompt without the generation prompt, a reply and a message, then
    // the generation prompt again.
    std::vector<int32_t> b(a.begin(), a.end() - 5);
    for (int32_t i = 0; i < 26; ++i) b.push_back(1000 + i);
    b.insert(b.end(), gen.begin(), gen.end());
    ASSERT_EQ(b.size(), 66u);
    r.sched.add_request(1, a.data(), 40, 4);
    EXPECT_EQ(r.sched.turn_tail_tokens(), 0) << "one prompt measures nothing";
    r.sched.add_request(9, other.data(), 40, 4);
    EXPECT_EQ(r.sched.turn_tail_tokens(), 0) << "a shared ending alone measures nothing";
    r.sched.abort_request(9);
    for (int i = 0; i < 2; ++i) { r.sched.schedule(); r.fold(1, false); }
    r.sched.schedule();
    r.fold(1, true);
    r.sched.add_request(2, b.data(), 66, 4);
    ASSERT_EQ(r.sched.turn_tail_tokens(), 5);
    const auto& s1 = r.sched.schedule();
    ASSERT_EQ(s1.num_scheduled, 1);
    ASSERT_EQ(s1.num_computed_tokens[0], 32) << "turn 2 restores turn 1's checkpoint";
    EXPECT_EQ(s1.num_scheduled_tokens[0], 16) << "cut before the tail, at 48, not at 64";
    r.fold(2, false);
    const auto& s2 = r.sched.schedule();
    ASSERT_EQ(s2.num_computed_tokens[0], 48);
    EXPECT_GE(s2.save_plane[0], 0) << "the tail row saves token 48";
    r.fold(2, true);
    EXPECT_GE(r.bm.window_plane_stats().cached_end, 1) << "token 48 is a turn-end plane";
    // The next turn: request 2's prompt without its last 5 tokens, then a new message.
    std::vector<int32_t> c(b.begin(), b.end() - 5);
    for (int32_t i = 0; i < 15; ++i) c.push_back(7000 + i);
    r.sched.add_request(3, c.data(), static_cast<int32_t>(c.size()), 4);
    const auto& s3 = r.sched.schedule();
    ASSERT_EQ(s3.num_scheduled, 1);
    EXPECT_EQ(s3.num_computed_tokens[0], 48) << "the hit restores at the turn-end plane";
    EXPECT_GE(s3.restore_plane[0], 0);
}

TEST(BatchAssemblerCheckpointSave, APlaneTakenTwiceInOneStepStaysWithTheLaterRow) {
    CheckpointRestoreRig r(/*planes=*/1);
    auto a = CheckpointRestoreRig::prompt(32, 100);
    auto b = CheckpointRestoreRig::prompt(32, 900);
    r.sched.add_request(1, a.data(), 32, 4);
    r.sched.add_request(2, b.data(), 32, 4);
    ASSERT_EQ(r.sched.schedule().num_scheduled, 2);
    uint64_t ids[] = {1, 2};
    int32_t toks[] = {7, 7};
    bool fin[] = {false, false};
    r.sched.update_from_output(ModelOutput{2, ids, nullptr, toks, fin});
    const auto& s = r.sched.schedule();
    ASSERT_EQ(s.num_scheduled, 2);
    // One plane for two blocks: the second checkpoint_block takes it from the first.
    EXPECT_EQ(s.save_plane[0], -1);
    EXPECT_EQ(s.save_plane[1], 0);
    int32_t nb = 0;
    const int32_t* blocks = r.bm.get_request_blocks(s.req_indices[0], &nb);
    ASSERT_GE(nb, 2);
    EXPECT_EQ(r.bm.plane_of(blocks[1]), -1) << "the first block lost its plane";
}

TEST(BatchAssemblerCheckpointSave, AFailedStepDropsItsSavePlaneAndTheRetrySavesAgain) {
    CheckpointRestoreRig r;
    auto t = CheckpointRestoreRig::prompt(48);
    r.sched.add_request(1, t.data(), 48, 4);
    r.sched.schedule();
    r.fold(1, false);
    const auto& s = r.sched.schedule();
    const int32_t p = s.save_plane[0];
    ASSERT_GE(p, 0);
    ASSERT_EQ(r.bm.window_plane_stats().cached, 1);
    uint64_t ids[] = {1};
    int32_t ntok[] = {1};
    uint8_t requeue[] = {1};
    r.sched.undo_failed_rows(ids, ntok, requeue, 1);
    EXPECT_EQ(r.bm.window_plane_stats().cached, 0) << "the plane may never have been written";
    const auto& again = r.sched.schedule();
    ASSERT_EQ(again.num_scheduled, 1);
    ASSERT_EQ(again.num_computed_tokens[0], 48);
    EXPECT_GE(again.save_plane[0], 0) << "the retried row saves again";
}

}  // namespace
}  // namespace tnd
