#include <gtest/gtest.h>
#include "csrc/core/batch_assembler.h"
#include "csrc/core/block_manager.h"
#include "csrc/core/scheduler_core.h"

namespace tnd {
namespace {

class EngineCoreTest : public ::testing::Test {
protected:
    void SetUp() override {
        block_mgr_ = std::make_unique<BlockManager>(num_blocks_, block_size_, 256, enable_caching_);
        scheduler_ = std::make_unique<SchedulerCore>(*block_mgr_, max_tokens_,
                                                      max_seqs_, block_size_, enable_caching_);
        assembler_ = std::make_unique<BatchAssembler>(max_seqs_, max_blocks_per_seq_,
                                                       max_tokens_, block_size_);
    }

    static constexpr int32_t num_blocks_ = 256;
    static constexpr int32_t block_size_ = 16;
    static constexpr int32_t max_tokens_ = 2048;
    static constexpr int32_t max_seqs_ = 64;
    static constexpr int32_t max_blocks_per_seq_ = 128;
    static constexpr bool enable_caching_ = true;

    std::unique_ptr<BlockManager> block_mgr_;
    std::unique_ptr<SchedulerCore> scheduler_;
    std::unique_ptr<BatchAssembler> assembler_;
};

TEST_F(EngineCoreTest, Construction) {
    EXPECT_EQ(block_mgr_->num_total_blocks(), num_blocks_);
    EXPECT_EQ(block_mgr_->num_free_blocks(), num_blocks_);
    EXPECT_EQ(scheduler_->num_running(), 0);
    EXPECT_EQ(scheduler_->num_waiting(), 0);
}

TEST_F(EngineCoreTest, AddAndSchedule) {
    std::vector<int32_t> tokens = {1, 2, 3, 4, 5};
    scheduler_->add_request(1, tokens.data(), 5, 10);

    const auto& result = scheduler_->schedule();
    EXPECT_EQ(result.num_scheduled, 1);

    auto batch = assembler_->assemble(result, *block_mgr_, *scheduler_);
    EXPECT_EQ(batch.num_reqs, 1);
    EXPECT_EQ(batch.num_tokens, 5);
}

TEST_F(EngineCoreTest, MultiStepLifecycle) {
    // Step 0: Add requests
    std::vector<int32_t> tokens1 = {1, 2, 3, 4, 5};
    std::vector<int32_t> tokens2 = {10, 20, 30};
    scheduler_->add_request(1, tokens1.data(), 5, 3);
    scheduler_->add_request(2, tokens2.data(), 3, 3);

    // Step 1: Schedule (prefill)
    auto& s1 = scheduler_->schedule();
    EXPECT_EQ(s1.num_scheduled, 2);

    auto b1 = assembler_->assemble(s1, *block_mgr_, *scheduler_);
    EXPECT_EQ(b1.num_reqs, 2);
    EXPECT_EQ(b1.num_tokens, 8);

    // Step 1 output
    uint64_t ids1[] = {1, 2};
    int32_t toks1[] = {100, 200};
    bool fin1[] = {false, false};
    scheduler_->update_from_output(ModelOutput{2, ids1, nullptr, toks1, fin1});

    // Step 2: Schedule (decode)
    auto& s2 = scheduler_->schedule();
    EXPECT_GE(s2.num_scheduled, 1);

    auto b2 = assembler_->assemble(s2, *block_mgr_, *scheduler_);
    EXPECT_GE(b2.num_reqs, 1);

    // Step 2 output — request 1 finishes
    uint64_t ids2[] = {1};
    int32_t toks2[] = {101};
    bool fin2[] = {true};
    scheduler_->update_from_output(ModelOutput{1, ids2, nullptr, toks2, fin2});

    auto finished = scheduler_->drain_finished();
    EXPECT_EQ(finished.size(), 1u);
    EXPECT_EQ(finished[0].req_id, 1u);
}

TEST_F(EngineCoreTest, BlockTableConsistency) {
    std::vector<int32_t> tokens(64);
    for (int i = 0; i < 64; ++i) tokens[i] = i;
    scheduler_->add_request(1, tokens.data(), 64, 10);

    auto& sched = scheduler_->schedule();
    auto batch = assembler_->assemble(sched, *block_mgr_, *scheduler_);

    // Check block table has valid entries
    int32_t num_blocks_needed = (64 + block_size_ - 1) / block_size_;
    for (int32_t i = 0; i < num_blocks_needed; ++i) {
        int32_t block_id = batch.block_table[i];
        EXPECT_GE(block_id, 0);
        EXPECT_LT(block_id, num_blocks_);
    }
}

TEST_F(EngineCoreTest, AbortDuringExecution) {
    std::vector<int32_t> tokens = {1, 2, 3};
    scheduler_->add_request(1, tokens.data(), 3, 10);
    scheduler_->add_request(2, tokens.data(), 3, 10);

    scheduler_->schedule();

    // Abort request 1 while it's running
    scheduler_->abort_request(1);
    EXPECT_EQ(scheduler_->num_running(), 1);

    // Next schedule should only have request 2
    auto& s2 = scheduler_->schedule();
    for (int i = 0; i < s2.num_scheduled; ++i) {
        EXPECT_NE(s2.req_ids[i], 1u);
    }
}

// Mirrors what EngineCorePy::step would expose to Python via py::dict: that
// `num_embed_reqs > 0` and the four embed_* index arrays are populated when
// EMBED requests are scheduled, and that they reference correct ranges.
TEST_F(EngineCoreTest, EngineCorePyStepEmitsEmbedFields) {
    std::vector<int32_t> gen_tokens = {1, 2, 3, 4, 5};
    std::vector<int32_t> emb_tokens = {7, 8, 9, 10, 11, 12};

    scheduler_->add_request(100, gen_tokens.data(), gen_tokens.size(),
                            /*max_output=*/4, TaskType::GENERATE);
    scheduler_->add_request(200, emb_tokens.data(), emb_tokens.size(),
                            /*max_output=*/0, TaskType::EMBED);

    auto& sched = scheduler_->schedule();
    ASSERT_EQ(sched.num_scheduled, 2);

    auto batch = assembler_->assemble(sched, *block_mgr_, *scheduler_);
    ASSERT_EQ(batch.num_reqs, 2);
    ASSERT_EQ(batch.num_embed_reqs, 1);
    ASSERT_NE(batch.embed_token_starts, nullptr);
    ASSERT_NE(batch.embed_token_ends, nullptr);
    ASSERT_NE(batch.embed_req_indices, nullptr);
    ASSERT_NE(batch.embed_req_ids, nullptr);

    int32_t row = batch.embed_req_indices[0];
    ASSERT_GE(row, 0);
    ASSERT_LT(row, batch.num_reqs);
    EXPECT_EQ(batch.embed_req_ids[0], 200u);
    EXPECT_EQ(batch.req_ids[row], 200u);
    EXPECT_EQ(batch.embed_token_starts[0], batch.query_start_loc[row]);
    EXPECT_EQ(batch.embed_token_ends[0], batch.query_start_loc[row + 1]);

    // GENERATE row has normal slots; EMBED row has -1 sentinels.
    for (int32_t out_idx = 0; out_idx < batch.num_reqs; ++out_idx) {
        int32_t start = batch.query_start_loc[out_idx];
        int32_t end = batch.query_start_loc[out_idx + 1];
        bool is_embed = (batch.req_ids[out_idx] == 200u);
        for (int32_t t = start; t < end; ++t) {
            if (is_embed) {
                EXPECT_EQ(batch.slot_mapping[t], -1);
            } else {
                EXPECT_GE(batch.slot_mapping[t], 0);
            }
        }
    }
}

TEST_F(EngineCoreTest, EngineCorePyStepNoEmbedFieldsWhenAbsent) {
    std::vector<int32_t> tokens = {1, 2, 3, 4};
    scheduler_->add_request(1, tokens.data(), tokens.size(), 4,
                            TaskType::GENERATE);

    auto& sched = scheduler_->schedule();
    auto batch = assembler_->assemble(sched, *block_mgr_, *scheduler_);
    EXPECT_EQ(batch.num_embed_reqs, 0);
}

TEST_F(EngineCoreTest, MemoryRecoveryAfterFree) {
    int32_t initial_free = block_mgr_->num_free_blocks();

    std::vector<int32_t> tokens(128);
    for (int i = 0; i < 128; ++i) tokens[i] = i;
    scheduler_->add_request(1, tokens.data(), 128, 10);

    scheduler_->schedule();
    int32_t after_alloc = block_mgr_->num_free_blocks();
    EXPECT_LT(after_alloc, initial_free);

    // Finish the request
    uint64_t ids[] = {1};
    int32_t toks[] = {99};
    bool fin[] = {true};
    scheduler_->update_from_output(ModelOutput{1, ids, nullptr, toks, fin});
    scheduler_->drain_finished();

    EXPECT_EQ(block_mgr_->num_free_blocks(), initial_free);
}

} // namespace
} // namespace tnd
