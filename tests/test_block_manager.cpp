#include <gtest/gtest.h>
#include "csrc/core/block_manager.h"

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace tnd {
namespace {

class BlockManagerTest : public ::testing::Test {
protected:
    void SetUp() override {
        mgr_ = std::make_unique<BlockManager>(num_blocks_, block_size_, 256, /*enable_caching=*/true);
    }

    static constexpr int32_t num_blocks_ = 100;
    static constexpr int32_t block_size_ = 16;
    std::unique_ptr<BlockManager> mgr_;
};

TEST_F(BlockManagerTest, InitialState) {
    EXPECT_EQ(mgr_->num_free_blocks(), num_blocks_);
    EXPECT_EQ(mgr_->num_total_blocks(), num_blocks_);
    EXPECT_EQ(mgr_->block_size(), block_size_);
}

TEST_F(BlockManagerTest, AllocateSimple) {
    std::vector<int32_t> out(10);
    auto result = mgr_->allocate_slots(1, 0, 32, nullptr, nullptr, 0, out.data());

    EXPECT_TRUE(result.success);
    EXPECT_EQ(result.num_new, 2); // 32 tokens / 16 per block = 2 blocks
    EXPECT_EQ(mgr_->num_free_blocks(), num_blocks_ - 2);
}

TEST_F(BlockManagerTest, AllocateMultipleRequests) {
    std::vector<int32_t> out1(10), out2(10);

    auto r1 = mgr_->allocate_slots(1, 0, 32, nullptr, nullptr, 0, out1.data());
    auto r2 = mgr_->allocate_slots(2, 0, 48, nullptr, nullptr, 0, out2.data());

    EXPECT_TRUE(r1.success);
    EXPECT_TRUE(r2.success);
    EXPECT_EQ(r1.num_new, 2);
    EXPECT_EQ(r2.num_new, 3);
    EXPECT_EQ(mgr_->num_free_blocks(), num_blocks_ - 5);
}

TEST_F(BlockManagerTest, FreeRequest) {
    std::vector<int32_t> out(10);
    mgr_->allocate_slots(1, 0, 32, nullptr, nullptr, 0, out.data());
    EXPECT_EQ(mgr_->num_free_blocks(), num_blocks_ - 2);

    mgr_->free_request(1);
    EXPECT_EQ(mgr_->num_free_blocks(), num_blocks_);
}

TEST_F(BlockManagerTest, FreeAndReuse) {
    std::vector<int32_t> out1(10), out2(10);

    mgr_->allocate_slots(1, 0, 16, nullptr, nullptr, 0, out1.data());
    mgr_->free_request(1);

    // Should reuse the freed block
    mgr_->allocate_slots(2, 0, 16, nullptr, nullptr, 0, out2.data());
    EXPECT_EQ(mgr_->num_free_blocks(), num_blocks_ - 1);
}

TEST_F(BlockManagerTest, OOM) {
    // Allocate all blocks
    std::vector<int32_t> out(num_blocks_ * 2);
    auto r = mgr_->allocate_slots(1, 0, num_blocks_ * block_size_,
                                   nullptr, nullptr, 0, out.data());
    EXPECT_TRUE(r.success);
    EXPECT_EQ(mgr_->num_free_blocks(), 0);

    // Next allocation should fail
    auto r2 = mgr_->allocate_slots(2, 0, block_size_,
                                    nullptr, nullptr, 0, out.data());
    EXPECT_FALSE(r2.success);
}

TEST_F(BlockManagerTest, WriteBlockTableRow) {
    std::vector<int32_t> out(10);
    mgr_->allocate_slots(1, 0, 48, nullptr, nullptr, 0, out.data());

    std::vector<int32_t> row(10, -1);
    mgr_->write_block_table_row(1, row.data(), 10);

    // First 3 entries should be valid block IDs.
    // Trailing entries are intentionally left untouched — the attention
    // kernel only reads up to seq_lens[i] // block_size, so zero-filling
    // them would just be wasted memory traffic on the hot path.
    for (int i = 0; i < 3; ++i) {
        EXPECT_GE(row[i], 0);
        EXPECT_LT(row[i], num_blocks_);
    }
}

TEST_F(BlockManagerTest, WriteBlockTableRowNonexistent) {
    std::vector<int32_t> row(5, -1);
    mgr_->write_block_table_row(999, row.data(), 5);
    // Only out_row[0] is defined for nonexistent requests; the kernel
    // skips the row entirely because seq_lens[i] == 0.
    EXPECT_EQ(row[0], 0);
}

TEST_F(BlockManagerTest, PrefixCacheHit) {
    // Allocate and cache blocks for request 1
    std::vector<int32_t> out1(10);
    mgr_->allocate_slots(1, 0, 32, nullptr, nullptr, 0, out1.data());

    std::vector<uint64_t> hash_lo = {111, 222};
    std::vector<uint64_t> hash_hi = {333, 444};
    mgr_->cache_full_blocks(1, hash_lo.data(), hash_hi.data(), 0, 2);

    // Free request 1
    mgr_->free_request(1);

    // Request 2 should find cache hits
    std::vector<int32_t> cached(10);
    int32_t hits = mgr_->find_longest_cache_hit(hash_lo.data(), hash_hi.data(),
                                                  2, cached.data());
    EXPECT_EQ(hits, 2);
}

TEST_F(BlockManagerTest, PrefixCachePartialHit) {
    std::vector<int32_t> out(10);
    mgr_->allocate_slots(1, 0, 48, nullptr, nullptr, 0, out.data());

    std::vector<uint64_t> hash_lo = {111, 222, 333};
    std::vector<uint64_t> hash_hi = {444, 555, 666};
    mgr_->cache_full_blocks(1, hash_lo.data(), hash_hi.data(), 0, 3);
    mgr_->free_request(1);

    // Query with 4 hashes — only first 3 should match
    std::vector<uint64_t> query_lo = {111, 222, 333, 999};
    std::vector<uint64_t> query_hi = {444, 555, 666, 999};
    std::vector<int32_t> cached(10);
    int32_t hits = mgr_->find_longest_cache_hit(query_lo.data(), query_hi.data(),
                                                  4, cached.data());
    EXPECT_EQ(hits, 3);
}

TEST_F(BlockManagerTest, PrefixCacheBreak) {
    // If prefix is broken (hash 2 doesn't match), should stop at hash 1
    std::vector<int32_t> out(10);
    mgr_->allocate_slots(1, 0, 48, nullptr, nullptr, 0, out.data());

    std::vector<uint64_t> hash_lo = {111, 222, 333};
    std::vector<uint64_t> hash_hi = {444, 555, 666};
    mgr_->cache_full_blocks(1, hash_lo.data(), hash_hi.data(), 0, 3);
    mgr_->free_request(1);

    // Query with broken prefix (hash 2 = 999 instead of 222)
    std::vector<uint64_t> query_lo = {111, 999, 333};
    std::vector<uint64_t> query_hi = {444, 999, 666};
    std::vector<int32_t> cached(10);
    int32_t hits = mgr_->find_longest_cache_hit(query_lo.data(), query_hi.data(),
                                                  3, cached.data());
    EXPECT_EQ(hits, 1); // Only first block matches
}

// B3: with the intrusive LRU free list, a cached shared-prefix block freed
// before a burst of transient allocations must be evicted LAST, not first.
// Under the old LIFO array it sat at the top of the stack and was re-popped
// immediately, destroying the shared-prefix cache hit. LRU keeps it alive until
// the pool nearly drains.
TEST_F(BlockManagerTest, SharedPrefixSurvivesEviction) {
    // Request A: allocate ONE block, cache its hash, then free A. The cached
    // block goes to the TAIL of the LRU free list (evicted last).
    std::vector<int32_t> outA(4);
    auto rA = mgr_->allocate_slots(1, 0, block_size_, nullptr, nullptr, 0, outA.data());
    ASSERT_TRUE(rA.success);
    ASSERT_EQ(rA.num_new, 1);
    int32_t prefix_block = outA[0];

    std::vector<uint64_t> shared_lo = {0xABCD};
    std::vector<uint64_t> shared_hi = {0x1234};
    mgr_->cache_full_blocks(1, shared_lo.data(), shared_hi.data(), 0, 1);
    mgr_->free_request(1);

    // The cached prefix is still resolvable right after free.
    std::vector<int32_t> probe(4);
    EXPECT_EQ(mgr_->find_longest_cache_hit(shared_lo.data(), shared_hi.data(), 1,
                                           probe.data()), 1);

    // Now churn: allocate and free many transient single-block requests. Each
    // pops from the HEAD (oldest) — the freed prefix block, sitting at the TAIL,
    // is NOT chosen until almost everything else is consumed. We drain most of
    // the pool but leave a few blocks free so the prefix block is not forced out.
    const int32_t churn = num_blocks_ - 4;  // leave headroom so prefix survives
    for (int32_t i = 0; i < churn; ++i) {
        std::vector<int32_t> t(4);
        uint64_t rid = 1000 + i;
        auto r = mgr_->allocate_slots(rid, 0, block_size_, nullptr, nullptr, 0, t.data());
        ASSERT_TRUE(r.success);
        // Do NOT free — hold them so the pool genuinely shrinks toward the tail.
    }

    // The shared prefix block must still be cached: LRU evicted the oldest free
    // blocks first, sparing the recently-freed (tail) prefix block.
    EXPECT_EQ(mgr_->find_longest_cache_hit(shared_lo.data(), shared_hi.data(), 1,
                                           probe.data()), 1)
        << "shared prefix block was evicted too early (LIFO regression)";

    // And it must NOT have been silently reassigned to a transient.
    EXPECT_EQ(mgr_->arena()[prefix_block].content_hash, 0xABCDu);
}

// B3: NEWEST policy restores legacy LIFO reuse — the most-recently-freed block
// is handed back first. Verifies set_eviction_policy plumbs through to the list.
TEST_F(BlockManagerTest, EvictionPolicyNewestReusesMru) {
    mgr_->set_eviction_policy(EvictionPolicy::NEWEST);

    // Allocate two single-block requests, then free in order 1 then 2.
    std::vector<int32_t> o1(4), o2(4);
    mgr_->allocate_slots(1, 0, block_size_, nullptr, nullptr, 0, o1.data());
    mgr_->allocate_slots(2, 0, block_size_, nullptr, nullptr, 0, o2.data());
    int32_t b2 = o2[0];
    mgr_->free_request(1);
    mgr_->free_request(2);  // 2 freed last → MRU under NEWEST

    // Next allocation must reuse block from request 2 (the MRU end).
    std::vector<int32_t> o3(4);
    mgr_->allocate_slots(3, 0, block_size_, nullptr, nullptr, 0, o3.data());
    EXPECT_EQ(o3[0], b2) << "NEWEST policy must pop the most-recently-freed block";
}

// B3: parse_eviction_policy maps strings to enums and fails open to LRU.
TEST(EvictionPolicyParseTest, MapsStringsAndFailsOpen) {
    EXPECT_EQ(BlockManager::parse_eviction_policy("lru"), EvictionPolicy::LRU);
    EXPECT_EQ(BlockManager::parse_eviction_policy("newest"), EvictionPolicy::NEWEST);
    // Advertised-but-unimplemented and unknown values fall back to LRU.
    EXPECT_EQ(BlockManager::parse_eviction_policy("priority"), EvictionPolicy::LRU);
    EXPECT_EQ(BlockManager::parse_eviction_policy("largest"), EvictionPolicy::LRU);
    EXPECT_EQ(BlockManager::parse_eviction_policy("nonsense"), EvictionPolicy::LRU);
}

TEST_F(BlockManagerTest, MultiRequestStress) {
    std::vector<int32_t> out(num_blocks_);

    // Allocate blocks for 20 requests
    for (int i = 0; i < 20; ++i) {
        auto r = mgr_->allocate_slots(i, 0, block_size_ * 2,
                                       nullptr, nullptr, 0, out.data());
        EXPECT_TRUE(r.success);
    }
    EXPECT_EQ(mgr_->num_free_blocks(), num_blocks_ - 40);

    // Free half
    for (int i = 0; i < 10; ++i) {
        mgr_->free_request(i);
    }
    EXPECT_EQ(mgr_->num_free_blocks(), num_blocks_ - 20);

    // Allocate more
    for (int i = 20; i < 30; ++i) {
        auto r = mgr_->allocate_slots(i, 0, block_size_,
                                       nullptr, nullptr, 0, out.data());
        EXPECT_TRUE(r.success);
    }
}

TEST_F(BlockManagerTest, GetRequestBlocks) {
    std::vector<int32_t> out(10);
    mgr_->allocate_slots(42, 0, 48, nullptr, nullptr, 0, out.data());

    int32_t count;
    const int32_t* blocks = mgr_->get_request_blocks(42, &count);
    EXPECT_EQ(count, 3);
    EXPECT_NE(blocks, nullptr);
}

TEST_F(BlockManagerTest, NoCaching) {
    BlockManager mgr(50, 16, 256, /*enable_caching=*/false);

    std::vector<int32_t> out(10);
    auto r = mgr.allocate_slots(1, 0, 32, nullptr, nullptr, 0, out.data());
    EXPECT_TRUE(r.success);
    EXPECT_EQ(r.num_cached, 0);

    // Cache attempt should be a no-op
    std::vector<uint64_t> lo = {1}, hi = {2};
    mgr.cache_full_blocks(1, lo.data(), hi.data(), 0, 1);

    mgr.free_request(1);

    std::vector<int32_t> cached(10);
    int32_t hits = mgr.find_longest_cache_hit(lo.data(), hi.data(), 1, cached.data());
    EXPECT_EQ(hits, 0);
}

TEST_F(BlockManagerTest, CSRIntegrity) {
    // Allocate incrementally for same request
    std::vector<int32_t> out(20);

    mgr_->allocate_slots(1, 0, 16, nullptr, nullptr, 0, out.data());
    mgr_->allocate_slots(1, 16, 16, nullptr, nullptr, 0, out.data());

    int32_t count;
    const int32_t* blocks = mgr_->get_request_blocks(1, &count);
    // Should have blocks from both allocations
    EXPECT_GE(count, 1);
}

// --- Sliding Window Tests ---

class SlidingWindowTest : public ::testing::Test {
protected:
    void SetUp() override {
        // 100 blocks, block_size=16, caching=false, sliding_window=128 (8 blocks)
        mgr_ = std::make_unique<BlockManager>(
            100, 16, /*max_num_seqs=*/256, /*enable_caching=*/false,
            /*sliding_window=*/128);
    }
    std::unique_ptr<BlockManager> mgr_;
};

TEST_F(SlidingWindowTest, EvictsOldBlocks) {
    // Allocate 20 blocks (320 tokens) for a request — well beyond window of 128 (8 blocks)
    std::vector<int32_t> out(32);
    auto r = mgr_->allocate_slots(1, 0, 320, nullptr, nullptr, 0, out.data());
    EXPECT_TRUE(r.success);

    // After sliding window eviction, only 8 blocks should be retained
    int32_t count;
    mgr_->get_request_blocks(1, &count);
    EXPECT_EQ(count, 8); // 128 / 16 = 8 blocks

    // Freed blocks should be returned to free list
    // Started with 100, allocated 20, evicted 12 → 100 - 20 + 12 = 92
    EXPECT_EQ(mgr_->num_free_blocks(), 92);
}

TEST_F(SlidingWindowTest, NoEvictionWithinWindow) {
    // Allocate 64 tokens (4 blocks) — within the 128-token window
    std::vector<int32_t> out(10);
    auto r = mgr_->allocate_slots(1, 0, 64, nullptr, nullptr, 0, out.data());
    EXPECT_TRUE(r.success);
    EXPECT_EQ(r.num_new, 4);

    int32_t count;
    mgr_->get_request_blocks(1, &count);
    EXPECT_EQ(count, 4); // All retained, no eviction
    EXPECT_EQ(mgr_->num_free_blocks(), 96);
}

TEST_F(SlidingWindowTest, IncrementalEviction) {
    // Allocate incrementally, simulating decode growth
    std::vector<int32_t> out(32);

    // First: 128 tokens (8 blocks) — exactly at window
    mgr_->allocate_slots(1, 0, 128, nullptr, nullptr, 0, out.data());
    int32_t count;
    mgr_->get_request_blocks(1, &count);
    EXPECT_EQ(count, 8);

    // Add 32 more tokens (2 more blocks needed, total 160 tokens = 10 blocks)
    mgr_->allocate_slots(1, 128, 32, nullptr, nullptr, 0, out.data());
    mgr_->get_request_blocks(1, &count);
    EXPECT_EQ(count, 8); // Evicted 2, still 8

    // Free blocks recovered: 100 - 10 + 2 = 92
    EXPECT_EQ(mgr_->num_free_blocks(), 92);
}

TEST_F(SlidingWindowTest, DisabledWhenZero) {
    // Create manager with sliding_window=0 (disabled)
    auto mgr = std::make_unique<BlockManager>(
        100, 16, /*max_num_seqs=*/256, /*enable_caching=*/false,
        /*sliding_window=*/0);
    std::vector<int32_t> out(32);

    mgr->allocate_slots(1, 0, 320, nullptr, nullptr, 0, out.data());
    int32_t count;
    mgr->get_request_blocks(1, &count);
    EXPECT_EQ(count, 20); // All 20 blocks retained, no eviction
    EXPECT_EQ(mgr->num_free_blocks(), 80);
}

// --- Copy-on-Write Fork Tests ---

class CowForkTest : public ::testing::Test {
protected:
    void SetUp() override {
        mgr_ = std::make_unique<BlockManager>(100, 16, 256, /*enable_caching=*/false);
    }
    std::unique_ptr<BlockManager> mgr_;
};

TEST_F(CowForkTest, ForkSharesBlocks) {
    // Allocate 4 blocks for parent
    std::vector<int32_t> out(10);
    auto r = mgr_->allocate_slots(1, 0, 64, nullptr, nullptr, 0, out.data());
    EXPECT_TRUE(r.success);
    EXPECT_EQ(r.num_new, 4);

    int32_t parent_count;
    const int32_t* parent_blocks = mgr_->get_request_blocks(1, &parent_count);
    EXPECT_EQ(parent_count, 4);

    // Fork to child
    EXPECT_TRUE(mgr_->fork_request(1, 2));

    // Child has same blocks
    int32_t child_count;
    const int32_t* child_blocks = mgr_->get_request_blocks(2, &child_count);
    EXPECT_EQ(child_count, 4);

    for (int32_t i = 0; i < 4; ++i) {
        EXPECT_EQ(child_blocks[i], parent_blocks[i]);
    }

    // ref_cnt should be 2 for all shared blocks
    for (int32_t i = 0; i < 4; ++i) {
        EXPECT_EQ(mgr_->arena()[parent_blocks[i]].ref_cnt, 2);
    }

    // No new blocks allocated — free count unchanged except for original 4
    EXPECT_EQ(mgr_->num_free_blocks(), 96);
}

TEST_F(CowForkTest, FreeChildRestoresRefCnt) {
    std::vector<int32_t> out(10);
    mgr_->allocate_slots(1, 0, 64, nullptr, nullptr, 0, out.data());
    mgr_->fork_request(1, 2);

    int32_t parent_count;
    const int32_t* parent_blocks = mgr_->get_request_blocks(1, &parent_count);

    // Free the child
    mgr_->free_request(2);

    // ref_cnt should drop back to 1
    for (int32_t i = 0; i < parent_count; ++i) {
        EXPECT_EQ(mgr_->arena()[parent_blocks[i]].ref_cnt, 1);
    }

    // Blocks not freed yet (parent still owns them)
    EXPECT_EQ(mgr_->num_free_blocks(), 96);
}

TEST_F(CowForkTest, FreeBothReleasesBlocks) {
    std::vector<int32_t> out(10);
    mgr_->allocate_slots(1, 0, 64, nullptr, nullptr, 0, out.data());
    mgr_->fork_request(1, 2);

    mgr_->free_request(1);
    // Blocks still held by child (ref_cnt=1)
    EXPECT_EQ(mgr_->num_free_blocks(), 96);

    mgr_->free_request(2);
    // Now all 4 blocks freed
    EXPECT_EQ(mgr_->num_free_blocks(), 100);
}

TEST_F(CowForkTest, CowBeforeWriteNoSharing) {
    std::vector<int32_t> out(10);
    mgr_->allocate_slots(1, 0, 64, nullptr, nullptr, 0, out.data());

    // No fork — sole owner, no copy needed
    auto cow = mgr_->cow_before_write(1, 0);
    EXPECT_EQ(cow.old_block_id, -1);
    EXPECT_EQ(cow.new_block_id, -1);
}

TEST_F(CowForkTest, CowBeforeWriteWithSharing) {
    std::vector<int32_t> out(10);
    mgr_->allocate_slots(1, 0, 64, nullptr, nullptr, 0, out.data());

    int32_t parent_count;
    const int32_t* parent_blocks = mgr_->get_request_blocks(1, &parent_count);
    int32_t orig_block0 = parent_blocks[0];

    // Fork creates sharing
    mgr_->fork_request(1, 2);
    EXPECT_EQ(mgr_->arena()[orig_block0].ref_cnt, 2);

    // CoW on parent's block 0
    auto cow = mgr_->cow_before_write(1, 0);
    EXPECT_EQ(cow.old_block_id, orig_block0);
    EXPECT_GE(cow.new_block_id, 0);
    EXPECT_NE(cow.new_block_id, orig_block0);

    // Parent's block table now points to the new block
    const int32_t* updated_parent = mgr_->get_request_blocks(1, &parent_count);
    EXPECT_EQ(updated_parent[0], cow.new_block_id);

    // Child still points to the original block
    int32_t child_count;
    const int32_t* child_blocks = mgr_->get_request_blocks(2, &child_count);
    EXPECT_EQ(child_blocks[0], orig_block0);

    // Old block ref_cnt dropped to 1 (child only)
    EXPECT_EQ(mgr_->arena()[orig_block0].ref_cnt, 1);
    // New block ref_cnt is 1 (parent only)
    EXPECT_EQ(mgr_->arena()[cow.new_block_id].ref_cnt, 1);

    // Free count: started 100, allocated 4, CoW allocated 1 more = 95
    EXPECT_EQ(mgr_->num_free_blocks(), 95);
}

TEST_F(CowForkTest, CowOOM) {
    // Fill almost all blocks
    std::vector<int32_t> out(256);
    mgr_->allocate_slots(1, 0, 100 * 16, nullptr, nullptr, 0, out.data());
    EXPECT_EQ(mgr_->num_free_blocks(), 0);

    // Fork (doesn't need new blocks)
    mgr_->fork_request(1, 2);

    // CoW should fail — no free blocks for the copy
    auto cow = mgr_->cow_before_write(1, 0);
    EXPECT_GE(cow.old_block_id, 0);  // needs copy
    EXPECT_EQ(cow.new_block_id, -1); // OOM
}

TEST_F(CowForkTest, ForkInvalidParent) {
    EXPECT_FALSE(mgr_->fork_request(999, 1)); // parent doesn't exist
}

TEST_F(CowForkTest, ForkDuplicateChild) {
    std::vector<int32_t> out(10);
    mgr_->allocate_slots(1, 0, 32, nullptr, nullptr, 0, out.data());
    mgr_->allocate_slots(2, 0, 32, nullptr, nullptr, 0, out.data());

    EXPECT_FALSE(mgr_->fork_request(1, 2)); // child already exists
}

TEST_F(CowForkTest, MultipleForks) {
    std::vector<int32_t> out(10);
    mgr_->allocate_slots(1, 0, 32, nullptr, nullptr, 0, out.data());

    // Fork to 3 children
    EXPECT_TRUE(mgr_->fork_request(1, 2));
    EXPECT_TRUE(mgr_->fork_request(1, 3));
    EXPECT_TRUE(mgr_->fork_request(1, 4));

    int32_t count;
    const int32_t* blocks = mgr_->get_request_blocks(1, &count);

    // ref_cnt should be 4 (parent + 3 children)
    for (int32_t i = 0; i < count; ++i) {
        EXPECT_EQ(mgr_->arena()[blocks[i]].ref_cnt, 4);
    }

    // CoW on parent: old block ref_cnt drops to 3
    auto cow = mgr_->cow_before_write(1, 0);
    EXPECT_GE(cow.new_block_id, 0);
    EXPECT_EQ(mgr_->arena()[cow.old_block_id].ref_cnt, 3);
    EXPECT_EQ(mgr_->arena()[cow.new_block_id].ref_cnt, 1);
}

// --- Defragmentation Tests ---

class DefragTest : public ::testing::Test {
protected:
    void SetUp() override {
        mgr_ = std::make_unique<BlockManager>(32, 16, 256, /*enable_caching=*/false);
    }
    std::unique_ptr<BlockManager> mgr_;
};

TEST_F(DefragTest, FragmentationScoreZeroWhenContiguous) {
    // Allocate blocks for 1 request — will get contiguous blocks
    std::vector<int32_t> out(10);
    mgr_->allocate_slots(1, 0, 64, nullptr, nullptr, 0, out.data());

    // Fresh allocation should be near-zero fragmentation
    float score = mgr_->fragmentation_score();
    EXPECT_LE(score, 0.5f);  // Might not be exactly 0 due to allocation order
}

TEST_F(DefragTest, FragmentationIncreasesAfterChurn) {
    std::vector<int32_t> out(16);

    // Fill the ENTIRE 32-block pool with 8 requests of 4 blocks each. Under the
    // LRU free list (B3) the never-allocated contiguous blocks are handed out
    // first, so to force a scattered allocation we must exhaust the pool before
    // freeing — otherwise a later alloc lands on a contiguous unused run and
    // fragmentation is (correctly) zero.
    for (int i = 1; i <= 8; ++i) {
        mgr_->allocate_slots(i, 0, 64, nullptr, nullptr, 0, out.data());
    }

    // Free alternating requests -> the only free blocks are now the scattered
    // gaps [0-3],[8-11],[16-19],[24-27].
    mgr_->free_request(1);
    mgr_->free_request(3);
    mgr_->free_request(5);
    mgr_->free_request(7);

    // A request spanning several gaps is forced onto non-contiguous blocks.
    mgr_->allocate_slots(9, 0, 128, nullptr, nullptr, 0, out.data());

    // Fragmentation should be nonzero (req 9 straddles gap boundaries).
    float score = mgr_->fragmentation_score();
    EXPECT_GT(score, 0.0f);
}

TEST_F(DefragTest, PlanDefragProducesMoves) {
    std::vector<int32_t> out(10);

    // Create fragmentation: alloc 4 requests, free 1 and 3, alloc 5
    for (int i = 1; i <= 4; ++i)
        mgr_->allocate_slots(i, 0, 64, nullptr, nullptr, 0, out.data());
    mgr_->free_request(1);
    mgr_->free_request(3);
    mgr_->allocate_slots(5, 0, 128, nullptr, nullptr, 0, out.data());

    auto moves = mgr_->plan_defrag();

    // Should have some moves (blocks need to be compacted)
    // Verify no move has src == dst
    for (const auto& m : moves) {
        EXPECT_NE(m.src_block_id, m.dst_block_id);
    }

    // Verify all src and dst are valid block IDs
    for (const auto& m : moves) {
        EXPECT_GE(m.src_block_id, 0);
        EXPECT_LT(m.src_block_id, 32);
        EXPECT_GE(m.dst_block_id, 0);
        EXPECT_LT(m.dst_block_id, 32);
    }
}

TEST_F(DefragTest, ApplyDefragReducesFragmentation) {
    std::vector<int32_t> out(10);

    for (int i = 1; i <= 4; ++i)
        mgr_->allocate_slots(i, 0, 64, nullptr, nullptr, 0, out.data());
    mgr_->free_request(1);
    mgr_->free_request(3);
    mgr_->allocate_slots(5, 0, 128, nullptr, nullptr, 0, out.data());

    float before = mgr_->fragmentation_score();

    auto moves = mgr_->plan_defrag();
    mgr_->apply_defrag(moves);

    float after = mgr_->fragmentation_score();
    EXPECT_LE(after, before);

    // Block counts should be preserved
    int32_t count2, count4, count5;
    mgr_->get_request_blocks(2, &count2);
    mgr_->get_request_blocks(4, &count4);
    mgr_->get_request_blocks(5, &count5);
    EXPECT_EQ(count2, 4);
    EXPECT_EQ(count4, 4);
    EXPECT_EQ(count5, 8);

    // Total blocks in use should be unchanged
    EXPECT_EQ(mgr_->num_free_blocks(), 32 - 4 - 4 - 8);
}

TEST_F(DefragTest, DefragNoOpWhenNotFragmented) {
    std::vector<int32_t> out(10);
    mgr_->allocate_slots(1, 0, 64, nullptr, nullptr, 0, out.data());

    auto moves = mgr_->plan_defrag();
    // May or may not have moves (depends on initial allocation)
    // But applying should not change block count
    int32_t before_free = mgr_->num_free_blocks();
    mgr_->apply_defrag(moves);
    EXPECT_EQ(mgr_->num_free_blocks(), before_free);
}

// ---------------------------------------------------------------------------
// Gap 2: common-prefix-block count (feeds cascade attention).
// ---------------------------------------------------------------------------
TEST_F(BlockManagerTest, NumCommonPrefixBlocks) {
    std::vector<int32_t> out(10);
    // req 1: 64 tokens => 4 full blocks.
    mgr_->allocate_slots(1, 0, 64, nullptr, nullptr, 0, out.data());
    // Fork two children: all 4 blocks now have ref_cnt == 3.
    ASSERT_TRUE(mgr_->fork_request(1, 2));
    ASSERT_TRUE(mgr_->fork_request(1, 3));

    // All 4 leading blocks are shared by all 3 running requests.
    EXPECT_EQ(mgr_->num_common_prefix_blocks(1, 3), 4);
    // A lower threshold is also satisfied.
    EXPECT_EQ(mgr_->num_common_prefix_blocks(1, 2), 4);
    // Threshold above the actual sharer count => no common blocks.
    EXPECT_EQ(mgr_->num_common_prefix_blocks(1, 4), 0);

    // Drop one sharer: ref_cnt falls to 2 on every block.
    mgr_->free_request(3);
    EXPECT_EQ(mgr_->num_common_prefix_blocks(1, 2), 4);
    EXPECT_EQ(mgr_->num_common_prefix_blocks(1, 3), 0);  // count drops

    // Diverge req 2's tail block via CoW: its last block stops being shared.
    auto cow = mgr_->cow_before_write(2, 3);
    ASSERT_NE(cow.new_block_id, -1);
    EXPECT_EQ(mgr_->num_common_prefix_blocks(1, 2), 3);  // tail diverged
}

TEST_F(BlockManagerTest, NumCommonPrefixBlocksEdgeCases) {
    EXPECT_EQ(mgr_->num_common_prefix_blocks(0, 0), 0);   // no running reqs
    EXPECT_EQ(mgr_->num_common_prefix_blocks(-1, 1), 0);  // bad ref index
    EXPECT_EQ(mgr_->num_common_prefix_blocks(999, 1), 0); // out-of-range ref
}

// ---------------------------------------------------------------------------
// Gap 5: prefix-cache hit-rate stats + reset_prefix_cache().
// ---------------------------------------------------------------------------
TEST_F(BlockManagerTest, PrefixCacheStatsCountHitsAndQueries) {
    std::vector<int32_t> out(10);
    std::vector<uint64_t> lo = {111, 222}, hi = {333, 444};

    // Warm the cache: allocate, register hashes, free.
    mgr_->allocate_slots(1, 0, 32, nullptr, nullptr, 0, out.data());
    mgr_->cache_full_blocks(1, lo.data(), hi.data(), 0, 2);
    mgr_->free_request(1);

    // No real lookups yet (cache_full_blocks/free don't query).
    EXPECT_EQ(mgr_->prefix_cache_stats().queries, 0u);
    EXPECT_EQ(mgr_->prefix_cache_stats().hits, 0u);

    // A real allocation lookup over 2 hashes that both hit.
    std::vector<int32_t> out2(10);
    auto r = mgr_->allocate_slots(2, 0, 32, lo.data(), hi.data(), 2, out2.data());
    // num_cached is intentionally 0 when the cached prefix fully satisfies the
    // request (allocate_slots suppresses the fast-forward double-count); the hit
    // is still recorded in the stats below.
    (void)r;
    EXPECT_EQ(mgr_->prefix_cache_stats().queries, 2u);
    EXPECT_EQ(mgr_->prefix_cache_stats().hits, 2u);
}

TEST_F(BlockManagerTest, ResetPrefixCacheClearsReuseButSparesLiveReqs) {
    std::vector<int32_t> out(10);
    std::vector<uint64_t> lo = {111, 222}, hi = {333, 444};

    mgr_->allocate_slots(1, 0, 32, nullptr, nullptr, 0, out.data());
    mgr_->cache_full_blocks(1, lo.data(), hi.data(), 0, 2);
    mgr_->free_request(1);

    // A live request that keeps its blocks (ref_cnt > 0) across the reset.
    std::vector<int32_t> live(10);
    std::vector<uint64_t> live_lo = {555, 666}, live_hi = {777, 888};
    mgr_->allocate_slots(9, 0, 32, nullptr, nullptr, 0, live.data());
    mgr_->cache_full_blocks(9, live_lo.data(), live_hi.data(), 0, 2);
    int32_t free_before = mgr_->num_free_blocks();

    mgr_->reset_prefix_cache();
    // Stats are flushed.
    EXPECT_EQ(mgr_->prefix_cache_stats().queries, 0u);
    EXPECT_EQ(mgr_->prefix_cache_stats().hits, 0u);
    // Live request's blocks are untouched (not freed).
    EXPECT_EQ(mgr_->num_free_blocks(), free_before);

    // The freed-but-cached prefix no longer resolves.
    std::vector<int32_t> probe(10);
    auto r = mgr_->allocate_slots(2, 0, 32, lo.data(), hi.data(), 2, probe.data());
    EXPECT_EQ(r.num_cached, 0);
    EXPECT_EQ(mgr_->prefix_cache_stats().hits, 0u);
    EXPECT_EQ(mgr_->prefix_cache_stats().queries, 2u);
}

// ---------------------------------------------------------------------------
// Gap 4: sliding-window-aware cache hit + allocation.
// ---------------------------------------------------------------------------
TEST(BlockManagerSlidingWindowTest, WindowedHitMatchesSuffixNotPrefix) {
    // sliding_window=32, block_size=16 => window = 2 blocks.
    BlockManager mgr(100, 16, 256, /*enable_caching=*/true, /*sliding_window=*/32);
    std::vector<uint64_t> lo = {10, 20, 30, 40};
    std::vector<uint64_t> hi = {11, 21, 31, 41};
    std::vector<int32_t> out(10);

    // 64-token request => 4 blocks; the window keeps only the last 2 (pos 2,3).
    auto r1 = mgr.allocate_slots(1, 0, 64, lo.data(), hi.data(), 4, out.data());
    ASSERT_TRUE(r1.success);
    int32_t cnt = 0;
    const int32_t* blks = mgr.get_request_blocks(1, &cnt);
    ASSERT_EQ(cnt, 2);
    int32_t b2 = blks[0], b3 = blks[1];
    // Cache the surviving window blocks under positions 2 and 3.
    mgr.cache_full_blocks(1, &lo[2], &hi[2], 0, 2);
    mgr.free_request(1);

    // Windowed find matches the suffix [2,3]; the global prefix find sees a
    // block-0 miss and returns 0.
    std::vector<int32_t> wout(4, -1);
    EXPECT_EQ(mgr.find_longest_cache_hit_windowed(lo.data(), hi.data(), 4,
                                                  wout.data()), 2);
    EXPECT_EQ(mgr.find_longest_cache_hit(lo.data(), hi.data(), 4, nullptr), 0);
    EXPECT_EQ(wout[0], b2);
    EXPECT_EQ(wout[1], b3);
}

TEST(BlockManagerSlidingWindowTest, WindowedAllocReusesCachedWindow) {
    BlockManager mgr(100, 16, 256, /*enable_caching=*/true, /*sliding_window=*/32);
    std::vector<uint64_t> lo = {10, 20, 30, 40};
    std::vector<uint64_t> hi = {11, 21, 31, 41};
    std::vector<int32_t> out(10);

    auto r1 = mgr.allocate_slots(1, 0, 64, lo.data(), hi.data(), 4, out.data());
    ASSERT_TRUE(r1.success);
    int32_t cnt = 0;
    const int32_t* blks = mgr.get_request_blocks(1, &cnt);
    ASSERT_EQ(cnt, 2);
    int32_t b2 = blks[0], b3 = blks[1];
    mgr.cache_full_blocks(1, &lo[2], &hi[2], 0, 2);
    mgr.free_request(1);

    // Identical new request reuses the cached window and allocates fresh front
    // blocks; eviction then trims the front, leaving exactly the cached window.
    std::vector<int32_t> out2(10);
    auto r2 = mgr.allocate_slots(2, 0, 64, lo.data(), hi.data(), 4, out2.data());
    ASSERT_TRUE(r2.success);
    EXPECT_EQ(r2.num_cached, 2);
    EXPECT_EQ(r2.num_new, 2);
    int32_t c2 = 0;
    const int32_t* b = mgr.get_request_blocks(2, &c2);
    ASSERT_EQ(c2, 2);
    EXPECT_EQ(b[0], b2);
    EXPECT_EQ(b[1], b3);
}

// ---- Window planes ----
// Block size 16 and window 16, the shape of DeepSeek-V4.1 (128 and 128).

class WindowPlaneTest : public ::testing::Test {
protected:
    static constexpr int32_t bs = 16;
    BlockManager mgr{64, bs, 16, /*enable_caching=*/true};
    std::vector<int32_t> out = std::vector<int32_t>(64);

    // Hashes h0, h1, ... (one per full block) shared by any request using `seed`.
    static std::vector<uint64_t> hashes(int32_t n, uint64_t seed) {
        std::vector<uint64_t> h(n);
        for (int32_t i = 0; i < n; ++i) h[i] = seed * 1000 + i + 1;
        return h;
    }
    std::vector<int32_t> blocks(int32_t req) {
        int32_t n = 0;
        const int32_t* p = mgr.get_request_blocks(req, &n);
        return std::vector<int32_t>(p, p + n);
    }
    // One step of `s` tokens from `c`: blocks, then planes.
    bool step(int32_t req, int32_t c, int32_t s, const std::vector<uint64_t>* h = nullptr) {
        const int32_t n = h ? static_cast<int32_t>(h->size()) : 0;
        auto r = mgr.allocate_slots(req, c, s, h ? h->data() : nullptr, h ? h->data() : nullptr,
                                    n, out.data());
        return r.success && mgr.sync_window_planes(req, c, s);
    }
    void cache(int32_t req, const std::vector<uint64_t>& h) {
        mgr.cache_full_blocks(req, h.data(), h.data(), 0, static_cast<int32_t>(h.size()));
    }
};

TEST_F(WindowPlaneTest, OffIsANoOp) {
    ASSERT_FALSE(mgr.window_planes_enabled());
    ASSERT_TRUE(step(1, 0, 40));
    for (int32_t b : blocks(1)) EXPECT_EQ(mgr.plane_of(b), -1);
    auto h = hashes(2, 7);
    EXPECT_EQ(mgr.window_plane_advance(h.data(), h.data(), 2, 32), 32);
    std::vector<int32_t> row(4, 99);
    mgr.write_plane_table_row(1, row.data(), 4);
    EXPECT_EQ(row, std::vector<int32_t>(4, -1));
    auto st = mgr.window_plane_stats();
    EXPECT_EQ(st.free + st.cached + st.held, 0);
}

TEST_F(WindowPlaneTest, ARunningRowHoldsOnlyItsWindowBlocks) {
    mgr.enable_window_planes(8, bs);
    ASSERT_TRUE(step(1, 0, 40));               // positions 0..39 in blocks 0, 1, 2
    auto b = blocks(1);
    EXPECT_EQ(mgr.plane_of(b[0]), -1);         // behind the window of position 40
    EXPECT_GE(mgr.plane_of(b[1]), 0);          // 25..39 -> blocks 1 and 2
    EXPECT_GE(mgr.plane_of(b[2]), 0);
    EXPECT_EQ(mgr.window_plane_stats().held, 2);
    for (int32_t c = 40; c < 48; ++c) ASSERT_TRUE(step(1, c, 1));
    // After the step at 47 the window [33, 47] lies in block 2 alone: block 1's
    // plane went to the LRU (full, behind), not back to the free list.
    auto st = mgr.window_plane_stats();
    EXPECT_EQ(st.held, 1);
    EXPECT_EQ(st.cached, 1);
    EXPECT_GE(mgr.plane_of(b[1]), 0);
    EXPECT_EQ(st.coverage_misses, 0u);
}

TEST_F(WindowPlaneTest, AHitIsExactOnlyWhereTheLastBlockKeptItsPlane) {
    mgr.enable_window_planes(8, bs);
    auto h = hashes(3, 1);
    ASSERT_TRUE(step(1, 0, 48, &h));           // 3 full blocks; window of 48 = block 2
    cache(1, h);
    auto b = blocks(1);
    mgr.free_request(1);
    EXPECT_GE(mgr.plane_of(b[2]), 0);          // hashed: kept in the LRU
    EXPECT_EQ(mgr.window_plane_stats().cached, 1);
    EXPECT_EQ(mgr.window_plane_advance(h.data(), h.data(), 3, 48), 48);
    EXPECT_EQ(mgr.window_plane_advance(h.data(), h.data(), 3, 47), 0);  // 32: block 1 has none
    EXPECT_EQ(mgr.window_plane_advance(h.data(), h.data(), 3, 0), 0);

    // A second request starts at 48 and reads block 2's plane: no miss.
    ASSERT_TRUE(step(2, 48, 5, &h));
    EXPECT_EQ(blocks(2)[2], b[2]);
    EXPECT_EQ(mgr.window_plane_stats().coverage_misses, 0u);
    EXPECT_EQ(mgr.window_plane_stats().cached, 0);
}

TEST_F(WindowPlaneTest, APartialLastBlockIsFreedNotCached) {
    mgr.enable_window_planes(8, bs);
    ASSERT_TRUE(step(1, 0, 40));               // block 2 is partial, never hashed
    auto b = blocks(1);
    mgr.free_request(1);
    EXPECT_EQ(mgr.plane_of(b[2]), -1);
    EXPECT_EQ(mgr.plane_of(b[1]), -1);         // full but never hashed
    auto st = mgr.window_plane_stats();
    EXPECT_EQ(st.free, 8);
}

TEST_F(WindowPlaneTest, TheOldestCachedPlaneIsEvictedFirst) {
    mgr.enable_window_planes(2, bs);
    std::vector<int32_t> last;
    for (int32_t r = 1; r <= 2; ++r) {         // two finished prompts, one cached plane each
        auto h = hashes(1, r);
        ASSERT_TRUE(step(r, 0, 16, &h));
        cache(r, h);
        last.push_back(blocks(r)[0]);
        mgr.free_request(r);
    }
    EXPECT_EQ(mgr.window_plane_stats().cached, 2);
    ASSERT_TRUE(step(3, 0, 16));               // needs one plane: takes request 1's
    EXPECT_EQ(mgr.plane_of(last[0]), -1);
    EXPECT_GE(mgr.plane_of(last[1]), 0);
    EXPECT_EQ(mgr.window_plane_stats().evicted, 1u);
}

TEST_F(WindowPlaneTest, AReusedBlockDropsItsPlane) {
    BlockManager small(2, bs, 4, true);
    small.enable_window_planes(4, bs);
    std::vector<uint64_t> h = {11};
    small.allocate_slots(1, 0, 16, h.data(), h.data(), 1, out.data());
    ASSERT_TRUE(small.sync_window_planes(1, 0, 16));
    small.cache_full_blocks(1, h.data(), h.data(), 0, 1);
    const int32_t b = out[0];
    small.free_request(1);
    ASSERT_GE(small.plane_of(b), 0);
    // Both blocks go to new content; block b is reused, so its plane is freed.
    small.allocate_slots(2, 0, 32, nullptr, nullptr, 0, out.data());
    EXPECT_EQ(small.plane_of(b), -1);
    EXPECT_EQ(small.window_plane_stats().free, 4);
}

TEST_F(WindowPlaneTest, ANoPlaneSyncChangesNothing) {
    mgr.enable_window_planes(1, bs);
    ASSERT_TRUE(step(1, 0, 8));                // request 1 holds the only plane
    auto r = mgr.allocate_slots(2, 0, 8, nullptr, nullptr, 0, out.data());
    ASSERT_TRUE(r.success);
    EXPECT_FALSE(mgr.sync_window_planes(2, 0, 8));
    EXPECT_EQ(mgr.plane_of(blocks(2)[0]), -1);
    EXPECT_GE(mgr.plane_of(blocks(1)[0]), 0);
    auto st = mgr.window_plane_stats();
    EXPECT_EQ(st.starved, 1u);
    EXPECT_EQ(st.held, 1);
}

TEST_F(WindowPlaneTest, ThePlaneTableMirrorsTheBlockTable) {
    mgr.enable_window_planes(8, bs);
    ASSERT_TRUE(step(1, 0, 40));
    auto b = blocks(1);
    std::vector<int32_t> row(5, 99);
    mgr.write_plane_table_row(1, row.data(), 5);
    EXPECT_EQ(row[0], -1);
    EXPECT_EQ(row[1], mgr.plane_of(b[1]));
    EXPECT_EQ(row[2], mgr.plane_of(b[2]));
    EXPECT_EQ(row[3], -1);                     // past the row's blocks
    EXPECT_EQ(row[4], -1);
}

TEST_F(WindowPlaneTest, ResettingThePrefixCacheDropsCachedPlanes) {
    mgr.enable_window_planes(4, bs);
    auto h = hashes(1, 3);
    ASSERT_TRUE(step(1, 0, 16, &h));
    cache(1, h);
    const int32_t b = blocks(1)[0];
    mgr.free_request(1);
    ASSERT_GE(mgr.plane_of(b), 0);
    mgr.reset_prefix_cache();
    EXPECT_EQ(mgr.plane_of(b), -1);
    EXPECT_EQ(mgr.window_plane_stats().free, 4);
}

TEST_F(WindowPlaneTest, ALookAheadBlockIsFreedWhenTheRowFallsBack) {
    mgr.enable_window_planes(8, bs);
    ASSERT_TRUE(step(1, 0, 30));
    ASSERT_TRUE(step(1, 30, 4));               // a verify row: positions 30..33 reach block 2
    auto b = blocks(1);
    ASSERT_GE(mgr.plane_of(b[2]), 0);
    // Nothing accepted: the next step computes position 31 alone, so block 2
    // only ever held rejected rows. Its plane is freed, never cached.
    ASSERT_TRUE(step(1, 31, 1));
    EXPECT_EQ(mgr.plane_of(b[2]), -1);
    // The same step moves the window to [16, 31], so block 0 (full, behind)
    // leaves it: its plane goes to the LRU. Block 2's plane is the freed one.
    EXPECT_GE(mgr.plane_of(b[0]), 0);
    auto st = mgr.window_plane_stats();
    EXPECT_EQ(st.held, 1);                     // block 1
    EXPECT_EQ(st.cached, 1);                   // block 0
    EXPECT_EQ(st.free, 6);                     // block 2's plane among them
}

TEST_F(WindowPlaneTest, BadArgumentsAreRefused) {
    EXPECT_THROW(mgr.enable_window_planes(-1, bs), std::invalid_argument);
    EXPECT_THROW(mgr.enable_window_planes(4, 0), std::invalid_argument);
    mgr.enable_window_planes(4, bs);
    ASSERT_TRUE(step(1, 0, 8));
    EXPECT_THROW(mgr.enable_window_planes(8, bs), std::logic_error);
}

// ---- Growth ----

class BlockManagerGrowTest : public ::testing::Test {
protected:
    static constexpr int32_t bs = 16;
    std::vector<int32_t> out = std::vector<int32_t>(64);

    std::vector<int32_t> take(BlockManager& m, int32_t req, int32_t blocks) {
        auto r = m.allocate_slots(req, 0, blocks * bs, nullptr, nullptr, 0, out.data());
        if (!r.success) return {};
        return std::vector<int32_t>(out.begin(), out.begin() + r.num_new);
    }
};

TEST_F(BlockManagerGrowTest, NewIdsAreFreeAndTakenBeforeCachedBlocks) {
    BlockManager m(4, bs, 16, /*enable_caching=*/true);
    std::vector<uint64_t> lo = {111}, hi = {222};
    ASSERT_EQ(take(m, 1, 1), (std::vector<int32_t>{0}));
    m.cache_full_blocks(1, lo.data(), hi.data(), 0, 1);
    m.free_request(1);                                   // block 0: free, cached

    ASSERT_TRUE(m.grow(8));
    EXPECT_EQ(m.num_total_blocks(), 8);
    EXPECT_EQ(m.num_free_blocks(), 8);
    EXPECT_EQ(take(m, 2, 4), (std::vector<int32_t>{4, 5, 6, 7}));
    std::vector<int32_t> hit(4);
    EXPECT_EQ(m.find_longest_cache_hit(lo.data(), hi.data(), 1, hit.data()), 1);
    EXPECT_EQ(hit[0], 0) << "growth must not evict a cached prefix block";
}

TEST_F(BlockManagerGrowTest, AFullPoolGrowsAndEveryIdIsHandedOutOnce) {
    BlockManager m(4, bs, 16, /*enable_caching=*/false);
    ASSERT_EQ(take(m, 1, 4).size(), 4u);
    EXPECT_EQ(m.num_free_blocks(), 0);

    ASSERT_TRUE(m.grow(6));
    EXPECT_EQ(take(m, 2, 2), (std::vector<int32_t>{4, 5}));
    EXPECT_TRUE(take(m, 3, 1).empty());                  // OOM: nothing left
    EXPECT_EQ(m.debug_validate_block_refs(), "");

    m.free_request(1);
    m.free_request(2);
    ASSERT_TRUE(m.grow(9));
    EXPECT_EQ(m.num_free_blocks(), 9);
    auto all = take(m, 4, 9);
    std::sort(all.begin(), all.end());
    EXPECT_EQ(all, (std::vector<int32_t>{0, 1, 2, 3, 4, 5, 6, 7, 8}));
    EXPECT_EQ(m.debug_validate_block_refs(), "");
}

TEST_F(BlockManagerGrowTest, LiveRequestsKeepTheirBlocks) {
    BlockManager m(8, bs, 16, /*enable_caching=*/false);
    const auto mine = take(m, 1, 3);
    ASSERT_EQ(mine.size(), 3u);
    ASSERT_TRUE(m.grow(12));
    int32_t n = 0;
    const int32_t* p = m.get_request_blocks(1, &n);
    EXPECT_EQ(std::vector<int32_t>(p, p + n), mine);
    EXPECT_EQ(m.num_free_blocks(), 12 - 3);
    m.free_request(1);
    EXPECT_EQ(m.num_free_blocks(), 12);
    EXPECT_EQ(m.debug_validate_block_refs(), "");
}

TEST_F(BlockManagerGrowTest, NewestPolicyTakesTheNewIdsFirstToo) {
    BlockManager m(4, bs, 16, /*enable_caching=*/false);
    m.set_eviction_policy(EvictionPolicy::NEWEST);
    take(m, 1, 1);
    m.free_request(1);
    ASSERT_TRUE(m.grow(6));
    const auto got = take(m, 2, 2);
    EXPECT_EQ(got, (std::vector<int32_t>{5, 4}));       // NEWEST pops from the tail
}

TEST_F(BlockManagerGrowTest, GrowingToTheSameOrFewerChangesNothing) {
    BlockManager m(4, bs, 16, /*enable_caching=*/false);
    EXPECT_FALSE(m.grow(4));
    EXPECT_FALSE(m.grow(2));
    EXPECT_EQ(m.num_total_blocks(), 4);
    EXPECT_EQ(m.num_free_blocks(), 4);
}

TEST_F(BlockManagerGrowTest, NewBlocksHaveNoWindowPlane) {
    BlockManager m(4, bs, 16, /*enable_caching=*/true);
    m.enable_window_planes(4, bs);
    ASSERT_TRUE(m.grow(8));
    for (int32_t b = 4; b < 8; ++b) EXPECT_EQ(m.plane_of(b), -1);
    auto r = m.allocate_slots(1, 0, 40, nullptr, nullptr, 0, out.data());
    ASSERT_TRUE(r.success);
    EXPECT_EQ(out[0], 4);                                // a new id
    EXPECT_TRUE(m.sync_window_planes(1, 0, 40));
    EXPECT_GE(m.plane_of(out[2]), 0);                    // positions 25..39
}

// ---- Window ring ----

// Grow one request from 1 token to `max_len` in steps of `step` tokens,
// writing each step's ring slots into a model of the ring pool (content[slot]
// = position). After every step the ring must hold every position the step's
// first query reads ([c - W + 1, L) for a row within the step bound) or, for
// longer rows, the last W positions, and never more than R blocks.
static void grow_and_check_ring(BlockManager& m, int32_t req, int32_t max_len, int32_t step) {
    const int32_t B = m.block_size();
    const int32_t W = m.window_ring_window();
    const int32_t R = m.window_ring_blocks();
    const int32_t S = m.window_ring_step_tokens();
    std::vector<int32_t> content(static_cast<size_t>(m.window_ring_pool_blocks()) * B, -1);
    std::vector<int32_t> out(max_len / B + 2), row(R), slots(step), held(R);
    int32_t c = 0;
    while (c < max_len) {
        const int32_t n = std::min(step, max_len - c);
        ASSERT_TRUE(m.allocate_slots(req, c, n, nullptr, nullptr, 0, out.data()).success);
        const int32_t L = c + n;
        const int32_t wlen = m.write_window_ring_row(req, c, n, row.data(), slots.data());
        for (int32_t t = 0; t < n; ++t) {
            if (slots[t] < 0) {
                // Only a row longer than S drops a token, and only one the
                // ring no longer holds when the step ends (older than the window).
                ASSERT_GT(n, S);
                ASSERT_LT(c + t, L - W);
                continue;
            }
            ASSERT_EQ(slots[t], m.window_ring_slot(req, c + t));
            content[slots[t]] = c + t;
        }
        // The visible range starts block-aligned and the row lists its blocks.
        ASSERT_GE(wlen, std::min(L, W)) << "L=" << L;
        ASSERT_LE(wlen, R * B);
        if (n <= S) ASSERT_LE(wlen, W + n + B - 2) << "L=" << L;
        if (n == 1) ASSERT_LE(wlen, W + B - 1) << "L=" << L;
        const int32_t vis_from = L - wlen;
        ASSERT_EQ(vis_from % B, 0);
        const int32_t first_read = n <= S ? std::max(0, c - W + 1) : std::max(0, L - W);
        ASSERT_LE(vis_from, first_read);
        for (int32_t p = first_read; p < L; ++p) {
            const int32_t slot = m.window_ring_slot(req, p);
            ASSERT_EQ(content[slot], p) << "position " << p << " gone at L=" << L;
            ASSERT_EQ(row[p / B - vis_from / B] * B + p % B, slot);
        }
        // Held blocks: at most R, distinct, all inside this request's ring.
        const int32_t nh = m.window_ring_blocks_of(req, L, held.data());
        ASSERT_GE(nh, 1);
        ASSERT_LE(nh, R);
        const int32_t base = m.window_ring_of(req) * R;
        std::vector<int32_t> sorted(held.begin(), held.begin() + nh);
        std::sort(sorted.begin(), sorted.end());
        ASSERT_EQ(std::adjacent_find(sorted.begin(), sorted.end()), sorted.end());
        ASSERT_GE(sorted.front(), base);
        ASSERT_LT(sorted.back(), base + R);
        ASSERT_GE(m.window_ring_tokens(req, L), std::min(L, W));
        ASSERT_LE(m.window_ring_tokens(req, L), R * B);
        c = L;
    }
}

TEST(BlockManagerWindowRing, HoldsTheWindowWhileGrowingToTenWindows) {
    constexpr int32_t B = 16, W = 128;
    BlockManager m(400, B, 16, /*enable_caching=*/false);
    m.enable_window_ring(W, 4);
    // R = ceil((128 + 1 - 2) / 16) + 1 = 9.
    EXPECT_EQ(m.window_ring_blocks(), 9);
    EXPECT_EQ(m.window_ring_pool_blocks(), 36);
    grow_and_check_ring(m, 0, 10 * W, 1);    // decode, one token at a time
    grow_and_check_ring(m, 1, 10 * W, 37);   // prefill chunks, longer than the ring
    grow_and_check_ring(m, 2, 10 * W, 200);
    // A ring sized for 5-token verify rows: R = ceil((128 + 5 - 2) / 16) + 1 = 10,
    // and no write of a 5-token step overwrites what its first query reads.
    BlockManager v(400, B, 16, /*enable_caching=*/false);
    v.enable_window_ring(W, 2, /*max_step_tokens=*/5);
    EXPECT_EQ(v.window_ring_blocks(), 10);
    grow_and_check_ring(v, 0, 10 * W, 5);
    // A window that is a block multiple plus one: R = ceil(16 / 16) + 1 = 2.
    BlockManager w(400, B, 16, /*enable_caching=*/false);
    w.enable_window_ring(17, 2);
    EXPECT_EQ(w.window_ring_blocks(), 2);
    grow_and_check_ring(w, 0, 10 * 17, 1);
}

TEST(BlockManagerWindowRing, OneTokenPrompt) {
    BlockManager m(10, 16, 16, /*enable_caching=*/false);
    m.enable_window_ring(128, 2);
    std::vector<int32_t> out(4), row(m.window_ring_blocks()), slot(1);
    ASSERT_TRUE(m.allocate_slots(5, 0, 1, nullptr, nullptr, 0, out.data()).success);
    const int32_t ring = m.window_ring_of(5);
    ASSERT_EQ(ring, 0);
    EXPECT_EQ(m.window_ring_valid_from(5), 0);
    EXPECT_EQ(m.write_window_ring_row(5, 0, 1, row.data(), slot.data()), 1);
    EXPECT_EQ(row[0], 0);
    for (int32_t j = 1; j < m.window_ring_blocks(); ++j) EXPECT_EQ(row[j], 0);
    EXPECT_EQ(slot[0], 0);
    EXPECT_EQ(m.window_ring_tokens(5, 1), 1);
    EXPECT_TRUE(m.window_ring_complete(5, 0));
    // First decode after the 1-token prompt: position 1 in the same block.
    ASSERT_TRUE(m.allocate_slots(5, 1, 1, nullptr, nullptr, 0, out.data()).success);
    EXPECT_EQ(m.write_window_ring_row(5, 1, 1, row.data(), slot.data()), 2);
    EXPECT_EQ(slot[0], 1);
    EXPECT_EQ(m.window_ring_of(5), ring);  // a later allocation keeps the ring
}

// Two requests never share a ring block; the ring pool running out fails the
// allocation with no change; free_request returns the ring.
TEST(BlockManagerWindowRing, RingsAreDisjointExhaustionFailsAndFreeReturnsTheRing) {
    constexpr int32_t B = 16;
    BlockManager m(100, B, 16, /*enable_caching=*/false);
    m.enable_window_ring(64, 2);
    const int32_t R = m.window_ring_blocks();  // ceil(63 / 16) + 1 = 5
    ASSERT_EQ(R, 5);
    std::vector<int32_t> out(16), ids0(R), ids1(R);
    ASSERT_TRUE(m.allocate_slots(0, 0, 100, nullptr, nullptr, 0, out.data()).success);
    ASSERT_TRUE(m.allocate_slots(1, 0, 100, nullptr, nullptr, 0, out.data()).success);
    ASSERT_EQ(m.window_ring_blocks_of(0, 100, ids0.data()), R);
    ASSERT_EQ(m.window_ring_blocks_of(1, 100, ids1.data()), R);
    for (int32_t a : ids0)
        for (int32_t b : ids1) EXPECT_NE(a, b);
    for (int32_t p = 0; p < 100; ++p)
        EXPECT_NE(m.window_ring_slot(0, p) / B, m.window_ring_slot(1, p) / B);
    EXPECT_EQ(m.window_ring_num_free(), 0);

    const int32_t free_before = m.num_free_blocks();
    auto r = m.allocate_slots(2, 0, 16, nullptr, nullptr, 0, out.data());
    EXPECT_FALSE(r.success);
    EXPECT_EQ(m.num_free_blocks(), free_before);
    int32_t held = -1;
    m.get_request_blocks(2, &held);
    EXPECT_EQ(held, 0);
    EXPECT_EQ(m.window_ring_of(2), -1);
    EXPECT_EQ(m.window_ring_stats().starved, 1u);

    const int32_t ring0 = m.window_ring_of(0);
    m.free_request(0);
    EXPECT_EQ(m.window_ring_of(0), -1);
    EXPECT_EQ(m.window_ring_num_free(), 1);
    EXPECT_EQ(m.window_ring_stats().held, 1);
    ASSERT_TRUE(m.allocate_slots(2, 0, 16, nullptr, nullptr, 0, out.data()).success);
    EXPECT_EQ(m.window_ring_of(2), ring0);
    // A fork would need a copy of the parent's ring, so it is refused.
    EXPECT_FALSE(m.fork_request(1, 3));
    EXPECT_THROW(m.enable_window_ring(64, 2), std::logic_error);
}

// The ring changes no full-class block: a twin with the ring off makes the
// same allocations, holds and frees. A prefix hit starts with an empty ring.
TEST(BlockManagerWindowRing, FullBlocksMatchARingOffTwinAndAHitStartsEmpty) {
    constexpr int32_t B = 16, W = 64;
    BlockManager on(50, B, 8, /*enable_caching=*/true);
    BlockManager off(50, B, 8, /*enable_caching=*/true);
    on.enable_window_ring(W, 4);
    std::vector<uint64_t> lo = {11, 12, 13, 14}, hi = {21, 22, 23, 24};
    std::vector<int32_t> out_on(16), out_off(16);
    auto both = [&](int32_t req, int32_t c, int32_t n) {
        auto a = on.allocate_slots(req, c, n, lo.data(), hi.data(), 4, out_on.data());
        auto b = off.allocate_slots(req, c, n, lo.data(), hi.data(), 4, out_off.data());
        ASSERT_EQ(a.success, b.success);
        ASSERT_EQ(a.num_cached, b.num_cached);
        ASSERT_EQ(a.num_new, b.num_new);
        int32_t na = 0, nb = 0;
        const int32_t* ba = on.get_request_blocks(req, &na);
        const int32_t* bb = off.get_request_blocks(req, &nb);
        ASSERT_EQ(na, nb);
        for (int32_t i = 0; i < na; ++i) ASSERT_EQ(ba[i], bb[i]);
        ASSERT_EQ(on.num_free_blocks(), off.num_free_blocks());
    };
    both(0, 0, 64);
    on.cache_full_blocks(0, lo.data(), hi.data(), 0, 4);
    off.cache_full_blocks(0, lo.data(), hi.data(), 0, 4);
    both(1, 0, 40);
    for (int32_t c = 64; c < 100; ++c) both(0, c, 1);
    on.free_request(0);
    off.free_request(0);
    EXPECT_EQ(on.num_free_blocks(), off.num_free_blocks());
    EXPECT_EQ(on.debug_validate_block_refs(), off.debug_validate_block_refs());

    // Request 2 hits the 4 cached blocks: the scheduler admits it at
    // num_computed = 48 (block-aligned, below the 64-token prompt).
    both(2, 48, 16);
    EXPECT_EQ(on.window_ring_valid_from(2), 48);
    EXPECT_FALSE(on.window_ring_complete(2, 48));  // reads [0, 48): never written
    EXPECT_LT(on.window_ring_tokens(2, 49), std::min(48, W));
    EXPECT_EQ(on.window_ring_tokens(2, 64), 16);
    // Once the window behind the query passes valid_from the ring is whole.
    EXPECT_FALSE(on.window_ring_complete(2, 48 + W - 2));
    EXPECT_TRUE(on.window_ring_complete(2, 48 + W - 1));
    // A fresh request (no hit) is complete from the start.
    EXPECT_TRUE(on.window_ring_complete(1, 0));
    EXPECT_TRUE(on.window_ring_complete(1, 39));
}

// KV block tracking for the KV_LIFECYCLE hook. With tracking on,
// every block popped for new content is listed with its old and new namespace, the same
// namespace or not (the provider filters). A never-written block is not listed on its
// first pop. Namespaces are 64 bits. With tracking off the manager hands out exactly the
// same blocks and builds no list.
TEST(BlockManagerKvSec, ListsEveryPopOfAWrittenBlockAndChangesNothingWhenOff) {
    // Two tenant ids that are equal in their low 32 bits: a 32-bit slot would merge them.
    static constexpr uint64_t kA = (uint64_t{1} << 40) | 7, kB = (uint64_t{2} << 40) | 7;
    auto run = [](bool track, std::vector<std::vector<int32_t>>* picked,
                  std::vector<BlockManager::KvReassign>* lists) {
        // 4 blocks, so every step reuses the same 4 (the free list is FIFO).
        BlockManager m(4, 16, 2, /*enable_caching=*/false);
        if (track) m.enable_kv_sec();
        std::vector<int32_t> out(4);
        BlockManager::KvReassign taken;
        auto step = [&](int32_t slot, uint64_t ns, int32_t tokens) {
            m.set_slot_namespace(slot, ns);
            auto r = m.allocate_slots(slot, 0, tokens, nullptr, nullptr, 0, out.data());
            EXPECT_TRUE(r.success);
            picked->emplace_back(out.begin(), out.begin() + r.num_new);
            m.take_kv_reassign(taken);
            lists->push_back(taken);
        };
        if (track) EXPECT_TRUE(m.block_never_written(0));
        step(0, kA, 64);     // 4 never-written blocks for tenant A: not a reassignment
        EXPECT_FALSE(m.block_never_written(0)) << "the mark clears on the first pop";
        m.free_request(0);
        step(1, kB, 64);     // tenant B reuses tenant A's blocks: listed A -> B
        m.free_request(1);
        step(2, kB, 64);     // slot 2 is past the first slot table size; same tenant B
        m.free_request(2);
        step(0, 0, 64);      // no tenant: namespace 0 is an ordinary namespace, B -> 0
        m.grow(8);           // added blocks never held content
        EXPECT_EQ(m.block_never_written(7), track);
        EXPECT_EQ(m.block_namespace(7), 0u);
    };
    std::vector<std::vector<int32_t>> on_ids, off_ids;
    std::vector<BlockManager::KvReassign> on_lists, off_lists;
    run(true, &on_ids, &on_lists);
    run(false, &off_ids, &off_lists);

    EXPECT_EQ(on_ids, off_ids) << "tracking must not change which blocks are handed out";
    for (const auto& l : off_lists) EXPECT_TRUE(l.empty());

    ASSERT_EQ(on_lists.size(), 4u);
    EXPECT_TRUE(on_lists[0].empty()) << "a never-written block is not listed on its first pop";
    const uint64_t want[4][2] = {{0, 0}, {kA, kB}, {kB, kB}, {kB, 0}};
    for (size_t s = 1; s < 4; ++s) {
        std::vector<int32_t> a = on_lists[s].ids, b = on_ids[s];
        std::sort(a.begin(), a.end());
        std::sort(b.begin(), b.end());
        EXPECT_EQ(a, b) << "step " << s << ": each popped block once, same namespace or not";
        ASSERT_EQ(on_lists[s].flags.size(), on_lists[s].ids.size());
        for (size_t i = 0; i < on_lists[s].ids.size(); ++i) {
            EXPECT_EQ(on_lists[s].old_ns[i], want[s][0]);
            EXPECT_EQ(on_lists[s].new_ns[i], want[s][1]);
            EXPECT_EQ(on_lists[s].flags[i], 0);
        }
    }
}

// A block popped twice in one step (preempted, then placed again) is listed once, with the
// namespace of the bytes it holds and the namespace it is for last.
TEST(BlockManagerKvSec, OneEntryPerBlockPerStep) {
    BlockManager m(4, 16, 2, /*enable_caching=*/false);
    m.enable_kv_sec();
    std::vector<int32_t> out(4);
    BlockManager::KvReassign taken;
    m.set_slot_namespace(0, 3);
    ASSERT_TRUE(m.allocate_slots(0, 0, 64, nullptr, nullptr, 0, out.data()).success);
    m.free_request(0);
    m.take_kv_reassign(taken);               // the first pop of never-written blocks
    ASSERT_TRUE(taken.empty());
    m.set_slot_namespace(1, 5);
    ASSERT_TRUE(m.allocate_slots(1, 0, 64, nullptr, nullptr, 0, out.data()).success);
    m.free_request(1);                       // preempted in the same step
    m.set_slot_namespace(0, 6);
    ASSERT_TRUE(m.allocate_slots(0, 0, 64, nullptr, nullptr, 0, out.data()).success);
    m.take_kv_reassign(taken);
    ASSERT_EQ(taken.ids.size(), 4u);
    for (size_t i = 0; i < 4; ++i) {
        EXPECT_EQ(taken.old_ns[i], 3u);
        EXPECT_EQ(taken.new_ns[i], 6u);
        EXPECT_EQ(m.block_namespace(taken.ids[i]), 6u);
    }
    m.take_kv_reassign(taken);
    EXPECT_TRUE(taken.empty()) << "taking the list empties it";
}

// A host-tier restore puts tenant 9's saved content into blocks that hold tenant 7's
// bytes. The host lists the block either way. While the restore is listed, the entry
// carries kRestorePending (the copy writes the block before the forward reads it). When
// the restore is cancelled (its request left and the block went to someone else before
// the copies were handed over), tenant 7's bytes are still there and the entry carries
// no flag.
TEST(BlockManagerKvSec, CancelledHostRestoreListsTheBlockWithoutTheRestoreFlag) {
    auto run = [](bool cancel, BlockManager::KvReassign* taken, std::vector<int32_t>* restored,
                  std::vector<int32_t>* all, uint64_t* cancelled) {
        BlockManager m(4, 16, 8, /*enable_caching=*/true);
        m.enable_host_tier(8, 64);
        m.enable_kv_sec();
        std::vector<uint64_t> lo = {11, 12}, hi = {21, 22};
        std::vector<int32_t> out(8);
        HostTierCopies copies;
        // Tenant 9 computes two full blocks and leaves them cached.
        m.set_slot_namespace(0, 9);
        ASSERT_TRUE(m.allocate_slots(0, 0, 32, lo.data(), hi.data(), 2, out.data()).success);
        m.cache_full_blocks(0, lo.data(), hi.data(), 0, 2);
        m.free_request(0);
        // Tenant 7 takes all four blocks: the two cached ones spill to the host.
        m.set_slot_namespace(1, 7);
        ASSERT_TRUE(m.allocate_slots(1, 0, 64, nullptr, nullptr, 0, out.data()).success);
        all->assign(out.begin(), out.begin() + 4);
        m.take_kv_reassign(*taken);
        ASSERT_EQ(taken->ids.size(), 2u) << "tenant 9's two blocks; the other two were never written";
        m.take_host_copies(copies);
        ASSERT_EQ(copies.spill_blocks.size(), 2u);
        m.free_request(1);
        for (int32_t b : *all) ASSERT_EQ(m.block_namespace(b), 7u);
        // Tenant 9 again: its two blocks come back from the host into tenant 7's blocks.
        m.set_slot_namespace(2, 9);
        ASSERT_EQ(m.prefix_hit_blocks(lo.data(), hi.data(), 2), 2);
        auto r = m.allocate_slots(2, 32, 1, lo.data(), hi.data(), 2, out.data());
        ASSERT_TRUE(r.success);
        ASSERT_EQ(r.num_restored, 2);
        restored->assign(out.begin(), out.begin() + 2);
        if (cancel) {
            m.free_request(2);            // aborted before the copies are handed over
            m.set_slot_namespace(3, 9);   // another request of tenant 9 takes every block
            ASSERT_TRUE(m.allocate_slots(3, 0, 64, nullptr, nullptr, 0, out.data()).success);
        }
        m.take_kv_reassign(*taken);       // before take_host_copies, as schedule() does
        m.take_host_copies(copies);
        *cancelled = m.host_tier_stats().restores_cancelled;
        for (int32_t b : *restored) EXPECT_EQ(m.block_namespace(b), 9u);
    };
    BlockManager::KvReassign taken;
    std::vector<int32_t> restored, all;
    uint64_t cancelled = 0;

    run(/*cancel=*/true, &taken, &restored, &all, &cancelled);
    ASSERT_EQ(cancelled, 2u);
    std::vector<int32_t> listed = taken.ids;
    std::sort(listed.begin(), listed.end());
    std::sort(all.begin(), all.end());
    EXPECT_EQ(listed, all) << "every block that held tenant 7's bytes is listed exactly once";
    for (size_t i = 0; i < taken.ids.size(); ++i) {
        EXPECT_EQ(taken.old_ns[i], 7u);
        EXPECT_EQ(taken.new_ns[i], 9u);
        EXPECT_EQ(taken.flags[i], 0) << "a cancelled restore writes nothing";
    }

    run(/*cancel=*/false, &taken, &restored, &all, &cancelled);
    EXPECT_EQ(cancelled, 0u);
    ASSERT_EQ(taken.ids.size(), 3u) << "the two restored blocks and the fresh third";
    for (size_t i = 0; i < taken.ids.size(); ++i) {
        const bool is_restore =
            std::count(restored.begin(), restored.end(), taken.ids[i]) > 0;
        EXPECT_EQ(taken.flags[i], is_restore ? BlockManager::KvReassign::kRestorePending : 0);
        EXPECT_EQ(taken.old_ns[i], 7u);
        EXPECT_EQ(taken.new_ns[i], 9u);
    }
}

// V4 window planes follow the same rule (D46 §3): a plane that take_plane hands over is
// listed with its old and new namespace; a plane that never held a window is not.
TEST_F(WindowPlaneTest, KvTrackingListsEachPlaneHandedOver) {
    mgr.enable_window_planes(2, bs);
    mgr.enable_kv_sec();
    BlockManager::KvReassign taken;
    mgr.set_slot_namespace(1, 7);
    ASSERT_TRUE(step(1, 0, 16));               // block 0 holds one plane, never written before
    const int32_t p = mgr.plane_of(blocks(1)[0]);
    ASSERT_GE(p, 0);
    mgr.take_kv_reassign(taken);
    EXPECT_TRUE(taken.plane_ids.empty()) << "a never-written plane is not listed";
    EXPECT_EQ(mgr.plane_namespace(p), 7u);
    mgr.free_request(1);                       // unhashed: the plane goes back to the free list

    mgr.set_slot_namespace(2, 9);
    ASSERT_TRUE(step(2, 0, 24));               // window of 24 = blocks 0 and 1: both planes
    mgr.take_kv_reassign(taken);
    ASSERT_EQ(taken.plane_ids.size(), 1u) << "tenant 7's plane; the second was never written";
    EXPECT_EQ(taken.plane_ids[0], p);
    EXPECT_EQ(taken.plane_old_ns[0], 7u);
    EXPECT_EQ(taken.plane_new_ns[0], 9u);
    EXPECT_EQ(taken.plane_flags[0], 0);
    mgr.free_request(2);

    mgr.set_slot_namespace(3, 9);              // the same tenant again: still listed
    ASSERT_TRUE(step(3, 0, 24));
    mgr.take_kv_reassign(taken);
    ASSERT_EQ(taken.plane_ids.size(), 2u);
    for (size_t i = 0; i < 2; ++i) {
        EXPECT_EQ(taken.plane_old_ns[i], 9u);
        EXPECT_EQ(taken.plane_new_ns[i], 9u);
    }
}

// ---- State checkpoints: the second plane kind (plan-2026-12-10 P1) ----
// A hybrid model's linear-attention state, saved after the last token of a
// block, rides that block as a plane. Plan §2 rule 1: a hit lands only on a
// block with a checkpoint. Rule 2: evicting the block evicts the checkpoint.

TEST_F(WindowPlaneTest, StateCheckpointHitLandsAtTheCheckpoint) {
    mgr.enable_state_checkpoints(4);
    ASSERT_TRUE(mgr.state_checkpoints_enabled());
    ASSERT_FALSE(mgr.window_planes_enabled());  // no window plane table, no window holds
    auto h = hashes(3, 1);
    ASSERT_TRUE(step(1, 0, 48, &h));           // 3 full blocks; sync holds no plane
    EXPECT_EQ(mgr.window_plane_stats().held, 0);
    cache(1, h);
    EXPECT_EQ(mgr.checkpoint_block(1, 40), -1);  // not block-aligned
    const int32_t p = mgr.checkpoint_block(1, 48, /*turn_end=*/true);
    ASSERT_GE(p, 0);
    EXPECT_EQ(mgr.checkpoint_block(1, 48), p);   // same tokens, same plane
    auto b = blocks(1);
    mgr.free_request(1);
    EXPECT_EQ(mgr.plane_of(b[2]), p);
    EXPECT_EQ(mgr.window_plane_advance(h.data(), h.data(), 3, 48), 48);
    EXPECT_EQ(mgr.resume_advance(h.data(), h.data(), 3, 48), 48);
}

// review: a chunk-edge save of a later request took the
// oldest turn end when no interior plane was left. It is refused instead; only
// another turn end takes an end plane.
TEST_F(WindowPlaneTest, StateCheckpointChunkEdgeSaveNeverTakesATurnEnd) {
    mgr.enable_state_checkpoints(2);
    std::vector<int32_t> ends;
    std::vector<int32_t> last;
    for (int32_t req = 1; req <= 2; ++req) {   // two finished turns: two end planes
        auto h = hashes(3, static_cast<uint64_t>(req));
        ASSERT_TRUE(step(req, 0, 48, &h));
        cache(req, h);
        ends.push_back(mgr.checkpoint_block(req, 48, /*turn_end=*/true));
        ASSERT_GE(ends.back(), 0);
        last.push_back(blocks(req)[2]);
        mgr.free_request(req);
    }
    ASSERT_EQ(mgr.window_plane_stats().cached_end, 2);
    ASSERT_EQ(mgr.window_plane_stats().free, 0);
    const uint64_t starved = mgr.window_plane_stats().starved;
    auto h = hashes(4, 3);
    ASSERT_TRUE(step(3, 0, 64, &h));           // a 64-token prompt chunked at 32
    cache(3, h);
    EXPECT_EQ(mgr.checkpoint_block(3, 32), -1);  // the chunk edge finds no interior plane
    EXPECT_EQ(mgr.window_plane_stats().starved, starved + 1);
    EXPECT_EQ(mgr.plane_of(last[0]), ends[0]);   // the first turn end survives
    EXPECT_EQ(mgr.window_plane_stats().cached_end, 2);
    // the prompt's own turn end may take the oldest end plane
    EXPECT_GE(mgr.checkpoint_block(3, 64, /*turn_end=*/true), 0);
    EXPECT_EQ(mgr.plane_of(last[0]), -1);
    EXPECT_EQ(mgr.plane_of(last[1]), ends[1]);
}

TEST_F(WindowPlaneTest, StateCheckpointHitIsCutBackToTheLastCheckpoint) {
    mgr.enable_state_checkpoints(4);
    auto h = hashes(4, 2);
    ASSERT_TRUE(step(1, 0, 64, &h));           // 4 full blocks
    cache(1, h);
    ASSERT_GE(mgr.checkpoint_block(1, 32), 0); // a prompt chunk ended at token 32
    mgr.free_request(1);
    // All 4 blocks are cached, but only block 1 has the state: the hit is cut
    // from 64 (or 63, 48) back to 32, never to a block without a checkpoint.
    EXPECT_EQ(mgr.prefix_hit_blocks(h.data(), h.data(), 4), 4);
    EXPECT_EQ(mgr.window_plane_advance(h.data(), h.data(), 4, 64), 32);
    EXPECT_EQ(mgr.window_plane_advance(h.data(), h.data(), 4, 63), 32);
    EXPECT_EQ(mgr.window_plane_advance(h.data(), h.data(), 4, 31), 0);
}

TEST_F(WindowPlaneTest, StateCheckpointEvictingTheBlockEvictsTheCheckpoint) {
    BlockManager small(2, bs, 4, true);
    small.enable_state_checkpoints(4);
    std::vector<uint64_t> h = {21};
    ASSERT_TRUE(small.allocate_slots(1, 0, 16, h.data(), h.data(), 1, out.data()).success);
    small.cache_full_blocks(1, h.data(), h.data(), 0, 1);
    const int32_t b = out[0];
    ASSERT_GE(small.checkpoint_block(1, 16), 0);
    small.free_request(1);
    ASSERT_EQ(small.window_plane_advance(h.data(), h.data(), 1, 16), 16);
    // Both blocks go to new content: block b is evicted and its checkpoint
    // leaves with it, in the same call. No hit can land there any more.
    ASSERT_TRUE(small.allocate_slots(2, 0, 32, nullptr, nullptr, 0, out.data()).success);
    EXPECT_EQ(small.plane_of(b), -1);
    EXPECT_EQ(small.window_plane_stats().free, 4);
    EXPECT_EQ(small.window_plane_advance(h.data(), h.data(), 1, 16), 0);
}

// Restore side: a request that hits a cached prefix asks which
// checkpoint plane sits at its hit's end block, and holds it while the model
// copies the state out.
TEST_F(WindowPlaneTest, StateCheckpointRestoreAtAMatchingHashHitsAndHolds) {
    mgr.enable_state_checkpoints(4);
    auto h = hashes(3, 5);
    ASSERT_TRUE(step(1, 0, 48, &h));
    cache(1, h);
    const int32_t p = mgr.checkpoint_block(1, 32);
    ASSERT_GE(p, 0);
    mgr.free_request(1);
    // The next turn: the same three blocks hit, cut back to the checkpoint at 32.
    const int32_t advance = mgr.resume_advance(h.data(), h.data(), 3, 48);
    ASSERT_EQ(advance, 32);
    ASSERT_TRUE(mgr.allocate_slots(2, 0, 48, h.data(), h.data(), 3, out.data()).success);
    EXPECT_EQ(mgr.restore_checkpoint(2, advance), p);
    EXPECT_EQ(mgr.window_plane_stats().held, 1);          // held until the state is copied
    EXPECT_EQ(mgr.restore_checkpoint(2, advance), p);     // same block: same plane, one hold
    EXPECT_EQ(mgr.window_plane_stats().held, 1);
    EXPECT_EQ(mgr.restore_checkpoint(2, 48), -1);         // block 2 has no checkpoint
    EXPECT_EQ(mgr.restore_checkpoint(2, 40), -1);         // not block-aligned
    EXPECT_TRUE(mgr.release_checkpoint(2, advance));
    EXPECT_EQ(mgr.window_plane_stats().held, 0);
    EXPECT_FALSE(mgr.release_checkpoint(2, advance));     // nothing left to release
    EXPECT_EQ(mgr.plane_of(blocks(2)[1]), p);             // still attached for a third turn
}

TEST_F(WindowPlaneTest, StateCheckpointRestoreOfADifferentPrefixMisses) {
    mgr.enable_state_checkpoints(4);
    auto h = hashes(2, 6);
    ASSERT_TRUE(step(1, 0, 32, &h));
    cache(1, h);
    ASSERT_GE(mgr.checkpoint_block(1, 32), 0);
    mgr.free_request(1);
    // A prompt with other hashes finds no cached block and so no checkpoint.
    auto other = hashes(2, 7);
    EXPECT_EQ(mgr.resume_advance(other.data(), other.data(), 2, 32), 0);
    ASSERT_TRUE(mgr.allocate_slots(2, 0, 32, other.data(), other.data(), 2, out.data()).success);
    EXPECT_EQ(mgr.restore_checkpoint(2, 32), -1);         // unhashed block: nothing to find
    cache(2, other);
    const auto before = mgr.window_plane_stats().coverage_misses;
    EXPECT_EQ(mgr.restore_checkpoint(2, 32), -1);         // hashed, no plane: a counted miss
    EXPECT_EQ(mgr.window_plane_stats().held, 0);
    EXPECT_EQ(mgr.window_plane_stats().coverage_misses, before + 1);
    EXPECT_EQ(mgr.restore_checkpoint(99, 32), -1);        // no such request
}

TEST_F(WindowPlaneTest, StateCheckpointRestoreReturnsThePoolToItsBaseline) {
    mgr.enable_state_checkpoints(4);
    auto h = hashes(2, 8);
    ASSERT_TRUE(step(1, 0, 32, &h));
    cache(1, h);
    ASSERT_GE(mgr.checkpoint_block(1, 32), 0);
    mgr.free_request(1);
    const auto base = mgr.window_plane_stats();           // 3 free, 1 cached, 0 held
    ASSERT_EQ(base.free + base.cached + base.held, 4);
    ASSERT_TRUE(mgr.allocate_slots(2, 0, 32, h.data(), h.data(), 2, out.data()).success);
    ASSERT_GE(mgr.restore_checkpoint(2, 32), 0);
    EXPECT_EQ(mgr.window_plane_stats().held, 1);
    EXPECT_EQ(mgr.window_plane_stats().cached, base.cached - 1);
    // free_request releases the hold with no release_checkpoint call.
    mgr.free_request(2);
    const auto after = mgr.window_plane_stats();
    EXPECT_EQ(after.free, base.free);
    EXPECT_EQ(after.cached, base.cached);
    EXPECT_EQ(after.held, 0);
}

// An allocation that fails hands out no block, so it lists none and relabels none.
TEST(BlockManagerKvSec, FailedAllocationListsNothing) {
    BlockManager m(4, 16, 2, /*enable_caching=*/false);
    m.enable_kv_sec();
    std::vector<int32_t> out(8);
    BlockManager::KvReassign taken;
    m.set_slot_namespace(0, 7);
    ASSERT_TRUE(m.allocate_slots(0, 0, 32, nullptr, nullptr, 0, out.data()).success);
    m.take_kv_reassign(taken);
    ASSERT_TRUE(taken.empty());
    m.set_slot_namespace(1, 9);
    EXPECT_FALSE(m.allocate_slots(1, 0, 48, nullptr, nullptr, 0, out.data()).success);  // 3 > 2 free
    EXPECT_TRUE(m.pending_kv_reassign().empty());
    int32_t untouched = 0;
    for (int32_t b = 0; b < 4; ++b) {
        EXPECT_NE(m.block_namespace(b), 9u);
        if (m.block_never_written(b)) ++untouched;
    }
    EXPECT_EQ(untouched, 2) << "the two free blocks keep their never-written mark";
    EXPECT_EQ(m.num_free_blocks(), 2);
}

// free_request ends the slot's namespace. The next request in that slot, with no
// namespace set, allocates in namespace 0 and its blocks are listed; it does not
// inherit the last tenant's label.
TEST(BlockManagerKvSec, FreedSlotDoesNotKeepItsNamespace) {
    BlockManager m(4, 16, 2, /*enable_caching=*/false);
    m.enable_kv_sec();
    std::vector<int32_t> out(4);
    BlockManager::KvReassign taken;
    m.set_slot_namespace(0, 7);
    ASSERT_TRUE(m.allocate_slots(0, 0, 64, nullptr, nullptr, 0, out.data()).success);
    m.take_kv_reassign(taken);
    m.free_request(0);
    // Slot 0 again, and the caller forgot set_slot_namespace.
    ASSERT_TRUE(m.allocate_slots(0, 0, 64, nullptr, nullptr, 0, out.data()).success);
    m.take_kv_reassign(taken);
    ASSERT_EQ(taken.ids.size(), 4u) << "tenant 7's blocks went to an unnamed request";
    for (size_t i = 0; i < 4; ++i) {
        EXPECT_EQ(taken.old_ns[i], 7u);
        EXPECT_EQ(taken.new_ns[i], 0u);
        EXPECT_EQ(m.block_namespace(taken.ids[i]), 0u);
    }
    // A slot at or above max_num_seqs (2), named and then freed before its first
    // allocation: req_entries_ has no row for it yet, and the reset still runs.
    m.free_request(0);
    m.set_slot_namespace(1, 7);
    ASSERT_TRUE(m.allocate_slots(1, 0, 64, nullptr, nullptr, 0, out.data()).success);
    m.take_kv_reassign(taken);
    m.free_request(1);  // the four free blocks hold namespace 7
    m.set_slot_namespace(5, 7);
    m.free_request(5);
    ASSERT_TRUE(m.allocate_slots(5, 0, 64, nullptr, nullptr, 0, out.data()).success);
    m.take_kv_reassign(taken);
    ASSERT_EQ(taken.ids.size(), 4u) << "slot 5 kept namespace 7 after free_request";
    for (size_t i = 0; i < 4; ++i) {
        EXPECT_EQ(taken.old_ns[i], 7u);
        EXPECT_EQ(taken.new_ns[i], 0u);
    }
}

// apply_defrag with a pending list: a block moved into a free block that has its own
// pending entry leaves one entry for that id, the moved block's.
TEST(BlockManagerKvSec, DefragKeepsOneEntryPerBlock) {
    BlockManager m(8, 16, 8, /*enable_caching=*/false);
    m.enable_kv_sec();
    std::vector<int32_t> out(8);
    BlockManager::KvReassign taken;
    m.set_slot_namespace(1, 9);
    ASSERT_TRUE(m.allocate_slots(1, 0, 16 * 8, nullptr, nullptr, 0, out.data()).success);
    m.free_request(1);
    m.take_kv_reassign(taken);  // every block now holds namespace 9
    m.set_slot_namespace(2, 5);
    ASSERT_TRUE(m.allocate_slots(2, 0, 16, nullptr, nullptr, 0, out.data()).success);
    const int32_t a = out[0];
    m.set_slot_namespace(3, 6);
    ASSERT_TRUE(m.allocate_slots(3, 0, 16, nullptr, nullptr, 0, out.data()).success);
    const int32_t c = out[0];
    ASSERT_NE(a, c);
    m.free_request(2);  // a is free and still listed, 9 -> 5
    ASSERT_EQ(m.pending_kv_reassign().ids.size(), 2u);
    m.apply_defrag({{c, a}});  // slot 3's block moves into a
    m.take_kv_reassign(taken);
    ASSERT_EQ(taken.ids.size(), 1u);
    EXPECT_EQ(taken.ids[0], a);
    EXPECT_EQ(taken.old_ns[0], 9u);
    EXPECT_EQ(taken.new_ns[0], 6u);
    EXPECT_EQ(m.block_namespace(a), 6u);
}

// Copy-on-write takes a free block for the writer; the block is listed under the
// writer's namespace like any other pop.
TEST(BlockManagerKvSec, CopyOnWriteListsTheNewBlock) {
    BlockManager m(4, 16, 4, /*enable_caching=*/false);
    m.enable_kv_sec();
    std::vector<int32_t> out(4);
    BlockManager::KvReassign taken;
    m.set_slot_namespace(2, 5);                // every block has held tenant 5's content
    ASSERT_TRUE(m.allocate_slots(2, 0, 64, nullptr, nullptr, 0, out.data()).success);
    m.free_request(2);
    m.set_slot_namespace(0, 7);
    ASSERT_TRUE(m.allocate_slots(0, 0, 16, nullptr, nullptr, 0, out.data()).success);
    m.fork_request(0, 1);
    m.set_slot_namespace(1, 9);
    m.take_kv_reassign(taken);
    const auto cow = m.cow_before_write(1, 0);
    ASSERT_GE(cow.new_block_id, 0);
    m.take_kv_reassign(taken);
    ASSERT_EQ(taken.ids.size(), 1u);
    EXPECT_EQ(taken.ids[0], cow.new_block_id);
    EXPECT_EQ(taken.old_ns[0], 5u);
    EXPECT_EQ(taken.new_ns[0], 9u);
    EXPECT_EQ(m.block_namespace(cow.new_block_id), 9u);
    EXPECT_EQ(m.block_namespace(cow.old_block_id), 7u);
}

// A window ring is a KV unit too: free_request returns it with its window K/V and the
// next request takes it. First hand-out not listed; every later one listed, the same
// namespace or not; one entry per step.
TEST(BlockManagerKvSec, WindowRingHandOverIsListed) {
    const uint64_t A = 0x100000007ull, Bn = 0x200000007ull;  // equal in their low 32 bits
    BlockManager m(100, 16, 16, /*enable_caching=*/false);
    m.enable_window_ring(64, 2);
    m.enable_kv_sec();
    std::vector<int32_t> out(16);
    BlockManager::KvReassign taken;
    m.set_slot_namespace(0, A);
    ASSERT_TRUE(m.allocate_slots(0, 0, 32, nullptr, nullptr, 0, out.data()).success);
    const int32_t ring = m.window_ring_of(0);
    ASSERT_GE(ring, 0);
    m.take_kv_reassign(taken);
    EXPECT_TRUE(taken.ring_ids.empty());       // never written: not listed
    EXPECT_EQ(m.ring_namespace(ring), A);
    // A second allocation for the same request hands over no ring.
    ASSERT_TRUE(m.allocate_slots(0, 32, 16, nullptr, nullptr, 0, out.data()).success);
    m.take_kv_reassign(taken);
    EXPECT_TRUE(taken.ring_ids.empty());

    m.free_request(0);
    m.set_slot_namespace(1, Bn);
    ASSERT_TRUE(m.allocate_slots(1, 0, 16, nullptr, nullptr, 0, out.data()).success);
    ASSERT_EQ(m.window_ring_of(1), ring);      // back() of the free list: the ring just freed
    // Preempted and placed again in the same step, for a third namespace: one entry.
    m.free_request(1);
    m.set_slot_namespace(1, 9);
    ASSERT_TRUE(m.allocate_slots(1, 0, 16, nullptr, nullptr, 0, out.data()).success);
    ASSERT_EQ(m.window_ring_of(1), ring);
    EXPECT_FALSE(m.pending_kv_reassign().empty());
    m.take_kv_reassign(taken);
    ASSERT_EQ(taken.ring_ids.size(), 1u);
    EXPECT_EQ(taken.ring_ids[0], ring);
    EXPECT_EQ(taken.ring_old_ns[0], A);
    EXPECT_EQ(taken.ring_new_ns[0], 9u);

    // The same namespace again is listed too: the provider filters.
    m.free_request(1);
    m.set_slot_namespace(0, 9);
    ASSERT_TRUE(m.allocate_slots(0, 0, 16, nullptr, nullptr, 0, out.data()).success);
    ASSERT_EQ(m.window_ring_of(0), ring);
    m.take_kv_reassign(taken);
    ASSERT_EQ(taken.ring_ids.size(), 1u);
    EXPECT_EQ(taken.ring_old_ns[0], 9u);
    EXPECT_EQ(taken.ring_new_ns[0], 9u);
}

// enable_window_ring called again with tracking on. A ring handed out and freed before
// the list is taken is still pending: an entry whose ring id is gone leaves the list, so
// take_kv_reassign writes no record past the end. A new ring size R moves the memory an
// index names, so every ring counts as written afterwards.
TEST(BlockManagerKvSec, SecondEnableWindowRingDropsEntriesOfRingsThatAreGone) {
    BlockManager m(200, 16, 16, /*enable_caching=*/false);
    m.enable_window_ring(64, 4);
    m.enable_kv_sec();
    std::vector<int32_t> out(16);
    BlockManager::KvReassign taken;
    // Slots 0..3 take rings 0..3 and write them; the first hand-out lists nothing.
    for (int32_t q = 0; q < 4; ++q)
        ASSERT_TRUE(m.allocate_slots(q, 0, 16, nullptr, nullptr, 0, out.data()).success);
    ASSERT_EQ(m.window_ring_of(3), 3);
    ASSERT_EQ(m.window_ring_of(0), 0);
    for (int32_t q = 0; q < 4; ++q) m.free_request(q);
    m.take_kv_reassign(taken);
    ASSERT_TRUE(taken.ring_ids.empty());
    // Hand rings out again and free them before the list is taken: all four are pending.
    std::vector<int32_t> rings;
    for (int32_t q = 0; q < 4; ++q) {
        m.set_slot_namespace(q, 7);
        ASSERT_TRUE(m.allocate_slots(q, 0, 16, nullptr, nullptr, 0, out.data()).success);
        rings.push_back(m.window_ring_of(q));
    }
    for (int32_t q = 0; q < 4; ++q) m.free_request(q);
    ASSERT_EQ(m.pending_kv_reassign().ring_ids.size(), 4u);

    m.enable_window_ring(64, 2);  // same R, two rings: ids 2 and 3 are gone
    ASSERT_EQ(m.pending_kv_reassign().ring_ids.size(), 2u);
    m.take_kv_reassign(taken);
    ASSERT_EQ(taken.ring_ids.size(), 2u);
    for (size_t i = 0; i < 2; ++i) {
        EXPECT_LT(taken.ring_ids[i], 2);
        EXPECT_EQ(taken.ring_new_ns[i], 7u);
    }
    // A kept ring is listed again on its next hand-over: its position was re-pointed.
    ASSERT_TRUE(m.allocate_slots(0, 0, 16, nullptr, nullptr, 0, out.data()).success);
    m.take_kv_reassign(taken);
    ASSERT_EQ(taken.ring_ids.size(), 1u);
    EXPECT_EQ(taken.ring_ids[0], m.window_ring_of(0));
    m.free_request(0);

    // A new R (max_step_tokens 1 -> 40) with more rings: ids 2 and 3 are new records, but
    // their memory overlaps what the old rings wrote, so their first hand-over is listed.
    const int32_t old_r = m.window_ring_blocks();
    m.enable_window_ring(64, 4, /*max_step_tokens=*/40);
    ASSERT_NE(m.window_ring_blocks(), old_r);
    for (int32_t q = 0; q < 4; ++q)
        ASSERT_TRUE(m.allocate_slots(q, 0, 16, nullptr, nullptr, 0, out.data()).success);
    m.take_kv_reassign(taken);
    EXPECT_EQ(taken.ring_ids.size(), 4u);
}

} // namespace
} // namespace tnd
