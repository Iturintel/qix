#include <algorithm>
#include <numeric>
#include <random>
#include <set>
#include <vector>

#include <gtest/gtest.h>
#include "csrc/core/block_arena.h"

namespace tnd {
namespace {

class FreeBlockListTest : public ::testing::Test {
protected:
    void SetUp() override {
        arena_ = std::make_unique<BlockArena>(num_blocks_);
        free_list_ = std::make_unique<FreeBlockList>(
            *arena_, arena_->sentinel_head_idx(), arena_->sentinel_tail_idx());
    }

    static constexpr int32_t num_blocks_ = 100;
    std::unique_ptr<BlockArena> arena_;
    std::unique_ptr<FreeBlockList> free_list_;
};

TEST_F(FreeBlockListTest, InitiallyEmpty) {
    EXPECT_EQ(free_list_->num_free(), 0);
    EXPECT_TRUE(free_list_->empty());
}

TEST_F(FreeBlockListTest, AppendAndPopleft) {
    std::vector<int32_t> ids = {0, 1, 2, 3, 4};
    free_list_->append_n(ids.data(), ids.size());
    EXPECT_EQ(free_list_->num_free(), 5);

    int32_t out[3];
    int32_t got = free_list_->popleft_n(3, out);
    EXPECT_EQ(got, 3);
    // LRU (default): popleft pulls from the HEAD = least-recently-freed first.
    // Appended {0,1,2,3,4} in order → 0 is oldest → pop yields {0,1,2} in order.
    EXPECT_EQ(out[0], 0);
    EXPECT_EQ(out[1], 1);
    EXPECT_EQ(out[2], 2);
    EXPECT_EQ(free_list_->num_free(), 2);
}

TEST_F(FreeBlockListTest, LruOrdering) {
    // Free blocks 0..9 in ascending order; under LRU the oldest-freed (0) is
    // reused first. This is the shared-prefix-survival property: a block freed
    // earliest comes out earliest, so the last block freed survives longest.
    std::vector<int32_t> ids(10);
    std::iota(ids.begin(), ids.end(), 0);
    free_list_->append_n(ids.data(), ids.size());

    int32_t out[10];
    int32_t got = free_list_->popleft_n(10, out);
    EXPECT_EQ(got, 10);
    for (int32_t i = 0; i < 10; ++i) {
        EXPECT_EQ(out[i], i) << "LRU must return blocks in free order (FIFO)";
    }
}

TEST_F(FreeBlockListTest, NewestPolicyPopsMru) {
    // NEWEST (opt-in) restores the legacy LIFO: the most-recently-freed block
    // is reused first.
    free_list_->set_policy(EvictionPolicy::NEWEST);
    std::vector<int32_t> ids(5);
    std::iota(ids.begin(), ids.end(), 0);  // free 0,1,2,3,4 (4 is newest)
    free_list_->append_n(ids.data(), ids.size());

    int32_t out[3];
    int32_t got = free_list_->popleft_n(3, out);
    EXPECT_EQ(got, 3);
    // MRU end: 4 (newest) first, then 3, then 2.
    EXPECT_EQ(out[0], 4);
    EXPECT_EQ(out[1], 3);
    EXPECT_EQ(out[2], 2);
}

TEST_F(FreeBlockListTest, ReverseFreeKeepsRootLast) {
    // Emulate BlockManager::free_request freeing a request's blocks suffix-first
    // (reverse order). Block 0 (the shared-prefix root) is freed LAST and must
    // therefore be the LAST one reused — it survives the longest.
    std::vector<int32_t> req_blocks = {0, 1, 2, 3};  // 0 = prefix root, 3 = suffix
    for (int32_t i = static_cast<int32_t>(req_blocks.size()) - 1; i >= 0; --i) {
        int32_t bid = req_blocks[i];
        free_list_->append_n(&bid, 1);  // append suffix-first: 3,2,1,0
    }
    int32_t out[4];
    free_list_->popleft_n(4, out);
    // Free order was 3,2,1,0 → LRU pop order is 3,2,1,0. Block 0 comes out LAST.
    EXPECT_EQ(out[0], 3);
    EXPECT_EQ(out[3], 0) << "shared-prefix root must be reused last";
}

TEST_F(FreeBlockListTest, PopleftMoreThanAvailable) {
    std::vector<int32_t> ids = {5, 6};
    free_list_->append_n(ids.data(), ids.size());

    int32_t out[10];
    int32_t got = free_list_->popleft_n(10, out);
    EXPECT_EQ(got, 2);
    // Both IDs should be returned
    std::set<int32_t> popped(out, out + 2);
    EXPECT_TRUE(popped.count(5));
    EXPECT_TRUE(popped.count(6));
    EXPECT_TRUE(free_list_->empty());
}

TEST_F(FreeBlockListTest, Remove) {
    std::vector<int32_t> ids = {10, 11, 12, 13, 14};
    free_list_->append_n(ids.data(), ids.size());

    free_list_->remove(12); // Remove from middle
    EXPECT_EQ(free_list_->num_free(), 4);

    int32_t out[4];
    int32_t got = free_list_->popleft_n(4, out);
    EXPECT_EQ(got, 4);
    // Should get {10,11,13,14} in some order (12 was removed)
    std::set<int32_t> popped(out, out + 4);
    EXPECT_EQ(popped, (std::set<int32_t>{10, 11, 13, 14}));
}

TEST_F(FreeBlockListTest, RemoveFirst) {
    std::vector<int32_t> ids = {0, 1, 2};
    free_list_->append_n(ids.data(), ids.size());

    free_list_->remove(0);
    EXPECT_EQ(free_list_->num_free(), 2);

    int32_t out[2];
    free_list_->popleft_n(2, out);
    std::set<int32_t> popped(out, out + 2);
    EXPECT_EQ(popped, (std::set<int32_t>{1, 2}));
}

TEST_F(FreeBlockListTest, RemoveLast) {
    std::vector<int32_t> ids = {0, 1, 2};
    free_list_->append_n(ids.data(), ids.size());

    free_list_->remove(2);
    EXPECT_EQ(free_list_->num_free(), 2);

    int32_t out[2];
    free_list_->popleft_n(2, out);
    std::set<int32_t> popped(out, out + 2);
    EXPECT_EQ(popped, (std::set<int32_t>{0, 1}));
}

TEST_F(FreeBlockListTest, RemoveAndReappend) {
    // Append 0,1,2,3; remove 1; re-append 1; pop all
    std::vector<int32_t> ids = {0, 1, 2, 3};
    free_list_->append_n(ids.data(), ids.size());

    free_list_->remove(1);
    int32_t one = 1;
    free_list_->append_n(&one, 1);

    EXPECT_EQ(free_list_->num_free(), 4);
    int32_t out[4];
    free_list_->popleft_n(4, out);
    // All 4 IDs should be present
    std::set<int32_t> popped(out, out + 4);
    EXPECT_EQ(popped, (std::set<int32_t>{0, 1, 2, 3}));
}

TEST_F(FreeBlockListTest, Stress100K) {
    BlockArena arena(100000);
    FreeBlockList list(arena, arena.sentinel_head_idx(), arena.sentinel_tail_idx());

    std::vector<int32_t> all_ids(100000);
    std::iota(all_ids.begin(), all_ids.end(), 0);
    list.append_n(all_ids.data(), all_ids.size());
    EXPECT_EQ(list.num_free(), 100000);

    // Pop half
    std::vector<int32_t> out(50000);
    int32_t got = list.popleft_n(50000, out.data());
    EXPECT_EQ(got, 50000);
    EXPECT_EQ(list.num_free(), 50000);

    // Verify all popped IDs are valid and unique
    std::set<int32_t> popped(out.begin(), out.end());
    EXPECT_EQ(popped.size(), 50000u);
    for (auto id : popped) {
        EXPECT_GE(id, 0);
        EXPECT_LT(id, 100000);
    }

    // Append them back
    list.append_n(out.data(), 50000);
    EXPECT_EQ(list.num_free(), 100000);
}

TEST_F(FreeBlockListTest, SetEquivalence) {
    // Verify that pop/push/remove are consistent:
    // the set of free block IDs is always correct.
    std::set<int32_t> ref_free;
    std::vector<int32_t> available(num_blocks_);
    std::iota(available.begin(), available.end(), 0);
    std::mt19937 rng(42);
    std::shuffle(available.begin(), available.end(), rng);

    for (int iter = 0; iter < 1000; ++iter) {
        if (available.size() > 5 && (rng() % 2 == 0)) {
            // Append
            int32_t n = rng() % 5 + 1;
            n = std::min(n, static_cast<int32_t>(available.size()));
            std::vector<int32_t> to_add(available.begin(), available.begin() + n);
            available.erase(available.begin(), available.begin() + n);

            free_list_->append_n(to_add.data(), n);
            for (auto id : to_add) ref_free.insert(id);
        } else if (free_list_->num_free() > 0) {
            // Pop
            int32_t n = rng() % 3 + 1;
            n = std::min(n, free_list_->num_free());

            std::vector<int32_t> out(n);
            int32_t got = free_list_->popleft_n(n, out.data());
            ASSERT_EQ(got, n);

            for (int32_t i = 0; i < n; ++i) {
                ASSERT_TRUE(ref_free.count(out[i])) << "Popped ID " << out[i] << " not in reference set";
                ref_free.erase(out[i]);
                available.push_back(out[i]);
            }
        }

        ASSERT_EQ(free_list_->num_free(), static_cast<int32_t>(ref_free.size()));
    }
}

TEST_F(FreeBlockListTest, ContainsCheck) {
    std::vector<int32_t> ids = {5, 6, 7};
    free_list_->append_n(ids.data(), ids.size());

    EXPECT_TRUE(free_list_->contains(5));
    EXPECT_TRUE(free_list_->contains(6));
    EXPECT_FALSE(free_list_->contains(0));

    free_list_->remove(6);
    EXPECT_FALSE(free_list_->contains(6));
}

} // namespace
} // namespace tnd
