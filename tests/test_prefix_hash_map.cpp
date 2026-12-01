#include <gtest/gtest.h>
#include "csrc/core/prefix_hash_map.h"

namespace tnd {
namespace {

TEST(PrefixHashMapTest, InsertAndFind) {
    PrefixHashMap map;
    map.insert(100, 200, 42);
    EXPECT_EQ(map.find(100, 200), 42);
    EXPECT_EQ(map.size(), 1u);
}

TEST(PrefixHashMapTest, FindMiss) {
    PrefixHashMap map;
    EXPECT_EQ(map.find(100, 200), -1);
    map.insert(100, 200, 42);
    EXPECT_EQ(map.find(100, 999), -1); // Different hash_hi
    EXPECT_EQ(map.find(999, 200), -1); // Different hash_lo
}

TEST(PrefixHashMapTest, InsertRemove) {
    PrefixHashMap map;
    map.insert(100, 200, 42);
    EXPECT_TRUE(map.remove(100, 200, 42));
    EXPECT_EQ(map.find(100, 200), -1);
    EXPECT_EQ(map.size(), 0u);
}

TEST(PrefixHashMapTest, RemoveNonexistent) {
    PrefixHashMap map;
    EXPECT_FALSE(map.remove(100, 200, 42));
}

TEST(PrefixHashMapTest, Collision) {
    PrefixHashMap map;
    // Same hash_lo, different hash_hi = collision
    map.insert(100, 200, 1);
    map.insert(100, 300, 2);
    EXPECT_EQ(map.find(100, 200), 1);
    EXPECT_EQ(map.find(100, 300), 2);
    EXPECT_EQ(map.size(), 2u);
}

TEST(PrefixHashMapTest, CollisionRemove) {
    PrefixHashMap map;
    map.insert(100, 200, 1);
    map.insert(100, 300, 2);
    map.insert(100, 400, 3);

    EXPECT_TRUE(map.remove(100, 300, 2));
    EXPECT_EQ(map.find(100, 200), 1);
    EXPECT_EQ(map.find(100, 300), -1);
    EXPECT_EQ(map.find(100, 400), 3);
}

TEST(PrefixHashMapTest, CollisionDemoteToSingle) {
    PrefixHashMap map;
    map.insert(100, 200, 1);
    map.insert(100, 300, 2);

    // Remove one → should demote back to single
    map.remove(100, 200, 1);
    EXPECT_EQ(map.find(100, 300), 2);
    EXPECT_EQ(map.size(), 1u);
}

TEST(PrefixHashMapTest, Clear) {
    PrefixHashMap map;
    map.insert(1, 1, 1);
    map.insert(2, 2, 2);
    map.clear();
    EXPECT_EQ(map.size(), 0u);
    EXPECT_EQ(map.find(1, 1), -1);
}

TEST(PrefixHashMapTest, ManyEntries) {
    PrefixHashMap map;
    for (int32_t i = 0; i < 10000; ++i) {
        map.insert(static_cast<uint64_t>(i), static_cast<uint64_t>(i * 2), i);
    }
    EXPECT_EQ(map.size(), 10000u);

    for (int32_t i = 0; i < 10000; ++i) {
        EXPECT_EQ(map.find(static_cast<uint64_t>(i), static_cast<uint64_t>(i * 2)), i);
    }
}

// Gap 7: two-level map — multiple physical blocks may share one content hash.
TEST(PrefixHashMapTest, SameHashMultipleBlocks) {
    PrefixHashMap map;
    map.insert(100, 200, 1);
    map.insert(100, 200, 2);  // same content, a second physical block
    EXPECT_EQ(map.size(), 1u);         // still one distinct content hash
    EXPECT_EQ(map.find(100, 200), 2);  // most-recently registered wins
    EXPECT_TRUE(map.remove(100, 200, 2));
    EXPECT_EQ(map.find(100, 200), 1);  // duplicate reclaimed, not lost
    EXPECT_TRUE(map.remove(100, 200, 1));
    EXPECT_EQ(map.find(100, 200), -1);
    EXPECT_EQ(map.size(), 0u);
}

TEST(PrefixHashMapTest, InsertDuplicateBlockIdIsIdempotent) {
    PrefixHashMap map;
    map.insert(7, 8, 5);
    map.insert(7, 8, 5);  // same block id again — must not double-store
    EXPECT_EQ(map.find(7, 8), 5);
    EXPECT_TRUE(map.remove(7, 8, 5));
    EXPECT_EQ(map.find(7, 8), -1);
}

// BlockHasher tests

TEST(BlockHasherTest, Construction) {
    BlockHasher hasher(16);
    EXPECT_EQ(hasher.block_size(), 16);
    EXPECT_EQ(hasher.tokens_in_current_block(), 0);
}

TEST(BlockHasherTest, AppendSingleTokenNoFullBlock) {
    BlockHasher hasher(16);
    auto result = hasher.append_token(42);
    EXPECT_FALSE(result.is_full_block);
    EXPECT_EQ(hasher.tokens_in_current_block(), 1);
}

TEST(BlockHasherTest, AppendTokensFullBlock) {
    BlockHasher hasher(4);
    for (int i = 0; i < 3; ++i) {
        auto result = hasher.append_token(i);
        EXPECT_FALSE(result.is_full_block);
    }
    auto result = hasher.append_token(3);
    EXPECT_TRUE(result.is_full_block);
    EXPECT_NE(result.lo, 0u);
    EXPECT_EQ(hasher.tokens_in_current_block(), 0); // Reset for next block
}

TEST(BlockHasherTest, AppendTokensBatch) {
    BlockHasher hasher(4);
    std::vector<int32_t> tokens = {0, 1, 2, 3, 4, 5, 6, 7, 8}; // 2 full blocks + 1 extra
    std::vector<uint64_t> lo(3), hi(3);

    int32_t completed = hasher.append_tokens(tokens.data(), tokens.size(),
                                              lo.data(), hi.data());
    EXPECT_EQ(completed, 2);
    EXPECT_EQ(hasher.tokens_in_current_block(), 1); // Token 8 in partial block
}

TEST(BlockHasherTest, ChainHashing) {
    // Two blocks with same tokens should produce different hashes
    // because the second block's hash includes the first block's hash
    BlockHasher hasher(2);
    std::vector<int32_t> tokens = {1, 2, 1, 2}; // Same tokens in both blocks
    std::vector<uint64_t> lo(2), hi(2);

    int32_t completed = hasher.append_tokens(tokens.data(), tokens.size(),
                                              lo.data(), hi.data());
    EXPECT_EQ(completed, 2);
    // Chain hashing means block 2's hash != block 1's hash even with same tokens
    EXPECT_NE(lo[0], lo[1]);
}

TEST(BlockHasherTest, BatchVsSingleEquivalence) {
    // Batch append should produce identical hashes to single-token append
    const int32_t block_size = 4;
    std::vector<int32_t> tokens = {10, 20, 30, 40, 50, 60, 70, 80};

    // Single-token append
    BlockHasher h1(block_size);
    std::vector<uint64_t> single_lo, single_hi;
    for (auto t : tokens) {
        auto result = h1.append_token(t);
        if (result.is_full_block) {
            single_lo.push_back(result.lo);
            single_hi.push_back(result.hi);
        }
    }

    // Batch append
    BlockHasher h2(block_size);
    std::vector<uint64_t> batch_lo(4), batch_hi(4);
    int32_t completed = h2.append_tokens(tokens.data(), tokens.size(),
                                          batch_lo.data(), batch_hi.data());

    ASSERT_EQ(completed, static_cast<int32_t>(single_lo.size()));
    for (int i = 0; i < completed; ++i) {
        EXPECT_EQ(single_lo[i], batch_lo[i]);
        EXPECT_EQ(single_hi[i], batch_hi[i]);
    }
}

TEST(BlockHasherTest, Reset) {
    BlockHasher hasher(4);
    hasher.append_token(1);
    hasher.append_token(2);
    hasher.reset();
    EXPECT_EQ(hasher.tokens_in_current_block(), 0);

    // After reset, same tokens should produce same hash as fresh hasher
    BlockHasher fresh(4);
    std::vector<int32_t> tokens = {1, 2, 3, 4};
    std::vector<uint64_t> lo1(1), hi1(1), lo2(1), hi2(1);

    hasher.append_tokens(tokens.data(), 4, lo1.data(), hi1.data());
    fresh.append_tokens(tokens.data(), 4, lo2.data(), hi2.data());
    EXPECT_EQ(lo1[0], lo2[0]);
    EXPECT_EQ(hi1[0], hi2[0]);
}

TEST(BlockHasherTest, ExtraKeyZeroIsByteIdentical) {
    // Default (zero) extra key must reproduce the plain-text hash chain exactly,
    // so existing text-only callers see no regression.
    const int32_t block_size = 4;
    std::vector<int32_t> tokens = {5, 6, 7, 8, 9, 10, 11, 12};
    std::vector<uint64_t> base_lo(2), base_hi(2), zero_lo(2), zero_hi(2);

    BlockHasher base(block_size);
    BlockHasher zero(block_size, 0, 0);
    base.append_tokens(tokens.data(), tokens.size(), base_lo.data(), base_hi.data());
    zero.append_tokens(tokens.data(), tokens.size(), zero_lo.data(), zero_hi.data());
    for (int i = 0; i < 2; ++i) {
        EXPECT_EQ(base_lo[i], zero_lo[i]);
        EXPECT_EQ(base_hi[i], zero_hi[i]);
    }
}

TEST(BlockHasherTest, ExtraKeyDivergesWholeChain) {
    // Same tokens, different extra keys (e.g. distinct tenants/LoRA adapters)
    // must produce disjoint hashes for *every* block, not just the first.
    const int32_t block_size = 4;
    std::vector<int32_t> tokens = {1, 2, 3, 4, 5, 6, 7, 8};
    std::vector<uint64_t> a_lo(2), a_hi(2), b_lo(2), b_hi(2);

    BlockHasher a(block_size, 0xAAAAAAAAAAAAAAAAull, 0x1111111111111111ull);
    BlockHasher b(block_size, 0xBBBBBBBBBBBBBBBBull, 0x2222222222222222ull);
    a.append_tokens(tokens.data(), tokens.size(), a_lo.data(), a_hi.data());
    b.append_tokens(tokens.data(), tokens.size(), b_lo.data(), b_hi.data());
    for (int i = 0; i < 2; ++i) {
        EXPECT_NE(a_lo[i], b_lo[i]);
    }
    // A non-zero key must also differ from the plain-text chain.
    std::vector<uint64_t> base_lo(2), base_hi(2);
    BlockHasher base(block_size);
    base.append_tokens(tokens.data(), tokens.size(), base_lo.data(), base_hi.data());
    EXPECT_NE(a_lo[0], base_lo[0]);
}

TEST(BlockHasherTest, ExtraKeySameKeySameHashes) {
    // Identical tokens + identical key => identical chain (full cache hit path).
    const int32_t block_size = 4;
    std::vector<int32_t> tokens = {1, 2, 3, 4, 5, 6, 7, 8};
    std::vector<uint64_t> a_lo(2), a_hi(2), b_lo(2), b_hi(2);

    BlockHasher a(block_size, 0xDEADBEEFull, 0xCAFEull);
    BlockHasher b(block_size, 0xDEADBEEFull, 0xCAFEull);
    a.append_tokens(tokens.data(), tokens.size(), a_lo.data(), a_hi.data());
    b.append_tokens(tokens.data(), tokens.size(), b_lo.data(), b_hi.data());
    for (int i = 0; i < 2; ++i) {
        EXPECT_EQ(a_lo[i], b_lo[i]);
        EXPECT_EQ(a_hi[i], b_hi[i]);
    }
}

TEST(BlockHasherTest, ResumeMatchesAnUnbrokenChain) {
    // Extending a chain from a saved boundary must produce exactly the hashes
    // an unbroken pass would. This is what lets a request hash its generated
    // tokens without replaying the prompt.
    const int32_t block_size = 4;
    std::vector<int32_t> all = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};

    std::vector<uint64_t> whole_lo(3), whole_hi(3);
    BlockHasher whole(block_size);
    whole.append_tokens(all.data(), all.size(), whole_lo.data(), whole_hi.data());

    // Hash the first block, then resume at that boundary for blocks 1 and 2.
    std::vector<uint64_t> part_lo(3), part_hi(3);
    BlockHasher first(block_size);
    first.append_tokens(all.data(), 4, part_lo.data(), part_hi.data());

    BlockHasher rest(block_size);
    rest.resume(part_lo[0], part_hi[0]);
    rest.append_tokens(all.data() + 4, 8, part_lo.data() + 1, part_hi.data() + 1);

    for (int i = 0; i < 3; ++i) {
        EXPECT_EQ(whole_lo[i], part_lo[i]) << "block " << i;
        EXPECT_EQ(whole_hi[i], part_hi[i]) << "block " << i;
    }
}

TEST(BlockHasherTest, ResumeCarriesTheExtraKeyThroughTheChain) {
    // The extra key enters at block 0, so a chain resumed at a later boundary
    // must still differ from a chain built with a different key.
    const int32_t block_size = 4;
    std::vector<int32_t> all = {1, 2, 3, 4, 5, 6, 7, 8};

    auto chain = [&](uint64_t key) {
        std::vector<uint64_t> lo(2), hi(2);
        BlockHasher h(block_size, key, 0);
        h.append_tokens(all.data(), 4, lo.data(), hi.data());
        BlockHasher r(block_size, key, 0);
        r.resume(lo[0], hi[0]);
        r.append_tokens(all.data() + 4, 4, lo.data() + 1, hi.data() + 1);
        return lo;
    };

    EXPECT_NE(chain(0xAAAAull)[1], chain(0xBBBBull)[1]);
}

// Plugin ABI A18. A zero key hashes exactly as before plugins: the
// golden value is block 0 of tokens 0..15 at block size 16, the same on the
// baseline 4526a66d (the zero-key path did not change).
TEST(BlockHasherTest, ZeroKeyHashIsUnchanged) {
    BlockHasher h(16, 0, 0);
    BlockHasher::HashResult r{};
    for (int32_t t = 0; t < 16; ++t) r = h.append_token(t);
    ASSERT_TRUE(r.is_full_block);
    EXPECT_EQ(r.lo, 0xf9d0a2aa4da337c5ull);
    EXPECT_EQ(r.hi, 0x3ff10ada66d8e18cull);
}

// A key equal to block 0's digest must not name block 1's content. Without the
// domain tag, block 0 of the keyed chain would hash xxh3(key || tokens), which is
// exactly how block 1 of the plain chain hashes xxh3(digest0 || tokens).
TEST(BlockHasherTest, KeyEqualToAChainedDigestDoesNotAlias) {
    BlockHasher plain(16);
    BlockHasher::HashResult d0{}, d1{};
    for (int32_t t = 0; t < 16; ++t) d0 = plain.append_token(t);
    for (int32_t t = 16; t < 32; ++t) d1 = plain.append_token(t);
    ASSERT_TRUE(d0.is_full_block && d1.is_full_block);

    BlockHasher keyed(16, d0.lo, d0.hi);
    BlockHasher::HashResult k0{};
    for (int32_t t = 16; t < 32; ++t) k0 = keyed.append_token(t);
    ASSERT_TRUE(k0.is_full_block);
    EXPECT_FALSE(k0.lo == d1.lo && k0.hi == d1.hi);
}

} // namespace
} // namespace tnd
