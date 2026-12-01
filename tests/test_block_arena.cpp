#include <gtest/gtest.h>
#include "csrc/core/block_arena.h"

namespace tnd {
namespace {

TEST(BlockArenaTest, SizeOf32Bytes) {
    static_assert(sizeof(BlockMeta) == 32, "BlockMeta must be 32 bytes");
}

TEST(BlockArenaTest, Construction) {
    BlockArena arena(100);
    EXPECT_EQ(arena.size(), 100);
    EXPECT_EQ(arena.capacity(), 102); // +2 sentinels
}

TEST(BlockArenaTest, BlockIdInitialization) {
    BlockArena arena(10);
    for (int32_t i = 0; i < 10; ++i) {
        EXPECT_EQ(arena[i].block_id, i);
        EXPECT_EQ(arena[i].ref_cnt, 0);
        EXPECT_EQ(arena[i].prev, -1);
        EXPECT_EQ(arena[i].next, -1);
        EXPECT_EQ(arena[i].content_hash, 0u);
    }
}

TEST(BlockArenaTest, SentinelIndices) {
    BlockArena arena(50);
    EXPECT_EQ(arena.sentinel_head_idx(), 50);
    EXPECT_EQ(arena.sentinel_tail_idx(), 51);
}

TEST(BlockArenaTest, OperatorAccess) {
    BlockArena arena(10);
    arena[3].ref_cnt = 5;
    EXPECT_EQ(arena[3].ref_cnt, 5);

    const auto& const_arena = arena;
    EXPECT_EQ(const_arena[3].ref_cnt, 5);
}

TEST(BlockArenaTest, DataPointer) {
    BlockArena arena(10);
    BlockMeta* data = arena.data();
    EXPECT_NE(data, nullptr);
    EXPECT_EQ(data[0].block_id, 0);
    EXPECT_EQ(data[9].block_id, 9);
}

TEST(BlockArenaTest, BoundaryAccess) {
    BlockArena arena(1);
    EXPECT_EQ(arena.size(), 1);
    EXPECT_EQ(arena[0].block_id, 0);
    // Sentinels
    EXPECT_EQ(arena[1].block_id, 1);
    EXPECT_EQ(arena[2].block_id, 2);
}

TEST(BlockArenaTest, LargeArena) {
    BlockArena arena(100000);
    EXPECT_EQ(arena.size(), 100000);
    // Check memory: ~3.2 MB for 100K blocks
    size_t expected_bytes = (100000 + 2) * sizeof(BlockMeta);
    EXPECT_EQ(expected_bytes, (100000 + 2) * 32);
    EXPECT_LT(expected_bytes, 4 * 1024 * 1024); // Under 4 MB
}

TEST(BlockArenaTest, ContentHashField) {
    BlockArena arena(10);
    arena[0].content_hash = 0xDEADBEEF;
    EXPECT_EQ(arena[0].content_hash, 0xDEADBEEFu);

    arena[0].kv_group_id = 5;
    EXPECT_EQ(arena[0].kv_group_id, 5);
}

} // namespace
} // namespace tnd
