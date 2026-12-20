// Host tier of the KV prefix cache, the C++ bookkeeping (part B2).
//
// Groups:
//   * HostSlotPool: free first, LRU eviction, pins.
//   * BlockManager: spill on eviction, restore on a hit, content already on
//     the host, the per-step bound, no free slot, no GPU room.
//   * Ordering hazards inside one step: a block spilled and handed out again,
//     a slot spilled and restored, a slot pinned by a restore while spills
//     want slots, two requests on one slot, a listed restore whose block gets
//     a new owner.
//   * SchedulerCore: the fast-forward counts host blocks, the clamp when the
//     restore has no room, copies of an empty step ride with the next.
//   * Window planes: plane spill and restore, a hit ends only at a plane;
//     only end and tail planes spill, a retired group's host slots go first.
//   * Off mode: the same allocations as the base commit (fingerprints).
//   * Random traffic with a shadow store: 20,000 steps per configuration; the
//     shadow applies each step's copy lists in the runner's order and every
//     block a request reads must hold the content its hash names.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "csrc/core/block_manager.h"
#include "csrc/core/host_tier.h"
#include "csrc/core/prefix_hash_map.h"
#include "csrc/core/scheduler_core.h"
#include "tests/kv_host_tier_traffic.h"

namespace tnd {
namespace {

constexpr int32_t kBs = 16;

// ---------------------------------------------------------------------------
// HostSlotPool
// ---------------------------------------------------------------------------

TEST(HostSlotPool, FreeFirstThenLeastRecentlyUsed) {
    HostSlotPool p;
    p.reset(3);
    bool ev = false;
    EXPECT_EQ(p.acquire(10, 1, &ev), 0);
    EXPECT_FALSE(ev);
    EXPECT_EQ(p.acquire(11, 1, &ev), 1);
    EXPECT_EQ(p.acquire(12, 1, &ev), 2);
    EXPECT_EQ(p.acquire(13, 1, &ev), -1);  // all three pinned
    p.unpin_all();                          // LRU: 0, 1, 2
    p.touch(0);                             // LRU: 1, 2, 0
    EXPECT_EQ(p.acquire(13, 1, &ev), 1);
    EXPECT_TRUE(ev);
    EXPECT_EQ(p.find(11, 1), -1);
    EXPECT_EQ(p.find(13, 1), 1);
    EXPECT_EQ(p.debug_check(), "");
}

TEST(HostSlotPool, PinnedSlotIsNeverEvicted) {
    HostSlotPool p;
    p.reset(2);
    bool ev = false;
    p.acquire(1, 0, &ev);
    p.acquire(2, 0, &ev);
    p.unpin_all();
    p.pin(0);  // a restore reads slot 0 this step
    EXPECT_EQ(p.acquire(3, 0, &ev), 1);  // slot 1, not the pinned 0
    EXPECT_EQ(p.acquire(4, 0, &ev), -1);
    EXPECT_EQ(p.find(1, 0), 0);
    EXPECT_EQ(p.debug_check(), "");
    p.clear_map();  // reset_prefix_cache: pinned slots stay pinned until handed over
    EXPECT_TRUE(p.is_pinned(0));
    EXPECT_EQ(p.used(), 0);
    p.unpin_all();
    EXPECT_EQ(p.num_free(), 2);
    EXPECT_EQ(p.debug_check(), "");
}

// A reuse-first slot (demote) is reused before every slot of the main list,
// oldest first; a pinned slot keeps the mark until unpin_all; touch clears it.
// acquire_reuse_first never takes a main-list slot, and its slot stays on the
// reuse-first list.
TEST(HostSlotPool, ReuseFirstSlotsAreReusedFirst) {
    HostSlotPool p;
    p.reset(4);
    bool ev = false, rf = false;
    for (uint64_t k = 0; k < 4; ++k) p.acquire(10 + k, 1, &ev);
    p.unpin_all();  // main LRU: 0, 1, 2, 3
    p.demote(3);
    p.pin(2);
    p.demote(2);    // pinned: marked, goes to the reuse-first list at unpin_all
    p.unpin_all();  // reuse-first: 3, 2; main: 0, 1
    p.demote(1);
    p.touch(1);     // wanted again: back on the main list
    EXPECT_EQ(p.debug_check(), "");
    EXPECT_EQ(p.acquire_reuse_first(20, 1, &ev), 3);  // an interior copy: reuse-first again
    EXPECT_TRUE(ev);
    EXPECT_TRUE(p.is_reuse_first(3));
    EXPECT_EQ(p.acquire(21, 1, &ev, &rf), 2);
    EXPECT_TRUE(ev && rf);
    EXPECT_EQ(p.acquire_reuse_first(22, 1, &ev), -1) << "only main-list (and pinned) slots are left";
    EXPECT_EQ(p.acquire(22, 1, &ev, &rf), 0);
    EXPECT_FALSE(rf);
    p.unpin_all();  // reuse-first: 3; main: 1, 2, 0
    EXPECT_TRUE(p.is_reuse_first(3));
    EXPECT_FALSE(p.is_reuse_first(2));
    EXPECT_EQ(p.debug_check(), "");
    EXPECT_EQ(p.acquire_reuse_first(23, 1, &ev), 3) << "the interior copy is the first to go";
    EXPECT_EQ(p.debug_check(), "");
}

// Low slots first: a slot given back is
// taken before a never-used one, so every slot ever named stays below the
// high-water mark, and the mark rises only when no given-back slot exists.
// The runner pins host memory up to that mark, so this order is what keeps the
// pinned bytes at the slots in use.
TEST(HostSlotPool, HandsOutLowSlotsAndGrowsTheHighWaterOnlyWhenNoneIsFree) {
    HostSlotPool p;
    p.reset(64);
    EXPECT_EQ(p.high_water(), 0);
    uint32_t x = 12345;
    auto rnd = [&]() { x = x * 1664525u + 1013904223u; return x >> 8; };
    uint64_t key = 1;
    std::vector<std::pair<uint64_t, uint64_t>> live;
    for (int it = 0; it < 20000; ++it) {
        const uint32_t op = rnd() % 10;
        if (op < 6) {
            const int32_t hw = p.high_water();
            const int32_t given_back = p.num_free() - (p.size() - hw);
            bool ev = false;
            const int32_t s = p.acquire(key, 7, &ev);
            if (s >= 0) {
                live.emplace_back(key, 7);
                ++key;
                ASSERT_LT(s, p.high_water());
                if (given_back > 0) {
                    ASSERT_EQ(p.high_water(), hw) << "a fresh slot was taken while a given-back one was free";
                } else if (!ev && hw < p.size()) {
                    ASSERT_EQ(s, hw) << "fresh slots go in ascending order";
                    ASSERT_EQ(p.high_water(), hw + 1);
                }
            }
        } else if (op < 9) {
            p.unpin_all();
        } else {
            // reset_prefix_cache gives slots back without moving the mark
            const int32_t hw = p.high_water();
            p.clear_map();
            p.unpin_all();
            ASSERT_EQ(p.high_water(), hw);
        }
        if (it % 251 == 0) ASSERT_EQ(p.debug_check(), "");
    }
    p.unpin_all();
    EXPECT_EQ(p.debug_check(), "");
}

// ---------------------------------------------------------------------------
// BlockManager helpers
// ---------------------------------------------------------------------------

struct Req {
    int32_t idx;
    std::vector<int32_t> tokens;
    std::vector<uint64_t> lo, hi;
    std::vector<int32_t> ids;
    int32_t nblocks() const { return static_cast<int32_t>(lo.size()); }
};

std::vector<int32_t> seq_tokens(int32_t base, int32_t n) {
    std::vector<int32_t> t(static_cast<size_t>(n));
    for (int32_t i = 0; i < n; ++i) t[i] = base + i;
    return t;
}

// A request of `full` full blocks; the chain starts from `prefix` tokens if given.
Req make_req(int32_t idx, const std::vector<int32_t>& tokens) {
    Req r;
    r.idx = idx;
    r.tokens = tokens;
    const int32_t n = static_cast<int32_t>(tokens.size()) / kBs;
    r.lo.resize(static_cast<size_t>(n) + 1);
    r.hi.resize(static_cast<size_t>(n) + 1);
    BlockHasher h(kBs);
    const int32_t got = h.append_tokens(tokens.data(), n * kBs, r.lo.data(), r.hi.data());
    r.lo.resize(static_cast<size_t>(got));
    r.hi.resize(static_cast<size_t>(got));
    return r;
}

// What the scheduler does at admission: fast-forward over the hit (GPU and
// host), then allocate the rest of the prompt plus one token. Returns the
// computed tokens, or -1 when allocate_slots failed.
int32_t admit(BlockManager& bm, Req& r, BlockManager::AllocResult* out = nullptr) {
    const int32_t n = r.nblocks();
    const int32_t total = n * kBs + 1;
    int32_t hit = bm.prefix_hit_blocks(r.lo.data(), r.hi.data(), n) * kBs;
    hit = bm.resume_advance(r.lo.data(), r.hi.data(), n, std::min(hit, total - 1));
    r.ids.assign(static_cast<size_t>(n) + 4, -1);
    auto res = bm.allocate_slots(r.idx, hit, total - hit, r.lo.data(), r.hi.data(), n, r.ids.data());
    if (out) *out = res;
    return res.success ? hit : -1;
}

void cache_all(BlockManager& bm, const Req& r) {
    bm.cache_full_blocks(r.idx, r.lo.data(), r.hi.data(), 0, r.nblocks());
}

std::vector<int32_t> blocks_of(const BlockManager& bm, int32_t idx) {
    int32_t n = 0;
    const int32_t* b = bm.get_request_blocks(idx, &n);
    return std::vector<int32_t>(b, b + n);
}

// The content of every GPU block and host slot, as the hash it holds (0 =
// nothing known). apply() runs one step's copies in the runner's order:
// every spill reads the GPU before any restore writes it.
struct Shadow {
    std::vector<uint64_t> gpu, host, plane, host_plane;
    Shadow(int32_t blocks, int32_t slots, int32_t planes = 0, int32_t plane_slots = 0)
        : gpu(blocks, 0), host(slots, 0), plane(planes, 0), host_plane(plane_slots, 0) {}
    void apply(const HostTierCopies& c) {
        for (size_t k = 0; k < c.spill_blocks.size(); ++k) host[c.spill_slots[k]] = gpu[c.spill_blocks[k]];
        for (size_t k = 0; k < c.spill_planes.size(); ++k)
            host_plane[c.spill_plane_slots[k]] = plane[c.spill_planes[k]];
        for (size_t k = 0; k < c.restore_slots.size(); ++k) gpu[c.restore_blocks[k]] = host[c.restore_slots[k]];
        for (size_t k = 0; k < c.restore_plane_slots.size(); ++k)
            plane[c.restore_planes[k]] = host_plane[c.restore_plane_slots[k]];
    }
    // The forward computes the request's blocks from position `from` on.
    void write(const BlockManager& bm, const Req& r, int32_t from_tokens) {
        const auto b = blocks_of(bm, r.idx);
        for (int32_t j = from_tokens / kBs; j < static_cast<int32_t>(b.size()); ++j)
            gpu[b[j]] = j < r.nblocks() ? r.lo[j] : 0;
    }
};

// Every pair list of one step is consistent: equal lengths, no slot or block twice.
void expect_lists_sane(const HostTierCopies& c) {
    ASSERT_EQ(c.spill_blocks.size(), c.spill_slots.size());
    ASSERT_EQ(c.restore_blocks.size(), c.restore_slots.size());
    ASSERT_EQ(c.spill_planes.size(), c.spill_plane_slots.size());
    ASSERT_EQ(c.restore_planes.size(), c.restore_plane_slots.size());
    for (const auto* v : {&c.spill_blocks, &c.spill_slots, &c.restore_blocks, &c.restore_slots,
                          &c.spill_planes, &c.spill_plane_slots, &c.restore_planes,
                          &c.restore_plane_slots}) {
        std::set<int32_t> s(v->begin(), v->end());
        EXPECT_EQ(s.size(), v->size()) << "an id appears twice in one list";
    }
}

HostTierCopies take(BlockManager& bm) {
    HostTierCopies c;
    bm.take_host_copies(c);
    expect_lists_sane(c);
    return c;
}

// ---------------------------------------------------------------------------
// BlockManager: spill, restore, present, bounds
// ---------------------------------------------------------------------------

TEST(KvHostTier, EvictedCachedBlocksSpillAndAHitRestoresThem) {
    BlockManager bm(8, kBs, 8, true);
    bm.enable_host_tier(16, 64);
    Shadow sh(8, 16);
    Req a = make_req(0, seq_tokens(100, 4 * kBs));  // 4 full blocks + 1 token -> 5 blocks
    ASSERT_EQ(admit(bm, a), 0);
    sh.write(bm, a, 0);
    cache_all(bm, a);
    bm.free_request(a.idx);
    EXPECT_TRUE(take(bm).empty());  // freeing keeps the blocks cached on the GPU

    // B needs all 8 blocks: the 3 never used, A's partial block 4, then LRU
    // takes A's four cached blocks, deepest first.
    Req b = make_req(1, seq_tokens(900, 7 * kBs));
    ASSERT_EQ(admit(bm, b), 0);
    HostTierCopies c = take(bm);
    sh.apply(c);
    sh.write(bm, b, 0);
    ASSERT_EQ(c.spill_blocks.size(), 4u);
    EXPECT_EQ(bm.host_slots().used(), 4);
    for (int32_t j = 0; j < 4; ++j) EXPECT_GE(bm.host_slots().find(a.lo[j], a.hi[j]), 0);
    EXPECT_EQ(bm.host_tier_stats().spilled, 4u);

    // A again: its whole prefix is on the host; B finished, so room exists.
    bm.free_request(b.idx);
    take(bm);
    a.idx = 2;
    EXPECT_EQ(bm.prefix_hit_blocks(a.lo.data(), a.hi.data(), 4), 4);
    BlockManager::AllocResult res{};
    ASSERT_EQ(admit(bm, a, &res), 4 * kBs);
    EXPECT_EQ(res.num_restored, 4);
    c = take(bm);
    ASSERT_EQ(c.restore_blocks.size(), 4u);
    sh.apply(c);
    const auto ab = blocks_of(bm, a.idx);
    for (int32_t j = 0; j < 4; ++j) {
        EXPECT_EQ(sh.gpu[ab[j]], a.lo[j]) << "restored block " << j << " holds the wrong content";
        EXPECT_EQ(bm.arena()[ab[j]].ref_cnt, 1);
        EXPECT_EQ(bm.arena()[ab[j]].content_hash, a.lo[j]);
    }
    // Registered in the GPU map, like blocks the request had just computed.
    EXPECT_EQ(bm.find_longest_cache_hit(a.lo.data(), a.hi.data(), 4), 4);
    const auto s = bm.host_tier_stats();
    EXPECT_EQ(s.restored, 4u);
    EXPECT_EQ(s.host_hits, 4u);
}

TEST(KvHostTier, ContentAlreadyOnTheHostIsNotCopiedAgain) {
    BlockManager bm(8, kBs, 8, true);
    bm.enable_host_tier(16, 64);
    Req a = make_req(0, seq_tokens(100, 4 * kBs));
    admit(bm, a);
    cache_all(bm, a);
    bm.free_request(0);
    Req b = make_req(1, seq_tokens(900, 7 * kBs));
    admit(bm, b);
    bm.free_request(1);
    take(bm);
    a.idx = 2;
    ASSERT_EQ(admit(bm, a), 4 * kBs);  // restored: the host still holds the four hashes
    take(bm);
    bm.free_request(2);
    Req c = make_req(3, seq_tokens(5000, 7 * kBs));  // evicts A's restored blocks again
    ASSERT_EQ(admit(bm, c), 0);
    const HostTierCopies cp = take(bm);
    EXPECT_TRUE(cp.spill_blocks.empty());
    EXPECT_EQ(bm.host_tier_stats().spill_present, 4u);
    EXPECT_EQ(bm.host_tier_stats().spilled, 4u);  // only the first eviction copied
}

// With window planes (DeepSeek-V4) a conversation copy would move only the
// blocks, never the planes that hold their window KV, and on V4-Flash its first
// copies ended the server with a device-side assert (2026-11-23). It lists
// nothing; the same chain without planes lists its four full blocks (below).
TEST(KvHostTier, RotatedConversationListsNothingWithWindowPlanes) {
    BlockManager bm(8, kBs, 8, true);
    bm.enable_window_planes(8, kBs);
    bm.enable_host_tier(16, 64, /*num_host_planes=*/8);
    Req a = make_req(0, seq_tokens(100, 4 * kBs));
    ASSERT_EQ(admit(bm, a), 0);
    cache_all(bm, a);
    const auto chain = blocks_of(bm, a.idx);
    bm.free_request(a.idx);
    EXPECT_EQ(bm.host_spill_conversation(chain.data(), static_cast<int32_t>(chain.size())), 0);
    const HostTierCopies& c = bm.pending_host_copies();
    EXPECT_TRUE(c.rotate_blocks.empty());
    EXPECT_TRUE(c.rotate_lens.empty());
    EXPECT_EQ(bm.host_tier_stats().rotate_skipped_planes, 1u);
    EXPECT_EQ(bm.host_tier_stats().rotated, 0u);
    // The blocks stay cached on the GPU: the next turn still hits them.
    EXPECT_EQ(bm.find_longest_cache_hit(a.lo.data(), a.hi.data(), 4), 4);
}

TEST(KvHostTier, RotatedConversationIsListedOnceAndFlushedWhenItsBlocksAreReused) {
    BlockManager bm(8, kBs, 8, true);
    bm.enable_host_tier(16, 64);
    Shadow sh(8, 16);
    Req a = make_req(0, seq_tokens(100, 4 * kBs));  // 4 full blocks + 1 token -> 5 blocks
    ASSERT_EQ(admit(bm, a), 0);
    sh.write(bm, a, 0);
    cache_all(bm, a);
    const auto chain = blocks_of(bm, a.idx);
    bm.free_request(a.idx);

    // The turn ends and the scheduler rotates A out: its four full blocks are
    // listed for a copy, the partial fifth is not, and nothing leaves the GPU.
    EXPECT_EQ(bm.host_spill_conversation(chain.data(), static_cast<int32_t>(chain.size())), 4);
    HostTierCopies c = take(bm);
    ASSERT_EQ(c.rotate_blocks.size(), 4u);
    ASSERT_EQ(c.rotate_slots.size(), 4u);
    ASSERT_EQ(c.rotate_lens, std::vector<int32_t>{4});
    EXPECT_TRUE(c.spill_blocks.empty());
    EXPECT_TRUE(c.rotate_flush.empty());
    for (int32_t j = 0; j < 4; ++j) EXPECT_EQ(c.rotate_blocks[j], chain[j]);
    EXPECT_EQ(bm.find_longest_cache_hit(a.lo.data(), a.hi.data(), 4), 4);
    // The runner copies them some steps later; nothing wrote the blocks since.
    for (size_t k = 0; k < 4; ++k) sh.host[c.rotate_slots[k]] = sh.gpu[c.rotate_blocks[k]];
    // A second rotation of the same chain copies nothing.
    EXPECT_EQ(bm.host_spill_conversation(chain.data(), static_cast<int32_t>(chain.size())), 0);
    EXPECT_EQ(bm.host_tier_stats().rotate_present, 4u);
    EXPECT_TRUE(take(bm).empty());

    // B takes every block. A's four are evicted: the host already has them, so
    // no spill is listed, and each is named in rotate_flush for the runner.
    Req b = make_req(1, seq_tokens(900, 7 * kBs));
    ASSERT_EQ(admit(bm, b), 0);
    c = take(bm);
    EXPECT_TRUE(c.spill_blocks.empty());
    EXPECT_EQ(std::set<int32_t>(c.rotate_flush.begin(), c.rotate_flush.end()),
              std::set<int32_t>(chain.begin(), chain.begin() + 4));
    EXPECT_EQ(bm.host_tier_stats().spill_present, 4u);
    sh.write(bm, b, 0);

    // A comes back: four restores, and the blocks hold A's content again.
    bm.free_request(b.idx);
    take(bm);
    a.idx = 2;
    BlockManager::AllocResult res{};
    ASSERT_EQ(admit(bm, a, &res), 4 * kBs);
    EXPECT_EQ(res.num_restored, 4);
    c = take(bm);
    sh.apply(c);
    const auto ab = blocks_of(bm, a.idx);
    for (int32_t j = 0; j < 4; ++j) EXPECT_EQ(sh.gpu[ab[j]], a.lo[j]);
    EXPECT_EQ(bm.host_tier_stats().rotated, 4u);
    EXPECT_EQ(bm.host_tier_stats().rotated_conversations, 1u);
}

TEST(KvHostTier, PastTheStepBoundTheBlockIsDropped) {
    BlockManager bm(8, kBs, 8, true);
    bm.enable_host_tier(16, 2);
    Req a = make_req(0, seq_tokens(100, 4 * kBs));
    admit(bm, a);
    cache_all(bm, a);
    bm.free_request(0);
    Req b = make_req(1, seq_tokens(900, 7 * kBs));
    admit(bm, b);
    HostTierCopies c = take(bm);
    EXPECT_EQ(c.spill_blocks.size(), 2u);
    auto s = bm.host_tier_stats();
    EXPECT_EQ(s.dropped_bound, 2u);
    EXPECT_EQ(s.max_spills_step, 2);
    // The two dropped blocks are gone from both tiers: A's hit stops at the gap.
    bm.free_request(1);
    take(bm);
    EXPECT_EQ(bm.prefix_hit_blocks(a.lo.data(), a.hi.data(), 4), 0);
}

TEST(KvHostTier, NoUnpinnedSlotDropsAndLaterSpillsEvictTheOldest) {
    BlockManager bm(8, kBs, 8, true);
    bm.enable_host_tier(2, 64);
    Req a = make_req(0, seq_tokens(100, 4 * kBs));
    admit(bm, a);
    cache_all(bm, a);
    bm.free_request(0);
    Req b = make_req(1, seq_tokens(900, 7 * kBs));
    admit(bm, b);  // four evictions, two slots: two spill, two drop
    HostTierCopies c = take(bm);
    EXPECT_EQ(c.spill_blocks.size(), 2u);
    EXPECT_EQ(bm.host_tier_stats().dropped_no_slot, 2u);
    cache_all(bm, b);
    bm.free_request(1);
    Req d = make_req(2, seq_tokens(7000, 7 * kBs));
    admit(bm, d);  // evicts B's blocks; both slots are unpinned now
    c = take(bm);
    EXPECT_EQ(c.spill_blocks.size(), 2u);
    EXPECT_EQ(bm.host_tier_stats().host_evictions, 2u);
    EXPECT_EQ(bm.host_slots().debug_check(), "");
}

TEST(KvHostTier, NoGpuRoomRestoresNothing) {
    BlockManager bm(8, kBs, 8, true);
    bm.enable_host_tier(16, 64);
    Req a = make_req(0, seq_tokens(100, 4 * kBs));
    admit(bm, a);
    cache_all(bm, a);
    bm.free_request(0);
    Req b = make_req(1, seq_tokens(900, 7 * kBs));
    admit(bm, b);  // holds all 8 blocks; A is on the host
    take(bm);
    a.idx = 2;
    BlockManager::AllocResult res{};
    EXPECT_EQ(admit(bm, a, &res), -1);
    EXPECT_EQ(res.num_restored, 0);
    EXPECT_TRUE(take(bm).restore_blocks.empty());
    EXPECT_EQ(bm.host_tier_stats().refused_no_gpu, 4u);
    EXPECT_TRUE(blocks_of(bm, a.idx).empty());  // holds nothing: the GPU run was empty
}

// ---------------------------------------------------------------------------
// Ordering hazards inside one step (one take_host_copies)
// ---------------------------------------------------------------------------

// A block is spilled and handed to a new owner in the same step: both in one
// list. The spill reads the old content before the owner's write.
TEST(KvHostTierHazard, BlockSpilledAndReallocatedInOneStep) {
    BlockManager bm(8, kBs, 8, true);
    bm.enable_host_tier(16, 64);
    Shadow sh(8, 16);
    Req a = make_req(0, seq_tokens(100, 4 * kBs));
    admit(bm, a);
    sh.write(bm, a, 0);
    cache_all(bm, a);
    bm.free_request(0);
    take(bm);
    Req b = make_req(1, seq_tokens(900, 7 * kBs));
    admit(bm, b);
    HostTierCopies c = take(bm);
    const auto bb = blocks_of(bm, 1);
    int32_t shared = 0;
    for (int32_t blk : c.spill_blocks)
        if (std::find(bb.begin(), bb.end(), blk) != bb.end()) ++shared;
    EXPECT_EQ(shared, 4);  // every spilled block is now B's
    sh.apply(c);           // spills first ...
    sh.write(bm, b, 0);    // ... then B's forward writes
    for (size_t k = 0; k < c.spill_slots.size(); ++k)
        EXPECT_NE(sh.host[c.spill_slots[k]], 0u);
    // Restore later: A's content comes back.
    bm.free_request(1);
    take(bm);
    a.idx = 2;
    ASSERT_EQ(admit(bm, a), 4 * kBs);
    sh.apply(take(bm));
    const auto ab = blocks_of(bm, 2);
    for (int32_t j = 0; j < 4; ++j) EXPECT_EQ(sh.gpu[ab[j]], a.lo[j]);
}

// A block is spilled and its hash is hit again in the same step: the slot is
// in both lists, and the restore reads what the spill wrote.
TEST(KvHostTierHazard, SlotSpilledAndRestoredInOneStep) {
    BlockManager bm(12, kBs, 8, true);
    bm.enable_host_tier(16, 64);
    Shadow sh(12, 16);
    Req a = make_req(0, seq_tokens(100, 4 * kBs));
    admit(bm, a);
    sh.write(bm, a, 0);
    cache_all(bm, a);
    bm.free_request(0);
    Req filler = make_req(1, seq_tokens(20000, 6 * kBs));  // uncached, 7 blocks
    admit(bm, filler);
    sh.write(bm, filler, 0);
    take(bm);
    // One step: B takes the 2 free blocks + A's 3 deepest... then filler leaves
    // and A comes back.
    Req b = make_req(2, seq_tokens(900, 4 * kBs));  // 5 blocks
    ASSERT_EQ(admit(bm, b), 0);
    bm.free_request(filler.idx);  // uncached: no hit, no spill
    a.idx = 3;
    const int32_t hit = admit(bm, a);
    ASSERT_EQ(hit, 4 * kBs);
    HostTierCopies c = take(bm);
    ASSERT_FALSE(c.spill_slots.empty());
    std::set<int32_t> spilled(c.spill_slots.begin(), c.spill_slots.end());
    int32_t both = 0;
    for (int32_t s : c.restore_slots) both += spilled.count(s) ? 1 : 0;
    EXPECT_GT(both, 0) << "the test wants a slot in both lists";
    sh.apply(c);
    sh.write(bm, b, 0);
    const auto ab = blocks_of(bm, a.idx);
    for (int32_t j = 0; j < 4; ++j) EXPECT_EQ(sh.gpu[ab[j]], a.lo[j]) << "block " << j;
}

// While a restore from a slot is listed, spills of the same step cannot take
// that slot even when no other slot is free: they drop instead.
TEST(KvHostTierHazard, SlotPinnedByARestoreIsNotEvictedInThatStep) {
    BlockManager bm(16, kBs, 8, true);
    bm.enable_host_tier(4, 64);
    Shadow sh(16, 4);
    Req a = make_req(0, seq_tokens(100, 4 * kBs));
    admit(bm, a);
    sh.write(bm, a, 0);
    cache_all(bm, a);
    bm.free_request(0);
    Req b = make_req(1, seq_tokens(900, 15 * kBs));  // 16 blocks: evicts all four of A
    admit(bm, b);
    sh.apply(take(bm));
    sh.write(bm, b, 0);
    cache_all(bm, b);
    bm.free_request(1);
    take(bm);
    ASSERT_EQ(bm.host_slots().used(), 4);
    // One step: A restores its four slots (5 blocks from the pool: B's deepest
    // cached blocks spill, but every host slot is pinned by A's restore).
    a.idx = 2;
    ASSERT_EQ(admit(bm, a), 4 * kBs);
    HostTierCopies c = take(bm);
    EXPECT_EQ(c.restore_slots.size(), 4u);
    EXPECT_TRUE(c.spill_slots.empty());
    EXPECT_EQ(bm.host_tier_stats().dropped_no_slot, 4u);  // B's four deepest cached blocks
    sh.apply(c);
    const auto ab = blocks_of(bm, a.idx);
    for (int32_t j = 0; j < 4; ++j) EXPECT_EQ(sh.gpu[ab[j]], a.lo[j]);
}

// Two requests hit the same host blocks in one step: one restore per slot,
// and the second request shares the restored GPU blocks.
TEST(KvHostTierHazard, TwoRequestsOnOneSlotInOneStep) {
    BlockManager bm(16, kBs, 8, true);
    bm.enable_host_tier(16, 64);
    Req a = make_req(0, seq_tokens(100, 4 * kBs));
    admit(bm, a);
    cache_all(bm, a);
    bm.free_request(0);
    Req b = make_req(1, seq_tokens(900, 15 * kBs));
    admit(bm, b);
    bm.free_request(1);
    take(bm);
    std::vector<int32_t> t1 = seq_tokens(100, 4 * kBs), t2 = t1;
    for (int32_t i = 0; i < kBs; ++i) {
        t1.push_back(50000 + i);
        t2.push_back(60000 + i);
    }
    Req x = make_req(2, t1), y = make_req(3, t2);
    // Both have 5 full blocks; the first 4 are A's.
    auto admit4 = [&](Req& r) {
        int32_t hit = bm.prefix_hit_blocks(r.lo.data(), r.hi.data(), 5);
        EXPECT_EQ(hit, 4);
        r.ids.assign(10, -1);
        return bm.allocate_slots(r.idx, hit * kBs, kBs + 1, r.lo.data(), r.hi.data(), 5, r.ids.data());
    };
    auto rx = admit4(x);
    auto ry = admit4(y);
    ASSERT_TRUE(rx.success && ry.success);
    EXPECT_EQ(rx.num_restored, 4);
    EXPECT_EQ(ry.num_restored, 0);
    const HostTierCopies c = take(bm);
    EXPECT_EQ(c.restore_slots.size(), 4u);
    const auto bx = blocks_of(bm, 2), by = blocks_of(bm, 3);
    for (int32_t j = 0; j < 4; ++j) {
        EXPECT_EQ(bx[j], by[j]);
        EXPECT_EQ(bm.arena()[bx[j]].ref_cnt, 2);
    }
}

// A restored block whose owner leaves before the copies are handed over, and
// is then given to someone else: its listed restore is removed.
TEST(KvHostTierHazard, ListedRestoreOfAReusedBlockIsCancelled) {
    BlockManager bm(8, kBs, 8, true);
    bm.enable_host_tier(16, 64);
    Req a = make_req(0, seq_tokens(100, 4 * kBs));
    admit(bm, a);
    cache_all(bm, a);
    bm.free_request(0);
    Req b = make_req(1, seq_tokens(900, 7 * kBs));
    admit(bm, b);
    bm.free_request(1);
    take(bm);
    a.idx = 2;
    ASSERT_EQ(admit(bm, a), 4 * kBs);
    const auto restored = blocks_of(bm, 2);
    bm.free_request(2);  // aborted in the same step
    Req c = make_req(3, seq_tokens(5000, 7 * kBs));  // takes every block
    ASSERT_EQ(admit(bm, c), 0);
    const HostTierCopies cp = take(bm);
    for (int32_t j = 0; j < 4; ++j)
        EXPECT_EQ(std::count(cp.restore_blocks.begin(), cp.restore_blocks.end(), restored[j]), 0);
    EXPECT_EQ(bm.host_tier_stats().restores_cancelled, 4u);
    EXPECT_TRUE(cp.spill_blocks.empty());  // the content is still on the host
}

// ---------------------------------------------------------------------------
// SchedulerCore
// ---------------------------------------------------------------------------

struct Sched {
    BlockManager bm;
    SchedulerCore sched;
    Sched(int32_t blocks, int32_t budget, int32_t planes = 0)
        : bm(blocks, kBs, 8, true), sched(bm, budget, 8, kBs, true, 64) {
        if (planes > 0) bm.enable_window_planes(planes, kBs);
    }
    // One step: every row samples 7000 + output index. Returns the copies.
    HostTierCopies step(std::map<uint64_t, int32_t>* first_computed = nullptr) {
        const ScheduleResult& r = sched.schedule();
        HostTierCopies c = r.host_copies;
        if (r.num_scheduled == 0) EXPECT_TRUE(c.empty());
        std::vector<uint64_t> ids(r.req_ids.begin(), r.req_ids.begin() + r.num_scheduled);
        std::vector<int32_t> tk(static_cast<size_t>(r.num_scheduled));
        bool fin[16] = {};
        for (int32_t i = 0; i < r.num_scheduled; ++i) {
            if (first_computed && !first_computed->count(r.req_ids[i]))
                (*first_computed)[r.req_ids[i]] = r.num_computed_tokens[i];
            tk[i] = 7000 + sched.get_request(r.req_ids[i]).num_output_tokens;
        }
        sched.update_from_output(ModelOutput{r.num_scheduled, ids.data(), nullptr, tk.data(), fin});
        return c;
    }
    void run_until_done(std::map<uint64_t, int32_t>* first = nullptr) {
        for (int g = 0; g < 500 && (sched.num_running() + sched.num_waiting()) > 0; ++g) step(first);
        EXPECT_EQ(sched.num_running() + sched.num_waiting(), 0);
    }
};

TEST(KvHostTierScheduler, FastForwardCountsHostBlocks) {
    Sched s(12, 256);
    s.bm.enable_host_tier(32, 64);
    const auto a = seq_tokens(100, 6 * kBs + 3);
    s.sched.add_request(1, a.data(), static_cast<int32_t>(a.size()), 2);
    s.run_until_done();
    const auto b = seq_tokens(900, 10 * kBs);
    s.sched.add_request(2, b.data(), static_cast<int32_t>(b.size()), 1);
    s.run_until_done();
    EXPECT_GT(s.bm.host_tier_stats().spilled, 0u);
    std::map<uint64_t, int32_t> first;
    s.sched.add_request(3, a.data(), static_cast<int32_t>(a.size()), 1);
    s.run_until_done(&first);
    EXPECT_EQ(first[3], 6 * kBs);  // the whole prefix, GPU and host together
    EXPECT_GT(s.bm.host_tier_stats().restored, 0u);
}

TEST(KvHostTierScheduler, NoRoomClampsTheFastForwardToTheHeldBlocks) {
    Sched s(12, 256);
    s.bm.enable_host_tier(32, 64);
    const auto a = seq_tokens(100, 6 * kBs + 3);
    s.sched.add_request(1, a.data(), static_cast<int32_t>(a.size()), 1);
    s.run_until_done();
    const auto b = seq_tokens(900, 10 * kBs);  // 11 blocks: A goes to the host
    s.sched.add_request(2, b.data(), static_cast<int32_t>(b.size()), 8);
    s.step();  // B prefills and holds 11 of 12 blocks
    s.sched.add_request(3, a.data(), static_cast<int32_t>(a.size()), 1);
    s.step();  // A's restore has no room
    // B took A's blocks 1-6 (LRU, deepest first); A holds only its block 0,
    // which is still on the GPU, so the fast-forward of 6 blocks drops to 1.
    EXPECT_EQ(s.sched.get_request(3).num_computed_tokens, kBs);
    EXPECT_GT(s.bm.host_tier_stats().refused_no_gpu, 0u);
    std::map<uint64_t, int32_t> first;
    s.run_until_done(&first);
    EXPECT_GT(first[3], 0) << "after B leaves, A restores";
}

// F4.2: under the convoy the step-time model is fed for the host-tier spill
// gate's R (recompute us per block), even though no ITL cap follows. The fit is
// the depth-free one: a rank does not know the group's deepest prompt.
TEST(KvHostTierScheduler, TheConvoyGatePricesRecomputeFromTheRanksOwnPromptSteps) {
    Sched s(12, 256);
    s.bm.enable_host_tier(32, 64);
    s.sched.set_ep_convoy(true);
    s.sched.set_host_spill_gate(true);
    EXPECT_NE(s.sched.host_spill_gate_stats().recompute_from, 1)
        << "no prompt step has been fed yet";
    // Real prompt rows only, as the serve loop feeds them: a pad round reports
    // 0 prompt tokens. Tokens, decode rows and time all vary, or the 3x3 normal
    // equations stay singular and the fit never solves.
    for (int32_t i = 0; i < 32; ++i) {
        const int32_t tokens = 128 + 64 * i;
        const int32_t decodes = i % 5;
        s.sched.observe_prefill_step(tokens, decodes, 4.0 + 0.02 * tokens + 0.5 * decodes);
    }
    const auto a = seq_tokens(100, 2 * kBs);
    s.sched.add_request(1, a.data(), static_cast<int32_t>(a.size()), 1);
    s.step();  // schedule() refreshes the gate
    ASSERT_GT(s.sched.prefill_budget_model().b(), 0.0) << "the fit did not solve";
    const auto st = s.sched.host_spill_gate_stats();
    EXPECT_EQ(st.recompute_from, 1) << "R fell back to the start-time floor";
    EXPECT_NEAR(st.recompute_us, 1000.0 * s.sched.prefill_budget_model().b() * kBs, 1e-6);
}

TEST(KvHostTierScheduler, CopiesOfAnEmptyStepRideWithTheNext) {
    Sched s(8, 256);
    s.bm.enable_host_tier(16, 64);
    Req a = make_req(7, seq_tokens(100, 4 * kBs));
    admit(s.bm, a);
    cache_all(s.bm, a);
    s.bm.free_request(7);
    Req b = make_req(6, seq_tokens(900, 7 * kBs));
    admit(s.bm, b);  // spills listed outside any schedule()
    s.bm.free_request(6);
    ASSERT_FALSE(s.bm.pending_host_copies().empty());
    HostTierCopies c = s.step();  // nothing to schedule
    EXPECT_TRUE(c.empty());
    EXPECT_FALSE(s.bm.pending_host_copies().empty());
    const auto t = seq_tokens(3000, 20);
    s.sched.add_request(1, t.data(), 20, 1);
    c = s.step();
    EXPECT_EQ(c.spill_blocks.size(), 4u);
    EXPECT_TRUE(s.bm.pending_host_copies().empty());
}

// ---------------------------------------------------------------------------
// Window planes
// ---------------------------------------------------------------------------

// A (165 tokens, 10 full blocks) runs, B evicts it; A's blocks spill with the
// planes they hold. A returns: the hit runs to a block whose plane is on the
// host or the GPU, the plane comes back, and no step reads a missing plane.
TEST(KvHostTierPlanes, PlanesSpillWithTheirBlocksAndAHitEndsAtAPlane) {
    Sched s(16, 64 + 8, 16);
    s.sched.set_prefill_step_budget(64);
    s.bm.enable_host_tier(64, 64, 64);
    const auto a = seq_tokens(100, 165);
    s.sched.add_request(1, a.data(), 165, 4);
    s.run_until_done();
    const auto b = seq_tokens(9000, 14 * kBs);
    s.sched.add_request(2, b.data(), static_cast<int32_t>(b.size()), 1);
    s.run_until_done();
    auto st = s.bm.host_tier_stats();
    EXPECT_GT(st.spilled, 0u);
    EXPECT_GT(st.plane_spilled, 0u);
    std::map<uint64_t, int32_t> first;
    s.sched.add_request(3, a.data(), 165, 1);
    s.run_until_done(&first);
    EXPECT_EQ(first[3], 160) << "A's whole prefix: its last full block's plane went to the host";
    st = s.bm.host_tier_stats();
    EXPECT_GT(st.plane_restored, 0u);
    EXPECT_EQ(st.plane_restore_failed, 0u);
    EXPECT_EQ(s.bm.window_plane_stats().coverage_misses, 0u);
}

// KV tracking beside the host tier: schedule() takes the reassign list before
// the copy lists, so a listed block or plane carries kRestorePending exactly when its
// restore is in the same step's copies.
TEST(KvHostTierPlanes, KvTrackingFlagsTheUnitsAStepRestores) {
    Sched s(16, 64 + 8, 16);
    s.sched.set_prefill_step_budget(64);
    s.bm.enable_host_tier(64, 64, 64);
    s.bm.enable_kv_sec();
    const auto a = seq_tokens(100, 165);
    const auto b = seq_tokens(9000, 14 * kBs);
    size_t flagged_blocks = 0, flagged_planes = 0;
    auto run = [&](uint64_t id, const std::vector<int32_t>& toks) {
        s.sched.add_request(id, toks.data(), static_cast<int32_t>(toks.size()), 2);
        for (int g = 0; g < 500 && (s.sched.num_running() + s.sched.num_waiting()) > 0; ++g) {
            const HostTierCopies c = s.step();
            if (c.empty()) continue;  // no copies this step: no restore flag to compare
            const auto& l = s.sched.kv_reassign();
            auto in = [](const std::vector<int32_t>& v, int32_t x) {
                return std::count(v.begin(), v.end(), x) > 0;
            };
            for (size_t i = 0; i < l.ids.size(); ++i) {
                ASSERT_EQ(l.flags[i] != 0, in(c.restore_blocks, l.ids[i])) << "block " << l.ids[i];
                flagged_blocks += l.flags[i];
            }
            for (size_t i = 0; i < l.plane_ids.size(); ++i) {
                ASSERT_EQ(l.plane_flags[i] != 0, in(c.restore_planes, l.plane_ids[i]))
                    << "plane " << l.plane_ids[i];
                flagged_planes += l.plane_flags[i];
            }
        }
    };
    run(1, a);
    run(2, b);
    run(3, a);
    run(4, b);
    run(5, a);
    EXPECT_GT(s.bm.host_tier_stats().plane_restored, 0u);
    EXPECT_GT(flagged_blocks, 0u);
    EXPECT_GT(flagged_planes, 0u);
}

// kv_reassign() describes one step. After a forward step that listed blocks, a schedule()
// that schedules nothing reads an empty list: the listed blocks now hold the new
// request's KV, so handing the entries over a second time would name live content.
TEST(KvHostTierScheduler, KvReassignIsEmptyAfterAStepWithNoForward) {
    Sched s(8, 256);
    s.bm.enable_kv_sec();
    const auto a = seq_tokens(100, 6 * kBs);
    s.sched.add_request(1, a.data(), static_cast<int32_t>(a.size()), 1);
    s.run_until_done();  // six of the eight blocks are written now
    const auto b = seq_tokens(9000, 6 * kBs);
    s.sched.add_request(2, b.data(), static_cast<int32_t>(b.size()), 1);
    size_t listed = 0;
    for (int g = 0; g < 50 && (s.sched.num_running() + s.sched.num_waiting()) > 0; ++g) {
        s.step();
        listed += s.sched.kv_reassign().ids.size();
    }
    ASSERT_EQ(s.sched.num_running() + s.sched.num_waiting(), 0);
    ASSERT_GT(listed, 0u) << "request 2 took blocks request 1 wrote";
    const ScheduleResult& r = s.sched.schedule();
    ASSERT_EQ(r.num_scheduled, 0);
    EXPECT_TRUE(s.sched.kv_reassign().empty());
}

// The plane LRU takes A's chain-end plane while A's blocks stay on the GPU:
// the plane alone spills, and A's next hit restores just the plane. Run with
// plane classes off (one LRU for every cached plane): with them on, the two
// sessions take interior planes, which are copied only into free or
// reuse-first host slots, and A's end plane never leaves the GPU (checked at
// the end).
TEST(KvHostTierPlanes, APlaneTakenByThePlaneLruSpillsAlone) {
  for (const bool classes : {false, true}) {
    SCOPED_TRACE(classes ? "plane classes on" : "plane classes off");
    Sched s(64, 64 + 8, 6);
    s.bm.set_plane_classes(classes);
    s.sched.set_prefill_step_budget(64);
    s.bm.enable_host_tier(64, 64, 64);
    const auto a = seq_tokens(100, 165);
    s.sched.add_request(1, a.data(), 165, 2);
    s.run_until_done();
    // Two more sessions churn through the 6 planes; the pool keeps A's blocks.
    for (int k = 0; k < 2; ++k) {
        const auto o = seq_tokens(20000 + 1000 * k, 165);
        s.sched.add_request(10 + k, o.data(), 165, 2);
        s.run_until_done();
    }
    EXPECT_EQ(s.bm.host_tier_stats().spilled, 0u);
    if (classes) {
        const auto& st = s.bm.host_tier_stats();
        EXPECT_GT(st.plane_spilled, 0u);
        EXPECT_EQ(st.plane_spilled, st.plane_interior_copied) << "only interior planes were taken";
        EXPECT_EQ(st.plane_interior_skipped, 0u) << "free host slots were left";
    } else {
        EXPECT_GT(s.bm.host_tier_stats().plane_spilled, 0u);
        EXPECT_EQ(s.bm.host_tier_stats().plane_interior_skipped, 0u) << "classes off: every plane spills";
    }
    std::map<uint64_t, int32_t> first;
    s.sched.add_request(3, a.data(), 165, 1);
    s.run_until_done(&first);
    EXPECT_EQ(first[3], 160);
    if (classes) {
        EXPECT_EQ(s.bm.host_tier_stats().plane_restored, 0u) << "A's end plane stayed on the GPU";
        EXPECT_EQ(s.bm.window_plane_stats().ends_taken, 0u);
    } else {
        EXPECT_GT(s.bm.host_tier_stats().plane_restored, 0u);
    }
    EXPECT_EQ(s.bm.window_plane_stats().coverage_misses, 0u);
  }
}

// A's blocks spill but its planes do not (plane bound 0): A's next hit cannot
// end at a block whose plane is gone, so it is the blocks before the first
// plane-less block... i.e. none here (every plane was dropped), and the hit is
// recomputed from 0 with no coverage miss.
TEST(KvHostTierPlanes, PlanesPastThePlaneBoundAreDroppedAndNoHitEndsThere) {
    Sched s(16, 64 + 8, 16);
    s.sched.set_prefill_step_budget(64);
    s.bm.enable_host_tier(64, 64, 64, /*max_plane_spill_per_step=*/0);
    const auto a = seq_tokens(100, 165);
    s.sched.add_request(1, a.data(), 165, 4);
    s.run_until_done();
    const auto b = seq_tokens(9000, 14 * kBs);
    s.sched.add_request(2, b.data(), static_cast<int32_t>(b.size()), 1);
    s.run_until_done();
    auto st = s.bm.host_tier_stats();
    EXPECT_GT(st.spilled, 0u);
    EXPECT_EQ(st.plane_spilled, 0u);
    EXPECT_GT(st.plane_dropped_bound, 0u);
    EXPECT_EQ(st.plane_dropped, st.plane_dropped_bound);
    std::map<uint64_t, int32_t> first;
    s.sched.add_request(3, a.data(), 165, 1);
    s.run_until_done(&first);
    // Only a block whose plane is still on the GPU can end the hit.
    const int32_t hit = first[3];
    EXPECT_EQ(hit % kBs, 0);
    EXPECT_EQ(s.bm.host_tier_stats().plane_restored, 0u);
    EXPECT_EQ(s.bm.window_plane_stats().coverage_misses, 0u);
}

// ---------------------------------------------------------------------------
// Live reply planes
//
// A window plane the plane LRU takes from a block that holds reply tokens of a
// request still running is not spilled: no hit can end there before that
// request ends. 4x B300 EP4 lg4 c512 (2026-11-24): every rank spilled about
// 400 such planes (2.1 GB) per 5.5 s, restored none.
// ---------------------------------------------------------------------------

// Sched::step samples 7000 + the output index, so a request's sequence is its
// prompt followed by 7000, 7001, ...; its full blocks hash as these do.
Req sequence_of(const std::vector<int32_t>& prompt, int32_t outputs) {
    std::vector<int32_t> t = prompt;
    for (int32_t k = 0; k < outputs; ++k) t.push_back(7000 + k);
    return make_req(-1, t);
}

bool plane_on_host(const BlockManager& bm, const Req& r, int32_t block) {
    return bm.host_plane_slots().find(r.lo[block], r.hi[block]) >= 0;
}

// 1. Two requests decode across many blocks with every plane taken. Each new
// block's plane comes from the LRU, which holds only the two requests' own
// reply planes: no step lists a plane spill. The planes were taken (evicted > 0)
// and counted as kept (plane_live_kept).
TEST(KvHostTierLivePlanes, RunningRepliesCrossingBlocksListNoPlaneSpill) {
    Sched s(64, 64 + 8, /*planes=*/6);
    s.sched.set_prefill_step_budget(64);
    s.bm.enable_host_tier(64, 64, 64);
    // 5-token prompts: block 0 already holds reply tokens, so every cached
    // plane of these chains is a reply plane.
    const auto p1 = seq_tokens(100, 5), p2 = seq_tokens(900, 5);
    s.sched.add_request(1, p1.data(), 5, 8 * kBs);
    s.sched.add_request(2, p2.data(), 5, 8 * kBs);
    int32_t steps = 0;
    while (s.sched.num_running() + s.sched.num_waiting() == 2 && steps < 400) {
        const HostTierCopies c = s.step();
        ++steps;
        if (s.sched.num_running() < 2) break;  // a request finished in this step
        ASSERT_TRUE(c.spill_planes.empty())
            << "step " << steps << ": a running reply's plane was spilled";
    }
    EXPECT_GT(steps, 6 * kBs) << "the requests ran across many blocks";
    EXPECT_GT(s.bm.window_plane_stats().evicted, 0u) << "the plane LRU took planes";
    EXPECT_EQ(s.bm.host_tier_stats().plane_spilled, 0u);
    EXPECT_GT(s.bm.host_tier_stats().plane_live_kept, 0u);
    EXPECT_EQ(s.bm.window_plane_stats().coverage_misses, 0u);
    s.run_until_done();
}

// 2. A finished request's planes still spill, and serve its next turn. A
// finishes; B then decodes across many blocks: the LRU takes A's planes first
// (spilled: A no longer runs) and then B's own (kept: B runs). Once B has
// finished, C's blocks take B's leftover planes, and those spill now. A's next
// turn ends its hit at A's last full block, whose plane comes back from the host.
TEST(KvHostTierLivePlanes, AFinishedRequestsEndPlaneStillSpills) {
    Sched s(96, 64 + 8, /*planes=*/5);
    s.sched.set_prefill_step_budget(64);
    s.bm.enable_host_tier(64, 64, 64);
    const auto pa = seq_tokens(100, 5), pb = seq_tokens(900, 5), pc = seq_tokens(5000, 5);
    const int32_t a_out = 3 * kBs, b_out = 8 * kBs;
    s.sched.add_request(1, pa.data(), 5, a_out);
    s.run_until_done();
    // A computed 5 + 47 tokens: blocks 0-2 are full and cached.
    const Req a = sequence_of(pa, a_out - 1);
    ASSERT_EQ(a.nblocks(), 3);
    for (int32_t j = 0; j < 3; ++j) ASSERT_FALSE(plane_on_host(s.bm, a, j));

    s.sched.add_request(2, pb.data(), 5, b_out);
    const Req b_seq = sequence_of(pb, b_out - 1);
    int32_t b_steps = 0;
    while (s.sched.num_running() + s.sched.num_waiting() > 0 && b_steps < 6 * kBs) {
        s.step();
        ++b_steps;
        // B still runs: none of its blocks' planes is on the host.
        const int32_t b_full = std::min(b_seq.nblocks(), (5 + b_steps) / kBs);
        for (int32_t j = 0; j < b_full; ++j)
            ASSERT_FALSE(plane_on_host(s.bm, b_seq, j))
                << "step " << b_steps << ": B's running block " << j << " plane spilled";
    }
    ASSERT_GT(s.sched.num_running(), 0) << "B must still run here";
    EXPECT_TRUE(plane_on_host(s.bm, a, 2)) << "A's end plane (its last full block) spilled";
    EXPECT_GT(s.bm.host_tier_stats().plane_live_kept, 0u) << "B's own planes were taken, not spilled";
    s.run_until_done();

    // B has finished: its reply planes are ordinary cached planes now.
    s.sched.add_request(3, pc.data(), 5, 6 * kBs);
    s.run_until_done();
    int32_t b_on_host = 0;
    for (int32_t j = 0; j < b_seq.nblocks(); ++j) b_on_host += plane_on_host(s.bm, b_seq, j) ? 1 : 0;
    EXPECT_GT(b_on_host, 0) << "after B finished, the LRU took its planes and they spilled";

    // A's next turn: the hit ends at block 2, whose plane is only on the host.
    std::vector<int32_t> next = pa;
    for (int32_t k = 0; k < a_out; ++k) next.push_back(7000 + k);
    for (int32_t k = 0; k < 7; ++k) next.push_back(60000 + k);
    const uint64_t restored = s.bm.host_tier_stats().plane_restored;
    std::map<uint64_t, int32_t> first;
    s.sched.add_request(4, next.data(), static_cast<int32_t>(next.size()), 1);
    s.run_until_done(&first);
    EXPECT_EQ(first[4], 3 * kBs) << "A's whole computed prefix";
    EXPECT_GT(s.bm.host_tier_stats().plane_restored, restored);
    EXPECT_EQ(s.bm.window_plane_stats().coverage_misses, 0u);
}

// 3. The boundary: the prompt's last full block holds only prompt tokens, so a
// sibling with the same prompt can hit it while the request runs: its plane
// still spills. The next block holds the prompt's last 5 tokens and the first
// reply token: the first live reply block, never spilled while the request runs.
TEST(KvHostTierLivePlanes, ThePromptsLastFullBlockSpillsTheFirstReplyBlockDoesNot) {
    Sched s(64, 64 + 8, /*planes=*/4);
    s.sched.set_prefill_step_budget(64);
    s.bm.enable_host_tier(64, 64, 64);
    const int32_t prompt_len = 2 * kBs + 5;  // block 1: prompt only; block 2: prompt + reply
    const auto p = seq_tokens(100, prompt_len);
    const int32_t out = 8 * kBs;
    s.sched.add_request(1, p.data(), prompt_len, out);
    const Req r = sequence_of(p, out - 1);
    int32_t steps = 0;
    while (s.sched.num_running() + s.sched.num_waiting() > 0 && steps < 6 * kBs) {
        s.step();
        ++steps;
    }
    ASSERT_GT(s.sched.num_running(), 0) << "the request must still run here";
    ASSERT_GT(s.bm.window_plane_stats().evicted, 2u) << "the LRU took planes of this chain";
    EXPECT_TRUE(plane_on_host(s.bm, r, 1)) << "the prompt's last full block: not a reply block";
    const int32_t full = (prompt_len + steps) / kBs;
    for (int32_t j = 2; j < std::min(full, r.nblocks()); ++j)
        EXPECT_FALSE(plane_on_host(s.bm, r, j)) << "reply block " << j << " of a running request";
    EXPECT_GT(s.bm.host_tier_stats().plane_live_kept, 0u);
    EXPECT_EQ(s.bm.window_plane_stats().coverage_misses, 0u);
    s.run_until_done();
}

// ---------------------------------------------------------------------------
// Plane classes on the host
//
// Only end-class planes (an end plane, a tail plane) are copied to the host; a
// retired end group's host copies are reused before a live group's. A
// V4-architecture test checkpoint (2026-12-06, pool 384 blocks, 64 conversations, 81 host plane slots): ~800
// planes of every class went into the 81 slots, and ~40 of 64 turns from turn
// 3 on hit only the shared prefix although their blocks were on the host.
// ---------------------------------------------------------------------------

// 1. A runs (37-token prompt, prefilled one block a step, 47 replies) and
// finishes: block 0's plane is interior (a prefill chunk moved past it), block
// 1 is the prompt's last full block and blocks 2-3 are reply blocks (tail
// planes), block 4 is its deepest cached block (end plane). A filler evicts
// every block: the tail and end planes go to the host's live list, the
// interior one to the reuse-first list (free slots were left).
TEST(KvHostTierPlaneClasses, EndAndTailPlanesGoLiveInteriorPlanesGoReuseFirst) {
    Sched s(12, 256, /*planes=*/16);
    s.sched.set_prefill_step_budget(kBs);
    s.bm.enable_host_tier(64, 64, 64);
    const int32_t prompt_len = 2 * kBs + 5;
    const auto p = seq_tokens(100, prompt_len);
    const int32_t out = 3 * kBs;
    s.sched.add_request(1, p.data(), prompt_len, out);
    s.run_until_done();
    const Req a = sequence_of(p, out - 1);
    ASSERT_EQ(a.nblocks(), 5);
    const auto f = seq_tokens(50000, 11 * kBs + 5);
    s.sched.add_request(2, f.data(), static_cast<int32_t>(f.size()), 1);
    s.run_until_done();
    for (int32_t j = 0; j < a.nblocks(); ++j)
        ASSERT_FALSE(s.bm.gpu_cached(a.lo[j], a.hi[j])) << "block " << j << " left the GPU";
    const HostSlotPool& hp = s.bm.host_plane_slots();
    ASSERT_TRUE(plane_on_host(s.bm, a, 0)) << "an interior plane takes a free slot";
    EXPECT_TRUE(hp.is_reuse_first(hp.find(a.lo[0], a.hi[0]))) << "and is reused first";
    for (int32_t j = 1; j < a.nblocks(); ++j) {
        ASSERT_TRUE(plane_on_host(s.bm, a, j)) << "tail or end plane of block " << j;
        EXPECT_FALSE(hp.is_reuse_first(hp.find(a.lo[j], a.hi[j]))) << "live: block " << j;
    }
    EXPECT_GT(s.bm.host_tier_stats().plane_interior_copied, 0u);
    EXPECT_EQ(s.bm.host_tier_stats().plane_interior_skipped, 0u);
    EXPECT_EQ(hp.debug_check(), "");
}

// 2. Three host plane slots. X and L finish turn 1; a filler F evicts both, so
// their end planes go to the host (slots X1, L1), and F's end plane follows
// when X's turn 2 restores X1's blocks (slot F). X's turn-2 admission retires
// X's turn-1 group, so the X1 copy is superseded. When a second filler evicts
// X's turn 2, its end plane needs a slot: the superseded X1 slot is reused,
// not L1, the oldest live copy, which a plain LRU takes (the base did). L's
// turn 2 still resumes at its end block.
TEST(KvHostTierPlaneClasses, ASupersededGroupsHostSlotGoesBeforeALiveOne) {
    Sched s(12, 256, /*planes=*/8);
    s.sched.set_prefill_step_budget(256);
    s.bm.enable_host_tier(64, 64, /*num_host_planes=*/3);
    const int32_t turn1 = 3 * kBs + 5;  // 3 full blocks; the end plane is on block 2
    const auto px = seq_tokens(100, turn1), pl = seq_tokens(3000, turn1);
    auto next_turn = [&](const std::vector<int32_t>& prev, int32_t base) {
        std::vector<int32_t> t = prev;
        t.push_back(7000);
        t.push_back(7001);
        for (int32_t k = 0; k < 28; ++k) t.push_back(base + k);
        return t;  // 83 tokens: the first 3 blocks are turn 1's
    };
    const auto filler = [&](uint64_t id, int32_t base) {
        const auto f = seq_tokens(base, 11 * kBs + 5);  // every block of the pool
        s.sched.add_request(id, f.data(), static_cast<int32_t>(f.size()), 1);
        s.run_until_done();
    };
    s.sched.add_request(1, px.data(), turn1, 2);
    s.run_until_done();
    s.sched.add_request(2, pl.data(), turn1, 2);
    s.run_until_done();
    filler(3, 50000);
    const Req x1 = make_req(-1, px), l1 = make_req(-1, pl);
    ASSERT_TRUE(plane_on_host(s.bm, x1, 2));
    ASSERT_TRUE(plane_on_host(s.bm, l1, 2));

    const auto x2 = next_turn(px, 60000);
    std::map<uint64_t, int32_t> first;
    s.sched.add_request(4, x2.data(), static_cast<int32_t>(x2.size()), 2);
    s.run_until_done(&first);
    ASSERT_EQ(first[4], 3 * kBs) << "X's turn 2 resumed at X1's end block, restored from the host";
    EXPECT_GE(s.bm.host_tier_stats().plane_slots_retired, 1u) << "X's turn-1 group was retired";
    const int32_t x1_slot = s.bm.host_plane_slots().find(x1.lo[2], x1.hi[2]);
    ASSERT_GE(x1_slot, 0);
    EXPECT_TRUE(s.bm.host_plane_slots().is_reuse_first(x1_slot));

    filler(5, 80000);
    EXPECT_FALSE(plane_on_host(s.bm, x1, 2)) << "the superseded slot was reused";
    EXPECT_TRUE(plane_on_host(s.bm, l1, 2)) << "L's live end plane stayed on the host";
    EXPECT_GE(s.bm.host_tier_stats().plane_host_evictions_reuse_first, 1u);

    const auto l2 = next_turn(pl, 70000);
    Req l2r = make_req(-1, l2);
    const int32_t hit = s.bm.prefix_hit_blocks(l2r.lo.data(), l2r.hi.data(), l2r.nblocks()) * kBs;
    EXPECT_EQ(s.bm.resume_advance(l2r.lo.data(), l2r.hi.data(), l2r.nblocks(), hit), 3 * kBs)
        << "L's hit ends at its end block";
    s.sched.add_request(6, l2.data(), static_cast<int32_t>(l2.size()), 2);
    s.run_until_done(&first);
    EXPECT_EQ(first[6], 3 * kBs);
    EXPECT_EQ(s.bm.window_plane_stats().coverage_misses, 0u);
    EXPECT_EQ(s.bm.host_plane_slots().debug_check(), "");
}

// 3. A shared prefix P (3 blocks). A = P + 3 blocks finishes, so the plane on
// P's last block is interior. A filler evicts every block. A NEW conversation
// B = P + other tokens can end its hit only at P's last block: its interior
// plane must be on the host (a reuse-first copy), or B recomputes from 0.
// With interior planes skipped outright, B's first computed token is 0.
TEST(KvHostTierPlaneClasses, ASharedPrefixsInteriorPlaneServesANewConversation) {
  for (const bool classes : {true, false}) {
    SCOPED_TRACE(classes ? "plane classes on" : "plane classes off");
    Sched s(12, 256, /*planes=*/16);
    s.bm.set_plane_classes(classes);
    s.sched.set_prefill_step_budget(kBs);
    s.bm.enable_host_tier(64, 64, 64);
    const auto prefix = seq_tokens(100, 3 * kBs);
    auto a = prefix;
    for (int32_t k = 0; k < 3 * kBs + 5; ++k) a.push_back(5000 + k);
    s.sched.add_request(1, a.data(), static_cast<int32_t>(a.size()), 2);
    s.run_until_done();
    const auto f = seq_tokens(50000, 11 * kBs + 5);
    s.sched.add_request(2, f.data(), static_cast<int32_t>(f.size()), 1);
    s.run_until_done();
    const Req p = make_req(-1, prefix);
    ASSERT_FALSE(s.bm.gpu_cached(p.lo[2], p.hi[2])) << "the filler evicted P's last block";
    ASSERT_TRUE(plane_on_host(s.bm, p, 2)) << "P's last block's interior plane is on the host";
    if (classes) {
        EXPECT_GT(s.bm.host_tier_stats().plane_interior_copied, 0u);
        const int32_t slot = s.bm.host_plane_slots().find(p.lo[2], p.hi[2]);
        EXPECT_TRUE(s.bm.host_plane_slots().is_reuse_first(slot)) << "an interior copy goes first";
    }
    auto b = prefix;
    for (int32_t k = 0; k < 3 * kBs + 5; ++k) b.push_back(9000 + k);
    std::map<uint64_t, int32_t> first;
    s.sched.add_request(3, b.data(), static_cast<int32_t>(b.size()), 1);
    s.run_until_done(&first);
    EXPECT_EQ(first[3], 3 * kBs) << "B resumes at the end of the shared prefix";
    EXPECT_EQ(s.bm.window_plane_stats().coverage_misses, 0u);
    EXPECT_EQ(s.bm.host_plane_slots().debug_check(), "");
  }
}

// 4. The prompt's last full block holds a tail plane, which the plane LRU may
// take (and spill) while the request still runs: no end group exists yet.
// free_request tags that host copy with the request's new group, so the
// conversation's next turn retires it to the reuse-first list. Without the
// tag the copy stays on the live list for good.
TEST(KvHostTierPlaneClasses, ARunningRequestsSpilledTailPlaneJoinsItsGroup) {
    Sched s(10, 256, /*planes=*/6);
    s.sched.set_prefill_step_budget(kBs);
    s.bm.enable_host_tier(64, 64, 64);
    const int32_t plen = 3 * kBs + 5;  // block 2 is the prompt's last full block
    const auto pa = seq_tokens(100, plen);
    const int32_t out = 4 * kBs;
    s.sched.add_request(1, pa.data(), plen, out);
    const auto o = seq_tokens(20000, 3 * kBs + 5);  // churns the 6 planes while A runs
    s.sched.add_request(2, o.data(), static_cast<int32_t>(o.size()), out);
    s.run_until_done();
    const Req a = make_req(-1, pa);
    const int32_t slot = s.bm.host_plane_slots().find(a.lo[2], a.hi[2]);
    ASSERT_GE(slot, 0) << "the tail plane was taken and spilled while A ran";
    ASSERT_FALSE(s.bm.host_plane_slots().is_reuse_first(slot));
    // A's next turn: its admission passes block 2 and retires A's group.
    std::vector<int32_t> next = pa;
    for (int32_t k = 0; k < out; ++k) next.push_back(7000 + k);
    for (int32_t k = 0; k < 7; ++k) next.push_back(60000 + k);
    const uint64_t retired = s.bm.host_tier_stats().plane_slots_retired;
    s.sched.add_request(3, next.data(), static_cast<int32_t>(next.size()), 1);
    s.step();
    EXPECT_GT(s.bm.host_tier_stats().plane_slots_retired, retired);
    EXPECT_EQ(s.bm.host_plane_slots().find(a.lo[2], a.hi[2]), slot);
    EXPECT_TRUE(s.bm.host_plane_slots().is_reuse_first(slot)) << "retired with A's group";
    s.run_until_done();
    EXPECT_EQ(s.bm.window_plane_stats().coverage_misses, 0u);
    EXPECT_EQ(s.bm.host_plane_slots().debug_check(), "");
}

// The demand-armed tier: off, with no
// copy listed, until a KvDemand check finds the returning conversations'
// tokens above the pool; then on, reported once. The check runs every
// min(KvDemand::kStatsEvery, live conversations) arrivals (the stay set's
// cadence: 8 here), and no conversation has come back during the first turn,
// so the tier is off for all of it.
TEST(KvHostTierScheduler, ArmedTierTurnsOnWhenDemandExceedsThePool) {
    Sched s(12, 256);  // 192 tokens of pool
    s.sched.arm_host_tier_on_demand(64, 64);
    EXPECT_TRUE(s.sched.host_tier_arm_pending());
    std::vector<std::vector<int32_t>> conv;
    for (int k = 0; k < 8; ++k) conv.push_back(seq_tokens(1000 * (k + 1), 4 * kBs + 3));
    int arrivals = 0;
    uint64_t rid = 1;
    for (int turn = 0; turn < 4; ++turn) {
        for (int k = 0; k < 8; ++k) {
            const bool before = s.bm.host_tier_enabled();
            s.sched.add_request(rid++, conv[k].data(), static_cast<int32_t>(conv[k].size()), 2);
            ++arrivals;
            if (turn == 0) {
                EXPECT_FALSE(s.bm.host_tier_enabled()) << "armed before any conversation came back";
            }
            for (int g = 0; g < 200 && (s.sched.num_running() + s.sched.num_waiting()) > 0; ++g) {
                const HostTierCopies c = s.step();
                if (!before && !s.bm.host_tier_enabled()) EXPECT_TRUE(c.empty());
            }
            // the reply (7000, 7001) and a short follow-up extend the prompt
            conv[k].push_back(7000);
            conv[k].push_back(7001);
            for (int j = 0; j < kBs; ++j) conv[k].push_back(50000 + 100 * k + 10 * turn + j);
        }
    }
    EXPECT_GT(s.sched.kv_demand_stats().tokens, s.sched.kv_pool_tokens());
    EXPECT_TRUE(s.bm.host_tier_enabled());
    EXPECT_FALSE(s.sched.host_tier_arm_pending());
    KvDemand::Stats d;
    EXPECT_TRUE(s.sched.take_host_tier_armed(&d));
    EXPECT_GT(d.tokens, s.sched.kv_pool_tokens());
    EXPECT_FALSE(s.sched.take_host_tier_armed(&d)) << "reported once";
}

// Demand under the pool: the armed tier stays off.
TEST(KvHostTierScheduler, ArmedTierStaysOffWhileDemandFits) {
    Sched s(64, 256);  // 1,024 tokens of pool
    s.sched.arm_host_tier_on_demand(64, 64);
    std::vector<int32_t> p = seq_tokens(100, 2 * kBs + 3);
    for (int turn = 0; turn < 40; ++turn) {
        s.sched.add_request(static_cast<uint64_t>(turn + 1), p.data(), static_cast<int32_t>(p.size()), 2);
        s.run_until_done();
        p.push_back(7000);
        p.push_back(7001);
        if (p.size() > 20 * kBs) p = seq_tokens(100 + 1000 * turn, 2 * kBs + 3);  // a new conversation
    }
    EXPECT_FALSE(s.bm.host_tier_enabled());
    EXPECT_TRUE(s.sched.host_tier_arm_pending());
    EXPECT_FALSE(s.sched.take_host_tier_armed(nullptr));
}

// ---------------------------------------------------------------------------
// The spill gate
// ---------------------------------------------------------------------------

// The step-time fit the gate prices a recompute with: step_ms = 1 + 0.01*P +
// 0.1*D, so R = 0.01 ms/token x 16 tokens = 160 us per block. With a copy of
// 20 us per block, p* = 20 / (160 - 20) = 1/7 and the window N = 14.
void feed_step_model(SchedulerCore& sched) {
    for (int i = 0; i < 24; ++i) {
        const int32_t p = 64 * (1 + i % 5), d = i % 3;
        sched.observe_prefill_step(p, d, 1.0 + 0.01 * p + 0.1 * d);
    }
}

// The case the change makes true (1x B200, V4-Flash, j8 on a fresh server):
// every conversation's first turn is evicted before any conversation comes
// back. The demand arm is still off then and drops those blocks; the gate,
// with no outcome yet (p = 1/2 > p* = 1/7), spills them, and the second turn
// restores its whole prefix and counts one evicted return.
TEST(KvHostTierGate, ColdStartSpillsTurnOneEvictions) {
    auto run = [](bool gate, std::map<uint64_t, int32_t>* first) {
        auto s = std::make_unique<Sched>(12, 256);  // 192 tokens of pool
        feed_step_model(s->sched);
        if (gate) {
            s->bm.enable_host_tier(64, 64);
            s->bm.set_host_copy_cost(20.0);
            s->sched.set_host_spill_gate(true);
        } else {
            s->sched.arm_host_tier_on_demand(64, 64);
        }
        std::vector<std::vector<int32_t>> conv;
        for (int k = 0; k < 4; ++k) conv.push_back(seq_tokens(1000 * (k + 1), 4 * kBs + 3));
        uint64_t rid = 1;
        for (int k = 0; k < 4; ++k) {  // turn 1 of every conversation, one after another
            s->sched.add_request(rid++, conv[k].data(), static_cast<int32_t>(conv[k].size()), 2);
            s->run_until_done();
        }
        // Conversation 0 comes back: its prompt, the reply, a follow-up block.
        conv[0].push_back(7000);
        conv[0].push_back(7001);
        for (int j = 0; j < kBs; ++j) conv[0].push_back(50000 + j);
        s->sched.add_request(rid++, conv[0].data(), static_cast<int32_t>(conv[0].size()), 1);
        s->run_until_done(first);
        return s;
    };
    std::map<uint64_t, int32_t> first_gate, first_demand;
    auto g = run(true, &first_gate);
    auto d = run(false, &first_demand);
    const HostTierStats gs = g->bm.host_tier_stats();
    EXPECT_GT(gs.spilled, 0u) << "turn-1 blocks evicted before any return are spilled";
    EXPECT_EQ(gs.dropped_gate, 0u);
    EXPECT_GT(gs.restored, 0u);
    EXPECT_GE(first_gate[5], 4 * kBs) << "turn 2 starts past the whole turn-1 prompt";
    const auto st = g->sched.host_spill_gate_stats();
    EXPECT_TRUE(st.on && st.open && st.measured);
    EXPECT_NEAR(st.recompute_us, 160.0, 1.0);
    EXPECT_NEAR(st.p_star, 20.0 / 140.0, 1e-3);
    EXPECT_EQ(st.window, static_cast<int64_t>(std::ceil(2.0 * (st.recompute_us - 20.0) / 20.0)));
    EXPECT_EQ(st.evicted_returned, 1) << "one evicted conversation came back";
    // The demand arm: no conversation had come back, so the tier was off and
    // the same evictions were dropped; turn 2 recomputes from block 0.
    EXPECT_FALSE(d->bm.host_tier_enabled());
    EXPECT_EQ(d->bm.host_tier_stats().spilled, 0u);
    EXPECT_EQ(first_demand[5], 0);
}

// The boundary: unique prompts that overflow the pool, none ever returns.
// Each request finishes and its conversation expires once it has been idle
// past the KvDemand horizon (256 steps: no turn period is known) with its key
// evicted. After N = 14 expiries with no return, p = 1/16 < p* = 1/7: the gate
// closes, evictions are dropped, and the spills stop where they were.
TEST(KvHostTierGate, NoReturnTrafficClosesTheGate) {
    Sched s(12, 256);
    feed_step_model(s.sched);
    s.bm.enable_host_tier(4096, 64);
    s.bm.set_host_copy_cost(20.0);
    s.sched.set_host_spill_gate(true);
    uint64_t closed_at_spilled = 0;
    bool closed = false;
    for (int i = 0; i < 400; ++i) {
        const auto p = seq_tokens(100000 + 1000 * i, 4 * kBs + 3);
        s.sched.add_request(static_cast<uint64_t>(i + 1), p.data(), static_cast<int32_t>(p.size()), 2);
        s.run_until_done();
        if (!closed && !s.sched.host_spill_gate_stats().open) {
            closed = true;
            closed_at_spilled = s.bm.host_tier_stats().spilled;
        }
    }
    const auto st = s.sched.host_spill_gate_stats();
    const HostTierStats h = s.bm.host_tier_stats();
    ASSERT_TRUE(closed) << "no conversation came back, the gate must close";
    EXPECT_FALSE(st.open);
    EXPECT_EQ(st.evicted_returned, 0);
    EXPECT_GE(st.evicted_expired, st.window);
    EXPECT_EQ(st.returned, 0);
    EXPECT_LE(st.p, st.p_star);
    EXPECT_EQ(h.spilled, closed_at_spilled) << "no spill after the gate closed";
    EXPECT_GT(h.dropped_gate, h.spilled) << "most evictions of a no-return run are dropped";
    EXPECT_EQ(h.restored, 0u);
}

// The runner's host time per spilled block is reported, not priced. On 1x B200
// one stalled spill step put it at 24,515 us/block, which closed the gate in a
// cell where 30 of 34 evicted conversations came back (plan §6.5). With the
// copy alone priced, the gate stays open whatever the host time reads.
TEST(KvHostTierGate, HostTimePerSpillIsNotPriced) {
    Sched s(12, 256);
    feed_step_model(s.sched);
    s.bm.enable_host_tier(64, 64);
    s.bm.set_host_copy_cost(20.0);
    s.sched.set_host_spill_gate(true);
    s.bm.set_host_spill_cost(25000.0);  // far above the recompute price
    const auto a = seq_tokens(100, 6 * kBs + 3);
    s.sched.add_request(1, a.data(), static_cast<int32_t>(a.size()), 2);
    s.run_until_done();
    const auto b = seq_tokens(900, 10 * kBs);  // evicts a's blocks
    s.sched.add_request(2, b.data(), static_cast<int32_t>(b.size()), 1);
    s.run_until_done();
    const auto st = s.sched.host_spill_gate_stats();
    EXPECT_TRUE(st.open);
    EXPECT_DOUBLE_EQ(st.spill_host_us, 25000.0);  // reported
    EXPECT_NEAR(st.p_star, 20.0 / (st.recompute_us - 20.0), 1e-9);
    EXPECT_GT(s.bm.host_tier_stats().spilled, 0u);
    EXPECT_EQ(s.bm.host_tier_stats().dropped_gate, 0u);
}

// gpt-oss's window ring starts every prefix hit earlier by the refill blocks
// (BlockManager::window_ring_resume), evicted or not. Before 2026-11-24 the
// return check compared num_computed_tokens, read after that back-off, with
// the previous prompt, so a conversation whose prefix never left the GPU
// counted as an evicted return and p went to 1 (on gpt-oss-120b the back-off
// is 143 blocks, more than most previous prompts). The check now reads the
// GPU part of the hit before any back-off. A conversation whose prefix did
// leave the GPU is still an evicted return with the ring on.
TEST(KvHostTierGate, WindowRingBackOffIsNotAnEviction) {
    auto make = [](int32_t blocks) {
        auto s = std::make_unique<Sched>(blocks, 256);
        // W = 17, N = 2: refill = ceil(2 * 16 / 16) = 2 blocks.
        s->bm.enable_window_ring(17, 8, 256, 2);
        feed_step_model(s->sched);
        s->bm.enable_host_tier(64, 64);
        s->bm.set_host_copy_cost(20.0);
        s->sched.set_host_spill_gate(true);
        return s;
    };
    auto follow_up = [](std::vector<int32_t>* conv, int32_t salt) {
        conv->push_back(7000);
        conv->push_back(7001);
        for (int j = 0; j < kBs; ++j) conv->push_back(50000 + 100 * salt + j);
    };
    {
        // The reviewer's repro: a 64-block pool, three turns, nothing evicted.
        auto s = make(64);
        auto a = seq_tokens(100, 4 * kBs + 3);
        std::map<uint64_t, int32_t> first;
        for (uint64_t turn = 1; turn <= 3; ++turn) {
            s->sched.add_request(turn, a.data(), static_cast<int32_t>(a.size()), 2);
            s->run_until_done(&first);
            follow_up(&a, static_cast<int32_t>(turn));
        }
        // Turn 2 hits the 4 blocks of turn 1 and starts 2 blocks earlier.
        EXPECT_EQ(first[2], 2 * kBs) << "the ring back-off ran";
        EXPECT_EQ(s->bm.host_tier_stats().spilled, 0u);
        EXPECT_EQ(s->bm.host_tier_stats().restored, 0u);
        const auto st = s->sched.host_spill_gate_stats();  // read at turn 3's arrival
        EXPECT_EQ(st.evicted_returned, 0) << "no block left the GPU";
        EXPECT_EQ(st.outcomes, 0);
        EXPECT_DOUBLE_EQ(st.p, 0.5);
    }
    {
        // A real eviction under the ring: conversation 0's turn-1 blocks go to
        // the host while conversations 1-3 run; its turn 2 is one evicted return.
        auto s = make(12);
        std::vector<std::vector<int32_t>> conv;
        for (int k = 0; k < 4; ++k) conv.push_back(seq_tokens(1000 * (k + 1), 4 * kBs + 3));
        uint64_t rid = 1;
        for (int k = 0; k < 4; ++k) {
            s->sched.add_request(rid++, conv[k].data(), static_cast<int32_t>(conv[k].size()), 2);
            s->run_until_done();
        }
        follow_up(&conv[0], 0);
        s->sched.add_request(rid++, conv[0].data(), static_cast<int32_t>(conv[0].size()), 1);
        s->run_until_done();
        EXPECT_GT(s->bm.host_tier_stats().spilled, 0u);
        EXPECT_EQ(s->sched.host_spill_gate_stats().evicted_returned, 1);
    }
}

// An aborted turn whose key block never reached the GPU is no outcome. Before
// 2026-11-24 abort_request ended it like a finish, and once idle past the
// expiry horizon it counted as an evicted conversation that expired (its key,
// never written, is not on the GPU). 20 cancelled turns, 19 waiting and one cut
// off mid-prefill, made 22 expiries with the two real ones and closed the gate
// (p = 1/16 < p* = 1/7). The two real conversations still expire: a, evicted by
// b, and b, evicted by the short requests at the end.
TEST(KvHostTierGate, AbortedTurnsAreNoExpiry) {
    Sched s(12, 32);  // 32 tokens per step: a 67-token prompt takes 3 steps
    feed_step_model(s.sched);
    s.bm.enable_host_tier(4096, 64);
    s.bm.set_host_copy_cost(20.0);
    s.sched.set_host_spill_gate(true);
    const auto a = seq_tokens(100, 4 * kBs + 3);
    s.sched.add_request(1, a.data(), static_cast<int32_t>(a.size()), 2);
    s.run_until_done();
    uint64_t rid = 100;
    for (int i = 0; i < 19; ++i, ++rid) {  // cancelled while waiting
        const auto p = seq_tokens(200000 + 1000 * i, 4 * kBs + 3);
        s.sched.add_request(rid, p.data(), static_cast<int32_t>(p.size()), 2);
        s.sched.abort_request(rid);
    }
    {  // cancelled after one 32-token chunk: blocks 0-1 cached, key block 3 not
        const auto p = seq_tokens(300000, 4 * kBs + 3);
        s.sched.add_request(rid, p.data(), static_cast<int32_t>(p.size()), 2);
        s.step();
        ASSERT_EQ(s.sched.get_request(rid).num_computed_tokens, 2 * kBs);
        s.sched.abort_request(rid++);
    }
    const auto b = seq_tokens(900, 10 * kBs);  // evicts a's blocks
    s.sched.add_request(2, b.data(), static_cast<int32_t>(b.size()), 1);
    s.run_until_done();
    for (int g = 0; g < 300; ++g) s.step();  // everything idle past 256 steps
    // Short unique requests: their arrivals run the evidence check.
    for (int i = 0; i < 40; ++i, ++rid) {
        const auto p = seq_tokens(400000 + 1000 * i, kBs + 1);
        s.sched.add_request(rid, p.data(), static_cast<int32_t>(p.size()), 1);
        s.run_until_done();
    }
    const auto st = s.sched.host_spill_gate_stats();
    EXPECT_EQ(st.evicted_expired, 2) << "a and b were evicted and stayed away; the aborts never ran";
    EXPECT_EQ(st.evicted_returned, 0);
    EXPECT_EQ(st.outcomes, 2);
    EXPECT_NEAR(st.p, 1.0 / 4.0, 1e-12);
    EXPECT_TRUE(st.open);
    EXPECT_EQ(st.flips, 0);
}

// The retry direction: a follow-up turn cancelled before it ran, then sent
// again. Before 2026-11-24 the cancelled turn left its own last block as the
// conversation's key. The retry matched that key, so the check asked whether
// the whole retried prompt was on the GPU (it never was) and counted an
// evicted return. Now the abort puts the previous turn's key back: the retry
// is a return of turn 1, whose blocks never left the GPU, so no outcome.
TEST(KvHostTierGate, RetryOfAnAbortedTurnIsNotAnEvictedReturn) {
    Sched s(64, 256);
    feed_step_model(s.sched);
    s.bm.enable_host_tier(64, 64);
    s.bm.set_host_copy_cost(20.0);
    s.sched.set_host_spill_gate(true);
    auto a = seq_tokens(100, 4 * kBs + 3);
    s.sched.add_request(1, a.data(), static_cast<int32_t>(a.size()), 2);
    s.run_until_done();
    a.push_back(7000);
    a.push_back(7001);
    for (int j = 0; j < kBs; ++j) a.push_back(50000 + j);  // 85 tokens, 5 full blocks
    s.sched.add_request(2, a.data(), static_cast<int32_t>(a.size()), 2);
    s.sched.abort_request(2);
    std::map<uint64_t, int32_t> first;
    s.sched.add_request(3, a.data(), static_cast<int32_t>(a.size()), 2);
    s.run_until_done(&first);
    EXPECT_EQ(first[3], 4 * kBs) << "the retry starts past turn 1's prompt";
    const auto st = s.sched.host_spill_gate_stats();
    EXPECT_EQ(st.evicted_returned, 0);
    EXPECT_EQ(st.outcomes, 0);
    EXPECT_EQ(s.bm.host_tier_stats().spilled, 0u);
}

// The CPU catch: the estimator itself. An expiry needs the key off the GPU and
// the conversation idle past the horizon; a late return still counts; the
// window reads only the last N outcomes; a reset wipes keys without an
// eviction, so it makes no outcome, and a turn that arrived before it is not
// counted when it is admitted after it.
TEST(KvDemandEvidence, WindowPriorAndResetEpoch) {
    KvDemand d;
    const uint64_t lo_a[] = {11, 12, 13, 14}, hi_a[] = {21, 22, 23, 24};
    const int32_t a = d.on_arrival(lo_a, 3, 48, 0, hi_a);
    d.on_finish(a, 50, 1);
    int64_t r = -1, n = -1;
    EXPECT_EQ(d.expiry_horizon(), KvDemand::kMinHorizon);  // no idle gap seen yet
    d.stats(100, [](uint64_t, uint64_t) { return false; });  // idle 99 <= 256: open
    d.evidence(100, &r, &n);
    EXPECT_EQ(n, 0);
    d.stats(300, [](uint64_t, uint64_t) { return true; });  // idle past 256, key on the GPU: no outcome
    d.evidence(100, &r, &n);
    EXPECT_EQ(n, 0);
    d.stats(300, [](uint64_t lo, uint64_t hi) { return !(lo == 13 && hi == 23); });  // key evicted
    d.evidence(100, &r, &n);
    EXPECT_EQ(n, 1);
    EXPECT_EQ(r, 0);
    EXPECT_EQ(d.evicted_expired(), 1);
    d.stats(400, [](uint64_t, uint64_t) { return false; });  // counted once
    EXPECT_EQ(d.outcomes(), 1);
    // A late return (idle 449 steps: past one horizon, within the two after
    // which the table forgets it): the previous prompt's three blocks are
    // inside the new one.
    const int32_t a2 = d.on_arrival(lo_a, 4, 64, 450, hi_a);
    EXPECT_EQ(a2, a);
    EXPECT_EQ(d.expiry_horizon(), 4 * 449) << "4 x the mean idle gap of the returns";
    EXPECT_EQ(d.last_key_blocks(), 3);
    d.note_return(a2, /*evicted=*/true, d.outcome_epoch());
    d.evidence(100, &r, &n);
    EXPECT_EQ(n, 2);
    EXPECT_EQ(r, 1);
    d.evidence(1, &r, &n);  // the window: only the last outcome
    EXPECT_EQ(n, 1);
    EXPECT_EQ(r, 1);
    d.note_return(a2, /*evicted=*/false, d.outcome_epoch());  // stayed on the GPU: no outcome
    EXPECT_EQ(d.outcomes(), 2);
    // A reset: the finished conversation gets no outcome, and a turn that
    // arrived before the reset is not counted at its admission.
    d.on_finish(a2, 70, 451);
    const uint64_t lo_b[] = {31, 32}, hi_b[] = {41, 42};
    const int32_t b = d.on_arrival(lo_b, 2, 32, 452, hi_b);
    d.on_finish(b, 40, 453);
    const uint64_t lo_b2[] = {31, 32, 33}, hi_b2[] = {41, 42, 43};
    const int32_t b2 = d.on_arrival(lo_b2, 3, 48, 454, hi_b2);
    const int32_t epoch = d.outcome_epoch();
    EXPECT_EQ(d.last_key_blocks(), 2);
    d.close_outcomes();
    d.note_return(b2, /*evicted=*/true, epoch);
    d.on_finish(b2, 50, 455);
    d.stats(800, [](uint64_t, uint64_t) { return false; });
    EXPECT_EQ(d.outcomes(), 2) << "a reset is not an eviction";
    // With no outcome at all, Laplace's rule gives 1/2.
    KvDemand e;
    e.evidence(14, &r, &n);
    EXPECT_EQ(n, 0);
    EXPECT_DOUBLE_EQ((r + 1.0) / (n + 2.0), 0.5);
}

// The estimator's side of the abort fix (KvDemand::on_end). A turn that ends
// before its key block reached the GPU undoes its arrival. A first turn is
// forgotten: a retry starts a new conversation, and neither expires. A
// follow-up puts the previous key back: a retry matches turn 1's blocks, not
// the aborted prompt's. A return counted at the aborted turn's admission is
// not counted again. A duplicate still in flight keeps the key until it ends.
TEST(KvDemandEvidence, AbortBeforeTheKeyIsCachedUndoesTheArrival) {
    KvDemand d;
    auto off_gpu = [](uint64_t, uint64_t) { return false; };
    // A first turn aborted while waiting, then its retry, aborted too.
    const uint64_t lo_x[] = {51, 52}, hi_x[] = {61, 62};
    const int32_t x = d.on_arrival(lo_x, 2, 32, 0, hi_x);
    d.on_end(x, 32, 1, 52, 62, /*key_cached=*/false);
    const int32_t x2 = d.on_arrival(lo_x, 2, 32, 2, hi_x);
    EXPECT_NE(x2, x) << "the aborted first turn left no key";
    EXPECT_EQ(d.turns_of(x2), 1);
    d.on_end(x2, 32, 3, 52, 62, /*key_cached=*/false);
    d.stats(400, off_gpu);  // both idle past 256 steps
    EXPECT_EQ(d.outcomes(), 0) << "no key reached the GPU, so none left it";

    // A follow-up aborted while waiting; its retry is a return of turn 1.
    const uint64_t lo_a[] = {11, 12, 13, 14}, hi_a[] = {21, 22, 23, 24};
    const int32_t a = d.on_arrival(lo_a, 2, 32, 500, hi_a);
    d.on_finish(a, 34, 501);
    EXPECT_EQ(d.on_arrival(lo_a, 4, 64, 502, hi_a), a);
    EXPECT_EQ(d.last_key_blocks(), 2);
    d.on_end(a, 64, 503, 14, 24, /*key_cached=*/false);
    EXPECT_EQ(d.turns_of(a), 1);
    EXPECT_EQ(d.on_arrival(lo_a, 4, 64, 504, hi_a), a);
    EXPECT_EQ(d.last_key_blocks(), 2) << "turn 1's two blocks, not the aborted turn's four";
    // The retry is admitted with turn 1 evicted (one return), then cut off
    // before its block 3 is computed.
    d.note_return(a, /*evicted=*/true, d.outcome_epoch());
    d.on_end(a, 64, 505, 14, 24, /*key_cached=*/false);
    d.stats(1000, off_gpu);  // idle 495 > 256, turn 1's key off the GPU
    EXPECT_EQ(d.evicted_returned(), 1);
    EXPECT_EQ(d.evicted_expired(), 0) << "turn 1's outcome was counted at the return";

    // Two requests with one prompt (n samples): the first aborted leaves the
    // key to the second, whose finish puts it on the GPU.
    const uint64_t lo_b[] = {71, 72}, hi_b[] = {81, 82};
    const int32_t b = d.on_arrival(lo_b, 2, 32, 1100, hi_b);
    EXPECT_EQ(d.on_arrival(lo_b, 2, 32, 1100, hi_b), b);
    d.on_end(b, 32, 1101, 72, 82, /*key_cached=*/false);
    d.on_end(b, 34, 1102, 72, 82, /*key_cached=*/true);
    d.stats(1500, off_gpu);
    EXPECT_EQ(d.evicted_expired(), 1) << "the finished duplicate cached the key; it left the GPU";
}

// ---------------------------------------------------------------------------
// Off mode, validation, reset
// ---------------------------------------------------------------------------

// Fingerprints of the allocation order (every scheduled row's blocks and
// planes, every step) of tests/kv_host_tier_traffic.h, produced by the same
// driver built against the base commit 96a09537 (before the host tier). With
// the tier off, or enabled with 0 slots, the engine must allocate exactly as
// it did there.
//
// 2026-11-23: configs 0, 1 and 3 moved (they were 0x5f99ebfab3c577fc,
// 0x7b03388c9d542171 and 0x317e72d33cb56548). The base commit let a waiting
// request that was fast-forwarded and then not admitted keep its start while
// it held no block; when the hit's tail was evicted meanwhile it started past
// blocks that were no longer cached. The scheduler now looks the prefix up
// again with the tier off too (it already did with the tier on), so those
// requests start elsewhere. The test still pins that the tier off and the tier
// with 0 slots allocate alike; StaleStart.WaitingRequestStartIsRedone pins
// the new start.
TEST(KvHostTier, OffModeIdentity) {
    const uint64_t base[] = {0x1a6abc265b6a0e30ULL, 0xd85df5f55b4f01cfULL, 0xe88fa920045c4059ULL,
                             0xf499379519705ef3ULL};
    const auto configs = traffic::off_mode_configs();
    ASSERT_EQ(configs.size(), 4u);
    // Plane classes (2026-11-17) change which cached plane goes first, which the
    // base commit did not have: they are off here, so the fingerprints still
    // check that the tier changes nothing.
    for (size_t k = 0; k < configs.size(); ++k) {
        SCOPED_TRACE("config " + std::to_string(k));
        EXPECT_EQ(traffic::fingerprint(configs[k], [](BlockManager& bm) { bm.set_plane_classes(false); }),
                  base[k]);
        EXPECT_EQ(traffic::fingerprint(configs[k], [](BlockManager& bm) {
                      bm.set_plane_classes(false);
                      bm.enable_host_tier(0, 0);
                  }),
                  base[k]);
    }
}

TEST(KvHostTier, EnableValidatesAndResetClearsTheHost) {
    BlockManager sw(8, kBs, 8, true, /*sliding_window=*/32);
    EXPECT_THROW(sw.enable_host_tier(4, 4), std::invalid_argument);
    BlockManager bm(8, kBs, 8, true);
    EXPECT_THROW(bm.enable_host_tier(4, 0), std::invalid_argument);
    bm.enable_host_tier(16, 64);
    Req a = make_req(0, seq_tokens(100, 4 * kBs));
    admit(bm, a);
    cache_all(bm, a);
    bm.free_request(0);
    Req b = make_req(1, seq_tokens(900, 7 * kBs));
    admit(bm, b);
    EXPECT_THROW(bm.enable_host_tier(8, 8), std::logic_error);  // copies pending
    take(bm);
    bm.free_request(1);
    bm.reset_prefix_cache();
    EXPECT_EQ(bm.host_slots().used(), 0);
    EXPECT_EQ(bm.prefix_hit_blocks(a.lo.data(), a.hi.data(), 4), 0);
    EXPECT_EQ(bm.host_slots().debug_check(), "");
    EXPECT_THROW(bm.apply_defrag({{0, 1}}), std::logic_error);
}

// ---------------------------------------------------------------------------
// Random traffic with a shadow store
// ---------------------------------------------------------------------------

struct RandomCase {
    const char* name;
    traffic::Config c;
    int32_t host_slots, max_spill, host_planes;
    int32_t max_plane_spill = -1;  // < 0: max_spill
    bool expect_no_block_drop = false;  // the bound is above every step's evictions
};

void run_random(const RandomCase& rc) {
    const traffic::Config& c = rc.c;
    BlockManager bm(c.blocks, c.block_size, c.max_seqs + 8, true);
    traffic::setup(bm, c);
    bm.enable_host_tier(rc.host_slots, rc.max_spill, rc.host_planes, rc.max_plane_spill);
    const int32_t plane_bound = rc.max_plane_spill < 0 ? rc.max_spill : rc.max_plane_spill;
    SchedulerCore sched(bm, c.max_tokens, c.max_seqs, c.block_size, true, 256);
    sched.set_prefill_step_budget(c.prefill);
    Shadow sh(c.blocks, rc.host_slots, c.planes, rc.host_planes);
    std::vector<int32_t> planes(256);
    int64_t checked_blocks = 0, hit_tokens = 0, rows = 0;
    int32_t step = 0;
    traffic::run(bm, sched, c, [&](const ScheduleResult& r) {
        ++step;
        const HostTierCopies& cp = r.host_copies;
        expect_lists_sane(cp);
        ASSERT_LE(static_cast<int32_t>(cp.spill_blocks.size()), rc.max_spill);
        ASSERT_LE(static_cast<int32_t>(cp.spill_planes.size()), plane_bound);
        for (size_t k = 0; k < cp.spill_blocks.size(); ++k) {
            ASSERT_GE(cp.spill_blocks[k], 0);
            ASSERT_LT(cp.spill_blocks[k], c.blocks);
            ASSERT_GE(cp.spill_slots[k], 0);
            ASSERT_LT(cp.spill_slots[k], rc.host_slots);
        }
        // Each id stays in its own index space: blocks and block slots, planes
        // and plane slots. The runner indexes four different tensors with them
        // (python/tnd/kv_host_tier.py), and an id from the wrong space reads
        // another tensor's rows or indexes past its end.
        for (size_t k = 0; k < cp.restore_blocks.size(); ++k) {
            ASSERT_GE(cp.restore_blocks[k], 0);
            ASSERT_LT(cp.restore_blocks[k], c.blocks);
            ASSERT_GE(cp.restore_slots[k], 0);
            ASSERT_LT(cp.restore_slots[k], rc.host_slots);
        }
        for (size_t k = 0; k < cp.spill_planes.size(); ++k) {
            ASSERT_GE(cp.spill_planes[k], 0);
            ASSERT_LT(cp.spill_planes[k], c.planes);
            ASSERT_GE(cp.spill_plane_slots[k], 0);
            ASSERT_LT(cp.spill_plane_slots[k], rc.host_planes);
        }
        for (size_t k = 0; k < cp.restore_planes.size(); ++k) {
            ASSERT_GE(cp.restore_planes[k], 0);
            ASSERT_LT(cp.restore_planes[k], c.planes);
            ASSERT_GE(cp.restore_plane_slots[k], 0);
            ASSERT_LT(cp.restore_plane_slots[k], rc.host_planes);
        }
        for (int32_t blk : cp.restore_blocks) ASSERT_GT(bm.arena()[blk].ref_cnt, 0) << "restore into a free block";
        if (r.num_scheduled == 0) {
            ASSERT_TRUE(cp.empty());
            return;
        }
        sh.apply(cp);
        // Every block a row reads (fully computed before this step) holds the
        // content of the request's hash at that position; with planes, the
        // plane of the block the row resumes after holds that block's content.
        for (int32_t i = 0; i < r.num_scheduled; ++i) {
            const RequestState& st = sched.get_request(r.req_ids[i]);
            const int32_t cmp = r.num_computed_tokens[i];
            int32_t n = 0;
            const int32_t* b = bm.get_request_blocks(r.req_indices[i], &n);
            ++rows;
            if (r.is_new_request[i]) hit_tokens += cmp;
            const int32_t full = std::min(cmp / c.block_size, static_cast<int32_t>(st.block_hash_lo.size()));
            for (int32_t j = 0; j < full; ++j) {
                ASSERT_FALSE(bm.is_free_block(b[j])) << "step " << step << ": a row reads a free block";
                ASSERT_EQ(sh.gpu[b[j]], st.block_hash_lo[j])
                    << "step " << step << " req " << r.req_ids[i] << " block " << j << " (id " << b[j]
                    << ") holds the wrong content";
                ++checked_blocks;
            }
            if (c.planes > 0 && cmp > 0 && cmp % c.block_size == 0 && full == cmp / c.block_size) {
                bm.write_plane_table_row(r.req_indices[i], planes.data(), 256);
                const int32_t e = cmp / c.block_size - 1;
                ASSERT_GE(planes[e], 0) << "step " << step << ": the resume block has no plane";
                ASSERT_EQ(sh.plane[planes[e]], st.block_hash_lo[e])
                    << "step " << step << ": the resume plane holds the wrong content";
            }
            // The forward writes this row's KV and its planes.
            const int32_t end = cmp + r.num_scheduled_tokens[i];
            for (int32_t j = cmp / c.block_size; j < n && j * c.block_size < end; ++j) {
                // A block full of known tokens holds its chain hash (its hash may
                // be registered only after this step); a partial one, a key of its own.
                uint64_t want = 0x8000000000000000ULL | (r.req_ids[i] << 16) | static_cast<uint64_t>(j);
                if (j < static_cast<int32_t>(st.block_hash_lo.size())) {
                    want = st.block_hash_lo[j];
                } else if ((j + 1) * c.block_size <= static_cast<int32_t>(st.token_ids.size())) {
                    std::vector<uint64_t> lo(static_cast<size_t>(j) + 1), hi(static_cast<size_t>(j) + 1);
                    BlockHasher hasher(c.block_size);
                    hasher.append_tokens(st.token_ids.data(), (j + 1) * c.block_size, lo.data(), hi.data());
                    want = lo[j];
                }
                sh.gpu[b[j]] = want;
            }
            if (c.planes > 0) {
                bm.write_plane_table_row(r.req_indices[i], planes.data(), 256);
                for (int32_t j = cmp / c.block_size; j < n && j * c.block_size < end; ++j)
                    if (planes[j] >= 0) sh.plane[planes[j]] = sh.gpu[b[j]];
            }
        }
        // Every cached GPU block holds its own hash; every mapped host slot too.
        for (int32_t blk = 0; blk < c.blocks; ++blk) {
            const uint64_t h = bm.arena()[blk].content_hash;
            if (h != 0) ASSERT_EQ(sh.gpu[blk], h) << "step " << step << ": cached block " << blk;
        }
        const HostSlotPool& hp = bm.host_slots();
        for (int32_t s = 0; s < hp.size(); ++s)
            if (hp.is_mapped(s)) ASSERT_EQ(sh.host[s], hp.slot_lo(s)) << "step " << step << ": host slot " << s;
        const HostSlotPool& pp = bm.host_plane_slots();
        for (int32_t s = 0; s < pp.size(); ++s)
            if (pp.is_mapped(s)) ASSERT_EQ(sh.host_plane[s], pp.slot_lo(s)) << "step " << step << ": host plane " << s;
        if (step % 97 == 0) {
            ASSERT_EQ(hp.debug_check(), "");
            ASSERT_EQ(pp.debug_check(), "");
        }
    });
    const auto s = bm.host_tier_stats();
    std::printf("[ %s ] rows %lld, hit tokens %lld, blocks checked %lld | spilled %llu present %llu "
                "dropped %llu/%llu restored %llu refused %llu cancelled %llu host evictions %llu | planes "
                "spilled %llu restored %llu | max per step: spill %d restore %d | coverage misses %llu\n",
                rc.name, (long long)rows, (long long)hit_tokens, (long long)checked_blocks,
                (unsigned long long)s.spilled, (unsigned long long)s.spill_present,
                (unsigned long long)s.dropped_no_slot, (unsigned long long)s.dropped_bound,
                (unsigned long long)s.restored, (unsigned long long)s.refused_no_gpu,
                (unsigned long long)s.restores_cancelled, (unsigned long long)s.host_evictions,
                (unsigned long long)s.plane_spilled, (unsigned long long)s.plane_restored,
                s.max_spills_step, s.max_restores_step,
                (unsigned long long)bm.window_plane_stats().coverage_misses);
    if (rc.host_slots > 0) {
        EXPECT_GT(s.spilled, 0u);
        // With planes and none spilled, a host block can never end a hit: no
        // restore (the plane-bound-0 case shows it).
        if (c.planes == 0 || plane_bound > 0) EXPECT_GT(s.restored, 0u);
        else EXPECT_EQ(s.restored, 0u);
    }
    if (c.planes > 0 && rc.host_planes > 0 && plane_bound > 0) {
        EXPECT_GT(s.plane_spilled, 0u);
        EXPECT_GT(s.plane_restored, 0u);
    }
    if (rc.expect_no_block_drop) EXPECT_EQ(s.dropped_bound, 0u);
    if (rc.max_plane_spill >= 0 && c.planes > 0) {
        std::printf("[ %s ] plane bound %d: %llu planes dropped at the bound, %d most in one step\n",
                    rc.name, plane_bound, (unsigned long long)s.plane_dropped_bound,
                    s.max_plane_spills_step);
        EXPECT_GT(s.plane_dropped_bound, 0u) << "the case is meant to hit the plane bound";
    }
    EXPECT_EQ(bm.window_plane_stats().coverage_misses, 0u);
}

RandomCase random_case(const char* name, int32_t planes, bool lrfu, int32_t slots, int32_t bound) {
    RandomCase rc;
    rc.name = name;
    rc.c.planes = planes;
    rc.c.lrfu = lrfu;
    rc.c.steps = 20000;
    rc.c.seed = 4242 + static_cast<uint32_t>(planes) * 7 + (lrfu ? 1u : 0u) + static_cast<uint32_t>(slots);
    rc.host_slots = slots;
    rc.max_spill = bound;
    rc.host_planes = slots;
    return rc;
}

TEST(KvHostTierRandom, LruNoPlanes) { run_random(random_case("lru", 0, false, 64, 6)); }
TEST(KvHostTierRandom, LruNoPlanesTinyHost) { run_random(random_case("lru tiny host", 0, false, 8, 3)); }
TEST(KvHostTierRandom, LruPlanes) { run_random(random_case("lru planes", 24, false, 64, 6)); }
TEST(KvHostTierRandom, LrfuTrimProtectPlanes) { run_random(random_case("lrfu planes", 24, true, 64, 6)); }
TEST(KvHostTierRandom, LrfuTrimProtectPlanesTinyHost) {
    run_random(random_case("lrfu planes tiny host", 24, true, 8, 2));
}

// Fewer host plane slots than host block slots, as `build_host_tier` sizes a
// DeepSeek-V4 tier (`host_plane_slots`: one end group per conversation, far
// fewer than the block slots): plane ids and plane slots stay inside the
// plane space, and every resumed row still finds its plane's content.
TEST(KvHostTierRandom, LruPlanesFewerPlaneSlots) {
    RandomCase rc = random_case("lru planes, 4 plane slots", 24, false, 128, 6);
    rc.host_planes = 4;
    run_random(rc);
}
TEST(KvHostTierRandom, LrfuPlanesFewerPlaneSlots) {
    RandomCase rc = random_case("lrfu planes, 4 plane slots", 24, true, 128, 6);
    rc.host_planes = 4;
    run_random(rc);
}

// A plane bound below what a step evicts: planes past it are dropped while their blocks still spill. The shadow
// check above asserts what must stay true: every row that resumes after a
// block reads a plane holding that block's content, and no hit ends at a block
// whose plane is on neither side (coverage misses 0). Block bound = the host
// slots, the server's setting: no block is dropped at the bound.
TEST(KvHostTierRandom, LruPlanesPlaneBoundOne) {
    RandomCase rc = random_case("lru planes, plane bound 1", 24, false, 64, 64);
    rc.max_plane_spill = 1;
    rc.expect_no_block_drop = true;
    run_random(rc);
}
TEST(KvHostTierRandom, LrfuPlanesPlaneBoundOneFewSlots) {
    RandomCase rc = random_case("lrfu planes, plane bound 1, 4 plane slots", 24, true, 128, 128);
    rc.max_plane_spill = 1;
    rc.host_planes = 4;
    rc.expect_no_block_drop = true;
    run_random(rc);
}
TEST(KvHostTierRandom, LruPlanesNoPlaneSpills) {
    RandomCase rc = random_case("lru planes, plane bound 0", 24, false, 64, 64);
    rc.max_plane_spill = 0;
    rc.expect_no_block_drop = true;
    run_random(rc);
}

// The same shadow check with the tier off. It fails on the base engine too
// (2026-11-16): a request fast-forwarded at a step with no prefill budget left
// keeps num_computed_tokens > 0 while holding no block; when its cached blocks
// are evicted before its admission, allocate_slots gives it fresh blocks at
// positions it counts as computed, and the forward never writes them. With the
// tier on, SchedulerCore::schedule looks the prefix up again in that case;
// with the tier off it does not, so the off path stays as it was. Disabled
// until that fix is decided for the off path.
TEST(KvHostTierRandom, DISABLED_TierOffStaleFastForward) {
    run_random(random_case("tier off", 0, false, 0, 1));
}

// ---------------------------------------------------------------------------
// Async detached host-tier restore-ahead
// ---------------------------------------------------------------------------

TEST(HostSlotPool, AsyncPinRefCountsSurviveStepUnpinAndClearMap) {
    HostSlotPool p;
    p.reset(3);
    bool ev = false;
    ASSERT_EQ(p.acquire(10, 1, &ev), 0);
    ASSERT_EQ(p.acquire(11, 1, &ev), 1);
    p.unpin_all();
    // Two concurrent async restores pin slot 0; per-step unpin_all must not release it.
    p.pin_async(0);
    p.pin_async(0);
    EXPECT_EQ(p.async_pin_count(0), 2);
    EXPECT_TRUE(p.is_pinned(0));
    p.unpin_all();
    EXPECT_TRUE(p.is_pinned(0));
    EXPECT_EQ(p.debug_check(), "");
    // Spills take free slot 2, then evict unpinned slot 1, never async-pinned slot 0.
    EXPECT_EQ(p.acquire(12, 1, &ev), 2);
    EXPECT_FALSE(ev);
    EXPECT_EQ(p.acquire(13, 1, &ev), 1);
    EXPECT_TRUE(ev);
    EXPECT_EQ(p.acquire(14, 1, &ev), -1);
    EXPECT_EQ(p.find(10, 1), 0);
    EXPECT_EQ(p.debug_check(), "");
    // First unpin_async leaves slot 0 pinned (refcount 1).
    p.unpin_all();
    p.unpin_async(0);
    EXPECT_EQ(p.async_pin_count(0), 1);
    EXPECT_TRUE(p.is_pinned(0));
    EXPECT_EQ(p.debug_check(), "");
    // reset_prefix_cache (clear_map) keeps async-pinned slot 0 out of free_ until final unpin.
    p.clear_map();
    EXPECT_TRUE(p.is_pinned(0));
    EXPECT_EQ(p.num_free(), 2);
    EXPECT_EQ(p.debug_check(), "");
    p.unpin_async(0);
    EXPECT_EQ(p.async_pin_count(0), 0);
    EXPECT_FALSE(p.is_pinned(0));
    EXPECT_EQ(p.num_free(), 3);
    EXPECT_EQ(p.debug_check(), "");
}

// 1. Waiting request hitting host tier enters RESTORING, reserves GPU blocks,
//    is absent from the current step's forward batch while resident decode rows
//    run with 0 restore ops.
// 2. complete_restores() promotes it into running_ on the very next step with
//    num_computed_tokens intact, 0 re-prefill, and 0 restore ops.
TEST(KvHostTierRestoreAhead, WaitingHostHitEntersRestoringWhileResidentDecodesRunWithZeroRestoreOps) {
    Sched s(12, 256);
    s.bm.enable_host_tier(32, 64);
    s.sched.set_host_restore_ahead(true);
    s.sched.set_host_restore_caps(4, 12);

    // A (4 full blocks + 5 tokens = 69 tokens) runs and caches its blocks.
    const auto a = seq_tokens(100, 4 * kBs + 5);
    s.sched.add_request(1, a.data(), static_cast<int32_t>(a.size()), 1);
    s.run_until_done();
    ASSERT_TRUE(s.sched.take_pending_restores().empty());

    // B evicts all 4 of A's cached blocks to host RAM and finishes.
    const auto b = seq_tokens(9000, 12 * kBs);
    s.sched.add_request(2, b.data(), static_cast<int32_t>(b.size()), 1);
    s.run_until_done();
    ASSERT_GE(s.bm.host_tier_stats().spilled, 4u);

    // Resident decode request D starts and enters decode phase.
    const auto d = seq_tokens(20000, kBs);
    s.sched.add_request(3, d.data(), static_cast<int32_t>(d.size()), 6);
    s.step();  // prefill D (1 block + output)
    ASSERT_EQ(s.sched.num_running(), 1);
    ASSERT_TRUE(s.sched.take_pending_restores().empty());

    // A's returning turn arrives while D is decoding.
    s.sched.add_request(4, a.data(), static_cast<int32_t>(a.size()), 2);
    const ScheduleResult& r1 = s.sched.schedule();
    // Current forward batch contains ONLY D (resident decode), with 0 restore ops.
    ASSERT_EQ(r1.num_scheduled, 1);
    EXPECT_EQ(r1.req_ids[0], 3u);
    EXPECT_TRUE(r1.host_copies.restore_blocks.empty());
    EXPECT_TRUE(r1.host_copies.restore_slots.empty());
    EXPECT_EQ(s.sched.num_restoring(), 1);
    EXPECT_EQ(s.sched.num_running(), 1);

    const auto jobs = s.sched.take_pending_restores();
    ASSERT_EQ(jobs.size(), 1u);
    EXPECT_EQ(jobs[0].req_id, 4u);
    EXPECT_EQ(jobs[0].restore_blocks.size(), 4u);
    EXPECT_EQ(jobs[0].restore_slots.size(), 4u);
    for (int32_t slot : jobs[0].restore_slots) {
        EXPECT_GT(s.bm.host_slots().async_pin_count(slot), 0);
    }
    EXPECT_EQ(s.bm.host_slots().debug_check(), "");

    // Restoring GPU blocks are NOT yet registered in hash_map_ while DMA is in flight.
    const Req a_req = make_req(-1, a);
    EXPECT_FALSE(s.bm.gpu_cached(a_req.lo[0], a_req.hi[0]));

    // Fold D's output and run another decode step while A is still RESTORING:
    // D continues with 0 restore ops and A stays parked in RESTORING.
    int32_t tok = 7001;
    bool fin = false;
    uint64_t did = r1.req_ids[0];
    int32_t dridx = r1.req_indices[0];
    s.sched.update_from_output(ModelOutput{1, &did, &dridx, &tok, &fin});
    const ScheduleResult& r2 = s.sched.schedule();
    ASSERT_EQ(r2.num_scheduled, 1);
    EXPECT_EQ(r2.req_ids[0], 3u);
    EXPECT_TRUE(r2.host_copies.restore_blocks.empty());
    EXPECT_EQ(s.sched.num_restoring(), 1);
    did = r2.req_ids[0];
    dridx = r2.req_indices[0];
    s.sched.update_from_output(ModelOutput{1, &did, &dridx, &tok, &fin});

    // Background DMA finishes: complete_restores promotes A to RESTORED_READY.
    s.sched.complete_restores({4});
    EXPECT_EQ(s.sched.num_restoring(), 0);
    EXPECT_EQ(s.sched.num_restored_ready(), 1);
    for (int32_t slot : jobs[0].restore_slots) {
        EXPECT_EQ(s.bm.host_slots().async_pin_count(slot), 0);
    }
    EXPECT_TRUE(s.bm.gpu_cached(a_req.lo[0], a_req.hi[0]));
    EXPECT_EQ(s.bm.host_slots().debug_check(), "");

    // Next step promotes A into running_ with num_computed intact (64), 0 re-prefill, 0 restore ops.
    const ScheduleResult& r3 = s.sched.schedule();
    ASSERT_EQ(r3.num_scheduled, 2);
    EXPECT_TRUE(r3.host_copies.restore_blocks.empty());
    bool found_a = false;
    for (int32_t i = 0; i < r3.num_scheduled; ++i) {
        if (r3.req_ids[i] == 4u) {
            found_a = true;
            EXPECT_EQ(r3.num_computed_tokens[i], 4 * kBs);
            EXPECT_EQ(r3.num_scheduled_tokens[i], 5);
        }
    }
    EXPECT_TRUE(found_a);
    EXPECT_EQ(s.sched.num_restored_ready(), 0);
    EXPECT_EQ(s.sched.restoring_blocks(), 0);
    EXPECT_EQ(s.bm.host_tier_stats().restore_ahead_jobs, 1u);
    EXPECT_EQ(s.bm.host_tier_stats().restore_ahead_completed, 1u);
}

// Window planes on: host-tier blocks and window planes both travel on
// PendingRestoreJob, stay held while RESTORING, and resume with 0 coverage misses.
TEST(KvHostTierRestoreAhead, WindowPlanesRestoredAheadWithoutCoverageMisses) {
    Sched s(16, 64 + 8, 16);
    s.sched.set_prefill_step_budget(64);
    s.bm.enable_host_tier(64, 64, 64);
    s.sched.set_host_restore_ahead(true);
    s.sched.set_host_restore_caps(4, 16);

    const auto a = seq_tokens(100, 165);
    s.sched.add_request(1, a.data(), 165, 2);
    s.run_until_done();
    const auto b = seq_tokens(9000, 14 * kBs);
    s.sched.add_request(2, b.data(), static_cast<int32_t>(b.size()), 1);
    s.run_until_done();
    ASSERT_GT(s.bm.host_tier_stats().spilled, 0u);
    ASSERT_GT(s.bm.host_tier_stats().plane_spilled, 0u);

    s.sched.add_request(3, a.data(), 165, 1);
    const ScheduleResult& r1 = s.sched.schedule();
    EXPECT_EQ(r1.num_scheduled, 0);
    EXPECT_EQ(s.sched.num_restoring(), 1);
    const auto jobs = s.sched.take_pending_restores();
    ASSERT_EQ(jobs.size(), 1u);
    EXPECT_EQ(jobs[0].req_id, 3u);
    EXPECT_FALSE(jobs[0].restore_blocks.empty());
    EXPECT_FALSE(jobs[0].restore_planes.empty());
    for (int32_t ps : jobs[0].restore_plane_slots) {
        EXPECT_GT(s.bm.host_plane_slots().async_pin_count(ps), 0);
    }

    s.sched.complete_restores({3});
    for (int32_t ps : jobs[0].restore_plane_slots) {
        EXPECT_EQ(s.bm.host_plane_slots().async_pin_count(ps), 0);
    }
    EXPECT_EQ(s.bm.host_plane_slots().debug_check(), "");

    std::map<uint64_t, int32_t> first;
    s.run_until_done(&first);
    EXPECT_EQ(first[3], 160);
    EXPECT_EQ(s.bm.window_plane_stats().coverage_misses, 0u);
    EXPECT_EQ(s.bm.host_tier_stats().plane_restore_failed, 0u);
    EXPECT_GT(s.bm.host_tier_stats().restore_ahead_planes, 0u);
}

// Aborting a RESTORING request holds its GPU blocks, planes, and async host pins
// until complete_restores confirms DMA completion, then frees every block with 0 leak.
TEST(KvHostTierRestoreAhead, AbortingRestoringHoldsBlocksUntilCompleteThenFreesWithZeroLeak) {
    Sched s(16, 64 + 8, 16);
    s.sched.set_prefill_step_budget(64);
    s.bm.enable_host_tier(64, 64, 64);
    s.sched.set_host_restore_ahead(true);
    s.sched.set_host_restore_caps(4, 16);

    const auto a = seq_tokens(100, 165);
    s.sched.add_request(1, a.data(), 165, 1);
    s.run_until_done();
    const auto b = seq_tokens(9000, 14 * kBs);
    s.sched.add_request(2, b.data(), static_cast<int32_t>(b.size()), 1);
    s.run_until_done();
    const int32_t free_before_restore = s.bm.num_free_blocks();
    const int32_t held_planes_before = s.bm.window_plane_stats().held;
    EXPECT_EQ(held_planes_before, 0);

    s.sched.add_request(3, a.data(), 165, 1);
    s.sched.schedule();
    ASSERT_EQ(s.sched.num_restoring(), 1);
    const auto jobs = s.sched.take_pending_restores();
    ASSERT_EQ(jobs.size(), 1u);
    const int32_t free_while_restoring = s.bm.num_free_blocks();
    EXPECT_LT(free_while_restoring, free_before_restore);
    EXPECT_GT(s.bm.window_plane_stats().held, 0);

    // Abort while DMA is still in flight: GPU blocks, planes, and host pins stay held!
    s.sched.abort_request(3);
    s.sched.abort_request(3);  // idempotent
    EXPECT_EQ(s.sched.num_restoring(), 0);
    EXPECT_EQ(s.sched.num_restoring_inflight(), 1);
    EXPECT_EQ(s.bm.num_free_blocks(), free_while_restoring)
        << "abort must not free GPU blocks while DMA is in flight";
    EXPECT_GT(s.bm.window_plane_stats().held, 0)
        << "abort must not free held GPU planes while DMA is in flight";
    for (int32_t slot : jobs[0].restore_slots) {
        EXPECT_GT(s.bm.host_slots().async_pin_count(slot), 0);
    }

    // DMA completes: every GPU block, plane, and async host pin is released (0 leak).
    s.sched.complete_restores({3});
    EXPECT_EQ(s.sched.num_restoring_inflight(), 0);
    EXPECT_EQ(s.sched.restoring_blocks(), 0);
    EXPECT_EQ(s.bm.num_free_blocks(), free_before_restore);
    EXPECT_EQ(s.bm.window_plane_stats().held, 0);
    EXPECT_EQ(s.bm.host_tier_stats().restore_ahead_aborted, 1u);
    EXPECT_EQ(s.bm.host_slots().debug_check(), "");
    EXPECT_EQ(s.bm.host_plane_slots().debug_check(), "");
}

// In-flight caps bound concurrent restoring requests/blocks without deadlocking a
// single large request, and host_restore_ahead=false preserves legacy synchronous
// in-step restores bit-for-bit.
TEST(KvHostTierRestoreAhead, InFlightCapsBoundConcurrentRestoresAndOffModeMatchesLegacyBitForBit) {
    // Part 1: max_restoring_reqs=1 caps concurrent restores to 1.
    {
        Sched s(24, 256);
        s.bm.enable_host_tier(64, 64);
        s.sched.set_host_restore_ahead(true);
        s.sched.set_host_restore_caps(/*max_restoring_reqs=*/1, /*max_restoring_blocks=*/3);

        const auto a1 = seq_tokens(100, 4 * kBs + 4);
        const auto a2 = seq_tokens(500, 4 * kBs + 4);
        s.sched.add_request(1, a1.data(), static_cast<int32_t>(a1.size()), 1);
        s.sched.add_request(2, a2.data(), static_cast<int32_t>(a2.size()), 1);
        s.run_until_done();
        const auto evict = seq_tokens(9000, 20 * kBs);
        s.sched.add_request(3, evict.data(), static_cast<int32_t>(evict.size()), 1);
        s.run_until_done();

        // Both a1 and a2 return: a1 (4 blocks > max_blocks=3!) is still admitted
        // because restoring_blocks==0 (liveness guarantee), while a2 is held back
        // by both max_restoring_reqs=1 and max_restoring_blocks=3.
        s.sched.add_request(4, a1.data(), static_cast<int32_t>(a1.size()), 1);
        s.sched.add_request(5, a2.data(), static_cast<int32_t>(a2.size()), 1);
        s.sched.schedule();
        EXPECT_EQ(s.sched.num_restoring(), 1);
        EXPECT_EQ(s.sched.num_waiting(), 1);
        EXPECT_GT(s.bm.host_tier_stats().restore_ahead_cap_waits, 0u);
        const auto jobs1 = s.sched.take_pending_restores();
        ASSERT_EQ(jobs1.size(), 1u);
        EXPECT_EQ(jobs1[0].req_id, 4u);

        // Complete req 4 and let it promote & finish; req 5 then enters RESTORING.
        s.sched.complete_restores({4});
        s.step();  // req 4 enters running_ and finishes; req 5 starts restoring
        const auto jobs2 = s.sched.take_pending_restores();
        ASSERT_EQ(jobs2.size(), 1u);
        EXPECT_EQ(jobs2[0].req_id, 5u);
        s.sched.complete_restores({5});
        s.run_until_done();
    }

    // Part 2: host_restore_ahead=false runs legacy synchronous in-step restores bit-for-bit.
    {
        Sched s(12, 256);
        s.bm.enable_host_tier(32, 64);
        s.sched.set_host_restore_ahead(false);

        const auto a = seq_tokens(100, 4 * kBs + 5);
        s.sched.add_request(1, a.data(), static_cast<int32_t>(a.size()), 1);
        s.run_until_done();
        const auto b = seq_tokens(9000, 12 * kBs);
        s.sched.add_request(2, b.data(), static_cast<int32_t>(b.size()), 1);
        s.run_until_done();

        s.sched.add_request(3, a.data(), static_cast<int32_t>(a.size()), 1);
        const ScheduleResult& r = s.sched.schedule();
        ASSERT_EQ(r.num_scheduled, 1);
        EXPECT_EQ(r.req_ids[0], 3u);
        EXPECT_EQ(r.num_computed_tokens[0], 4 * kBs);
        EXPECT_EQ(r.host_copies.restore_blocks.size(), 4u);
        EXPECT_TRUE(s.sched.take_pending_restores().empty());
        EXPECT_EQ(s.sched.num_restoring(), 0);
    }
}

// When a 0-scheduled-row step pops cached GPU blocks for an async restore job,
// the resulting spills attach to the job as prerequisite spills so the host tier
// flushes them before writing the reused GPU blocks.
TEST(KvHostTierRestoreAhead, PrereqSpillsAttachedWhenZeroRowsScheduled) {
    Sched s(8, 256);
    s.bm.enable_host_tier(32, 64);
    s.sched.set_host_restore_ahead(true);
    s.sched.set_host_restore_caps(4, 8);

    const auto a = seq_tokens(100, 4 * kBs + 4);
    s.sched.add_request(1, a.data(), static_cast<int32_t>(a.size()), 1);
    s.run_until_done();
    // B fills all 8 GPU blocks (evicting A to host) and caches all 8 blocks on GPU.
    const auto b = seq_tokens(9000, 8 * kBs);
    s.sched.add_request(2, b.data(), static_cast<int32_t>(b.size()), 1);
    s.run_until_done();

    // Idle engine: A returns alone -> pops 4 of B's cached GPU blocks (spills!)
    // while scheduling 0 forward rows.
    s.sched.add_request(3, a.data(), static_cast<int32_t>(a.size()), 1);
    const ScheduleResult& r = s.sched.schedule();
    EXPECT_EQ(r.num_scheduled, 0);
    EXPECT_TRUE(s.bm.pending_host_copies().empty())
        << "prerequisite spills must be drained onto the PendingRestoreJob";
    const auto jobs = s.sched.take_pending_restores();
    ASSERT_EQ(jobs.size(), 1u);
    EXPECT_TRUE(jobs[0].has_prereq_spills());
    EXPECT_EQ(jobs[0].prereq_spill_blocks.size(), 4u);
    EXPECT_EQ(jobs[0].restore_blocks.size(), 4u);
    s.sched.complete_restores({3});
    s.run_until_done();
}

// Destination window planes stay unlinked from plane_of_[b] while DMA is in
// flight so a concurrent request sharing GPU-cached block b cannot bypass
// restore-ahead and read an uninitialized plane; committing two concurrent
// restores for the same block's plane deduplicates without leaking a plane.
TEST(KvHostTierRestoreAhead, UnlinkedWindowPlanesStayHiddenUntilCommitAndDedupeConcurrentRestores) {
    // 32 GPU blocks (plenty so A's 4 blocks stay GPU-cached), but only 4 GPU
    // window planes (window=16) so B's chunks exhaust free_planes_ and evict
    // A's cached plane to host RAM while A's blocks remain on GPU.
    Sched s(32, 64 + 8, 4);
    s.sched.set_prefill_step_budget(64);
    s.bm.enable_host_tier(64, 64, 64);
    s.sched.set_host_restore_ahead(true);
    s.sched.set_host_restore_caps(4, 32);

    const auto a = seq_tokens(100, 4 * kBs + 5);  // 4 full blocks + 5 tokens
    s.sched.add_request(1, a.data(), static_cast<int32_t>(a.size()), 1);
    s.run_until_done();

    // 4 distinct 4-block requests (total 21 < 32 GPU blocks so A's 4 blocks
    // stay GPU-cached) each leave an end plane, filling all 4 planes and
    // evicting A's cached plane to host RAM.
    for (int k = 0; k < 4; ++k) {
        const auto b = seq_tokens(9000 + k * 500, 4 * kBs + 1);
        s.sched.add_request(static_cast<uint64_t>(10 + k), b.data(),
                            static_cast<int32_t>(b.size()), 1);
        s.run_until_done();
    }

    const Req a_req = make_req(-1, a);
    ASSERT_TRUE(s.bm.gpu_cached(a_req.lo[3], a_req.hi[3]))
        << "A's last prefix block should remain cached on GPU";
    const int32_t gpu_blk3 = s.bm.find_longest_cache_hit(a_req.lo.data(), a_req.hi.data(), 4, nullptr) == 4
                                 ? [&]() {
                                       std::vector<int32_t> ids(4, -1);
                                       s.bm.find_longest_cache_hit(a_req.lo.data(), a_req.hi.data(), 4, ids.data());
                                       return ids[3];
                                   }()
                                 : -1;
    ASSERT_GE(gpu_blk3, 0);
    ASSERT_EQ(s.bm.plane_of(gpu_blk3), -1)
        << "A's window plane should have been evicted to host RAM";
    ASSERT_GT(s.bm.host_tier_stats().plane_spilled, 0u);

    // Two concurrent returning requests hit A's GPU blocks + host-resident plane.
    s.sched.add_request(3, a.data(), static_cast<int32_t>(a.size()), 1);
    s.sched.add_request(4, a.data(), static_cast<int32_t>(a.size()), 1);
    const ScheduleResult& r1 = s.sched.schedule();
    EXPECT_EQ(r1.num_scheduled, 0)
        << "neither request may run before the host-resident plane finishes restoring";
    EXPECT_EQ(s.sched.num_restoring(), 2)
        << "second concurrent request must also enter RESTORING rather than reading an unlinked plane";
    EXPECT_EQ(s.bm.plane_of(gpu_blk3), -1)
        << "plane_of_[b] must stay -1 until commit_async_restore";

    const auto jobs = s.sched.take_pending_restores();
    ASSERT_EQ(jobs.size(), 2u);
    EXPECT_FALSE(jobs[0].restore_planes.empty());
    EXPECT_FALSE(jobs[1].restore_planes.empty());

    // First completes: links plane onto gpu_blk3. Second completes: deduplicates
    // its redundant reserved plane back to free_planes_ with zero leak.
    s.sched.complete_restores({3});
    EXPECT_GE(s.bm.plane_of(gpu_blk3), 0);
    s.sched.complete_restores({4});
    EXPECT_EQ(s.sched.num_restoring_inflight(), 0);
    EXPECT_EQ(s.sched.num_restored_ready(), 2);

    std::map<uint64_t, int32_t> first;
    s.run_until_done(&first);
    EXPECT_EQ(first[3], 4 * kBs);
    EXPECT_EQ(first[4], 4 * kBs);
    EXPECT_EQ(s.bm.window_plane_stats().coverage_misses, 0u);
    EXPECT_EQ(s.bm.window_plane_stats().held, 0)
        << "all held/deduplicated window planes must be released when both requests finish";
    EXPECT_EQ(s.bm.host_plane_slots().debug_check(), "");
}

// ---------------------------------------------------------------------------
// State checkpoints with the host tier ( W5.4)
//
// A checkpoint plane holds a hybrid model's linear state after the last token
// of its block. The Shadow stores the state as the hash of the block it ends at
// (Shadow::plane), so a plane is right when it holds the hash of the block the
// hit ends at. The runner's order is spills and restores first, then the
// step's saves: each test applies the copies before it writes a save.
// Three paths restored a wrong state without an error before these rules:
// a spill listed after the hand-over, a plane copied out before it was
// written, and a promoted restore-ahead row that named no plane.
// ---------------------------------------------------------------------------

// G1. Three conversations finish a turn on a pool of 2 planes. Each turn has a
// 4-block prompt and a reply that fills a fifth block, so the deepest hashed
// block (a reply block) is not the turn end. The third turn end takes the
// oldest turn end's plane, so conversation 0's state goes to the host under
// conversation 0's hash. Conversation 0 returns: its hit ends at the host
// copy, the restore fills a plane with conversation 0's state, and its
// admission retires the turn-1 end group. The group exists only when
// checkpoint_block records the turn end in the request's tail_blocks
// (free_request groups tail blocks and the deepest hashed block): without it the
// host copy never retires.
TEST(KvHostTierCheckpoints, TurnEndCheckpointSpillsAndAReturningTurnRestoresIt) {
    constexpr int32_t kPlanes = 2;
    BlockManager bm(64, kBs, 8, true);
    bm.enable_state_checkpoints(kPlanes);
    bm.enable_host_tier(32, 64, /*num_host_planes=*/8, 64);
    Shadow sh(64, 32, kPlanes, 8);

    std::vector<Req> turns;
    std::vector<int32_t> end_plane;
    for (int32_t c = 0; c < 3; ++c) {
        turns.push_back(make_req(c, seq_tokens(1000 * (c + 1), 5 * kBs)));
        Req& r = turns.back();
        ASSERT_EQ(admit(bm, r), 0);
        cache_all(bm, r);
        const int32_t p = bm.checkpoint_block(r.idx, 4 * kBs, /*turn_end=*/true);
        ASSERT_GE(p, 0) << "conversation " << c;
        sh.apply(take(bm));       // the runner copies the step's spills first,
        sh.plane[p] = r.lo[3];    // then the model saves the state into the plane
        end_plane.push_back(p);
        bm.free_request(r.idx);
    }
    ASSERT_EQ(end_plane[2], end_plane[0]) << "the third turn end took the oldest turn end's plane";
    ASSERT_TRUE(plane_on_host(bm, turns[0], 3)) << "conversation 0's state went to the host";
    EXPECT_EQ(bm.host_tier_stats().plane_spilled, 1u);
    const int32_t hs = bm.host_plane_slots().find(turns[0].lo[3], turns[0].hi[3]);
    EXPECT_EQ(sh.host_plane[hs], turns[0].lo[3]) << "the copy holds conversation 0's state, not conversation 2's";

    // Conversation 0 returns: the same 5 blocks plus 2 new ones. Its hit covers
    // 5 blocks and is cut back to the turn end, the only block with a plane.
    Req ret = make_req(10, seq_tokens(1000, 7 * kBs));
    ASSERT_EQ(admit(bm, ret), 4 * kBs) << "the hit ends at the block whose plane is on the host";
    const int32_t plane = bm.restore_checkpoint(ret.idx, 4 * kBs);
    ASSERT_GE(plane, 0);
    sh.apply(take(bm));
    EXPECT_EQ(sh.plane[plane], turns[0].lo[3]) << "the restored plane holds conversation 0's state";
    EXPECT_EQ(bm.host_tier_stats().plane_restored, 1u);
    EXPECT_EQ(bm.window_plane_stats().coverage_misses, 0u);

    // The admission passes conversation 0's turn end: its group retires and the
    // host copy goes to the reuse-first list.
    EXPECT_EQ(bm.window_plane_stats().groups_retired, 0u);
    bm.retire_end_groups(ret.idx);
    EXPECT_EQ(bm.window_plane_stats().groups_retired, 1u);
    EXPECT_EQ(bm.host_tier_stats().plane_slots_retired, 1u);
    EXPECT_TRUE(bm.host_plane_slots().is_reuse_first(hs));
    EXPECT_EQ(bm.host_plane_slots().debug_check(), "");
}

// W5.4 risk 5. A conversation rotated out at its turn end (Qwen3.5/3.6 state
// checkpoints) copies its turn-end checkpoint plane with its blocks, and the
// plane stays on the GPU. Before, every rotation with planes listed nothing,
// so a returning turn whose blocks had left the GPU found no state on either
// side and recomputed from token 0.
TEST(KvHostTierCheckpoints, RotatedConversationCopiesItsCheckpointPlane) {
    constexpr int32_t kPlanes = 2;
    BlockManager bm(64, kBs, 8, true);
    bm.enable_state_checkpoints(kPlanes);
    bm.enable_host_tier(32, 64, /*num_host_planes=*/8, 64);
    Shadow sh(64, 32, kPlanes, 8);

    Req a = make_req(0, seq_tokens(100, 5 * kBs));
    ASSERT_EQ(admit(bm, a), 0);
    cache_all(bm, a);
    const int32_t p = bm.checkpoint_block(a.idx, 4 * kBs, /*turn_end=*/true);
    ASSERT_GE(p, 0);
    sh.apply(take(bm));      // the step's copies, then the model saves the state
    sh.plane[p] = a.lo[3];
    const auto chain = blocks_of(bm, a.idx);
    bm.free_request(a.idx);

    // 5 full blocks: the prompt is exactly 5 blocks long
    EXPECT_EQ(bm.host_spill_conversation(chain.data(), static_cast<int32_t>(chain.size())), 5);
    HostTierCopies c = take(bm);
    ASSERT_EQ(c.spill_planes, std::vector<int32_t>{p}) << "the turn-end plane is listed";
    EXPECT_EQ(c.rotate_blocks.size(), 5u);
    sh.apply(c);
    ASSERT_TRUE(plane_on_host(bm, a, 3));
    const int32_t hs = bm.host_plane_slots().find(a.lo[3], a.hi[3]);
    EXPECT_EQ(sh.host_plane[hs], a.lo[3]) << "the host copy holds the conversation's state";
    EXPECT_EQ(bm.host_tier_stats().rotate_planes, 1u);
    EXPECT_EQ(bm.host_tier_stats().rotate_skipped_planes, 0u);
    // Nothing left the GPU: the next turn still hits the blocks and their plane.
    EXPECT_EQ(bm.find_longest_cache_hit(a.lo.data(), a.hi.data(), 4), 4);
    EXPECT_EQ(bm.resume_advance(a.lo.data(), a.hi.data(), 4, 4 * kBs), 4 * kBs);
    // A second rotation copies nothing: the host already holds both.
    EXPECT_EQ(bm.host_spill_conversation(chain.data(), static_cast<int32_t>(chain.size())), 0);
    EXPECT_TRUE(take(bm).spill_planes.empty());
    EXPECT_EQ(bm.host_tier_stats().rotate_planes, 1u);
    EXPECT_EQ(bm.host_plane_slots().debug_check(), "");
}

// W5.4 risk 2. A restore that failed its token check (the scheduler's
// kUndoRestoreMiss) drops the GPU plane and the host copy of the same
// checkpoint. Before, the host copy stayed: every later hit restored the same
// wrong state and rewound again.
TEST(KvHostTierCheckpoints, AFailedRestoreDropsTheHostCopyToo) {
    constexpr int32_t kPlanes = 2;
    BlockManager bm(64, kBs, 8, true);
    bm.enable_state_checkpoints(kPlanes);
    bm.enable_host_tier(32, 64, /*num_host_planes=*/8, 64);
    Req a = make_req(0, seq_tokens(100, 5 * kBs));
    ASSERT_EQ(admit(bm, a), 0);
    cache_all(bm, a);
    const int32_t p = bm.checkpoint_block(a.idx, 4 * kBs, /*turn_end=*/true);
    ASSERT_GE(p, 0);
    take(bm);
    const auto chain = blocks_of(bm, a.idx);
    bm.free_request(a.idx);
    bm.host_spill_conversation(chain.data(), static_cast<int32_t>(chain.size()));
    take(bm);
    ASSERT_TRUE(plane_on_host(bm, a, 3));
    const int32_t used = bm.host_plane_slots().used();

    EXPECT_TRUE(bm.drop_checkpoint_plane(p, /*drop_host_copy=*/true));
    EXPECT_FALSE(plane_on_host(bm, a, 3)) << "the host copy of the bad state is gone";
    EXPECT_EQ(bm.host_plane_slots().used(), used - 1);
    EXPECT_EQ(bm.host_tier_stats().plane_host_dropped_bad, 1u);
    // The next hit finds the plane on neither side: no restore, a recompute.
    EXPECT_EQ(bm.resume_advance(a.lo.data(), a.hi.data(), 4, 4 * kBs), 0);
    EXPECT_EQ(bm.host_plane_slots().debug_check(), "");
}

// G2. One schedule makes four saves on a pool of 2 planes. The third save takes
// the oldest plane, which the first save attached in the same schedule: its
// bytes are written only when the step runs, so a copy of it would carry the
// previous tenant's state under block 0's hash. It is skipped and counted. After
// take_host_copies the marks are clear: the fourth save takes a plane that was
// handed over, and that one spills.
TEST(KvHostTierCheckpoints, APlaneSavedThisScheduleIsNotSpilledUntilHandedOver) {
    BlockManager bm(32, kBs, 8, true);
    bm.enable_state_checkpoints(2);
    bm.enable_host_tier(32, 64, /*num_host_planes=*/8, 64);
    Req a = make_req(0, seq_tokens(100, 4 * kBs));
    ASSERT_EQ(admit(bm, a), 0);
    cache_all(bm, a);

    const int32_t p0 = bm.checkpoint_block(0, 1 * kBs);
    const int32_t p1 = bm.checkpoint_block(0, 2 * kBs);
    ASSERT_GE(p0, 0);
    ASSERT_GE(p1, 0);
    ASSERT_NE(p0, p1);
    ASSERT_EQ(bm.checkpoint_block(0, 3 * kBs), p0) << "no free plane: the oldest cached one is taken";
    EXPECT_EQ(bm.plane_of(blocks_of(bm, 0)[0]), -1);
    EXPECT_EQ(bm.host_tier_stats().plane_unsaved_skipped, 1u);
    EXPECT_EQ(bm.host_tier_stats().plane_spilled, 0u);
    EXPECT_FALSE(plane_on_host(bm, a, 0)) << "block 0's plane holds no state of block 0";
    HostTierCopies c = take(bm);
    EXPECT_TRUE(c.spill_planes.empty());

    // Handed over: the next schedule's save takes block 1's plane, written by the step.
    ASSERT_EQ(bm.checkpoint_block(0, 4 * kBs), p1);
    EXPECT_EQ(bm.host_tier_stats().plane_unsaved_skipped, 1u);
    EXPECT_EQ(bm.host_tier_stats().plane_spilled, 1u);
    EXPECT_TRUE(plane_on_host(bm, a, 1));
    c = take(bm);
    ASSERT_EQ(c.spill_planes.size(), 1u);
    EXPECT_EQ(c.spill_planes[0], p1);
    EXPECT_EQ(bm.host_plane_slots().debug_check(), "");
}

// A hit over blocks that are on the host needs a restore-ahead job. Two
// conversations finish a 3-block prompt on a pool of 8 blocks; only B saves a
// turn end. A filler evicts both, so every block is on the host and only B's
// last block has a plane there. A job for A would restore its blocks and then
// resume the row past token 0 on a slot that holds no state:
// prepare_async_restore refuses it before it reserves anything. B's job is made.
TEST(KvHostTierCheckpoints, AHitWhoseLastBlockHasNoPlaneIsNotRestoredAhead) {
    BlockManager bm(8, kBs, 8, true);
    bm.enable_state_checkpoints(2);
    bm.enable_host_tier(32, 64, /*num_host_planes=*/8, 64);
    Req a = make_req(0, seq_tokens(100, 3 * kBs));
    Req b = make_req(1, seq_tokens(5000, 3 * kBs));
    ASSERT_EQ(admit(bm, a), 0);
    cache_all(bm, a);
    bm.free_request(a.idx);
    ASSERT_EQ(admit(bm, b), 0);
    cache_all(bm, b);
    ASSERT_GE(bm.checkpoint_block(b.idx, 3 * kBs, /*turn_end=*/true), 0);
    take(bm);
    bm.free_request(b.idx);
    Req f = make_req(2, seq_tokens(9000, 7 * kBs));  // 8 blocks: the whole pool
    ASSERT_EQ(admit(bm, f), 0);
    take(bm);
    bm.free_request(f.idx);
    for (int32_t j = 0; j < 3; ++j) {
        ASSERT_FALSE(bm.gpu_cached(a.lo[j], a.hi[j]));
        ASSERT_FALSE(bm.gpu_cached(b.lo[j], b.hi[j]));
    }
    ASSERT_EQ(bm.prefix_hit_blocks(a.lo.data(), a.hi.data(), 3), 3);
    ASSERT_TRUE(plane_on_host(bm, b, 2));
    ASSERT_FALSE(plane_on_host(bm, a, 2));

    PendingRestoreJob job;
    EXPECT_FALSE(bm.prepare_async_restore(3, 3, 3 * kBs, a.lo.data(), a.hi.data(), 3, job));
    EXPECT_EQ(bm.num_request_blocks(3), 0) << "nothing was reserved";
    EXPECT_EQ(bm.host_tier_stats().plane_restore_failed, 1u);
    EXPECT_EQ(bm.host_tier_stats().restore_ahead_jobs, 0u);

    ASSERT_TRUE(bm.prepare_async_restore(4, 4, 3 * kBs, b.lo.data(), b.hi.data(), 3, job));
    EXPECT_EQ(job.restore_blocks.size(), 3u);
    EXPECT_EQ(job.restore_planes.size(), 1u) << "B's last block brings its plane";
    EXPECT_EQ(bm.host_tier_stats().restore_ahead_jobs, 1u);
    EXPECT_EQ(bm.host_slots().debug_check(), "");
    EXPECT_EQ(bm.host_plane_slots().debug_check(), "");
}

// G3. A pool of 1 plane. Conversation A's turn end holds it. B's turn-end save
// takes it: A's spill must ride in the same ScheduleResult as B's save row,
// because the runner copies a step's spills before its saves. (After the
// hand-over the spill would run a step late and read B's state.) A returns:
// its hit ends at the plane on the host, restore-ahead reserves a plane, and
// the promoted row names that plane and is cut to the prompt's last block edge,
// so the next row saves a checkpoint there. What this test does not cover: the
// python runner that copies the planes (python/tnd/kv_host_tier.py).
TEST(KvHostTierScheduler, CheckpointSpillRidesTheSavesBatchAndAPromotedTurnNamesItsPlane) {
    Sched s(32, 256);
    s.bm.enable_state_checkpoints(1);
    s.bm.enable_host_tier(64, 64, /*num_host_planes=*/16);
    s.sched.set_request_slots(true);
    s.sched.set_host_restore_ahead(true);
    s.sched.set_host_restore_caps(4, 16);

    const auto pa = seq_tokens(100, 3 * kBs);
    s.sched.add_request(1, pa.data(), 3 * kBs, 2);
    s.run_until_done();
    ASSERT_EQ(s.bm.window_plane_stats().cached_end, 1) << "A's turn end holds the only plane";
    const Req a = make_req(-1, pa);
    ASSERT_FALSE(plane_on_host(s.bm, a, 2));

    // B: a prompt row, then the row that starts on the block edge and saves its turn end.
    const auto pb = seq_tokens(5000, 3 * kBs);
    s.sched.add_request(2, pb.data(), 3 * kBs, 2);
    const ScheduleResult& b1 = s.sched.schedule();
    ASSERT_EQ(b1.num_scheduled, 1);
    uint64_t id = 2;
    int32_t tok = 7000;
    bool fin = false;
    s.sched.update_from_output(ModelOutput{1, &id, nullptr, &tok, &fin});
    const ScheduleResult& b2 = s.sched.schedule();
    ASSERT_EQ(b2.num_scheduled, 1);
    ASSERT_EQ(b2.num_computed_tokens[0], 3 * kBs);
    ASSERT_GE(b2.save_plane[0], 0) << "B saves its turn end";
    ASSERT_EQ(b2.host_copies.spill_planes.size(), 1u)
        << "the spill of A's plane rides with the save that took it";
    EXPECT_EQ(b2.host_copies.spill_planes[0], b2.save_plane[0]);
    EXPECT_TRUE(plane_on_host(s.bm, a, 2));
    EXPECT_EQ(s.bm.host_tier_stats().plane_unsaved_skipped, 0u);
    tok = 7001;
    s.sched.update_from_output(ModelOutput{1, &id, nullptr, &tok, &fin});
    ASSERT_EQ(s.sched.num_running() + s.sched.num_waiting(), 0);

    // A's next turn: A's 3 blocks plus 20 new tokens (68 in all, 4 past the edge at 64).
    std::vector<int32_t> next = pa;
    for (int32_t k = 0; k < 20; ++k) next.push_back(60000 + k);
    s.sched.add_request(3, next.data(), static_cast<int32_t>(next.size()), 2);
    const ScheduleResult& r3 = s.sched.schedule();
    EXPECT_EQ(r3.num_scheduled, 0) << "the hit waits for its plane's restore";
    ASSERT_EQ(s.sched.num_restoring(), 1);
    const auto jobs = s.sched.take_pending_restores();
    ASSERT_EQ(jobs.size(), 1u);
    ASSERT_EQ(jobs[0].restore_planes.size(), 1u) << "the plane on the host is the only restore";
    EXPECT_TRUE(jobs[0].restore_blocks.empty()) << "A's blocks never left the GPU";
    s.sched.complete_restores({3});
    ASSERT_EQ(s.sched.num_restored_ready(), 1);

    const ScheduleResult& r4 = s.sched.schedule();
    ASSERT_EQ(r4.num_scheduled, 1);
    EXPECT_EQ(r4.req_ids[0], 3u);
    EXPECT_EQ(r4.num_computed_tokens[0], 3 * kBs);
    EXPECT_EQ(r4.restore_plane[0], jobs[0].restore_planes[0])
        << "the promoted row names the plane the job restored";
    EXPECT_EQ(r4.num_scheduled_tokens[0], kBs)
        << "cut to the last block edge (64), not the whole 20-token rest";
    EXPECT_EQ(s.bm.window_plane_stats().coverage_misses, 0u);
    EXPECT_EQ(s.bm.window_plane_stats().held, 1) << "held until the row's step folds";
    EXPECT_EQ(s.bm.host_tier_stats().restore_ahead_completed, 1u);
    EXPECT_EQ(s.bm.host_plane_slots().debug_check(), "");
}

}  // namespace
}  // namespace tnd
